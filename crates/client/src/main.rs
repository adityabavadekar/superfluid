//! Superfluid client binary: captures desktop frames through the PAL
//! [`FrameSource`], applies client-side 16x9 diff/dedup and adaptive TurboJPEG
//! encoding, connects to `superfluid-server` over real HTTP SDP/ICE signaling
//! + WebRTC, and runs actions through [`InputActuator`] (dry-run by default).

#[allow(dead_code)]
mod audio;
mod diff;
mod encode;
mod pal;
mod ring;
mod safety;
mod tracker;

use anyhow::{Context, Result};
use bytes::Buf;
use clap::Parser;
use encode::{EncodeOutcome, Encoder};
use pal::{
    FrameEvent, FrameSource, InputActuator, capture_pinray::PinraySource,
    input_dry_run::DryRunActuator,
};
use ring::FrameRing;
use safety::{FirewallDecision, PolicyFirewall, TieredFirewall};
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
    time::Duration,
};
use superfluid_protocol::{
    dsl::Action,
    now_ns,
    signal::{ClientMessage, OfferRequest, ServerMessage},
    transport::{HttpSignalClient, SignalClient, new_peer, parse_candidates},
    unix_ms, wire,
};
use tokio::{
    sync::Semaphore,
    time::{sleep, timeout},
};
use tracker::{NccPatchTracker, PassthroughTracker, TargetTracker, TrackResult};
use webrtc::data_channel::RTCDataChannel;

#[derive(Parser)]
#[command(name = "superfluid-client", version)]
struct Args {
    /// Server HTTP signaling URL (e.g. http://127.0.0.1:8787).
    #[arg(long, default_value = "http://127.0.0.1:8787")]
    server: String,
    /// Ignore saved Wayland portal grant and open the display picker.
    #[arg(long)]
    choose_screen: bool,
    /// Disable the 16x9 tile frame-diff gate and send every captured frame.
    #[arg(long)]
    no_dedup: bool,
    /// Target capture frame rate.
    #[arg(long, default_value_t = 30)]
    fps: u32,
    /// Stop after this many seconds. Defaults to continuous operation.
    #[arg(long)]
    seconds: Option<u64>,
    /// Allow non-loopback ICE candidates when connecting across LAN/WAN.
    #[arg(long)]
    allow_lan: bool,
    /// Also write metadata trace lines to stdout as JSONL.
    #[arg(long)]
    jsonl: bool,
    /// Enable real OS input injection (Linux `/dev/uinput`). Defaults to dry-run.
    #[arg(long)]
    arm_input: bool,
    /// Disable client-side 48x48 NCC moving-target tracking (for ablation).
    #[arg(long)]
    no_track: bool,
    /// Allow Tier 2 (destructive/privileged) actions without interactive confirmation.
    #[arg(long)]
    allow_tier2: bool,
    /// Suppress bare mouse cursor movement during dedup (only pass distributed UI changes).
    #[arg(long)]
    ignore_cursor: bool,
}

fn emit(dc: &Arc<RTCDataChannel>, jsonl: bool, offset_ns: i64, mut payload: Value) {
    if payload.get("ns").is_none() {
        payload["ns"] = json!(to_server_ns(now_ns(), offset_ns));
    } else if let Some(raw) = payload["ns"].as_u64() {
        payload["ns"] = json!(to_server_ns(raw, offset_ns));
    }
    if jsonl {
        println!("{payload}");
    }
    let msg = ClientMessage::Event { payload };
    if let Ok(text) = serde_json::to_string(&msg) {
        let dc = dc.clone();
        tokio::spawn(async move {
            let _ = dc.send_text(text).await;
        });
    }
}

fn to_server_ns(local_ns: u64, offset_ns: i64) -> u64 {
    (local_ns as i128 + offset_ns as i128).max(0) as u64
}

fn to_client_ns(server_ns: u64, offset_ns: i64) -> u64 {
    (server_ns as i128 - offset_ns as i128).max(0) as u64
}

async fn connect_via_signaling(
    signal: &dyn SignalClient,
    loopback_only: bool,
) -> Result<(
    webrtc::peer_connection::RTCPeerConnection,
    Arc<RTCDataChannel>,
    String,
    i64,
)> {
    let (pc, dc, opened) = new_peer(loopback_only).await?;
    let cands = Arc::new(Mutex::new(Vec::<String>::new()));
    let gathered = Arc::new(tokio::sync::Notify::new());
    let c_store = cands.clone();
    let g_sig = gathered.clone();
    pc.on_ice_candidate(Box::new(move |candidate| {
        if let Some(c) = candidate {
            if let Ok(j) = c.to_json()
                && let Ok(s) = serde_json::to_string(&j)
            {
                c_store.lock().unwrap().push(s);
            }
        } else {
            g_sig.notify_one();
        }
        Box::pin(async {})
    }));

    let offer = pc.create_offer(None).await?;
    let sdp = offer.sdp.clone();
    pc.set_local_description(offer).await?;
    let _ = timeout(Duration::from_secs(2), gathered.notified()).await;

    let req = OfferRequest {
        sdp,
        candidates: cands.lock().unwrap().clone(),
        client_unix_ms: unix_ms() as u64,
    };
    let t0 = now_ns();
    let answer = signal.exchange(&req).await?;
    let t1 = now_ns();
    let mid = (t0 + t1) / 2;
    let offset_ns = (answer.server_elapsed_ns as i128 - mid as i128)
        .clamp(i64::MIN as i128, i64::MAX as i128) as i64;
    pc.set_remote_description(
        webrtc::peer_connection::sdp::session_description::RTCSessionDescription::answer(
            answer.sdp,
        )?,
    )
    .await?;
    for cand in parse_candidates(&answer.candidates)? {
        pc.add_ice_candidate(cand).await?;
    }
    timeout(Duration::from_secs(10), opened.notified())
        .await
        .context("timed out waiting for WebRTC data channel open")?;
    Ok((pc, dc, answer.session_id, offset_ns))
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let setup_start = now_ns();
    let signal = HttpSignalClient::from_url(&args.server)?;
    let dedup = !args.no_dedup;
    let actuator: Arc<dyn InputActuator> = if args.arm_input {
        #[cfg(target_os = "linux")]
        {
            Arc::new(pal::input_linux::UinputActuator::open()?)
        }
        #[cfg(not(target_os = "linux"))]
        {
            anyhow::bail!("--arm-input is currently only implemented on Linux (uinput)")
        }
    } else {
        Arc::new(DryRunActuator)
    };
    let tracker: Arc<dyn TargetTracker> = if args.no_track {
        Arc::new(PassthroughTracker)
    } else {
        Arc::new(NccPatchTracker)
    };
    let frame_ring = Arc::new(Mutex::new(FrameRing::new(ring::DEFAULT_CAPACITY)));
    let kill_switch = Arc::new(safety::KillSwitch::new());
    let mut firewall: Box<dyn PolicyFirewall> = Box::new(TieredFirewall::new(args.allow_tier2));

    eprintln!(
        "superfluid-client v{} • server={} • dedup={} • tracker={} • actuator={}",
        superfluid_protocol::VERSION,
        args.server,
        dedup,
        tracker.name(),
        actuator.name()
    );

    let (pc, dc, session_id, offset_ns) = connect_via_signaling(&signal, !args.allow_lan).await?;
    eprintln!("Connected • session={session_id}");
    if let Ok(text) = serde_json::to_string(&ClientMessage::ClockSync {
        server_minus_client_ns: offset_ns,
    }) {
        let _ = dc.send_text(text).await;
    }

    // Bounded FIFO queue for multi-action sequences within the same epoch
    // (never drop step 2/3 of `Ctrl+l -> Type URL -> Enter`). Stale-epoch
    // actions are flushed immediately when a newer epoch or Cancel arrives.
    let (out, actions) =
        async_channel::bounded::<(u64, u64, u64, superfluid_protocol::signal::ActionEnvelope)>(64);
    let actions_flush = actions.clone();
    let window = Arc::new(Semaphore::new(2));
    let ack_window = window.clone();
    let dc_msg = dc.clone();
    let jsonl = args.jsonl;
    let latest_epoch = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let epoch_rx = latest_epoch.clone();

    dc.on_message(Box::new(move |mut msg| {
        if msg.is_string {
            let received = now_ns();
            match serde_json::from_slice::<ServerMessage>(&msg.data) {
                Ok(ServerMessage::Action(env)) => {
                    let cur_epoch = epoch_rx.load(std::sync::atomic::Ordering::Acquire);
                    if env.epoch < cur_epoch {
                        emit(
                            &dc_msg,
                            jsonl,
                            offset_ns,
                            json!({"event":"DROP","frame":env.frame,"reason":"stale_epoch","epoch":env.epoch}),
                        );
                    } else {
                        if env.epoch > cur_epoch {
                            epoch_rx.store(env.epoch, std::sync::atomic::Ordering::Release);
                            // Flush queued actions from superseded epochs immediately.
                            while let Ok((old_ep, old_frame, _, _)) = actions_flush.try_recv() {
                                if old_ep < env.epoch {
                                    emit(
                                        &dc_msg,
                                        jsonl,
                                        offset_ns,
                                        json!({"event":"DROP","frame":old_frame,"reason":"stale_epoch","epoch":old_ep}),
                                    );
                                }
                            }
                        }
                        let downlink_ns =
                            received.saturating_sub(to_client_ns(env.server_sent_ns, offset_ns));
                        emit(
                            &dc_msg,
                            jsonl,
                            offset_ns,
                            json!({
                                "event": "CLIENT_RECEIVE",
                                "frame": env.frame,
                                "epoch": env.epoch,
                                "intent": env.intent,
                                "dsl": env.dsl,
                                "action": env.action,
                                "downlink_ns": downlink_ns,
                                "age_ns": received.saturating_sub(env.capture_ns)
                            }),
                        );
                        let (ev_epoch, ev_frame) = (env.epoch, env.frame);
                        if out.try_send((ev_epoch, ev_frame, received, env)).is_err() {
                            emit(
                                &dc_msg,
                                jsonl,
                                offset_ns,
                                json!({"event":"DROP","frame":ev_frame,"reason":"executor_queue_full","epoch":ev_epoch}),
                            );
                        }
                    }
                }
                Ok(ServerMessage::Cancel { epoch, reason }) => {
                    let cur = epoch_rx.fetch_max(epoch, std::sync::atomic::Ordering::AcqRel);
                    if epoch >= cur {
                        while let Ok((_, old_frame, _, _)) = actions_flush.try_recv() {
                            emit(
                                &dc_msg,
                                jsonl,
                                offset_ns,
                                json!({"event":"DROP","frame":old_frame,"reason":"cancelled","epoch":epoch}),
                            );
                        }
                        emit(
                            &dc_msg,
                            jsonl,
                            offset_ns,
                            json!({"event":"CANCEL","frame":Value::Null,"stage":"client_queue","epoch":epoch,"reason":reason}),
                        );
                    }
                }
                Err(_) => emit(
                    &dc_msg,
                    jsonl,
                    offset_ns,
                    json!({"event":"ERROR","frame":Value::Null,"component":"client","detail":"Invalid server message"}),
                ),
            }
        } else if msg.data.len() == 8 {
            ack_window.add_permits(1);
            emit(&dc_msg, jsonl, offset_ns, json!({"event":"ACK","frame":msg.data.get_u64()}));
        } else {
            emit(
                &dc_msg,
                jsonl,
                offset_ns,
                json!({"event":"ERROR","frame":Value::Null,"component":"client","detail":"Invalid ACK"}),
            );
        }
        Box::pin(async {})
    }));

    emit(
        &dc,
        args.jsonl,
        offset_ns,
        json!({"event":"SETUP","frame":Value::Null,"screen":true,"seconds":args.seconds,"dedup":dedup,"actuator":actuator.name()}),
    );
    emit(
        &dc,
        args.jsonl,
        offset_ns,
        json!({"event":"CONNECTED","frame":Value::Null,"setup_ns":now_ns()-setup_start}),
    );

    let source: Box<dyn FrameSource> = Box::new(PinraySource {
        choose_screen: args.choose_screen,
        target_fps: args.fps,
    });
    let (frames, source_events) = source.start();
    let dc_src = dc.clone();
    let src_jsonl = args.jsonl;
    tokio::spawn(async move {
        while let Ok(ev) = source_events.recv().await {
            match ev {
                FrameEvent::Backend { name } => emit(
                    &dc_src,
                    src_jsonl,
                    offset_ns,
                    json!({"event":"SOURCE","frame":Value::Null,"backend":name}),
                ),
                FrameEvent::Gap { reason } => emit(
                    &dc_src,
                    src_jsonl,
                    offset_ns,
                    json!({"event":"SOURCE_GAP","frame":Value::Null,"component":"client","reason":reason}),
                ),
                FrameEvent::Stall { stalled_ms } => emit(
                    &dc_src,
                    src_jsonl,
                    offset_ns,
                    json!({"event":"SOURCE_STALL","frame":Value::Null,"component":"client","stalled_ms":stalled_ms}),
                ),
                FrameEvent::Recovered { stalled_ms } => emit(
                    &dc_src,
                    src_jsonl,
                    offset_ns,
                    json!({"event":"SOURCE_RECOVERED","frame":Value::Null,"component":"client","stalled_ms":stalled_ms}),
                ),
                FrameEvent::Warning { detail } => emit(
                    &dc_src,
                    src_jsonl,
                    offset_ns,
                    json!({"event":"WARN","frame":Value::Null,"component":"client","detail":detail}),
                ),
            }
        }
    });
    let dc_obs = dc.clone();
    let win_obs = window.clone();
    let observe = async {
        let mut encoder = Encoder::new(dedup, !args.ignore_cursor)?;
        let mut packer = wire::Packer::new();
        let mut last_mask: Vec<[usize; 2]> = Vec::new();
        while let Ok(item) = frames.recv().await {
            {
                let captured = item?;
                let i = captured.id;
                let start = captured.received_ns;
                emit(
                    &dc_obs,
                    args.jsonl,
                    offset_ns,
                    json!({
                        "ns": start,
                        "event": "CAPTURE",
                        "frame": i,
                        "resolution": [captured.video.width, captured.video.height],
                        "source_ns": captured.video.stream_time_ns,
                        "sequence": captured.video.sequence
                    }),
                );
                let ring_for_enc = frame_ring.clone();
                let (next_enc, outcome) = tokio::task::spawn_blocking(move || {
                    let out = encoder.encode(i, start, captured.video, Some(&ring_for_enc));
                    (encoder, out)
                })
                .await?;
                encoder = next_enc;
                let (begin, scaled, diff_ns, quality, attempts, mut packet, gate) = match outcome? {
                    EncodeOutcome::Skipped { diff_ns, gate } => {
                        let coords = gate.masked_coords();
                        let mut ev = json!({
                            "event": "DEDUP",
                            "frame": i,
                            "reason": gate.decision.skip_reason().unwrap_or("dedup_identical"),
                            "diff_ns": diff_ns,
                            "changed_tiles": gate.changed_tiles,
                            "changed_cols": gate.changed_cols,
                            "changed_rows": gate.changed_rows,
                            "changed_samples": gate.changed_samples,
                            "masked_changed_tiles": gate.masked_changed_tiles(),
                            "active_mask_tiles": gate.active_mask_tiles()
                        });
                        if coords != last_mask {
                            last_mask = coords.clone();
                            ev["masked_coords"] = json!(coords);
                        }
                        emit(&dc_obs, args.jsonl, offset_ns, ev);
                        continue;
                    }
                    EncodeOutcome::Encoded {
                        begin,
                        scaled,
                        diff_ns,
                        quality,
                        attempts,
                        packet,
                        gate,
                    } => (begin, scaled, diff_ns, quality, attempts, packet, gate),
                };
                let raw_bytes = packet.len();
                let encoded_ns = now_ns().saturating_sub(scaled + diff_ns);
                let mut ev = json!({
                    "event": "ENCODED",
                    "frame": i,
                    "capture_ns": scaled - start,
                    "queue_ns": begin - start,
                    "resize_ns": scaled - begin,
                    "diff_ns": diff_ns,
                    "encode_ns": encoded_ns,
                    "size": raw_bytes - wire::HEADER,
                    "quality": quality,
                    "attempts": attempts
                });
                if let Some(g) = gate {
                    let coords = g.masked_coords();
                    let triggers = g.trigger_coords();
                    ev["changed_tiles"] = json!(g.changed_tiles);
                    ev["changed_cols"] = json!(g.changed_cols);
                    ev["changed_rows"] = json!(g.changed_rows);
                    ev["changed_samples"] = json!(g.changed_samples);
                    ev["active_mask_tiles"] = json!(g.active_mask_tiles());
                    if coords != last_mask {
                        last_mask = coords.clone();
                        ev["masked_coords"] = json!(coords);
                    }
                    if !triggers.is_empty() {
                        ev["trigger_coords"] = json!(triggers);
                    }
                }
                emit(&dc_obs, args.jsonl, offset_ns, ev);

                let pack_start = now_ns();
                packet = packer.pack(packet)?;
                let packed = now_ns();
                if packet.len() > wire::MAX_MESSAGE_BYTES {
                    emit(
                        &dc_obs,
                        args.jsonl,
                        offset_ns,
                        json!({"event":"DROP","frame":i,"reason":"oversize"}),
                    );
                    continue;
                }
                let Ok(slot) = win_obs.try_acquire() else {
                    emit(
                        &dc_obs,
                        args.jsonl,
                        offset_ns,
                        json!({"event":"DROP","frame":i,"reason":"transport_busy"}),
                    );
                    continue;
                };
                let wire_bytes = packet.len();
                wire::stamp_header(&mut packet, i, start, now_ns());
                slot.forget();
                dc_obs.send(&packet.into()).await?;
                emit(
                    &dc_obs,
                    args.jsonl,
                    offset_ns,
                    json!({"event":"CLIENT_SEND","frame":i,"wire_bytes":wire_bytes,"raw_bytes":raw_bytes,"pack_ns":packed-pack_start}),
                );
            }
        }
        Ok::<_, anyhow::Error>(())
    };

    let dc_exec = dc.clone();
    let act_exec = actuator.clone();
    let epoch_exec = latest_epoch.clone();
    let ring_exec = frame_ring.clone();
    let tracker_exec = tracker.clone();
    let kill_exec = kill_switch.clone();
    let mut samples = VecDeque::new();
    let execute = async {
        while let Ok((epoch, i, received, env)) = actions.recv().await {
            if kill_exec.is_stopped() {
                emit(
                    &dc_exec,
                    args.jsonl,
                    offset_ns,
                    json!({"event":"DROP","frame":i,"reason":"killswitch_stopped","epoch":epoch}),
                );
                continue;
            }
            if kill_exec.is_paused() {
                emit(
                    &dc_exec,
                    args.jsonl,
                    offset_ns,
                    json!({"event":"DROP","frame":i,"reason":"user_takeover_paused","epoch":epoch}),
                );
                continue;
            }
            if epoch < epoch_exec.load(std::sync::atomic::Ordering::Acquire) {
                emit(
                    &dc_exec,
                    args.jsonl,
                    offset_ns,
                    json!({"event":"DROP","frame":i,"reason":"stale_epoch","epoch":epoch}),
                );
                continue;
            }
            // Client-side JIT moving-target tracking + velocity lead compensation.
            let track_start = now_ns();
            let (final_action, correction_px, confidence) = match &env.action {
                Action::Move { x, y }
                | Action::Click { x, y }
                | Action::DoubleClick { x, y }
                | Action::RightClick { x, y } => {
                    let tr = {
                        let guard = ring_exec.lock().unwrap();
                        tracker_exec.rebind(&guard, i, *x, *y, 8.0)
                    };
                    match tr {
                        TrackResult::Tracked {
                            x: nx,
                            y: ny,
                            correction_px,
                            confidence,
                            ..
                        } => {
                            let updated = match &env.action {
                                Action::Move { .. } => Action::Move { x: nx, y: ny },
                                Action::Click { .. } => Action::Click { x: nx, y: ny },
                                Action::DoubleClick { .. } => Action::DoubleClick { x: nx, y: ny },
                                Action::RightClick { .. } => Action::RightClick { x: nx, y: ny },
                                other => other.clone(),
                            };
                            (updated, correction_px, confidence)
                        }
                        TrackResult::Aborted { confidence } => {
                            emit(
                                &dc_exec,
                                args.jsonl,
                                offset_ns,
                                json!({
                                    "event": "DROP",
                                    "frame": i,
                                    "epoch": epoch,
                                    "reason": "track_abort",
                                    "confidence": confidence,
                                    "track_ns": now_ns() - track_start
                                }),
                            );
                            continue;
                        }
                    }
                }
                other => (other.clone(), 0.0, 1.0),
            };
            let track_ns = now_ns() - track_start;

            // Deterministic 3-tier safety firewall + 500 ms idempotency cache.
            match firewall.evaluate(epoch, env.intent, env.committed, &final_action, now_ns()) {
                FirewallDecision::Allow { .. } => {}
                FirewallDecision::Duplicate { .. } => {
                    emit(
                        &dc_exec,
                        args.jsonl,
                        offset_ns,
                        json!({"event":"DROP","frame":i,"epoch":epoch,"reason":"action_duplicate"}),
                    );
                    continue;
                }
                FirewallDecision::Blocked { reason, .. } => {
                    emit(
                        &dc_exec,
                        args.jsonl,
                        offset_ns,
                        json!({"event":"DROP","frame":i,"epoch":epoch,"reason":reason}),
                    );
                    continue;
                }
            }

            let begin = now_ns();
            emit(
                &dc_exec,
                args.jsonl,
                offset_ns,
                json!({
                    "event":"ACTION_START",
                    "frame":i,
                    "epoch":epoch,
                    "wait_ns":begin-received,
                    "track_ns":track_ns,
                    "correction_px":correction_px,
                    "confidence":confidence,
                    "dsl":final_action.to_dsl(),
                    "action":final_action
                }),
            );
            let execution_ns = match act_exec.execute(&final_action, env.duration_ms).await {
                Ok(ns) => ns,
                Err(err) => {
                    emit(
                        &dc_exec,
                        args.jsonl,
                        offset_ns,
                        json!({
                            "event": "WARN",
                            "component": "client",
                            "frame": i,
                            "epoch": epoch,
                            "detail": format!("action failed ({}): {err}", final_action.to_dsl())
                        }),
                    );
                    continue;
                }
            };
            let end = now_ns();
            let total_ns = end.saturating_sub(env.capture_ns);
            if samples.len() == 10_000 {
                samples.pop_front();
            }
            samples.push_back(total_ns);
            emit(
                &dc_exec,
                args.jsonl,
                offset_ns,
                json!({"event":"ACTION_DONE","frame":i,"epoch":epoch,"execution_ns":execution_ns,"total_ns":total_ns}),
            );
        }
        Ok::<_, anyhow::Error>(())
    };

    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    let result = tokio::select! {
        r = observe => r,
        r = execute => r,
        _ = tokio::signal::ctrl_c() => Ok(()),
        _ = terminate.recv() => Ok(()),
        _ = sleep(Duration::from_secs(args.seconds.unwrap_or(315_360_000))) => Ok(()),
    };

    let sorted = samples.make_contiguous();
    sorted.sort_unstable();
    let p = |q: usize| {
        (!sorted.is_empty()).then(|| sorted[(sorted.len() * q).div_ceil(100) - 1] as f64 / 1e6)
    };
    emit(
        &dc,
        args.jsonl,
        offset_ns,
        json!({"event":"STOP","frame":Value::Null,"samples":sorted.len(),"p50_ms":p(50),"p95_ms":p(95),"p99_ms":p(99),"pending_acks":2-window.available_permits()}),
    );
    // Give the final STOP metadata event a brief chance to flush over SCTP.
    sleep(Duration::from_millis(50)).await;
    let _ = dc.close().await;
    let _ = pc.close().await;
    eprintln!(
        "Stopped • {} actions sampled • median {} ms",
        sorted.len(),
        p(50).map_or_else(|| "—".into(), |v| format!("{v:.1}"))
    );
    result
}
