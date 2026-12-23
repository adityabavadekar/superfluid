//! Superfluid server binary: serves HTTP SDP/ICE signaling, `POST /intent`,
//! and the live dashboard; accepts WebRTC frame streams; maintains 3-tier
//! agent memory; and runs the preemptible [`StreamingBackend`] planner with
//! strict `0 FPS` idle gating on live VLM backends.

mod backend;
mod dashboard;
mod json_repair;
mod memory;
mod planner;
mod router;
mod screen_cache;
mod shell;
mod stt;
mod tools;
mod ui_snapshot;

use anyhow::{Result, bail};
use backend::{
    PlanRequest, StreamingBackend, action_parse, gemini::GeminiBackend, mock::MockBackend,
    openai_compat::OpenAiCompatBackend, pool::PoolBackend,
};
use bytes::Bytes;
use clap::Parser;
use memory::{MemoryStore, TieredMemory, needs_recall};
use planner::EpochController;
use router::{RouteDecision, Tier};
use serde_json::{Value, json};
use shell::{LinuxSystemShell, SystemShell};
use std::{
    sync::{Arc, Mutex},
    time::Duration,
};
use stt::{DeepgramSttBackend, SarvamSttBackend, SttBackend};
use superfluid_protocol::{
    dsl::{DslStreamParser, IntentTag},
    now_ns,
    signal::{ActionEnvelope, AnswerResponse, ClientMessage, ServerMessage},
    telemetry,
    transport::{new_peer, parse_candidates},
    wire,
};
use tokio::{
    sync::mpsc,
    time::{sleep, timeout},
};
use webrtc::{
    data_channel::RTCDataChannel,
    peer_connection::{RTCPeerConnection, sdp::session_description::RTCSessionDescription},
};

#[derive(Parser)]
#[command(name = "superfluid-server", version)]
struct Args {
    /// Local HTTP port serving dashboard, `/signal/offer`, and `/intent`.
    #[arg(long, default_value_t = 8787)]
    port: u16,
    /// Inference backend: `mock` ($0 default), `pool` (round-robin JSON config), `local`, `groq`, or `gemini`.
    #[arg(long, default_value = "mock")]
    backend: String,
    /// Optional path to `providers.json` for `--backend pool` (auto-loads `config/providers.json`).
    #[arg(long)]
    providers: Option<std::path::PathBuf>,
    /// Model name for `local`, `groq`, or `gemini` backends.
    #[arg(long, default_value = "gemini-3.1-flash-lite")]
    model: String,
    /// Base URL for `--backend local` (Ollama / vLLM / llama.cpp).
    #[arg(long, default_value = "http://127.0.0.1:11434/v1/chat/completions")]
    endpoint: String,
    /// Simulated model latency per decision in milliseconds (`mock` backend).
    #[arg(long, default_value_t = 500)]
    decision_ms: u64,
    /// Allow non-loopback ICE candidates when accepting remote clients.
    #[arg(long)]
    allow_lan: bool,
    /// Stream per-frame JSONL events to stdout in addition to `logs/superfluid.jsonl`.
    #[arg(long)]
    jsonl: bool,
    /// Stop automatically after this many seconds. Defaults to continuous operation.
    #[arg(long)]
    seconds: Option<u64>,
    /// Enable real OS shell actions (`xdg-open`, app launches, window focus).
    #[arg(long)]
    arm_shell: bool,
    /// Optional cloud escalation model when `GEMINI_API_KEY` is set.
    #[arg(long, default_value = "gemini-3.1-flash-lite")]
    cloud_model: String,
}

struct ActiveSession {
    pc: RTCPeerConnection,
    dc: Arc<RTCDataChannel>,
}

struct PendingTurn {
    frame: u64,
    capture_ns: u64,
    jpeg: Bytes,
    committed: bool,
    user_prompt: String,
    assigned_epoch: Option<u64>,
    use_cloud: bool,
    reply_tx: Option<tokio::sync::oneshot::Sender<Value>>,
}

type BuiltBackend = (Arc<dyn StreamingBackend>, Option<Arc<PoolBackend>>);

fn build_backend(args: &Args) -> Result<BuiltBackend> {
    match args.backend.as_str() {
        "mock" => Ok((
            Arc::new(MockBackend {
                decision_ms: args.decision_ms,
            }),
            None,
        )),
        "pool" => {
            let pool = Arc::new(PoolBackend::load(args.providers.as_deref())?);
            Ok((pool.clone(), Some(pool)))
        }
        "local" => Ok((
            Arc::new(OpenAiCompatBackend::new(
                &args.endpoint,
                args.model.clone(),
            )?),
            None,
        )),
        "groq" => {
            let m = if args.model == "gemini-3.1-flash-lite" {
                None
            } else {
                Some(args.model.clone())
            };
            let pool = Arc::new(PoolBackend::groq_from_env(m)?);
            Ok((pool.clone(), Some(pool)))
        }
        "gemini" => Ok((Arc::new(GeminiBackend::from_env(args.model.clone())?), None)),
        other => {
            bail!("unknown --backend '{other}' (expected mock, pool, local, groq, or gemini)")
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let (backend, pool_ref) = build_backend(&args)?;
    let cloud_backend: Option<Arc<dyn StreamingBackend>> =
        if matches!(backend.name(), "gemini" | "pool") {
            Some(backend.clone())
        } else if std::env::var_os("GEMINI_API_KEY").is_some() {
            GeminiBackend::from_env(args.cloud_model.clone())
                .ok()
                .map(|b| Arc::new(b) as Arc<dyn StreamingBackend>)
        } else {
            None
        };
    let sys_shell: Arc<dyn SystemShell> = Arc::new(LinuxSystemShell::new(args.arm_shell));
    let stt_backend: Option<Arc<dyn SttBackend>> = DeepgramSttBackend::from_env()
        .map(|b| Arc::new(b) as Arc<dyn SttBackend>)
        .or_else(|| SarvamSttBackend::from_env().map(|b| Arc::new(b) as Arc<dyn SttBackend>));
    let session = telemetry::Session::start(args.decision_ms, backend.name(), true)?;
    let session_id = session.id().to_string();
    eprintln!(
        "Shell skills {} • cloud_t4={} • stt={}",
        sys_shell.name(),
        cloud_backend.is_some(),
        stt_backend.as_ref().map_or("off", |s| s.name())
    );
    if let Some(pool) = &pool_ref {
        eprintln!("Pool        {}", pool.summary());
    }
    eprintln!(
        "superfluid-server v{} • backend={} • idle_gate={} • logs/superfluid.jsonl",
        superfluid_protocol::VERSION,
        backend.name(),
        backend.requires_active_intent()
    );

    let (turn_tx, turn_rx) = async_channel::bounded::<PendingTurn>(1);
    let epoch_ctrl = Arc::new(EpochController::new());
    let memory: Arc<Mutex<Box<dyn MemoryStore>>> =
        Arc::new(Mutex::new(Box::new(TieredMemory::new())));
    let active_peer: Arc<Mutex<Option<ActiveSession>>> = Arc::new(Mutex::new(None));
    let dc_slot: Arc<Mutex<Option<Arc<RTCDataChannel>>>> = Arc::new(Mutex::new(None));
    let latest_frame: Arc<Mutex<Option<(u64, u64, Bytes)>>> = Arc::new(Mutex::new(None));
    let clock_offset = Arc::new(std::sync::atomic::AtomicI64::new(0));
    let (dc_ready_tx, mut dc_ready_rx) = mpsc::channel::<Arc<RTCDataChannel>>(1);

    let signal_session_id = session_id.clone();
    let signal_decision_ms = args.decision_ms;
    let signal_loopback = !args.allow_lan;
    let signal_turn_tx = turn_tx.clone();
    let signal_epoch = epoch_ctrl.clone();
    let signal_peer = active_peer.clone();
    let signal_dc_slot = dc_slot.clone();
    let signal_offset = clock_offset.clone();
    let signal_memory = memory.clone();
    let signal_latest = latest_frame.clone();
    let backend_requires_intent = backend.requires_active_intent();

    let signal_handler: dashboard::SignalHandler = Arc::new(move |offer| {
        let sid = signal_session_id.clone();
        let t_tx = signal_turn_tx.clone();
        let ep = signal_epoch.clone();
        let peer_store = signal_peer.clone();
        let dc_store = signal_dc_slot.clone();
        let off_store = signal_offset.clone();
        let mem_store = signal_memory.clone();
        let latest_store = signal_latest.clone();
        let ready_tx = dc_ready_tx.clone();
        Box::pin(async move {
            let (pc, dc, opened) = new_peer(signal_loopback).await?;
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

            let ack_dc = Arc::downgrade(&dc);
            let msg_turn_tx = t_tx.clone();
            let msg_epoch = ep.clone();
            let msg_offset = off_store.clone();
            let msg_mem = mem_store.clone();
            let msg_latest = latest_store.clone();
            let cancel_dc = Arc::downgrade(&dc);
            dc.on_message(Box::new(move |msg| {
                if msg.is_string {
                    if let Ok(client_msg) = serde_json::from_slice::<ClientMessage>(&msg.data) {
                        match client_msg {
                            ClientMessage::ClockSync {
                                server_minus_client_ns,
                            } => {
                                msg_offset.store(
                                    server_minus_client_ns,
                                    std::sync::atomic::Ordering::Release,
                                );
                            }
                            ClientMessage::Event { mut payload } => {
                                if payload.get("ns").is_none() {
                                    payload["ns"] = json!(now_ns());
                                }
                                dashboard::record(payload);
                            }
                            ClientMessage::Intent {
                                epoch,
                                frame,
                                intent,
                                committed,
                                prompt,
                            } => {
                                if intent != IntentTag::Act {
                                    dashboard::record(json!({
                                        "ns": now_ns(),
                                        "event": "INTENT_IGNORED",
                                        "frame": frame,
                                        "epoch": epoch,
                                        "intent": intent
                                    }));
                                    return Box::pin(async {});
                                }
                                let new_epoch = msg_epoch.preempt(epoch);
                                let (fid, cap_ns, jpeg) = msg_latest
                                    .lock()
                                    .unwrap()
                                    .clone()
                                    .unwrap_or((frame.unwrap_or(0), now_ns(), Bytes::new()));
                                msg_mem.lock().unwrap().record_episode(
                                    now_ns(),
                                    frame.unwrap_or(fid),
                                    None,
                                    "utterance",
                                    prompt.clone(),
                                );
                                let _ = msg_turn_tx.force_send(PendingTurn {
                                    frame: frame.unwrap_or(fid),
                                    capture_ns: cap_ns,
                                    jpeg,
                                    committed,
                                    user_prompt: prompt,
                                    assigned_epoch: Some(new_epoch),
                                    use_cloud: false,
                                    reply_tx: None,
                                });
                                dashboard::record(json!({
                                    "ns": now_ns(),
                                    "event": "PREEMPT",
                                    "frame": frame.unwrap_or(fid),
                                    "epoch": new_epoch,
                                    "reason": if committed { "voice_commit" } else { "voice_speculate" }
                                }));
                            }
                            ClientMessage::Preempt { epoch, reason } => {
                                let new_epoch = msg_epoch.preempt(epoch);
                                dashboard::record(json!({
                                    "ns": now_ns(),
                                    "event": "PREEMPT",
                                    "frame": Value::Null,
                                    "epoch": new_epoch,
                                    "reason": reason
                                }));
                                if let Some(dc) = cancel_dc.upgrade() {
                                    let text = serde_json::to_string(&ServerMessage::Cancel {
                                        epoch: new_epoch,
                                        reason,
                                    })
                                    .unwrap_or_default();
                                    return Box::pin(async move {
                                        let _ = dc.send_text(text).await;
                                    });
                                }
                            }
                        }
                    }
                    return Box::pin(async {});
                }
                let Ok((i, start, sent, packet)) = wire::unpack(msg.data) else {
                    dashboard::record(json!({"ns":now_ns(),"event":"ERROR","frame":Value::Null,"component":"server","detail":"Invalid frame"}));
                    return Box::pin(async {});
                };
                let received = now_ns();
                let off = msg_offset.load(std::sync::atomic::Ordering::Acquire) as i128;
                let sent_srv = (sent as i128 + off).max(0) as u64;
                let start_srv = (start as i128 + off).max(0) as u64;
                dashboard::record(json!({
                    "ns": received,
                    "event": "SERVER_RECEIVE",
                    "frame": i,
                    "uplink_ns": received.saturating_sub(sent_srv),
                    "frame_ns": received.saturating_sub(start_srv)
                }));
                dashboard::preview(packet.clone());
                msg_mem.lock().unwrap().push_frame(i, received, packet.clone());
                *msg_latest.lock().unwrap() = Some((i, start, packet.clone()));

                // Strict 0-FPS idle inference gate: live VLM backends only run on explicit intent.
                if !backend_requires_intent
                    && let Ok(Some(old)) = msg_turn_tx.force_send(PendingTurn {
                        frame: i,
                        capture_ns: start,
                        jpeg: packet,
                        committed: true,
                        user_prompt: String::new(),
                        assigned_epoch: None,
                        use_cloud: false,
                        reply_tx: None,
                    })
                {
                    dashboard::record(json!({
                        "ns": received,
                        "event": "DROP",
                        "frame": old.frame,
                        "reason": "server_busy"
                    }));
                }
                let peer = ack_dc.upgrade();
                Box::pin(async move {
                    if let Some(dc) = peer
                        && let Err(e) = dc.send(&i.to_be_bytes().to_vec().into()).await
                    {
                        dashboard::record(json!({"ns":now_ns(),"event":"ERROR","frame":i,"component":"server","detail":e.to_string()}));
                    }
                })
            }));

            pc.set_remote_description(RTCSessionDescription::offer(offer.sdp)?)
                .await?;
            let answer = pc.create_answer(None).await?;
            let sdp = answer.sdp.clone();
            pc.set_local_description(answer).await?;
            for cand in parse_candidates(&offer.candidates)? {
                pc.add_ice_candidate(cand).await?;
            }
            let _ = timeout(Duration::from_secs(2), gathered.notified()).await;

            *dc_store.lock().unwrap() = Some(dc.clone());
            let _ = ready_tx.try_send(dc.clone());
            let prev = peer_store.lock().unwrap().replace(ActiveSession { pc, dc });
            if let Some(old) = prev {
                let _ = old.dc.close().await;
                let _ = old.pc.close().await;
            }
            tokio::spawn(async move {
                let _ = timeout(Duration::from_secs(10), opened.notified()).await;
            });

            Ok(AnswerResponse {
                sdp,
                candidates: cands.lock().unwrap().clone(),
                session_id: sid,
                decision_ms: signal_decision_ms,
                server_elapsed_ns: now_ns(),
            })
        })
    });

    let preempt_dc = dc_slot.clone();
    let preempt_epoch = epoch_ctrl.clone();
    let preempt_handler: dashboard::PreemptHandler = Arc::new(move |reason| {
        let dc_store = preempt_dc.clone();
        let ep = preempt_epoch.clone();
        Box::pin(async move {
            let new_epoch = ep.preempt(ep.current());
            dashboard::record(json!({
                "ns": now_ns(),
                "event": "PREEMPT",
                "frame": Value::Null,
                "epoch": new_epoch,
                "reason": reason
            }));
            let dc_opt = dc_store.lock().unwrap().clone();
            if let Some(dc) = dc_opt
                && let Ok(text) = serde_json::to_string(&ServerMessage::Cancel {
                    epoch: new_epoch,
                    reason: reason.clone(),
                })
            {
                let _ = dc.send_text(text).await;
            }
            Ok(json!({
                "route": "preempt",
                "tier": Tier::Cancel.as_str(),
                "epoch": new_epoch,
                "cancelled": true,
                "reason": reason
            }))
        })
    });

    // Shared prompt dispatcher used by both `POST /intent` (live=false) and
    // `POST /voice?live=1` (live=true with side-speech & backchannel shielding).
    type DispatchFn = Arc<
        dyn Fn(String, bool) -> superfluid_protocol::transport::BoxFuture<'static, Result<Value>>
            + Send
            + Sync,
    >;
    let intent_dc = dc_slot.clone();
    let intent_latest = latest_frame.clone();
    let intent_epoch = epoch_ctrl.clone();
    let intent_mem = memory.clone();
    let intent_tx = turn_tx.clone();
    let intent_preempt = preempt_handler.clone();
    let last_cmd: Arc<Mutex<Option<(u64, String)>>> = Arc::new(Mutex::new(None));
    let dispatch_prompt: DispatchFn = Arc::new(move |prompt, live_voice| {
        let dc_store = intent_dc.clone();
        let latest_store = intent_latest.clone();
        let ep = intent_epoch.clone();
        let mem = intent_mem.clone();
        let t_tx = intent_tx.clone();
        let preempt = intent_preempt.clone();
        let prev_cmd = last_cmd.clone();
        Box::pin(async move {
            let (frame_id, capture_ns, jpeg) =
                latest_store
                    .lock()
                    .unwrap()
                    .clone()
                    .unwrap_or((0, now_ns(), Bytes::new()));

            let send_actions =
                |epoch: u64,
                 route_label: &'static str,
                 actions: Vec<superfluid_protocol::dsl::Action>| {
                    let dc_opt = dc_store.lock().unwrap().clone();
                    async move {
                        let mut sent = Vec::new();
                        for action in actions {
                            let dsl = action.to_dsl();
                            sent.push(dsl.clone());
                            let env = ActionEnvelope {
                                epoch,
                                frame: frame_id,
                                capture_ns,
                                server_sent_ns: now_ns(),
                                intent: IntentTag::Act,
                                committed: true,
                                dsl: dsl.clone(),
                                duration_ms: 0,
                                action,
                            };
                            if let Some(dc) = &dc_opt
                                && let Ok(text) =
                                    serde_json::to_string(&ServerMessage::Action(env.clone()))
                            {
                                let _ = dc.send_text(text).await;
                            }
                            dashboard::record(json!({
                                "ns": now_ns(),
                                "event": "SERVER_SEND",
                                "frame": frame_id,
                                "epoch": epoch,
                                "route": route_label,
                                "dsl": dsl,
                                "action": env.action,
                                "decision_ns": 0
                            }));
                        }
                        sent
                    }
                };

            let now = now_ns();
            let engaged = {
                let guard = prev_cmd.lock().unwrap();
                guard
                    .as_ref()
                    .is_some_and(|(prev_ns, _)| now.saturating_sub(*prev_ns) <= 15_000_000_000)
            };
            let decision = if live_voice {
                router::route_live_transcript(&prompt, engaged)
            } else {
                router::route_prompt(&prompt)
            };

            match decision {
                RouteDecision::Empty => Ok(json!({
                    "route": "ignored",
                    "tier": Tier::Ignored.as_str(),
                    "actions": []
                })),
                RouteDecision::Cancel { reason } => {
                    dashboard::record(json!({
                        "ns": now_ns(),
                        "event": "ROUTED",
                        "frame": frame_id,
                        "epoch": ep.current(),
                        "tier": Tier::Cancel.as_str(),
                        "route": "preempt",
                        "reason": reason,
                        "prompt": prompt
                    }));
                    preempt(reason.to_string()).await
                }
                RouteDecision::Ignored { intent, reason } => {
                    // Never preempt or distract active work on backchannels/random self-talk!
                    dashboard::record(json!({
                        "ns": now_ns(),
                        "event": "INTENT_IGNORED",
                        "frame": frame_id,
                        "epoch": ep.current(),
                        "intent": intent,
                        "reason": reason,
                        "prompt": prompt
                    }));
                    Ok(json!({
                        "route": "ignored",
                        "tier": Tier::Ignored.as_str(),
                        "intent": intent,
                        "reason": reason,
                        "ignored": true,
                        "actions": []
                    }))
                }
                RouteDecision::DirectDsl { actions } => {
                    let (epoch, _) = ep.begin_turn();
                    mem.lock().unwrap().record_episode(
                        now_ns(),
                        frame_id,
                        None,
                        "utterance",
                        prompt.clone(),
                    );
                    let sent = send_actions(epoch, "instant", actions).await;
                    dashboard::record(json!({
                        "ns": now_ns(),
                        "event": "ROUTED",
                        "frame": frame_id,
                        "epoch": epoch,
                        "tier": Tier::DirectDsl.as_str(),
                        "route": "instant",
                        "branch": "direct_dsl",
                        "prompt": prompt,
                        "actions": sent
                    }));
                    ep.finish_turn(epoch);
                    Ok(json!({
                        "route": "instant",
                        "tier": Tier::DirectDsl.as_str(),
                        "epoch": epoch,
                        "decision_ms": 0.1,
                        "actions": sent
                    }))
                }
                RouteDecision::FastAction {
                    matched,
                    similarity,
                    actions,
                } => {
                    // Instant predefined shortcut (<1 ms, $0); preempts stale turns so
                    // voice commands like "switch tab" or "pause" fire immediately.
                    let epoch = ep.preempt(ep.current());
                    mem.lock().unwrap().record_episode(
                        now_ns(),
                        frame_id,
                        None,
                        "utterance",
                        prompt.clone(),
                    );
                    let sent = send_actions(epoch, "instant", actions).await;
                    let sim_r = (similarity * 1000.0).round() / 1000.0;
                    dashboard::record(json!({
                        "ns": now_ns(),
                        "event": "ROUTED",
                        "frame": frame_id,
                        "epoch": epoch,
                        "tier": Tier::FastAction.as_str(),
                        "route": "instant",
                        "matched": matched,
                        "similarity": sim_r,
                        "prompt": prompt,
                        "actions": sent
                    }));
                    ep.finish_turn(epoch);
                    Ok(json!({
                        "route": "instant",
                        "tier": Tier::FastAction.as_str(),
                        "matched": matched,
                        "similarity": sim_r,
                        "epoch": epoch,
                        "decision_ms": 0.2,
                        "actions": sent
                    }))
                }
                RouteDecision::AgentTurn { cleaned_prompt } => {
                    let epoch = ep.preempt(ep.current());
                    // Always attach the recent prior command (within 15s) as neutral
                    // conversational context — no hardcoded correction phrases needed.
                    // The unified model natively handles pivots, follow-ups, or asides
                    // in any language.
                    let effective_prompt = {
                        let mut guard = prev_cmd.lock().unwrap();
                        let ctx = if let Some((prev_ns, prior)) = guard.as_ref()
                            && now.saturating_sub(*prev_ns) <= 15_000_000_000
                        {
                            format!(
                                "Recent prior utterance ({:.1}s ago): \"{prior}\"\nCurrent utterance: \"{cleaned_prompt}\"",
                                now.saturating_sub(*prev_ns) as f64 / 1e9
                            )
                        } else {
                            cleaned_prompt.clone()
                        };
                        *guard = Some((now, cleaned_prompt.clone()));
                        ctx
                    };
                    mem.lock().unwrap().record_episode(
                        now,
                        frame_id,
                        None,
                        "utterance",
                        cleaned_prompt.clone(),
                    );
                    dashboard::record(json!({
                        "ns": now_ns(),
                        "event": "ROUTED",
                        "frame": frame_id,
                        "epoch": epoch,
                        "tier": Tier::UnifiedAgent.as_str(),
                        "route": "unified",
                        "engaged": engaged,
                        "prompt": cleaned_prompt
                    }));
                    dashboard::record(json!({
                        "ns": now_ns(),
                        "event": "INTENT",
                        "frame": frame_id,
                        "epoch": epoch,
                        "route": "unified",
                        "prompt": cleaned_prompt
                    }));
                    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
                    let _ = t_tx.force_send(PendingTurn {
                        frame: frame_id,
                        capture_ns,
                        jpeg,
                        committed: true,
                        user_prompt: effective_prompt,
                        assigned_epoch: Some(epoch),
                        use_cloud: false,
                        reply_tx: Some(reply_tx),
                    });
                    match timeout(Duration::from_secs(28), reply_rx).await {
                        Ok(Ok(reply)) => Ok(reply),
                        _ => Ok(json!({
                            "route": "backend",
                            "tier": "unified_agent",
                            "epoch": epoch,
                            "frame": frame_id
                        })),
                    }
                }
            }
        })
    });

    let intent_dispatch = dispatch_prompt.clone();
    let intent_handler: dashboard::IntentHandler = Arc::new(move |prompt, live| {
        let d = intent_dispatch.clone();
        Box::pin(async move { d(prompt, live).await })
    });

    let voice_stt = stt_backend.clone();
    let voice_dispatch = dispatch_prompt.clone();
    let voice_handler: dashboard::VoiceHandler = Arc::new(move |audio, content_type, live| {
        let stt = voice_stt.clone();
        let dispatch = voice_dispatch.clone();
        Box::pin(async move {
            let Some(stt) = stt else {
                dashboard::record(json!({
                    "ns": now_ns(),
                    "event": "STT_ERROR",
                    "component": "server",
                    "error": "STT not configured (set DEEPGRAM_API_KEY or SARVAM_API_KEY in .env)"
                }));
                bail!("STT not configured (set DEEPGRAM_API_KEY or SARVAM_API_KEY in .env)");
            };
            let ext = SarvamSttBackend::ext_from_content_type(content_type.as_deref());
            let audio_bytes = audio.len();
            let res = match stt.transcribe(&audio, ext).await {
                Ok(r) => r,
                Err(err) => {
                    dashboard::record(json!({
                        "ns": now_ns(),
                        "event": "STT_ERROR",
                        "component": "server",
                        "provider": stt.name(),
                        "audio_bytes": audio_bytes,
                        "live": live,
                        "error": err.to_string()
                    }));
                    return Err(err);
                }
            };
            dashboard::record(json!({
                "ns": now_ns(),
                "event": "STT_RESULT",
                "provider": stt.name(),
                "model": res.model,
                "language_code": res.language_code,
                "transcript": res.transcript,
                "live": live,
                "audio_bytes": audio_bytes,
                "stt_ms": (res.stt_ns as f64 / 1e6 * 10.0).round() / 10.0,
                "stt_ns": res.stt_ns
            }));
            let intent = if res.transcript.is_empty() {
                json!({"route": "ignored", "tier": "ignored_speech", "ignored": true, "actions": []})
            } else {
                dispatch(res.transcript.clone(), live).await?
            };
            Ok(json!({
                "transcript": res.transcript,
                "language_code": res.language_code,
                "live": live,
                "stt_ms": (res.stt_ns as f64 / 1e6 * 10.0).round() / 10.0,
                "intent": intent
            }))
        })
    });

    /// Pre-warmed local screen & OS baseline captured at speech onset (`StartOfTurn`).
    #[derive(Clone)]
    struct BaselineSnapshot {
        captured_ns: u64,
        frame_id: u64,
        resolution: [usize; 2],
        ui_snap: Option<ui_snapshot::UiSnapshot>,
        os_snapshot: String,
        decode_ms: f64,
        kwin_ms: f64,
    }
    let baseline_store: Arc<Mutex<Option<BaselineSnapshot>>> = Arc::new(Mutex::new(None));
    let prefill_latest = latest_frame.clone();
    let prefill_shell = sys_shell.clone();
    let prefill_store = baseline_store.clone();
    let prefill_handler: dashboard::PrefillHandler = Arc::new(move || {
        let latest = prefill_latest.clone();
        let shell = prefill_shell.clone();
        let store = prefill_store.clone();
        Box::pin(async move {
            let t0 = now_ns();
            // Pre-warm the persistent TLS + HTTP/2 socket to Gemini in parallel with local
            // TurboJPEG + KWin snapshot prefill so `EndOfTurn` sees 0 ms handshake overhead.
            backend::gemini::warm_gemini_connection();
            let frame_opt = latest.lock().unwrap().clone();
            let result = tokio::task::spawn_blocking(move || -> Result<BaselineSnapshot> {
                let mut resolution = [0usize; 2];
                let mut ui_snap = None;
                let mut frame_id = 0u64;
                let dec_t0 = now_ns();
                if let Some((fid, _cap_ns, jpeg)) = frame_opt {
                    frame_id = fid;
                    if !jpeg.is_empty() {
                        let mut dec = turbojpeg::Decompressor::new()?;
                        let header = dec.read_header(&jpeg)?;
                        let mut buf = vec![0u8; header.width * header.height * 4];
                        dec.decompress(
                            &jpeg,
                            turbojpeg::Image {
                                pixels: &mut buf,
                                width: header.width,
                                height: header.height,
                                pitch: header.width * 4,
                                format: turbojpeg::PixelFormat::BGRX,
                            },
                        )?;
                        resolution = [header.width, header.height];
                        ui_snap =
                            Some(ui_snapshot::analyze_bgrx(&buf, header.width, header.height));
                    }
                }
                let decode_ms = now_ns().saturating_sub(dec_t0) as f64 / 1e6;
                let kw_t0 = now_ns();
                let os_snapshot = shell.snapshot_for_llm();
                let kwin_ms = now_ns().saturating_sub(kw_t0) as f64 / 1e6;
                Ok(BaselineSnapshot {
                    captured_ns: now_ns(),
                    frame_id,
                    resolution,
                    ui_snap,
                    os_snapshot,
                    decode_ms,
                    kwin_ms,
                })
            })
            .await??;
            let total_ms = now_ns().saturating_sub(t0) as f64 / 1e6;
            let elements = result.ui_snap.as_ref().map_or(0, |s| s.elements.len());
            let modality = result
                .ui_snap
                .as_ref()
                .map_or("TEXT_ONLY", |s| s.modality.as_str());
            let fid = result.frame_id;
            let dec_ms = (result.decode_ms * 10.0).round() / 10.0;
            let kw_ms = (result.kwin_ms * 10.0).round() / 10.0;
            let tot_ms = (total_ms * 10.0).round() / 10.0;
            *store.lock().unwrap() = Some(result);
            dashboard::record(json!({
                "ns": now_ns(),
                "event": "PREFILL_READY",
                "component": "server",
                "frame": fid,
                "decode_ms": dec_ms,
                "kwin_ms": kw_ms,
                "total_ms": tot_ms,
                "elements": elements,
                "modality": modality
            }));
            Ok(json!({
                "ok": true,
                "frame": fid,
                "decode_ms": dec_ms,
                "kwin_ms": kw_ms,
                "total_ms": tot_ms,
                "elements": elements,
                "modality": modality
            }))
        })
    });

    dashboard::start(
        args.port,
        args.decision_ms,
        backend.name(),
        stt_backend.is_some(),
        args.jsonl,
        dashboard::Handlers {
            signal: signal_handler,
            intent: intent_handler,
            voice: voice_handler,
            preempt: preempt_handler,
            prefill: prefill_handler,
        },
    )
    .await?;

    let mut current_dc: Option<Arc<RTCDataChannel>> = None;
    let plan_backend = backend.clone();
    let plan_epoch = epoch_ctrl.clone();
    let plan_offset = clock_offset.clone();
    let plan_memory = memory.clone();
    let plan_shell = sys_shell.clone();
    let plan_baseline = baseline_store.clone();
    let plan_latest = latest_frame.clone();
    let decide = async {
        let mut decoder = turbojpeg::Decompressor::new()?;
        let mut decode_buf: Vec<u8> = Vec::new();
        let mut screen_cache = screen_cache::ScreenCache::new();
        let mut prev_luma: Option<Vec<u8>> = None;
        while let Ok(turn) = turn_rx.recv().await {
            while let Ok(dc) = dc_ready_rx.try_recv() {
                current_dc = Some(dc);
            }
            let dc_opt = current_dc.clone();
            // For continuous mock-frame turns with no connected client and no explicit HTTP reply, skip.
            if dc_opt.is_none() && turn.reply_tx.is_none() {
                continue;
            }
            let i = turn.frame;
            let start = turn.capture_ns;
            let jpeg = turn.jpeg;
            let turn_committed = turn.committed;
            let mut reply_tx = turn.reply_tx;
            let (epoch, cancel) = match turn.assigned_epoch {
                Some(ep) => plan_epoch.activate_turn(ep),
                None => plan_epoch.begin_turn(),
            };
            if cancel.is_cancelled() {
                continue;
            }
            let decision_start = now_ns();
            let off = plan_offset.load(std::sync::atomic::Ordering::Acquire) as i128;
            let start_srv = (start as i128 + off).max(0) as u64;
            dashboard::record(json!({
                "ns": decision_start,
                "event": "DECISION_START",
                "frame": i,
                "epoch": epoch,
                "prompt": turn.user_prompt,
                "age_ns": decision_start.saturating_sub(start_srv)
            }));

            // Reuse speech-onset prefilled baseline when fresh (< 8 s) to skip
            // decode + UI labeler + KWin window query off the EndOfTurn critical path.
            let prefilled = plan_baseline
                .lock()
                .unwrap()
                .take()
                .filter(|b| decision_start.saturating_sub(b.captured_ns) <= 8_000_000_000);
            let mut reused_decode = false;
            let mut reused_os = false;
            let mut saved_ms = 0.0f64;
            let pre_speech_luma = prefilled
                .as_ref()
                .and_then(|b| b.ui_snap.as_ref().map(|s| s.luma_320x180.clone()));

            let (size, ui_snap) = if let Some(b) = prefilled.as_ref()
                && b.frame_id == i
                && b.ui_snap.is_some()
            {
                reused_decode = true;
                saved_ms += b.decode_ms;
                (b.resolution, b.ui_snap.clone())
            } else if jpeg.is_empty() {
                ([0, 0], None)
            } else {
                let jpeg_for_decode = jpeg.clone();
                let (next_dec, next_buf, decoded) = tokio::task::spawn_blocking(move || {
                    let res = (|| -> Result<([usize; 2], ui_snapshot::UiSnapshot)> {
                        let header = decoder.read_header(&jpeg_for_decode)?;
                        let needed = header.width * header.height * 4;
                        if decode_buf.len() < needed {
                            decode_buf.resize(needed, 0);
                        }
                        decoder.decompress(
                            &jpeg_for_decode,
                            turbojpeg::Image {
                                pixels: &mut decode_buf[..needed],
                                width: header.width,
                                height: header.height,
                                pitch: header.width * 4,
                                format: turbojpeg::PixelFormat::BGRX,
                            },
                        )?;
                        let snap = ui_snapshot::analyze_bgrx(
                            &decode_buf[..needed],
                            header.width,
                            header.height,
                        );
                        Ok(([header.width, header.height], snap))
                    })();
                    (decoder, decode_buf, res)
                })
                .await?;
                decoder = next_dec;
                decode_buf = next_buf;
                let (sz, snap) = decoded?;
                (sz, Some(snap))
            };
            dashboard::record(json!({
                "ns": now_ns(),
                "event": "DECODED",
                "frame": i,
                "epoch": epoch,
                "resolution": size,
                "reused_prefill": reused_decode,
                "decode_ns": now_ns().saturating_sub(decision_start)
            }));

            // Live OS/window snapshot + scan-once perceptual screen cache + dirty-region delta.
            let use_unified_tools = plan_backend.requires_active_intent();
            let os_snapshot = if !use_unified_tools {
                String::new()
            } else if let Some(b) = prefilled.as_ref()
                && !b.os_snapshot.is_empty()
                && decision_start.saturating_sub(b.captured_ns) <= 3_500_000_000
            {
                reused_os = true;
                saved_ms += b.kwin_ms;
                b.os_snapshot.clone()
            } else {
                let sh_clone = plan_shell.clone();
                tokio::task::spawn_blocking(move || sh_clone.snapshot_for_llm())
                    .await
                    .unwrap_or_default()
            };
            if reused_decode || reused_os {
                dashboard::record(json!({
                    "ns": now_ns(),
                    "event": "PREFILL_REUSED",
                    "component": "server",
                    "frame": i,
                    "epoch": epoch,
                    "reused_decode": reused_decode,
                    "reused_os": reused_os,
                    "saved_ms": (saved_ms * 10.0).round() / 10.0
                }));
            }
            if let Some(base_luma) = pre_speech_luma
                && !reused_decode
            {
                // Compare current post-speech frame against the pre-speech baseline
                // so any popup/scroll/hover change during speech is surfaced cleanly.
                prev_luma = Some(base_luma);
            }
            let focused_app_hint = os_snapshot
                .lines()
                .find_map(|l| l.strip_prefix("focused: "))
                .and_then(|l| l.split(" | ").next())
                .unwrap_or("unknown")
                .to_string();

            let mut active_screen_id: Option<u64> = None;
            let mut cache_hit_meta: Option<Value> = None;
            let mut cache_context = String::new();
            let mut dirty_context = String::new();
            let mut ui_json_context = String::new();
            let mut modality_label = "TEXT_ONLY";

            if let Some(snap) = &ui_snap {
                modality_label = snap.modality.as_str();
                ui_json_context = snap.to_minified_json(plan_shell.os_name());
                if let Some(prev) = &prev_luma
                    && let Some(dirty) = ui_snapshot::compute_dirty_region(prev, &snap.luma_320x180)
                {
                    dirty_context = if dirty.is_scene_cut {
                        format!(
                            "dirty_region: scene_cut ({:.0}% changed)",
                            dirty.changed_frac * 100.0
                        )
                    } else {
                        format!(
                            "dirty_region: localized {:?} ({:.0}% changed)",
                            dirty.rect,
                            dirty.changed_frac * 100.0
                        )
                    };
                }
                if let Some(hit) = screen_cache.lookup(&snap.luma_320x180) {
                    active_screen_id = Some(hit.screen_id);
                    cache_context = hit.context_summary();
                    cache_hit_meta = Some(json!({
                        "screen_id": hit.screen_id,
                        "similarity": (hit.similarity * 1000.0).round() / 1000.0,
                        "estimated_scale": (hit.estimated_scale * 100.0).round() / 100.0,
                        "offset": [hit.offset_x.round(), hit.offset_y.round()],
                        "hamming": hit.hamming,
                        "reused_elements": hit.remapped_elements.len(),
                        "notes": hit.notes.len()
                    }));
                    dashboard::record(json!({
                        "ns": now_ns(),
                        "event": "SCREEN_CACHE_HIT",
                        "frame": i,
                        "epoch": epoch,
                        "screen_id": hit.screen_id,
                        "similarity": (hit.similarity * 1000.0).round() / 1000.0,
                        "estimated_scale": (hit.estimated_scale * 100.0).round() / 100.0,
                        "offset_x": hit.offset_x.round(),
                        "offset_y": hit.offset_y.round(),
                        "hamming": hit.hamming,
                        "notes": hit.notes.len()
                    }));
                } else {
                    let sid = screen_cache.insert(
                        &snap.luma_320x180,
                        snap.resolution,
                        focused_app_hint,
                        snap.elements.clone(),
                    );
                    active_screen_id = Some(sid);
                    dashboard::record(json!({
                        "ns": now_ns(),
                        "event": "SCREEN_CACHE_STORE",
                        "frame": i,
                        "epoch": epoch,
                        "screen_id": sid,
                        "elements": snap.elements.len(),
                        "coverage": (snap.coverage * 100.0).round() / 100.0,
                        "modality": snap.modality.as_str(),
                        "labeler_ms": (snap.elapsed_ms * 10.0).round() / 10.0
                    }));
                }
                prev_luma = Some(snap.luma_320x180.clone());
            }

            // Gather hot 3 frames, episodic summary, and optional cold recall.
            let (hot_frames, episodic_summary, recalled_context) = {
                let mem = plan_memory.lock().unwrap();
                let hot: Vec<_> = mem.hot_frames().into_iter().map(|f| f.jpeg).collect();
                let summary = mem.episodic_summary(2);
                let recalled = if !turn.user_prompt.is_empty() && needs_recall(&turn.user_prompt) {
                    mem.recall(&turn.user_prompt, 4)
                        .into_iter()
                        .map(|e| {
                            format!("[f#{} {}] {}", e.frame, e.app.unwrap_or_default(), e.text)
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                (hot, summary, recalled)
            };

            let b_base = if turn.use_cloud
                && let Some(cb) = &cloud_backend
            {
                cb.clone()
            } else {
                plan_backend.clone()
            };
            let active_backend_name = b_base.name();
            let prompt_for_trace = turn.user_prompt.clone();

            // Opt-in HUD overlay (`SUPERFLUID_HUD_OVERLAY=1`); off by default because
            // clean `960x600` frames achieve higher accuracy and lower latency on frontier VLMs.
            let hud_overlay_enabled = std::env::var("SUPERFLUID_HUD_OVERLAY")
                .map(|v| matches!(v.as_str(), "1" | "true" | "yes"))
                .unwrap_or(false);
            let (initial_vlm_jpeg, initial_hud_targets) = if hud_overlay_enabled
                && use_unified_tools
                && !jpeg.is_empty()
                && let Some(snap) = &ui_snap
            {
                let j_clone = jpeg.clone();
                let s_clone = snap.clone();
                match tokio::task::spawn_blocking(move || {
                    ui_snapshot::annotate_jpeg(&j_clone, &s_clone)
                })
                .await
                .ok()
                .flatten()
                {
                    Some((ann, targets)) => {
                        dashboard::preview(ann.clone());
                        (ann, targets)
                    }
                    None => (jpeg.clone(), Vec::new()),
                }
            } else {
                (jpeg.clone(), Vec::new())
            };
            let hud_targets_line = ui_snapshot::format_hud_targets(&initial_hud_targets);

            // Build rich single-pass context for live backends (zero LLM router hop).
            let mut running_prompt = if use_unified_tools {
                let mut ctx = String::new();
                if !os_snapshot.is_empty() {
                    ctx.push_str("Live desktop snapshot:\n");
                    ctx.push_str(&os_snapshot);
                    ctx.push('\n');
                }
                if !hud_targets_line.is_empty() {
                    ctx.push_str(&hud_targets_line);
                    ctx.push('\n');
                }
                // Only include full geometry UI JSON when no image is sent (text-only fallback).
                if initial_vlm_jpeg.is_empty() && !ui_json_context.is_empty() {
                    ctx.push_str("UI JSON:\n");
                    ctx.push_str(&ui_json_context);
                    ctx.push('\n');
                }
                if !dirty_context.is_empty() {
                    ctx.push_str(&dirty_context);
                    ctx.push('\n');
                }
                if !cache_context.is_empty() {
                    ctx.push_str(&cache_context);
                    ctx.push('\n');
                }
                ctx.push_str("Command: ");
                ctx.push_str(&turn.user_prompt);
                ctx
            } else {
                turn.user_prompt
            };

            let sys_prompt = if use_unified_tools {
                Some(tools::UNIFIED_AGENT_PROMPT)
            } else {
                None
            };

            let mut emitted = 0usize;
            let mut emitted_dsl: Vec<String> = Vec::new();
            let mut branches: Vec<&'static str> = Vec::new();
            let mut summaries: Vec<String> = Vec::new();
            let mut say_messages: Vec<String> = Vec::new();
            let mut parse_errors = 0usize;
            let mut raw_output = String::new();
            let mut total_usage = backend::UsageStats::default();
            let mut has_usage = false;
            let mut chain_steps = 0usize;
            let mut mem_for_actions = plan_memory.clone();
            let dispatch =
                |action: superfluid_protocol::dsl::Action,
                 intent: IntentTag,
                 mem_ref: &mut Arc<Mutex<Box<dyn MemoryStore>>>| {
                    let dsl = action.to_dsl();
                    let env = ActionEnvelope {
                        epoch,
                        frame: i,
                        capture_ns: start,
                        server_sent_ns: now_ns(),
                        intent,
                        committed: turn_committed,
                        dsl: dsl.clone(),
                        duration_ms: if plan_backend.requires_active_intent() {
                            0
                        } else {
                            rand::random_range(10..=80)
                        },
                        action,
                    };
                    mem_ref.lock().unwrap().record_episode(
                        now_ns(),
                        i,
                        None,
                        "action",
                        dsl.clone(),
                    );
                    let text = serde_json::to_string(&ServerMessage::Action(env.clone())).ok();
                    (env, text)
                };

            let max_steps = if use_unified_tools { 12 } else { 1 };
            let mut step_jpeg = initial_vlm_jpeg;
            let mut step_hud_targets = initial_hud_targets;
            let mut step_frame = i;
            let mut step_res = size;
            let mut chain_turns: Vec<(String, String)> = Vec::new();
            let mut step_history: Vec<String> = Vec::new();
            let mut chain_memos: Vec<String> = Vec::new();
            let mut step_sigs: Vec<String> = Vec::new();
            let mut loop_repeat_count = 0usize;
            let mut pending_next_note: Option<String> = None;
            for step in 0..max_steps {
                if cancel.is_cancelled() {
                    break;
                }
                chain_steps = step + 1;
                let step_start = now_ns();
                let (tx, mut rx) = mpsc::channel::<String>(16);
                let b = b_base.clone();
                let c = cancel.clone();
                let req = PlanRequest {
                    epoch,
                    frame: step_frame,
                    resolution: step_res,
                    jpeg: step_jpeg.clone(),
                    hot_frames: hot_frames.clone(),
                    user_prompt: running_prompt.clone(),
                    episodic_summary: episodic_summary.clone(),
                    recalled_context: recalled_context.clone(),
                    system_prompt: sys_prompt,
                    chain_turns: chain_turns.clone(),
                };
                let stream_task = tokio::spawn(async move { b.stream(req, tx, c).await });

                let mut parser = DslStreamParser::new();
                let mut step_emitted = 0usize;
                let mut step_raw = String::new();

                while let Some(chunk) = rx.recv().await {
                    if cancel.is_cancelled() {
                        break;
                    }
                    if step_raw.len() < 8192 {
                        let room = 8192 - step_raw.len();
                        step_raw.extend(chunk.chars().take(room));
                    }
                    let trimmed = step_raw.trim_start();
                    let look_json = trimmed.starts_with('{')
                        || trimmed.starts_with('[')
                        || trimmed.starts_with("```")
                        || trimmed.starts_with("<tool_call>");
                    if look_json {
                        continue;
                    }
                    let parsed = match parser.push(&chunk) {
                        Ok(actions) => actions,
                        Err(e) => {
                            parse_errors += 1;
                            dashboard::record(json!({
                                "ns": now_ns(),
                                "event": "WARN",
                                "frame": i,
                                "epoch": epoch,
                                "component": "planner",
                                "detail": format!("DSL parse error: {e}")
                            }));
                            continue;
                        }
                    };
                    for action in parsed {
                        let intent = parser.intent().unwrap_or(IntentTag::Act);
                        if intent != IntentTag::Act {
                            continue;
                        }
                        let (env, text) = dispatch(action, intent, &mut mem_for_actions);
                        if let Some(text) = text {
                            if let Some(dc) = &dc_opt {
                                let _ = dc.send_text(text).await;
                            }
                            emitted += 1;
                            step_emitted += 1;
                            emitted_dsl.push(env.dsl.clone());
                            dashboard::record(json!({
                                "ns": now_ns(),
                                "event": "SERVER_SEND",
                                "frame": i,
                                "epoch": epoch,
                                "dsl": env.dsl,
                                "action": env.action,
                                "decision_ns": now_ns().saturating_sub(decision_start)
                            }));
                        }
                    }
                }
                if !cancel.is_cancelled() {
                    let trimmed = step_raw.trim_start();
                    let look_json = trimmed.starts_with('{')
                        || trimmed.starts_with('[')
                        || trimmed.starts_with("```")
                        || trimmed.starts_with("<tool_call>");
                    if !look_json {
                        let tail = match parser.finish() {
                            Ok(actions) => actions,
                            Err(e) => {
                                parse_errors += 1;
                                dashboard::record(json!({
                                    "ns": now_ns(),
                                    "event": "WARN",
                                    "frame": i,
                                    "epoch": epoch,
                                    "component": "planner",
                                    "detail": format!("DSL parse error: {e}")
                                }));
                                Vec::new()
                            }
                        };
                        for action in tail {
                            let intent = parser.intent().unwrap_or(IntentTag::Act);
                            if intent != IntentTag::Act {
                                continue;
                            }
                            let (env, text) = dispatch(action, intent, &mut mem_for_actions);
                            if let Some(text) = text {
                                if let Some(dc) = &dc_opt {
                                    let _ = dc.send_text(text).await;
                                }
                                emitted += 1;
                                step_emitted += 1;
                                emitted_dsl.push(env.dsl.clone());
                                dashboard::record(json!({
                                    "ns": now_ns(),
                                    "event": "SERVER_SEND",
                                    "frame": i,
                                    "epoch": epoch,
                                    "dsl": env.dsl,
                                    "action": env.action,
                                    "decision_ns": now_ns().saturating_sub(decision_start)
                                }));
                            }
                        }
                    }
                }
                let stream_res = stream_task.await;
                let step_latency_ms =
                    (now_ns().saturating_sub(step_start) as f64 / 1e6 * 10.0).round() / 10.0;
                let (step_provider, step_model, step_failovers) = if active_backend_name == "pool"
                    && let Some(pool) = &pool_ref
                {
                    let sel = pool.last_selection();
                    (sel.provider, sel.model, sel.failovers)
                } else {
                    (active_backend_name.to_string(), String::new(), 0usize)
                };
                match stream_res {
                    Ok(Ok(u)) => {
                        has_usage = true;
                        total_usage.prompt_tokens += u.prompt_tokens;
                        total_usage.completion_tokens += u.completion_tokens;
                        total_usage.cached_tokens += u.cached_tokens;
                        total_usage.estimated_cost_usd += u.estimated_cost_usd;
                        dashboard::record(json!({
                            "ns": now_ns(),
                            "event": "LLM_CALL",
                            "component": "server",
                            "epoch": epoch,
                            "step": step + 1,
                            "frame": step_frame,
                            "provider": step_provider,
                            "model": step_model,
                            "modality": modality_label,
                            "latency_ms": step_latency_ms,
                            "prompt_tokens": u.prompt_tokens,
                            "completion_tokens": u.completion_tokens,
                            "cached_tokens": u.cached_tokens,
                            "total_tokens": u.prompt_tokens + u.completion_tokens,
                            "estimated_cost_usd": u.estimated_cost_usd,
                            "failovers": step_failovers,
                            "ok": true,
                            "cancelled": cancel.is_cancelled()
                        }));
                    }
                    Ok(Err(err)) if !cancel.is_cancelled() => {
                        dashboard::record(json!({
                            "ns": now_ns(),
                            "event": "LLM_ERROR",
                            "component": "planner",
                            "epoch": epoch,
                            "step": step + 1,
                            "frame": step_frame,
                            "provider": step_provider,
                            "model": step_model,
                            "latency_ms": step_latency_ms,
                            "error": err.to_string().chars().take(280).collect::<String>()
                        }));
                    }
                    _ => {}
                }
                raw_output = step_raw.clone();

                let mut step_observations: Vec<String> = Vec::new();
                let mut continue_req: Option<(u64, Option<String>)> = None;
                let mut step_summaries: Vec<String> = Vec::new();
                let mut step_dsl_log: Vec<String> = Vec::new();
                let mut had_page_transition = false;
                let mut had_canvas_drag = false;
                if let Some(memo) = tools::extract_step_memo(&step_raw)
                    && !chain_memos.contains(&memo)
                {
                    chain_memos.push(memo);
                }
                // Unified branching JSON tool execution (compact ops batch + HUD #id resolution, switch_or_launch, switch_desktop, open_url, run_cmd, drag, continue, say, click, ...).
                if !cancel.is_cancelled() && step_emitted == 0 {
                    if let Some(tool_calls) =
                        tools::parse_tool_calls_with_hud(&step_raw, &step_hud_targets)
                    {
                        parse_errors = 0;
                        for call in &tool_calls {
                            match call {
                                tools::PlannerTool::Continue { wait_ms, note } => {
                                    continue_req = Some((*wait_ms, note.clone()));
                                }
                                tools::PlannerTool::OpenUrl { .. }
                                | tools::PlannerTool::SwitchOrLaunch { .. }
                                | tools::PlannerTool::SwitchDesktop { .. }
                                | tools::PlannerTool::Search { .. } => {
                                    had_page_transition = true;
                                }
                                tools::PlannerTool::Drag { .. } => {
                                    had_canvas_drag = true;
                                }
                                tools::PlannerTool::RawActions { actions, .. }
                                    if actions.iter().any(|a| {
                                        matches!(a, superfluid_protocol::dsl::Action::Drag { .. })
                                    }) =>
                                {
                                    had_canvas_drag = true;
                                }
                                _ => {}
                            }
                        }
                        let sh_exec = plan_shell.clone();
                        let outcomes = tokio::task::spawn_blocking(move || {
                            tool_calls
                                .iter()
                                .map(|call| shell::execute_tool(call, sh_exec.as_ref()))
                                .collect::<Vec<_>>()
                        })
                        .await
                        .unwrap_or_default();
                        let mut prev_was_click = false;
                        for outcome in outcomes {
                            if cancel.is_cancelled() {
                                break;
                            }
                            branches.push(outcome.branch);
                            step_summaries.push(outcome.summary.clone());
                            summaries.push(outcome.summary);
                            if let Some(msg) = outcome.say {
                                say_messages.push(msg);
                            }
                            if let Some(obs) = outcome.observation {
                                step_observations.push(obs);
                            }
                            for action in outcome.actions {
                                let is_click = matches!(
                                    action,
                                    superfluid_protocol::dsl::Action::Click { .. }
                                        | superfluid_protocol::dsl::Action::DoubleClick { .. }
                                        | superfluid_protocol::dsl::Action::RightClick { .. }
                                );
                                // Space consecutive clicks in a multi-click tool array so
                                // collapsing lists / menus finish animating before the next click.
                                if prev_was_click && is_click {
                                    let (w_env, w_text) = dispatch(
                                        superfluid_protocol::dsl::Action::Wait { duration_ms: 260 },
                                        IntentTag::Act,
                                        &mut mem_for_actions,
                                    );
                                    if let Some(w_text) = w_text {
                                        if let Some(dc) = &dc_opt {
                                            let _ = dc.send_text(w_text).await;
                                        }
                                        emitted += 1;
                                        emitted_dsl.push(w_env.dsl);
                                    }
                                }
                                prev_was_click = is_click;
                                let (env, text) =
                                    dispatch(action, IntentTag::Act, &mut mem_for_actions);
                                if let Some(text) = text {
                                    if let Some(dc) = &dc_opt {
                                        let _ = dc.send_text(text).await;
                                    }
                                    emitted += 1;
                                    step_dsl_log.push(env.dsl.clone());
                                    emitted_dsl.push(env.dsl.clone());
                                    dashboard::record(json!({
                                        "ns": now_ns(),
                                        "event": "SERVER_SEND",
                                        "frame": i,
                                        "epoch": epoch,
                                        "route": active_backend_name,
                                        "dsl": env.dsl,
                                        "action": env.action,
                                        "decision_ns": now_ns().saturating_sub(decision_start)
                                    }));
                                }
                            }
                        }
                    } else if let Some(json_actions) =
                        action_parse::try_parse_json_actions(&step_raw)
                    {
                        parse_errors = 0;
                        for action in json_actions {
                            let (env, text) =
                                dispatch(action, IntentTag::Act, &mut mem_for_actions);
                            if let Some(text) = text {
                                if let Some(dc) = &dc_opt {
                                    let _ = dc.send_text(text).await;
                                }
                                emitted += 1;
                                emitted_dsl.push(env.dsl.clone());
                                dashboard::record(json!({
                                    "ns": now_ns(),
                                    "event": "SERVER_SEND",
                                    "frame": i,
                                    "epoch": epoch,
                                    "route": active_backend_name,
                                    "dsl": env.dsl,
                                    "action": env.action,
                                    "decision_ns": now_ns().saturating_sub(decision_start)
                                }));
                            }
                        }
                    } else if !step_raw.trim().is_empty()
                        && !step_raw.trim_start().starts_with('{')
                        && !step_raw.trim_start().starts_with('[')
                        && !step_raw.trim_start().starts_with("```")
                    {
                        // Plain-language conversational reply when the model omitted `{"tool":"say"}`.
                        let clean_say = step_raw.trim().chars().take(260).collect::<String>();
                        parse_errors = 0;
                        branches.push("say");
                        summaries.push(format!("overlay: {clean_say}"));
                        say_messages.push(clean_say);
                    }
                }

                // Carry unfinished sub-task across prerequisite navigation (`open_url` /
                // `switch_or_launch` / `switch_desktop`) if the model omitted `"next"` on
                // the navigation call itself (e.g. opened Excalidraw and forgot to draw).
                if continue_req.is_none()
                    && had_page_transition
                    && let Some(prev_note) = pending_next_note.take()
                {
                    continue_req = Some((1500, Some(prev_note)));
                } else if let Some((_, ref n)) = continue_req {
                    if n.is_some() {
                        pending_next_note = n.clone();
                    }
                } else {
                    pending_next_note = None;
                }

                // Autonomous multi-step chaining:
                // 1) Same-screen micro-step (e.g. drawing chunk N -> N+1): pipeline
                //    IMMEDIATELY in the background with ZERO sleep while the client executes
                //    step N, keeping the initial `[system, image, prompt]` prefix byte-identical
                //    for Gemini/Groq KV prompt-cache hits!
                // 2) Page/app transition (`open_url` / `switch_or_launch` / `switch_desktop`):
                //    wait for settle (cancellable <5 ms), grab fresh screenshot + KWin snapshot,
                //    and start a clean visual observation step.
                if !cancel.is_cancelled()
                    && (!step_observations.is_empty() || continue_req.is_some())
                    && step + 1 < max_steps
                {
                    if let Some((wait_ms, note)) = continue_req {
                        // Only pipeline blindly (`wait=0 ms`) for canvas drawing micro-steps
                        // (`had_canvas_drag`). Interactive UI clicks/dialogs/lists always
                        // re-observe a fresh screenshot so collapsing rows or dismissed
                        // popups are seen before the next step acts.
                        if !had_page_transition && had_canvas_drag {
                            let step_sig = if step_dsl_log.is_empty() {
                                step_summaries.join(" | ")
                            } else {
                                step_dsl_log.join(", ")
                            };
                            step_history.push(format!(
                                "Step {}: [{}] ({})",
                                step + 1,
                                step_sig,
                                step_summaries.join(" | ")
                            ));
                            let delta = format!(
                                "Step {} dispatched ({}).{} Emit next compact chunk (no overlapping coords; omit \"next\" when done).",
                                step + 1,
                                step_summaries.join(" | "),
                                note.as_deref()
                                    .map(|n| format!(" Remaining: {n}."))
                                    .unwrap_or_default()
                            );
                            chain_turns.push((step_raw.clone(), delta));
                            dashboard::record(json!({
                                "ns": now_ns(),
                                "event": "CHAIN_STEP",
                                "component": "server",
                                "epoch": epoch,
                                "step": step + 2,
                                "mode": "pipelined_cached",
                                "frame": step_frame,
                                "wait_ms": 0,
                                "note": note,
                                "completed": step_summaries
                            }));
                            continue;
                        }
                        // Record exact action trace for cross-step memory and ping-pong detection.
                        let step_sig = if step_dsl_log.is_empty() {
                            step_summaries.join(" | ")
                        } else {
                            step_dsl_log.join(", ")
                        };
                        step_history.push(format!(
                            "Step {}: [{}] ({})",
                            step + 1,
                            step_sig,
                            step_summaries.join(" | ")
                        ));
                        let repeated_same = step_sigs.last().is_some_and(|p| p == &step_sig);
                        let ping_pong = step_sigs.len() >= 2
                            && step_sigs[step_sigs.len() - 2] == step_sig
                            && step_sigs.len() >= 3
                            && step_sigs[step_sigs.len() - 3] == step_sigs[step_sigs.len() - 1];
                        step_sigs.push(step_sig);
                        if repeated_same || ping_pong {
                            loop_repeat_count += 1;
                        } else {
                            loop_repeat_count = 0;
                        }
                        if loop_repeat_count >= 3 {
                            let msg =
                                "Stopped loop: repeated the same step without visual progress."
                                    .to_string();
                            summaries.push(msg.clone());
                            say_messages.push(msg);
                            break;
                        }

                        // Event-driven settle wait: allow clicks and navigations to paint a fresh frame.
                        let base_wait = if had_page_transition {
                            wait_ms.clamp(1200, 3500)
                        } else {
                            wait_ms.clamp(450, 900)
                        };
                        let prev_frame_id = step_frame;
                        tokio::select! {
                            _ = cancel.cancelled() => break,
                            _ = tokio::time::sleep(Duration::from_millis(base_wait)) => {}
                        }
                        if cancel.is_cancelled() {
                            break;
                        }
                        let mut extra_waited = 0u64;
                        while extra_waited < 700 {
                            let cur_fid = plan_latest
                                .lock()
                                .unwrap()
                                .as_ref()
                                .map_or(prev_frame_id, |(fid, _, _)| *fid);
                            if cur_fid != prev_frame_id {
                                break;
                            }
                            tokio::select! {
                                _ = cancel.cancelled() => break,
                                _ = tokio::time::sleep(Duration::from_millis(80)) => {}
                            }
                            extra_waited += 80;
                        }
                        let waited = base_wait + extra_waited;
                        if cancel.is_cancelled() {
                            break;
                        }
                        // Pull the newest live screen frame + fresh HUD overlay + OS snapshot.
                        let mut fresh_hud_line = String::new();
                        let latest_snap = plan_latest.lock().unwrap().clone();
                        if let Some((nfid, _cap, njpeg)) = latest_snap
                            && !njpeg.is_empty()
                        {
                            step_frame = nfid;
                            if let Ok(hdr) = decoder.read_header(&njpeg) {
                                step_res = [hdr.width, hdr.height];
                            }
                            let annotated = if hud_overlay_enabled {
                                let nj_clone = njpeg.clone();
                                tokio::task::spawn_blocking(move || {
                                    let mut dec = turbojpeg::Decompressor::new().ok()?;
                                    let hdr = dec.read_header(&nj_clone).ok()?;
                                    let mut buf = vec![0u8; hdr.width * hdr.height * 4];
                                    dec.decompress(
                                        &nj_clone,
                                        turbojpeg::Image {
                                            pixels: &mut buf,
                                            width: hdr.width,
                                            height: hdr.height,
                                            pitch: hdr.width * 4,
                                            format: turbojpeg::PixelFormat::BGRX,
                                        },
                                    )
                                    .ok()?;
                                    let snap =
                                        ui_snapshot::analyze_bgrx(&buf, hdr.width, hdr.height);
                                    ui_snapshot::annotate_jpeg(&nj_clone, &snap)
                                })
                                .await
                                .ok()
                                .flatten()
                            } else {
                                None
                            };
                            if let Some((ann, targets)) = annotated {
                                dashboard::preview(ann.clone());
                                fresh_hud_line = ui_snapshot::format_hud_targets(&targets);
                                step_jpeg = ann;
                                step_hud_targets = targets;
                            } else {
                                dashboard::preview(njpeg.clone());
                                step_jpeg = njpeg;
                                step_hud_targets.clear();
                            }
                        }
                        let sh_next = plan_shell.clone();
                        let fresh_os =
                            tokio::task::spawn_blocking(move || sh_next.snapshot_for_llm())
                                .await
                                .unwrap_or_default();
                        chain_turns.clear();
                        dashboard::record(json!({
                            "ns": now_ns(),
                            "event": "CHAIN_STEP",
                            "component": "server",
                            "epoch": epoch,
                            "step": step + 2,
                            "mode": "reobserve_fresh",
                            "frame": step_frame,
                            "wait_ms": waited,
                            "note": note,
                            "completed": step_summaries
                        }));
                        let memo_block = if chain_memos.is_empty() {
                            String::new()
                        } else {
                            format!(
                                "Saved memo from earlier steps:\n- {}\n",
                                chain_memos.join("\n- ")
                            )
                        };
                        let loop_warn = if loop_repeat_count > 0 {
                            "WARNING: Your previous step repeated an earlier click/tab cycle without progress. Do NOT repeat the same coordinates/tabs — use open_url, keyboard shortcuts, or memo, or finish with {\"tool\":\"say\",\"text\":\"...\"}.\n"
                        } else {
                            ""
                        };
                        running_prompt = format!(
                            "Live desktop snapshot (fresh after step {}):\n{}\n{}Original user goal: {}\nCompleted steps (do NOT repeat):\n- {}\n{}{}{}Now execute ONLY the next unfinished sub-task on the fresh screenshot above. Omit \"next\" when all sub-tasks are done.",
                            step + 1,
                            fresh_os,
                            if fresh_hud_line.is_empty() {
                                String::new()
                            } else {
                                format!("{fresh_hud_line}\n")
                            },
                            prompt_for_trace,
                            step_history.join("\n- "),
                            memo_block,
                            note.map(|n| format!("Remaining sub-tasks: {n}\n"))
                                .unwrap_or_default(),
                            loop_warn
                        );
                        continue;
                    }
                    chain_turns.push((
                        step_raw.clone(),
                        format!(
                            "Tool output (step {}):\n{}\nNow finish the remaining steps (do NOT re-run the same command).",
                            step + 1,
                            step_observations.join("\n")
                        ),
                    ));
                    continue;
                }
                break;
            }
            let usage = has_usage.then_some(total_usage);

            // Remember successful prompt/actions on the cached screen entry.
            if let Some(sid) = active_screen_id
                && !emitted_dsl.is_empty()
            {
                screen_cache.record_note(sid, prompt_for_trace.clone(), emitted_dsl.clone());
            }

            let decision_ns = now_ns().saturating_sub(decision_start);
            let mut sel_provider = active_backend_name.to_string();
            let mut sel_model = String::new();
            let mut sel_failovers = 0usize;
            if active_backend_name == "pool"
                && let Some(pool) = &pool_ref
            {
                let sel = pool.last_selection();
                sel_provider = sel.provider;
                sel_model = sel.model;
                sel_failovers = sel.failovers;
            }

            if plan_backend.requires_active_intent() || parse_errors > 0 {
                let mut trace = json!({
                    "ns": now_ns(),
                    "event": "VLM_RESPONSE",
                    "frame": i,
                    "epoch": epoch,
                    "backend": active_backend_name,
                    "provider": sel_provider,
                    "model": sel_model,
                    "failovers": sel_failovers,
                    "modality": modality_label,
                    "chain_steps": chain_steps,
                    "prompt": prompt_for_trace,
                    "actions": emitted_dsl,
                    "branches": branches,
                    "summary": summaries.join(" | "),
                    "decision_ms": (decision_ns as f64 / 1e6 * 10.0).round() / 10.0,
                    "decision_ns": decision_ns,
                    "emitted": emitted,
                    "parse_errors": parse_errors,
                    "cancelled": cancel.is_cancelled(),
                    "raw_output": raw_output
                });
                if !say_messages.is_empty() {
                    let combined = say_messages.join(" · ");
                    dashboard::record(json!({
                        "ns": now_ns(),
                        "event": "OVERLAY_SAY",
                        "frame": i,
                        "epoch": epoch,
                        "text": combined,
                        "ttl_ms": 8500
                    }));
                    trace["say"] = json!(say_messages);
                }
                if let Some(meta) = &cache_hit_meta {
                    trace["screen_cache_hit"] = meta.clone();
                }
                if let Some(u) = usage {
                    trace["prompt_tokens"] = json!(u.prompt_tokens);
                    trace["completion_tokens"] = json!(u.completion_tokens);
                    trace["cached_tokens"] = json!(u.cached_tokens);
                    trace["total_tokens"] = json!(u.prompt_tokens + u.completion_tokens);
                    trace["estimated_cost_usd"] = json!(u.estimated_cost_usd);
                }
                dashboard::record(trace);
            }
            if let Some(usage) = usage
                && (usage.prompt_tokens > 0 || usage.completion_tokens > 0)
            {
                dashboard::record(json!({
                    "ns": now_ns(),
                    "event": "USAGE",
                    "frame": i,
                    "epoch": epoch,
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "estimated_cost_usd": usage.estimated_cost_usd
                }));
            }
            if let Some(tx) = reply_tx.take() {
                let mut resp = json!({
                    "route": "unified",
                    "tier": "unified_agent",
                    "epoch": epoch,
                    "frame": i,
                    "provider": sel_provider,
                    "model": sel_model,
                    "modality": modality_label,
                    "chain_steps": chain_steps,
                    "branches": branches,
                    "summary": summaries.join(" | "),
                    "actions": emitted_dsl,
                    "decision_ms": (decision_ns as f64 / 1e6 * 10.0).round() / 10.0
                });
                if !say_messages.is_empty() {
                    resp["say"] = json!(say_messages);
                }
                if let Some(meta) = cache_hit_meta {
                    resp["screen_cache_hit"] = meta;
                }
                let _ = tx.send(resp);
            }
            plan_epoch.finish_turn(epoch);
            if emitted == 0 && cancel.is_cancelled() {
                dashboard::record(json!({
                    "ns": now_ns(),
                    "event": "CANCEL",
                    "frame": i,
                    "epoch": epoch,
                    "stage": "decision"
                }));
            }
        }
        Ok::<_, anyhow::Error>(())
    };

    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    let result = tokio::select! {
        r = decide => r,
        _ = tokio::signal::ctrl_c() => Ok(()),
        _ = terminate.recv() => Ok(()),
        _ = sleep(Duration::from_secs(args.seconds.unwrap_or(315_360_000))) => Ok(()),
    };

    telemetry::record(json!({"event":"CLOSING"}));
    let active = active_peer.lock().unwrap().take();
    if let Some(s) = active {
        let _ = s.dc.close().await;
        let _ = s.pc.close().await;
    }
    session.finish(result.is_ok())?;
    result
}
