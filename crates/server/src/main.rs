//! Superfluid server binary: serves HTTP SDP/ICE signaling, `POST /intent`,
//! and the live dashboard; accepts WebRTC frame streams; maintains 3-tier
//! agent memory; and runs the preemptible [`StreamingBackend`] planner with
//! strict `0 FPS` idle gating on live VLM backends.

mod backend;
mod dashboard;
mod json_repair;
mod memory;
mod planner;
mod prompts;
mod recorder;
mod router;
mod screen_cache;
mod shell;
mod stt;
mod task_state;
mod tools;
mod ui_snapshot;

use anyhow::{Result, bail};
use backend::{
    PlanRequest, StreamingBackend, action_parse, gemini::GeminiBackend,
    openai_compat::OpenAiCompatBackend, pool::PoolBackend,
};
use bytes::Bytes;
use clap::Parser;
use memory::{MemoryStore, TieredMemory, needs_recall};
use planner::EpochController;
use router::{RouteDecision, Tier};
use serde_json::{Value, json};
use shell::{RemoteSystemShell, SystemShell};
use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};
use stt::{DeepgramSttBackend, SarvamSttBackend, SttBackend};
use superfluid_protocol::{
    dsl::{DslStreamParser, IntentTag},
    now_ns,
    signal::{ActionEnvelope, ActionOutcome, AnswerResponse, ClientMessage, ServerMessage},
    telemetry,
    transport::{new_peer, parse_candidates},
    wire,
};
use tokio::{
    sync::{mpsc, oneshot},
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
    /// Inference backend: `pool` (default, reads environment / `config/providers.json`), `local`, `groq`, or `gemini`.
    #[arg(long, default_value = "pool")]
    backend: String,
    /// Optional path to `providers.json` for `--backend pool` (auto-loads `config/providers.json`).
    #[arg(long)]
    providers: Option<std::path::PathBuf>,
    /// Model name (required for local, optional for Groq and Gemini).
    #[arg(long)]
    model: Option<String>,
    /// Base URL for `--backend local` (Ollama / vLLM / llama.cpp).
    #[arg(long, default_value = "http://127.0.0.1:11434/v1/chat/completions")]
    endpoint: String,
    /// Allow non-loopback ICE candidates when accepting remote clients.
    #[arg(long)]
    allow_lan: bool,
    /// Stream per-frame JSONL events to stdout in addition to `logs/superfluid.jsonl`.
    #[arg(long)]
    jsonl: bool,
    /// Stop automatically after this many seconds. Defaults to continuous operation.
    #[arg(long)]
    seconds: Option<u64>,
    /// Optional cloud escalation model when `GEMINI_API_KEY` is set.
    #[arg(long, default_value = "gemini-3.1-flash-lite")]
    cloud_model: String,
}

struct ActiveSession {
    pc: RTCPeerConnection,
    dc: Arc<RTCDataChannel>,
}

/// Correlates dispatched [`ActionEnvelope`]s with explicit [`ClientMessage::ActionAck`]
/// outcomes so the multi-step planner knows whether actions actually executed, were
/// blocked by the client firewall/tracker, or failed.
struct ActionAckTracker {
    next_id: AtomicU64,
    pending: Mutex<HashMap<u64, oneshot::Sender<ActionOutcome>>>,
}

impl ActionAckTracker {
    fn new() -> Self {
        Self {
            next_id: AtomicU64::new(1),
            pending: Mutex::new(HashMap::new()),
        }
    }

    fn register(&self) -> (u64, oneshot::Receiver<ActionOutcome>) {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        self.pending.lock().unwrap().insert(id, tx);
        (id, rx)
    }

    fn resolve(&self, action_id: u64, outcome: ActionOutcome) {
        if let Some(tx) = self.pending.lock().unwrap().remove(&action_id) {
            let _ = tx.send(outcome);
        }
    }

    fn cancel_all(&self) {
        self.pending.lock().unwrap().clear();
    }
}

struct PendingTurn {
    frame: u64,
    capture_ns: u64,
    jpeg: Bytes,
    committed: bool,
    /// Present on speculative `EagerEndOfTurn` turns; holds actions in memory until
    /// `EndOfTurn` commits (`true`) or `cancel` discards with zero OS side effects.
    commit_rx: Option<tokio::sync::watch::Receiver<bool>>,
    /// True on mid-speech `LocalAgreement` rolling-clause turns (reversible nav only).
    early_clause: bool,
    user_prompt: String,
    assigned_epoch: Option<u64>,
    use_cloud: bool,
    reply_tx: Option<tokio::sync::oneshot::Sender<Value>>,
}

/// Active in-flight speculative preflight waiting for matching `EndOfTurn` commit.
struct SpeculativeHandle {
    speech_turn: Option<u64>,
    epoch: u64,
    norm_prompt: String,
    started_ns: u64,
    commit_tx: tokio::sync::watch::Sender<bool>,
    reply_rx: Arc<tokio::sync::Mutex<Option<tokio::sync::oneshot::Receiver<Value>>>>,
}

/// Reversible navigation step executed mid-speech while the user continued speaking.
#[derive(Clone)]
struct EarlyClauseRecord {
    executed_ns: u64,
    clause: String,
    summary: String,
}

/// Normalize transcript for LiveKit-style speculative equivalence matching.
fn normalize_transcript_key(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c.is_whitespace() {
                c.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

type BuiltBackend = (Arc<dyn StreamingBackend>, Option<Arc<PoolBackend>>);

fn build_backend(args: &Args) -> Result<BuiltBackend> {
    if args.model.as_ref().is_some_and(|m| m.trim().is_empty()) {
        bail!("--model cannot be blank");
    }
    match args.backend.as_str() {
        "pool" => {
            let pool = Arc::new(PoolBackend::load(args.providers.as_deref())?);
            Ok((pool.clone(), Some(pool)))
        }
        "local" => Ok((
            Arc::new(OpenAiCompatBackend::new(
                &args.endpoint,
                args.model
                    .clone()
                    .ok_or_else(|| anyhow::anyhow!("--backend local requires --model"))?,
            )?),
            None,
        )),
        "groq" => {
            let pool = Arc::new(PoolBackend::groq_from_env(args.model.clone())?);
            Ok((pool.clone(), Some(pool)))
        }
        "gemini" => Ok((
            Arc::new(GeminiBackend::from_env(
                args.model
                    .clone()
                    .unwrap_or_else(|| "gemini-3.1-flash-lite".into()),
            )?),
            None,
        )),
        other => {
            bail!(
                "unknown --backend '{other}' (expected pool, local, groq, or gemini; configure a VLM provider in .env or config/providers.json)"
            )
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
    let stt_backend: Option<Arc<dyn SttBackend>> = DeepgramSttBackend::from_env()
        .map(|b| Arc::new(b) as Arc<dyn SttBackend>)
        .or_else(|| SarvamSttBackend::from_env().map(|b| Arc::new(b) as Arc<dyn SttBackend>));
    let session = telemetry::Session::start(0, backend.name(), true)?;
    let session_id = session.id().to_string();

    let (turn_tx, turn_rx) = async_channel::bounded::<PendingTurn>(1);
    let epoch_ctrl = Arc::new(EpochController::new());
    let memory: Arc<Mutex<Box<dyn MemoryStore>>> =
        Arc::new(Mutex::new(Box::new(TieredMemory::new())));
    let active_peer: Arc<Mutex<Option<ActiveSession>>> = Arc::new(Mutex::new(None));
    let dc_slot: Arc<Mutex<Option<Arc<RTCDataChannel>>>> = Arc::new(Mutex::new(None));
    let latest_frame: Arc<Mutex<Option<(u64, u64, Bytes)>>> = Arc::new(Mutex::new(None));
    let clock_offset = Arc::new(std::sync::atomic::AtomicI64::new(0));
    let (dc_ready_tx, mut dc_ready_rx) = mpsc::channel::<Arc<RTCDataChannel>>(1);
    let remote_shell = Arc::new(RemoteSystemShell::new(
        dc_slot.clone(),
        tokio::runtime::Handle::current(),
    ));
    let sys_shell: Arc<dyn SystemShell> = remote_shell.clone();
    let action_acks = Arc::new(ActionAckTracker::new());
    let recorder = recorder::SessionRecorder::from_env();
    let conn_counter = Arc::new(AtomicU64::new(0));
    eprintln!(
        "Shell RPC   remote (executes on superfluid-client) • cloud_t4={} • stt={}",
        cloud_backend.is_some(),
        stt_backend.as_ref().map_or("off", |s| s.name())
    );
    if let Some(pool) = &pool_ref {
        eprintln!("Pool        {}", pool.summary());
    }
    if let Some(rec) = &recorder {
        eprintln!(
            "Recording   {}/ (videos/ + SESSIONS.md)",
            rec.root_dir().display()
        );
    }
    eprintln!(
        "superfluid-server v{} • backend={} • idle_gate={} • logs/superfluid.jsonl",
        superfluid_protocol::VERSION,
        backend.name(),
        backend.requires_active_intent()
    );

    let signal_session_id = session_id.clone();
    let signal_decision_ms = 0u64;
    let signal_loopback = !args.allow_lan;
    let signal_turn_tx = turn_tx.clone();
    let signal_epoch = epoch_ctrl.clone();
    let signal_peer = active_peer.clone();
    let signal_dc_slot = dc_slot.clone();
    let signal_offset = clock_offset.clone();
    let signal_memory = memory.clone();
    let signal_latest = latest_frame.clone();
    let signal_shell = remote_shell.clone();
    let signal_acks = action_acks.clone();
    let signal_recorder = recorder.clone();
    let signal_conn_counter = conn_counter.clone();
    let backend_requires_intent = backend.requires_active_intent();

    let signal_handler: dashboard::SignalHandler = Arc::new(move |offer| {
        let sid = signal_session_id.clone();
        let t_tx = signal_turn_tx.clone();
        let ep = signal_epoch.clone();
        let peer_store = signal_peer.clone();
        let dc_store = signal_dc_slot.clone();
        let off_store = signal_offset.clone();
        let mem_store = signal_memory.clone();
        let sh_store = signal_shell.clone();
        let acks_store = signal_acks.clone();
        let rec_store = signal_recorder.clone();
        let conn_seq = signal_conn_counter.fetch_add(1, Ordering::AcqRel) + 1;
        let latest_store = signal_latest.clone();
        let ready_tx = dc_ready_tx.clone();
        Box::pin(async move {
            let (pc, dc, opened) = new_peer(signal_loopback).await?;
            if let Some(rec) = &rec_store {
                let rec_sid = if conn_seq == 1 {
                    sid.clone()
                } else {
                    format!("{sid}-c{conn_seq}")
                };
                rec.start_session(&rec_sid);
            }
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
            let msg_shell = sh_store.clone();
            let msg_acks = acks_store.clone();
            let msg_recorder = rec_store.clone();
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
                            ClientMessage::ClientHello {
                                os_name,
                                shell_name,
                                armed_shell,
                                os_profile_summary,
                                os_guidance,
                                launcher_shortcut,
                            } => {
                                msg_shell.handle_client_hello(
                                    os_name.clone(),
                                    shell_name.clone(),
                                    armed_shell,
                                    os_profile_summary.clone(),
                                    os_guidance,
                                    launcher_shortcut,
                                );
                                eprintln!(
                                    "Client OS   {os_profile_summary} • shell={shell_name}"
                                );
                                dashboard::record(json!({
                                    "ns": now_ns(),
                                    "event": "OS_PROFILE",
                                    "component": "client",
                                    "os": os_name,
                                    "shell": shell_name,
                                    "armed_shell": armed_shell,
                                    "summary": os_profile_summary
                                }));
                            }
                            ClientMessage::ShellResult { id, res } => {
                                msg_shell.handle_shell_result(id, res);
                            }
                            ClientMessage::ActionAck {
                                action_id,
                                epoch,
                                frame,
                                dsl,
                                outcome,
                            } => {
                                if !matches!(outcome, ActionOutcome::Executed { .. }) {
                                    dashboard::record(json!({
                                        "ns": now_ns(),
                                        "event": "ACTION_ACK",
                                        "component": "client",
                                        "action_id": action_id,
                                        "epoch": epoch,
                                        "frame": frame,
                                        "dsl": dsl,
                                        "outcome": outcome
                                    }));
                                }
                                msg_acks.resolve(action_id, outcome);
                            }
                            ClientMessage::Event { mut payload } => {
                                if payload.get("ns").is_none() {
                                    payload["ns"] = json!(now_ns());
                                }
                                let ev_name = payload["event"].as_str().unwrap_or("");
                                if matches!(ev_name, "USER_TAKEOVER" | "KILLSWITCH_STOP") {
                                    // Immediately preempt any in-flight planning/chaining turn
                                    // when the user grabs their physical mouse or double-taps Esc.
                                    let _ = msg_epoch.preempt(msg_epoch.current());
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
                                    commit_rx: None,
                                    early_clause: false,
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
                if let Some(rec) = &msg_recorder {
                    rec.push_frame(packet.clone());
                }
                msg_mem.lock().unwrap().push_frame(i, received, packet.clone());
                *msg_latest.lock().unwrap() = Some((i, start, packet.clone()));

                // Strict 0-FPS idle inference gate: live VLM backends only run on explicit intent.
                if !backend_requires_intent
                    && let Ok(Some(old)) = msg_turn_tx.force_send(PendingTurn {
                        frame: i,
                        capture_ns: start,
                        jpeg: packet,
                        committed: true,
                        commit_rx: None,
                        early_clause: false,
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

            sh_store.cancel_pending();
            acks_store.cancel_all();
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

    let spec_slot: Arc<Mutex<Option<SpeculativeHandle>>> = Arc::new(Mutex::new(None));
    let early_clause_mem: Arc<Mutex<Option<EarlyClauseRecord>>> = Arc::new(Mutex::new(None));

    let preempt_dc = dc_slot.clone();
    let preempt_epoch = epoch_ctrl.clone();
    let preempt_spec = spec_slot.clone();
    let preempt_handler: dashboard::PreemptHandler = Arc::new(move |reason, speech_turn| {
        let dc_store = preempt_dc.clone();
        let ep = preempt_epoch.clone();
        let spec_store = preempt_spec.clone();
        Box::pin(async move {
            if let Some(turn) = speech_turn {
                let preview = spec_store
                    .lock()
                    .unwrap()
                    .take_if(|h| h.speech_turn == Some(turn));
                let discarded = preview.is_some_and(|h| ep.discard_preview(h.epoch));
                return Ok(json!({"cancelled": discarded}));
            }
            let _ = spec_store.lock().unwrap().take();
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

    // Shared prompt dispatcher used by both `POST /intent` (live/speculative/early_clause)
    // and `POST /voice?live=1` (with side-speech & backchannel shielding).
    type DispatchFn = Arc<
        dyn Fn(
                String,
                dashboard::IntentOpts,
            ) -> superfluid_protocol::transport::BoxFuture<'static, Result<Value>>
            + Send
            + Sync,
    >;
    let intent_dc = dc_slot.clone();
    let intent_latest = latest_frame.clone();
    let intent_epoch = epoch_ctrl.clone();
    let intent_mem = memory.clone();
    let intent_tx = turn_tx.clone();
    let intent_preempt = preempt_handler.clone();
    let intent_spec = spec_slot.clone();
    let intent_early = early_clause_mem.clone();
    let last_cmd: Arc<Mutex<Option<(u64, String)>>> = Arc::new(Mutex::new(None));
    let dispatch_prompt: DispatchFn = Arc::new(move |prompt, opts| {
        let dc_store = intent_dc.clone();
        let latest_store = intent_latest.clone();
        let ep = intent_epoch.clone();
        let mem = intent_mem.clone();
        let t_tx = intent_tx.clone();
        let preempt = intent_preempt.clone();
        let spec_store = intent_spec.clone();
        let early_store = intent_early.clone();
        let prev_cmd = last_cmd.clone();
        let live_voice = opts.live;
        Box::pin(async move {
            let now = now_ns();
            // Layer 1 adoption: if a speculative `EagerEndOfTurn` preflight is already
            // running/buffered for this equivalent final transcript, commit it in <0.1 ms!
            if !opts.speculative && !opts.early_clause {
                let norm = normalize_transcript_key(&prompt);
                let adopted = {
                    let mut guard = spec_store.lock().unwrap();
                    let matches = guard.as_ref().is_some_and(|h| {
                        h.speech_turn == opts.speech_turn
                            && if opts.speech_turn.is_some() {
                                h.norm_prompt == prompt
                                    && !h.commit_tx.is_closed()
                                    && ep.current() == h.epoch
                            } else {
                                h.norm_prompt == norm
                            }
                            && now.saturating_sub(h.started_ns) <= 4_500_000_000
                    });
                    if matches {
                        guard.take()
                    } else {
                        let _ = guard.take();
                        None
                    }
                };
                // A timed-out speculative planner can close the receiver between
                // lookup and commit. In that case route the final normally.
                if let Some(handle) =
                    adopted.filter(|h| h.commit_tx.send(true).is_ok() || h.speech_turn.is_none())
                {
                    let prestarted_ms =
                        (now.saturating_sub(handle.started_ns) as f64 / 1e6 * 10.0).round() / 10.0;
                    *prev_cmd.lock().unwrap() = Some((now, prompt.clone()));
                    dashboard::record(json!({
                        "ns": now,
                        "event": "SPECULATIVE_COMMIT",
                        "epoch": handle.epoch,
                        "prestarted_ms": prestarted_ms,
                        "prompt": prompt
                    }));
                    let rx_opt = handle.reply_rx.lock().await.take();
                    if let Some(rx) = rx_opt
                        && let Ok(Ok(mut reply)) = timeout(Duration::from_secs(28), rx).await
                    {
                        reply["speculative_commit"] = json!(true);
                        reply["prestarted_ms"] = json!(prestarted_ms);
                        return Ok(reply);
                    }
                    return Ok(json!({
                        "route": "unified",
                        "tier": "unified_agent",
                        "epoch": handle.epoch,
                        "speculative_commit": true,
                        "prestarted_ms": prestarted_ms
                    }));
                }
            }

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
                                action_id: 0,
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

            // A gated preview may only enter the buffered planner. In particular,
            // raw DSL, stop and keyboard shortcuts must wait for the final.
            if opts.speech_turn.is_some()
                && opts.speculative
                && !matches!(decision, RouteDecision::AgentTurn { .. })
            {
                return Ok(json!({"deferred":true}));
            }
            match decision {
                RouteDecision::Empty => Ok(json!({
                    "route": "ignored",
                    "tier": Tier::Ignored.as_str(),
                    "actions": []
                })),
                RouteDecision::Cancel { reason } => {
                    *prev_cmd.lock().unwrap() = None;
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
                    preempt(reason.to_string(), None).await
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
                    if opts.speculative {
                        return Ok(json!({
                            "route": "instant",
                            "speculative": true,
                            "deferred": true
                        }));
                    }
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
                    if opts.early_clause {
                        *early_store.lock().unwrap() = Some(EarlyClauseRecord {
                            executed_ns: now,
                            clause: prompt.clone(),
                            summary: format!("instant shortcut ({matched}) -> {}", sent.join(", ")),
                        });
                    }
                    dashboard::record(json!({
                        "ns": now_ns(),
                        "event": "ROUTED",
                        "frame": frame_id,
                        "epoch": epoch,
                        "tier": Tier::FastAction.as_str(),
                        "route": "instant",
                        "matched": matched,
                        "similarity": sim_r,
                        "early_clause": opts.early_clause,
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
                    if opts.speculative {
                        // Layer 1 speculative preflight (`EagerEndOfTurn`): start LLM now,
                        // buffer all streamed ops in server memory, zero OS side effects
                        // until matching `EndOfTurn` commits or `TurnResumed` cancels.
                        let epoch = if opts.speech_turn.is_some() {
                            let Some(reserved) = ep.reserve_idle_preview() else {
                                return Ok(json!({"deferred":true}));
                            };
                            reserved
                        } else {
                            ep.preempt(ep.current())
                        };
                        let (commit_tx, commit_rx) = tokio::sync::watch::channel(false);
                        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
                        let effective_prompt = {
                            let guard = prev_cmd.lock().unwrap();
                            if !router::is_meta_question_or_aside(&cleaned_prompt)
                                && let Some((prev_ns, prior)) = guard.as_ref()
                                && now.saturating_sub(*prev_ns) <= 15_000_000_000
                            {
                                format!(
                                    "Recent prior utterance ({:.1}s ago): \"{prior}\"\nCurrent utterance: \"{cleaned_prompt}\"",
                                    now.saturating_sub(*prev_ns) as f64 / 1e9
                                )
                            } else {
                                cleaned_prompt.clone()
                            }
                        };
                        *spec_store.lock().unwrap() = Some(SpeculativeHandle {
                            epoch,
                            speech_turn: opts.speech_turn,
                            norm_prompt: if opts.speech_turn.is_some() {
                                prompt.clone()
                            } else {
                                normalize_transcript_key(&prompt)
                            },
                            started_ns: now,
                            commit_tx,
                            reply_rx: Arc::new(tokio::sync::Mutex::new(Some(reply_rx))),
                        });
                        dashboard::record(json!({
                            "ns": now,
                            "event": "SPECULATIVE_START",
                            "frame": frame_id,
                            "epoch": epoch,
                            "prompt": cleaned_prompt
                        }));
                        let _ = t_tx.force_send(PendingTurn {
                            frame: frame_id,
                            capture_ns,
                            jpeg,
                            committed: false,
                            commit_rx: Some(commit_rx),
                            early_clause: false,
                            user_prompt: effective_prompt,
                            assigned_epoch: Some(epoch),
                            use_cloud: false,
                            reply_tx: Some(reply_tx),
                        });
                        return Ok(json!({
                            "route": "unified",
                            "tier": "speculative",
                            "speculative": true,
                            "epoch": epoch,
                            "frame": frame_id
                        }));
                    }

                    let epoch = ep.preempt(ep.current());
                    let prior_early = if !opts.early_clause {
                        early_store
                            .lock()
                            .unwrap()
                            .take()
                            .filter(|r| now.saturating_sub(r.executed_ns) <= 12_000_000_000)
                    } else {
                        None
                    };
                    let effective_prompt = if let Some(early) = prior_early {
                        *prev_cmd.lock().unwrap() = Some((now, cleaned_prompt.clone()));
                        format!(
                            "Already executed mid-speech for prefix \"{}\" (do NOT repeat this step; continue with ONLY the remaining part on the fresh screenshot): {}\nFull user request: \"{}\"",
                            early.clause, early.summary, cleaned_prompt
                        )
                    } else {
                        let mut guard = prev_cmd.lock().unwrap();
                        let meta = router::is_meta_question_or_aside(&cleaned_prompt);
                        let ctx = if !meta
                            && let Some((prev_ns, prior)) = guard.as_ref()
                            && now.saturating_sub(*prev_ns) <= 15_000_000_000
                        {
                            format!(
                                "Recent prior utterance ({:.1}s ago): \"{prior}\"\nCurrent utterance: \"{cleaned_prompt}\"",
                                now.saturating_sub(*prev_ns) as f64 / 1e9
                            )
                        } else {
                            cleaned_prompt.clone()
                        };
                        if !opts.early_clause && !meta {
                            *guard = Some((now, cleaned_prompt.clone()));
                        }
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
                        "tier": if opts.early_clause { "early_clause" } else { Tier::UnifiedAgent.as_str() },
                        "route": "unified",
                        "engaged": engaged,
                        "early_clause": opts.early_clause,
                        "prompt": cleaned_prompt
                    }));
                    dashboard::record(json!({
                        "ns": now_ns(),
                        "event": "INTENT",
                        "frame": frame_id,
                        "epoch": epoch,
                        "route": "unified",
                        "early_clause": opts.early_clause,
                        "prompt": cleaned_prompt
                    }));
                    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
                    let _ = t_tx.force_send(PendingTurn {
                        frame: frame_id,
                        capture_ns,
                        jpeg,
                        committed: true,
                        commit_rx: None,
                        early_clause: opts.early_clause,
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
    let intent_handler: dashboard::IntentHandler = Arc::new(move |prompt, opts| {
        let d = intent_dispatch.clone();
        Box::pin(async move { d(prompt, opts).await })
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
                dispatch(
                    res.transcript.clone(),
                    dashboard::IntentOpts {
                        live,
                        speculative: false,
                        speech_turn: None,
                        early_clause: false,
                    },
                )
                .await?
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

    let rm_latest = latest_frame.clone();
    let rm_dc_slot = dc_slot.clone();
    let rm_epoch = epoch_ctrl.clone();
    let rm_acks = action_acks.clone();
    let reveal_modal_handler: dashboard::RevealModalHandler = Arc::new(move || {
        let latest = rm_latest.clone();
        let dc_slot = rm_dc_slot.clone();
        let epoch_ctrl = rm_epoch.clone();
        let acks = rm_acks.clone();
        Box::pin(
            async move { reveal_clipped_modal_zero_llm(latest, dc_slot, epoch_ctrl, acks).await },
        )
    });

    dashboard::start(
        args.port,
        0,
        backend.name(),
        stt_backend.is_some(),
        args.jsonl,
        dashboard::Handlers {
            signal: signal_handler,
            intent: intent_handler,
            voice: voice_handler,
            preempt: preempt_handler,
            prefill: prefill_handler,
            reveal_modal: reveal_modal_handler,
        },
    )
    .await?;

    let mut current_dc: Option<Arc<RTCDataChannel>> = None;
    let plan_backend = backend.clone();
    let plan_epoch = epoch_ctrl.clone();
    let plan_offset = clock_offset.clone();
    let plan_memory = memory.clone();
    let plan_shell = sys_shell.clone();
    let plan_acks = action_acks.clone();
    let plan_baseline = baseline_store.clone();
    let plan_latest = latest_frame.clone();
    let plan_early_mem = early_clause_mem.clone();
    let plan_recorder = recorder.clone();
    let decide = async {
        let mut decoder = turbojpeg::Decompressor::new()?;
        let mut decode_buf: Vec<u8> = Vec::new();
        let mut screen_cache = screen_cache::ScreenCache::new();
        let mut prev_luma: Option<Vec<u8>> = None;
        let mut paused_task: Option<task_state::PausedTaskState> = None;
        while let Ok(turn) = turn_rx.recv().await {
            while let Ok(dc) = dc_ready_rx.try_recv() {
                current_dc = Some(dc);
            }
            let dc_opt = current_dc.clone();
            // Skip turns with no remaining recipient.
            if dc_opt.is_none() && turn.reply_tx.is_none() {
                continue;
            }
            let i = turn.frame;
            let start = turn.capture_ns;
            let jpeg = turn.jpeg;
            let mut commit_rx = turn.commit_rx;
            let is_early_clause = turn.early_clause;
            let mut is_committed =
                turn.committed && commit_rx.as_ref().is_none_or(|rx| *rx.borrow());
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
            let looks_browser = |app: &str| {
                let low = app.to_ascii_lowercase();
                [
                    "chrome", "chromium", "firefox", "brave", "vivaldi", "edge", "zen", "helium",
                    "arc",
                ]
                .iter()
                .any(|k| low.contains(k))
            };
            let mut step_focused_is_browser = looks_browser(&focused_app_hint);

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
                        focused_app_hint.clone(),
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

            // Gather hot 3 frames, session timeline, episodic summary, and optional cold recall.
            let (hot_frames, session_history_ctx, episodic_summary, recalled_context) = {
                let mem = plan_memory.lock().unwrap();
                let hot: Vec<_> = mem.hot_frames().into_iter().map(|f| f.jpeg).collect();
                let sess_hist = mem.session_history(now_ns(), 10);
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
                (hot, sess_hist, summary, recalled)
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
            // clean frames + subtle edge-only `100..900` coordinate ticks (`SUPERFLUID_COORD_RULER`,
            // default ON) give higher click accuracy and lower latency on VLMs.
            let hud_overlay_enabled = std::env::var("SUPERFLUID_HUD_OVERLAY")
                .map(|v| matches!(v.as_str(), "1" | "true" | "yes"))
                .unwrap_or(false);
            let coord_ruler_enabled = !hud_overlay_enabled
                && std::env::var("SUPERFLUID_COORD_RULER")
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
            } else if coord_ruler_enabled && use_unified_tools && !jpeg.is_empty() {
                let j_clone = jpeg.clone();
                let stamped = tokio::task::spawn_blocking(move || {
                    ui_snapshot::stamp_edge_ruler_jpeg(&j_clone)
                })
                .await
                .ok()
                .flatten()
                .unwrap_or_else(|| jpeg.clone());
                dashboard::preview(stamped.clone());
                (stamped, Vec::new())
            } else {
                (jpeg.clone(), Vec::new())
            };
            let hud_targets_line = ui_snapshot::format_hud_targets(&initial_hud_targets);
            let initial_modal = ui_snap
                .as_ref()
                .and_then(|s| ui_snapshot::detect_modal_overlay(&s.luma_320x180));
            let initial_modal_hint = initial_modal.as_ref().map(ui_snapshot::format_modal_hint);

            // Check whether this utterance continues a recently paused multi-step task
            // (e.g., user answered `"yes"` or `"second one"` after an agent `SAY` pause).
            let resumed_task = if use_unified_tools
                && !is_early_clause
                && let Some(prev) = paused_task.as_ref()
                && task_state::should_resume_paused_task(
                    prev,
                    &turn.user_prompt,
                    std::time::Instant::now(),
                ) {
                paused_task.take()
            } else {
                None
            };
            let effective_goal = resumed_task
                .as_ref()
                .map(|r| r.original_goal.clone())
                .unwrap_or_else(|| prompt_for_trace.clone());
            let effective_user_cmd = resumed_task
                .as_ref()
                .map(|r| r.format_resume_prefix(&turn.user_prompt))
                .unwrap_or_else(|| turn.user_prompt.clone());

            let fast_loop = std::env::var("SUPERFLUID_FAST_LOOP")
                .map(|v| matches!(v.as_str(), "1" | "true" | "yes"))
                .unwrap_or(false);
            // Build rich single-pass context for live backends via the single prompts owner.
            // In `SUPERFLUID_FAST_LOOP=1` (reactive visual/game loops), keep the user turn
            // minimal so static system prompt KV prefix stays 100% cached (~85% hit rate)
            // and stale prior coordinates never pollute the next click.
            let mut running_prompt = if fast_loop && use_unified_tools {
                format!("Command: {effective_user_cmd}")
            } else if use_unified_tools {
                prompts::turn_message(
                    &os_snapshot,
                    &session_history_ctx,
                    &hud_targets_line,
                    initial_modal_hint.as_deref(),
                    &ui_json_context,
                    !initial_vlm_jpeg.is_empty(),
                    &dirty_context,
                    &cache_context,
                    &effective_user_cmd,
                )
            } else {
                turn.user_prompt
            };

            let sys_prompt = if use_unified_tools && fast_loop {
                Some(Arc::from(
                    "Superfluid fast visual loop. Coords 0..1000 (x=left->right, y=top->bottom).\n\
                     Output ONLY 1-line commands (no markdown, no prose):\n\
                     C x y\n\
                     NEXT\n\
                     Use C x y + NEXT on every active step; emit SAY Done (omit NEXT) once the goal is visibly complete.",
                ))
            } else if use_unified_tools {
                Some(plan_shell.system_prompt())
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
            let mut first_action_ns: Option<u64> = None;
            let mut turn_end_ns: Option<u64> = None;
            let mut mem_for_actions = plan_memory.clone();
            let acks_for_actions = plan_acks.clone();
            let has_dc = dc_opt.is_some();
            // Latest deterministic UI element boxes for magnetic click micro-snapping.
            let snap_elements = Arc::new(Mutex::new(
                ui_snap
                    .as_ref()
                    .map(|s| s.elements.clone())
                    .unwrap_or_default(),
            ));
            let snap_for_dispatch = snap_elements.clone();
            let dispatch =
                |mut action: superfluid_protocol::dsl::Action,
                 intent: IntentTag,
                 cur_frame: u64,
                 cur_capture_ns: u64,
                 mem_ref: &mut Arc<Mutex<Box<dyn MemoryStore>>>,
                 ack_rxs: &mut Vec<(String, oneshot::Receiver<ActionOutcome>)>| {
                    // Gently micro-snap near-miss Click/DoubleClick coords onto an unambiguous
                    // adjacent interactive UI element (<=22 norm units away) without altering
                    // clicks that already land inside a target or non-click actions.
                    if let superfluid_protocol::dsl::Action::Click { x, y }
                    | superfluid_protocol::dsl::Action::DoubleClick { x, y } = &mut action
                        && let Ok(els) = snap_for_dispatch.lock()
                        && let Some((sx, sy, role)) =
                            ui_snapshot::snap_click_to_element(*x, *y, &els)
                    {
                        let (ox, oy) = (*x, *y);
                        *x = sx;
                        *y = sy;
                        dashboard::record(json!({
                            "ns": now_ns(),
                            "event": "CLICK_SNAP",
                            "epoch": epoch,
                            "frame": cur_frame,
                            "orig": [ox, oy],
                            "snapped": [sx, sy],
                            "role": role
                        }));
                    }
                    let dsl = action.to_dsl();
                    let action_id = if has_dc {
                        let (id, rx) = acks_for_actions.register();
                        ack_rxs.push((dsl.clone(), rx));
                        id
                    } else {
                        0
                    };
                    let env = ActionEnvelope {
                        action_id,
                        epoch,
                        frame: cur_frame,
                        capture_ns: cur_capture_ns,
                        server_sent_ns: now_ns(),
                        intent,
                        committed: true,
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
                        cur_frame,
                        None,
                        "action",
                        dsl.clone(),
                    );
                    let text = serde_json::to_string(&ServerMessage::Action(env.clone())).ok();
                    (env, text)
                };

            let max_steps = if !use_unified_tools || is_early_clause {
                1
            } else if fast_loop {
                40
            } else {
                32
            };
            let mut step_jpeg = initial_vlm_jpeg.clone();
            let mut root_jpeg = initial_vlm_jpeg;
            let root_prompt = running_prompt.clone();
            let compact_root_prompt = format!("Command: {effective_goal}");
            let mut current_page_label = task_state::extract_page_label(&os_snapshot);
            let max_chain_images: usize = std::env::var("SUPERFLUID_MAX_CHAIN_IMAGES")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(2)
                .clamp(1, 4);
            let max_chain_turns: usize = std::env::var("SUPERFLUID_MAX_CHAIN_TURNS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(3)
                .clamp(1, 6);
            let mut step_hud_targets = initial_hud_targets;
            let mut step_luma: Option<Vec<u8>> = ui_snap.as_ref().map(|s| s.luma_320x180.clone());
            let mut anchor_luma: Option<Vec<u8>> = step_luma.clone();
            let mut step_frame = i;
            let mut step_capture_ns = start;
            let mut step_res = size;
            let mut chain_turns: Vec<backend::ChainTurn> = Vec::new();
            let mut step_history: Vec<String> = resumed_task
                .as_ref()
                .map(|r| r.step_history.clone())
                .unwrap_or_default();
            let mut chain_memos: Vec<String> = resumed_task
                .as_ref()
                .map(|r| r.chain_memos.clone())
                .unwrap_or_default();
            let mut active_plan: Option<String> =
                resumed_task.as_ref().and_then(|r| r.active_plan.clone());
            let mut step_sigs: Vec<String> = Vec::new();
            let mut loop_repeat_count = 0usize;
            let mut stagnant_steps = 0usize;
            let mut supervisor_consults = 0usize;
            let mut active_supervisor_guidance: Option<String> = None;
            let mut viewport = task_state::ViewportState::default();
            let mut active_modal_rect: Option<[u16; 4]> = initial_modal.as_ref().map(|m| m.rect);
            let mut pending_next_note: Option<String> = None;
            let mut modal_checks = 0usize;
            let mut last_revealed_modal_luma: Option<Vec<u8>> = None;
            let mut auto_modal_reveals = 0usize;
            for step in 0..max_steps {
                if cancel.is_cancelled() {
                    break;
                }
                // Reactive zero-LLM clipped-modal stall-breaker: NEVER auto-scrolls proactively
                // on normal sites (avoiding unsolicited scroll side effects or scroll-trap abuse).
                // Activates ONLY after the agent stalls (`stagnant_steps >= 1`) on a confirmed
                // dimmed-backdrop blocking modal clipped at the bottom edge.
                if use_unified_tools
                    && !fast_loop
                    && !is_early_clause
                    && stagnant_steps >= 1
                    && auto_modal_reveals < 2
                    && let Some(dc) = &dc_opt
                    && let Some(sl) = step_luma.as_ref()
                    && let Some(m) = ui_snapshot::detect_modal_overlay(sl)
                    && m.dimmed_backdrop
                    && m.clipped_bottom
                    && (220..=880).contains(&m.rect[2].saturating_sub(m.rect[0]))
                {
                    let already_revealed = last_revealed_modal_luma.as_ref().is_some_and(|prev| {
                        ui_snapshot::compute_content_dirty_region(prev, sl)
                            .is_none_or(|d| d.changed_frac < 0.08)
                    });
                    if !already_revealed {
                        auto_modal_reveals += 1;
                        if let Ok(rev) =
                            reveal_clipped_modal_in_epoch(&plan_latest, dc, &plan_acks, epoch, m)
                                .await
                        {
                            dashboard::record(json!({
                                "ns": now_ns(),
                                "event": "MODAL_AUTO_REVEAL",
                                "component": "server",
                                "epoch": epoch,
                                "step": step + 1,
                                "result": rev
                            }));
                            sleep(Duration::from_millis(120)).await;
                            let post_snap = plan_latest.lock().unwrap().clone();
                            if let Some((pfid, pcap, pjpeg)) = post_snap
                                && !pjpeg.is_empty()
                            {
                                step_frame = pfid;
                                step_capture_ns = pcap;
                                let pjpeg_dec = pjpeg.clone();
                                if let Ok((pbgrx, pw, ph)) = decode_jpeg_bgrx(pjpeg_dec).await {
                                    step_res = [pw, ph];
                                    let new_snap = tokio::task::spawn_blocking(move || {
                                        ui_snapshot::analyze_bgrx(&pbgrx, pw, ph)
                                    })
                                    .await
                                    .ok();
                                    if let Some(fsnap) = new_snap {
                                        *snap_elements.lock().unwrap() = fsnap.elements;
                                        let nl = fsnap.luma_320x180;
                                        active_modal_rect = ui_snapshot::detect_modal_overlay(&nl)
                                            .map(|nm| nm.rect);
                                        last_revealed_modal_luma = Some(nl.clone());
                                        step_luma = Some(nl.clone());
                                        prev_luma = Some(nl);
                                    }
                                }
                                let stamped = if coord_ruler_enabled {
                                    let j_cl = pjpeg.clone();
                                    tokio::task::spawn_blocking(move || {
                                        ui_snapshot::stamp_edge_ruler_jpeg(&j_cl)
                                    })
                                    .await
                                    .ok()
                                    .flatten()
                                    .unwrap_or(pjpeg)
                                } else {
                                    pjpeg
                                };
                                dashboard::preview(stamped.clone());
                                step_jpeg = stamped.clone();
                                if let Some(last_turn) = chain_turns.last_mut() {
                                    last_turn.jpeg = Some(stamped);
                                }
                                let kind_s = rev["kind"].as_str().unwrap_or("scrollable_inner");
                                step_history.push(format!(
                                    "auto-revealed clipped dialog ({kind_s}) -> bottom action button now visible"
                                ));
                            }
                        }
                    }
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
                    jpeg: if chain_turns.is_empty() {
                        step_jpeg.clone()
                    } else {
                        root_jpeg.clone()
                    },
                    hot_frames: hot_frames.clone(),
                    user_prompt: if chain_turns.is_empty() {
                        running_prompt.clone()
                    } else if root_jpeg.is_empty() {
                        compact_root_prompt.clone()
                    } else {
                        root_prompt.clone()
                    },
                    episodic_summary: episodic_summary.clone(),
                    recalled_context: recalled_context.clone(),
                    system_prompt: sys_prompt.clone(),
                    chain_turns: chain_turns.clone(),
                    escalate_model: stagnant_steps >= 2
                        || loop_repeat_count > 0
                        || active_supervisor_guidance.is_some(),
                    media_resolution_override: None,
                    thinking_budget_override: None,
                };
                let stream_task = tokio::spawn(async move { b.stream(req, tx, c).await });

                let mut parser = DslStreamParser::new();
                let mut json_ops_parser = tools::StreamingJsonOpsParser::new();
                let use_dsl_verbs = prompts::is_dsl_mode();
                let mut step_emitted = 0usize;
                let mut streamed_json_ops = 0usize;
                let mut step_ttft_ns: Option<u64> = None;
                let mut step_first_action_ns: Option<u64> = None;
                let mut prev_was_click = false;
                let mut had_interactive_click = false;
                let mut had_type_or_enter = false;
                let mut had_canvas_drag = false;
                let mut had_scroll = false;
                let mut step_dsl_log: Vec<String> = Vec::new();
                let mut spec_buf_actions: Vec<superfluid_protocol::dsl::Action> = Vec::new();
                let mut step_ack_rxs: Vec<(String, oneshot::Receiver<ActionOutcome>)> = Vec::new();
                let mut pre_action_fid: Option<u64> = None;
                let mut streamed_click_sent_ns: Option<u64> = None;
                let mut defer_non_browser_url = false;
                let mut step_raw = String::new();

                while let Some(chunk) = rx.recv().await {
                    if cancel.is_cancelled() {
                        break;
                    }
                    if step_ttft_ns.is_none() && !chunk.is_empty() {
                        step_ttft_ns = Some(now_ns());
                    }
                    // If `EndOfTurn` committed this speculative preflight mid-stream,
                    // flush any buffered actions over WebRTC immediately!
                    if !is_committed && commit_rx.as_ref().is_some_and(|r| *r.borrow()) {
                        is_committed = true;
                        for buffered in spec_buf_actions.drain(..) {
                            let is_click = matches!(
                                buffered,
                                superfluid_protocol::dsl::Action::Click { .. }
                                    | superfluid_protocol::dsl::Action::DoubleClick { .. }
                                    | superfluid_protocol::dsl::Action::RightClick { .. }
                            );
                            if prev_was_click && is_click {
                                let (w_env, w_text) = dispatch(
                                    superfluid_protocol::dsl::Action::Wait { duration_ms: 300 },
                                    IntentTag::Act,
                                    step_frame,
                                    step_capture_ns,
                                    &mut mem_for_actions,
                                    &mut step_ack_rxs,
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
                            let (env, text) = dispatch(
                                buffered,
                                IntentTag::Act,
                                step_frame,
                                step_capture_ns,
                                &mut mem_for_actions,
                                &mut step_ack_rxs,
                            );
                            if let Some(text) = text {
                                let send_now = now_ns();
                                if first_action_ns.is_none() {
                                    first_action_ns = Some(send_now);
                                }
                                if step_first_action_ns.is_none() {
                                    step_first_action_ns = Some(send_now);
                                }
                                if let Some(dc) = &dc_opt {
                                    let _ = dc.send_text(text).await;
                                }
                                emitted += 1;
                                step_emitted += 1;
                                step_dsl_log.push(env.dsl.clone());
                                emitted_dsl.push(env.dsl.clone());
                                dashboard::record(json!({
                                    "ns": send_now,
                                    "event": "SERVER_SEND",
                                    "frame": step_frame,
                                    "epoch": epoch,
                                    "route": active_backend_name,
                                    "streamed": true,
                                    "speculative_flush": true,
                                    "dsl": env.dsl,
                                    "action": env.action,
                                    "decision_ns": send_now.saturating_sub(decision_start)
                                }));
                            }
                        }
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
                        // True incremental JSON `"ops"` execution: dispatch each completed
                        // action over WebRTC the millisecond its closing quote+delimiter arrives
                        // (or buffer in memory while a speculative turn awaits `EndOfTurn`).
                        let streamed_acts = json_ops_parser.push(&chunk, &step_hud_targets);
                        for action in streamed_acts {
                            if is_early_clause {
                                // Mid-speech rolling clauses only execute reversible navigation tools.
                                continue;
                            }
                            // Guard against browser URL-bar chords (`PrimaryMod+l` / `PrimaryMod+t`)
                            // leaking `^L` + raw URL typing into a focused terminal/editor: defer to
                            // post-EOF so we can cleanly promote them to `OpenUrl`.
                            if !step_focused_is_browser {
                                let is_browser_url_chord = matches!(
                                    &action,
                                    superfluid_protocol::dsl::Action::Key { chord }
                                        if chord.eq_ignore_ascii_case("primarymod+l")
                                            || chord.eq_ignore_ascii_case("ctrl+l")
                                            || chord.eq_ignore_ascii_case("primarymod+t")
                                            || chord.eq_ignore_ascii_case("ctrl+t")
                                );
                                let is_url_type = matches!(
                                    &action,
                                    superfluid_protocol::dsl::Action::Type { text }
                                        if text.trim_start().starts_with("http://")
                                            || text.trim_start().starts_with("https://")
                                );
                                if is_browser_url_chord || is_url_type || defer_non_browser_url {
                                    defer_non_browser_url = true;
                                    continue;
                                }
                            }
                            let is_click = matches!(
                                action,
                                superfluid_protocol::dsl::Action::Click { .. }
                                    | superfluid_protocol::dsl::Action::DoubleClick { .. }
                                    | superfluid_protocol::dsl::Action::RightClick { .. }
                            );
                            let is_type_or_enter = matches!(
                                &action,
                                superfluid_protocol::dsl::Action::Type { .. }
                                    | superfluid_protocol::dsl::Action::Key { .. }
                            );
                            if is_click {
                                had_interactive_click = true;
                            }
                            if is_type_or_enter {
                                had_type_or_enter = true;
                            }
                            if matches!(action, superfluid_protocol::dsl::Action::Drag { .. }) {
                                had_canvas_drag = true;
                            }
                            if matches!(action, superfluid_protocol::dsl::Action::Scroll { .. }) {
                                had_scroll = true;
                            }
                            if !is_committed {
                                spec_buf_actions.push(action);
                                streamed_json_ops += 1;
                                continue;
                            }
                            if prev_was_click && is_click {
                                let (w_env, w_text) = dispatch(
                                    superfluid_protocol::dsl::Action::Wait { duration_ms: 300 },
                                    IntentTag::Act,
                                    step_frame,
                                    step_capture_ns,
                                    &mut mem_for_actions,
                                    &mut step_ack_rxs,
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
                            let (env, text) = dispatch(
                                action,
                                IntentTag::Act,
                                step_frame,
                                step_capture_ns,
                                &mut mem_for_actions,
                                &mut step_ack_rxs,
                            );
                            if let Some(text) = text {
                                let send_now = now_ns();
                                if first_action_ns.is_none() {
                                    first_action_ns = Some(send_now);
                                }
                                if step_first_action_ns.is_none() {
                                    step_first_action_ns = Some(send_now);
                                }
                                if let Some(dc) = &dc_opt {
                                    let _ = dc.send_text(text).await;
                                }
                                emitted += 1;
                                step_emitted += 1;
                                streamed_json_ops += 1;
                                step_dsl_log.push(env.dsl.clone());
                                emitted_dsl.push(env.dsl.clone());
                                dashboard::record(json!({
                                    "ns": send_now,
                                    "event": "SERVER_SEND",
                                    "frame": step_frame,
                                    "epoch": epoch,
                                    "route": active_backend_name,
                                    "streamed": true,
                                    "dsl": env.dsl,
                                    "action": env.action,
                                    "decision_ns": send_now.saturating_sub(decision_start)
                                }));
                            }
                        }
                        continue;
                    }
                    if use_dsl_verbs {
                        // In `fast_loop`, dispatch a completed first-line click (`C x y\n`)
                        // immediately while `NEXT` + EOS finish streaming so VM click execution
                        // and next-frame capture overlap with tail-token generation (~0 ms gap).
                        if fast_loop
                            && is_committed
                            && !is_early_clause
                            && streamed_json_ops == 0
                            && let Some((first_line, _)) = step_raw.split_once('\n')
                            && let Ok(Some(act @ superfluid_protocol::dsl::Action::Click { .. })) =
                                superfluid_protocol::dsl::Action::parse_line(first_line)
                        {
                            pre_action_fid = Some(
                                plan_latest
                                    .lock()
                                    .unwrap()
                                    .as_ref()
                                    .map_or(step_frame, |(fid, _, _)| *fid),
                            );
                            had_interactive_click = true;
                            prev_was_click = true;
                            let (env, text) = dispatch(
                                act,
                                IntentTag::Act,
                                step_frame,
                                step_capture_ns,
                                &mut mem_for_actions,
                                &mut step_ack_rxs,
                            );
                            if let Some(text) = text {
                                let send_now = now_ns();
                                streamed_click_sent_ns = Some(send_now);
                                if first_action_ns.is_none() {
                                    first_action_ns = Some(send_now);
                                }
                                if step_first_action_ns.is_none() {
                                    step_first_action_ns = Some(send_now);
                                }
                                if let Some(dc) = &dc_opt {
                                    let _ = dc.send_text(text).await;
                                }
                                emitted += 1;
                                step_emitted += 1;
                                streamed_json_ops += 1;
                                step_dsl_log.push(env.dsl.clone());
                                emitted_dsl.push(env.dsl.clone());
                                dashboard::record(json!({
                                    "ns": send_now,
                                    "event": "SERVER_SEND",
                                    "frame": step_frame,
                                    "epoch": epoch,
                                    "route": active_backend_name,
                                    "streamed": true,
                                    "dsl": env.dsl,
                                    "action": env.action,
                                    "decision_ns": send_now.saturating_sub(decision_start)
                                }));
                            }
                        }
                        continue;
                    }
                    let parsed = match parser.push(&chunk) {
                        Ok(actions) => actions,
                        Err(e) => {
                            parse_errors += 1;
                            dashboard::record(json!({
                                "ns": now_ns(),
                                "event": "WARN",
                                "frame": step_frame,
                                "epoch": epoch,
                                "component": "planner",
                                "detail": format!("DSL parse error: {e}")
                            }));
                            continue;
                        }
                    };
                    for action in parsed {
                        let intent = parser.intent().unwrap_or(IntentTag::Act);
                        if intent != IntentTag::Act || is_early_clause {
                            continue;
                        }
                        if matches!(
                            action,
                            superfluid_protocol::dsl::Action::Click { .. }
                                | superfluid_protocol::dsl::Action::DoubleClick { .. }
                                | superfluid_protocol::dsl::Action::RightClick { .. }
                        ) {
                            had_interactive_click = true;
                        }
                        if matches!(action, superfluid_protocol::dsl::Action::Drag { .. }) {
                            had_canvas_drag = true;
                        }
                        if !is_committed {
                            spec_buf_actions.push(action);
                            continue;
                        }
                        let (env, text) = dispatch(
                            action,
                            intent,
                            step_frame,
                            step_capture_ns,
                            &mut mem_for_actions,
                            &mut step_ack_rxs,
                        );
                        if let Some(text) = text {
                            let send_now = now_ns();
                            if first_action_ns.is_none() {
                                first_action_ns = Some(send_now);
                            }
                            if step_first_action_ns.is_none() {
                                step_first_action_ns = Some(send_now);
                            }
                            if let Some(dc) = &dc_opt {
                                let _ = dc.send_text(text).await;
                            }
                            emitted += 1;
                            step_emitted += 1;
                            step_dsl_log.push(env.dsl.clone());
                            emitted_dsl.push(env.dsl.clone());
                            dashboard::record(json!({
                                "ns": send_now,
                                "event": "SERVER_SEND",
                                "frame": step_frame,
                                "epoch": epoch,
                                "streamed": true,
                                "dsl": env.dsl,
                                "action": env.action,
                                "decision_ns": send_now.saturating_sub(decision_start)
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
                    if !look_json && !use_dsl_verbs {
                        let tail = match parser.finish() {
                            Ok(actions) => actions,
                            Err(e) => {
                                parse_errors += 1;
                                dashboard::record(json!({
                                    "ns": now_ns(),
                                    "event": "WARN",
                                    "frame": step_frame,
                                    "epoch": epoch,
                                    "component": "planner",
                                    "detail": format!("DSL parse error: {e}")
                                }));
                                Vec::new()
                            }
                        };
                        for action in tail {
                            let intent = parser.intent().unwrap_or(IntentTag::Act);
                            if intent != IntentTag::Act || is_early_clause {
                                continue;
                            }
                            if !is_committed {
                                spec_buf_actions.push(action);
                                continue;
                            }
                            let (env, text) = dispatch(
                                action,
                                intent,
                                step_frame,
                                step_capture_ns,
                                &mut mem_for_actions,
                                &mut step_ack_rxs,
                            );
                            if let Some(text) = text {
                                let send_now = now_ns();
                                if first_action_ns.is_none() {
                                    first_action_ns = Some(send_now);
                                }
                                if step_first_action_ns.is_none() {
                                    step_first_action_ns = Some(send_now);
                                }
                                if let Some(dc) = &dc_opt {
                                    let _ = dc.send_text(text).await;
                                }
                                emitted += 1;
                                step_emitted += 1;
                                step_dsl_log.push(env.dsl.clone());
                                emitted_dsl.push(env.dsl.clone());
                                dashboard::record(json!({
                                    "ns": send_now,
                                    "event": "SERVER_SEND",
                                    "frame": step_frame,
                                    "epoch": epoch,
                                    "dsl": env.dsl,
                                    "action": env.action,
                                    "decision_ns": send_now.saturating_sub(decision_start)
                                }));
                            }
                        }
                    }
                }
                let stream_res = stream_task.await;
                let step_latency_ms =
                    (now_ns().saturating_sub(step_start) as f64 / 1e6 * 10.0).round() / 10.0;
                let step_ttft_ms = step_ttft_ns
                    .map(|ns| (ns.saturating_sub(step_start) as f64 / 1e6 * 10.0).round() / 10.0);
                let step_first_ms = step_first_action_ns
                    .map(|ns| (ns.saturating_sub(step_start) as f64 / 1e6 * 10.0).round() / 10.0);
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
                        let mut call_ev = json!({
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
                            "streamed_ops": streamed_json_ops,
                            "prompt_tokens": u.prompt_tokens,
                            "completion_tokens": u.completion_tokens,
                            "cached_tokens": u.cached_tokens,
                            "total_tokens": u.prompt_tokens + u.completion_tokens,
                            "estimated_cost_usd": u.estimated_cost_usd,
                            "failovers": step_failovers,
                            "ok": true,
                            "cancelled": cancel.is_cancelled()
                        });
                        if let Some(tms) = step_ttft_ms {
                            call_ev["ttft_ms"] = json!(tms);
                        }
                        if let Some(fms) = step_first_ms {
                            call_ev["first_action_ms"] = json!(fms);
                        }
                        dashboard::record(call_ev);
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

                // Speculative commit barrier: never release buffered ops or run OS tools
                // until matching `EndOfTurn` commits (zero side effects on discard).
                if !is_committed && !cancel.is_cancelled() {
                    let committed_ok = if let Some(rx) = commit_rx.as_mut() {
                        if *rx.borrow() {
                            true
                        } else {
                            tokio::select! {
                                _ = cancel.cancelled() => false,
                                _ = tokio::time::sleep(Duration::from_secs(3)) => false,
                                res = rx.changed() => res.is_ok() && *rx.borrow(),
                            }
                        }
                    } else {
                        false
                    };
                    if !committed_ok || cancel.is_cancelled() {
                        dashboard::record(json!({
                            "ns": now_ns(),
                            "event": "SPECULATIVE_DISCARD",
                            "frame": i,
                            "epoch": epoch,
                            "buffered_ops": spec_buf_actions.len()
                        }));
                        spec_buf_actions.clear();
                        break;
                    }
                    is_committed = true;
                }
                // Flush any buffered speculative actions immediately on commit.
                if is_committed && !spec_buf_actions.is_empty() && !cancel.is_cancelled() {
                    for buffered in spec_buf_actions.drain(..) {
                        let is_click = matches!(
                            buffered,
                            superfluid_protocol::dsl::Action::Click { .. }
                                | superfluid_protocol::dsl::Action::DoubleClick { .. }
                                | superfluid_protocol::dsl::Action::RightClick { .. }
                        );
                        if prev_was_click && is_click {
                            let (w_env, w_text) = dispatch(
                                superfluid_protocol::dsl::Action::Wait { duration_ms: 300 },
                                IntentTag::Act,
                                step_frame,
                                step_capture_ns,
                                &mut mem_for_actions,
                                &mut step_ack_rxs,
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
                        let (env, text) = dispatch(
                            buffered,
                            IntentTag::Act,
                            step_frame,
                            step_capture_ns,
                            &mut mem_for_actions,
                            &mut step_ack_rxs,
                        );
                        if let Some(text) = text {
                            let send_now = now_ns();
                            if first_action_ns.is_none() {
                                first_action_ns = Some(send_now);
                            }
                            if step_first_action_ns.is_none() {
                                step_first_action_ns = Some(send_now);
                            }
                            if let Some(dc) = &dc_opt {
                                let _ = dc.send_text(text).await;
                            }
                            emitted += 1;
                            step_emitted += 1;
                            step_dsl_log.push(env.dsl.clone());
                            emitted_dsl.push(env.dsl.clone());
                            dashboard::record(json!({
                                "ns": send_now,
                                "event": "SERVER_SEND",
                                "frame": step_frame,
                                "epoch": epoch,
                                "route": active_backend_name,
                                "streamed": true,
                                "speculative_flush": true,
                                "dsl": env.dsl,
                                "action": env.action,
                                "decision_ns": send_now.saturating_sub(decision_start)
                            }));
                        }
                    }
                }

                let mut step_observations: Vec<String> = Vec::new();
                let mut continue_req: Option<(u64, Option<String>)> = None;
                let mut step_summaries: Vec<String> = Vec::new();
                let mut step_say_count = 0usize;
                let mut saw_noop_tool = false;
                let mut had_page_transition = false;
                if let Some(memo) = tools::extract_step_memo(&step_raw)
                    && !chain_memos.contains(&memo)
                {
                    chain_memos.push(memo);
                }
                if let Some(plan) = tools::extract_step_plan(&step_raw) {
                    active_plan = Some(plan);
                }
                // Unified branching JSON tool execution. When `"ops"` already streamed
                // incrementally before EOF, skip the already-dispatched prefix while
                // still honoring any trailing rescued ops, `"say"`, `"next"`, or OS tools.
                if !cancel.is_cancelled() && (step_emitted == 0 || streamed_json_ops > 0) {
                    if let Some(tool_calls) =
                        tools::parse_tool_calls_with_hud(&step_raw, &step_hud_targets)
                    {
                        parse_errors = 0;
                        let mut to_skip = streamed_json_ops;
                        let mut remaining_calls: Vec<tools::PlannerTool> = Vec::new();
                        for call in tool_calls {
                            match &call {
                                tools::PlannerTool::Continue { wait_ms, note } => {
                                    continue_req = Some((*wait_ms, note.clone()));
                                }
                                tools::PlannerTool::OpenUrl { .. }
                                | tools::PlannerTool::SwitchOrLaunch { .. }
                                | tools::PlannerTool::SwitchDesktop { .. } => {
                                    had_page_transition = true;
                                }
                                tools::PlannerTool::Scroll { .. } => {
                                    had_scroll = true;
                                }
                                tools::PlannerTool::Drag { .. } => {
                                    had_canvas_drag = true;
                                }
                                tools::PlannerTool::RawActions { actions, .. } => {
                                    if actions.iter().any(|a| {
                                        matches!(a, superfluid_protocol::dsl::Action::Drag { .. })
                                    }) {
                                        had_canvas_drag = true;
                                    }
                                    if actions.iter().any(|a| {
                                        matches!(a, superfluid_protocol::dsl::Action::Scroll { .. })
                                    }) {
                                        had_scroll = true;
                                    }
                                }
                                _ => {}
                            }
                            if let tools::PlannerTool::RawActions { mut actions, plan } = call {
                                // Promote accidental non-browser `PrimaryMod+l -> T https://... -> Enter`
                                // into safe `OpenUrl` so terminals never receive `^L` + URL text.
                                if !step_focused_is_browser
                                    && let Some(url) = actions.iter().find_map(|a| {
                                        if let superfluid_protocol::dsl::Action::Type { text } = a {
                                            let t = text.trim();
                                            if t.starts_with("http://") || t.starts_with("https://")
                                            {
                                                return Some(t.to_string());
                                            }
                                        }
                                        None
                                    })
                                    && actions.iter().any(|a| {
                                        matches!(
                                            a,
                                            superfluid_protocol::dsl::Action::Key { chord }
                                                if chord.eq_ignore_ascii_case("primarymod+l")
                                                    || chord.eq_ignore_ascii_case("ctrl+l")
                                                    || chord.eq_ignore_ascii_case("primarymod+t")
                                                    || chord.eq_ignore_ascii_case("ctrl+t")
                                        )
                                    })
                                {
                                    had_page_transition = true;
                                    remaining_calls
                                        .push(tools::PlannerTool::OpenUrl { url, browser: None });
                                    continue;
                                }
                                if to_skip > 0 {
                                    let drop_n = to_skip.min(actions.len());
                                    actions.drain(..drop_n);
                                    to_skip -= drop_n;
                                    if actions.is_empty() {
                                        branches.push("ops_streamed");
                                        let summary = match plan {
                                            Some(p) => {
                                                format!("plan({p}) -> {drop_n} streamed ops")
                                            }
                                            None => format!("{drop_n} streamed ops"),
                                        };
                                        step_summaries.push(summary.clone());
                                        summaries.push(summary);
                                        continue;
                                    }
                                }
                                remaining_calls
                                    .push(tools::PlannerTool::RawActions { actions, plan });
                            } else {
                                remaining_calls.push(call);
                            }
                        }
                        if is_early_clause {
                            // Mid-speech rolling clause safety filter: only execute reversible
                            // navigation/focus tools (never clicks, typing, or destructive tools).
                            remaining_calls.retain(|c| {
                                matches!(
                                    c,
                                    tools::PlannerTool::OpenUrl { .. }
                                        | tools::PlannerTool::SwitchOrLaunch { .. }
                                        | tools::PlannerTool::SwitchDesktop { .. }
                                )
                            });
                            continue_req = None;
                        }
                        let sh_exec = plan_shell.clone();
                        let outcomes = tokio::task::spawn_blocking(move || {
                            remaining_calls
                                .iter()
                                .map(|call| shell::execute_tool(call, sh_exec.as_ref()))
                                .collect::<Vec<_>>()
                        })
                        .await
                        .unwrap_or_default();
                        if is_early_clause && !outcomes.is_empty() {
                            let early_summary = outcomes
                                .iter()
                                .map(|o| o.summary.clone())
                                .collect::<Vec<_>>()
                                .join(" | ");
                            *plan_early_mem.lock().unwrap() = Some(EarlyClauseRecord {
                                executed_ns: now_ns(),
                                clause: prompt_for_trace.clone(),
                                summary: early_summary.clone(),
                            });
                            dashboard::record(json!({
                                "ns": now_ns(),
                                "event": "EARLY_CLAUSE_EXEC",
                                "frame": i,
                                "epoch": epoch,
                                "clause": prompt_for_trace,
                                "summary": early_summary
                            }));
                        }
                        for outcome in outcomes {
                            if cancel.is_cancelled() {
                                break;
                            }
                            branches.push(outcome.branch);
                            if outcome.branch == "noop" {
                                saw_noop_tool = true;
                            }
                            step_summaries.push(outcome.summary.clone());
                            summaries.push(outcome.summary);
                            if let Some(msg) = outcome.say {
                                step_say_count += 1;
                                let trimmed = msg.trim();
                                let is_dup = say_messages
                                    .last()
                                    .is_some_and(|prev| prev.trim().eq_ignore_ascii_case(trimmed));
                                if !is_dup && !trimmed.is_empty() {
                                    // Show spoken status immediately on the live overlay HUD with a
                                    // brief mid-chain TTL so it clears before the next screenshot.
                                    dashboard::record(json!({
                                        "ns": now_ns(),
                                        "event": "OVERLAY_SAY",
                                        "epoch": epoch,
                                        "text": msg,
                                        "ttl_ms": 2800
                                    }));
                                    say_messages.push(msg);
                                }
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
                                let is_type_or_enter = matches!(
                                    &action,
                                    superfluid_protocol::dsl::Action::Type { .. }
                                        | superfluid_protocol::dsl::Action::Key { .. }
                                );
                                if is_click {
                                    had_interactive_click = true;
                                }
                                if is_type_or_enter {
                                    had_type_or_enter = true;
                                }
                                // Space consecutive clicks in a multi-click tool array so
                                // collapsing lists / menus finish animating before the next click.
                                if prev_was_click && is_click {
                                    let (w_env, w_text) = dispatch(
                                        superfluid_protocol::dsl::Action::Wait { duration_ms: 300 },
                                        IntentTag::Act,
                                        step_frame,
                                        step_capture_ns,
                                        &mut mem_for_actions,
                                        &mut step_ack_rxs,
                                    );
                                    if let Some(w_text) = w_text {
                                        if let Some(dc) = &dc_opt {
                                            let _ = dc.send_text(w_text).await;
                                        }
                                        emitted += 1;
                                        emitted_dsl.push(w_env.dsl);
                                    }
                                }
                                // When a blocking foreground modal is active and the model scrolls
                                // without first positioning the pointer inside the modal, hover its
                                // center so the wheel scrolls the modal rather than the dimmed page.
                                if matches!(action, superfluid_protocol::dsl::Action::Scroll { .. })
                                    && let Some([mx1, my1, mx2, my2]) = active_modal_rect
                                    && !step_dsl_log
                                        .iter()
                                        .any(|d| d.starts_with("M ") || d.starts_with("C "))
                                {
                                    let (m_env, m_text) = dispatch(
                                        superfluid_protocol::dsl::Action::Move {
                                            x: (mx1 + mx2) / 2,
                                            y: (my1 + my2) / 2,
                                        },
                                        IntentTag::Act,
                                        step_frame,
                                        step_capture_ns,
                                        &mut mem_for_actions,
                                        &mut step_ack_rxs,
                                    );
                                    if let Some(m_text) = m_text {
                                        if let Some(dc) = &dc_opt {
                                            let _ = dc.send_text(m_text).await;
                                        }
                                        emitted += 1;
                                        step_dsl_log.push(m_env.dsl.clone());
                                        emitted_dsl.push(m_env.dsl);
                                    }
                                }
                                prev_was_click = is_click;
                                if pre_action_fid.is_none() {
                                    pre_action_fid = Some(
                                        plan_latest
                                            .lock()
                                            .unwrap()
                                            .as_ref()
                                            .map_or(step_frame, |(fid, _, _)| *fid),
                                    );
                                }
                                let (env, text) = dispatch(
                                    action,
                                    IntentTag::Act,
                                    step_frame,
                                    step_capture_ns,
                                    &mut mem_for_actions,
                                    &mut step_ack_rxs,
                                );
                                if let Some(text) = text {
                                    let send_now = now_ns();
                                    if first_action_ns.is_none() {
                                        first_action_ns = Some(send_now);
                                    }
                                    if let Some(dc) = &dc_opt {
                                        let _ = dc.send_text(text).await;
                                    }
                                    emitted += 1;
                                    step_emitted += 1;
                                    step_dsl_log.push(env.dsl.clone());
                                    emitted_dsl.push(env.dsl.clone());
                                    dashboard::record(json!({
                                        "ns": send_now,
                                        "event": "SERVER_SEND",
                                        "frame": step_frame,
                                        "epoch": epoch,
                                        "route": active_backend_name,
                                        "dsl": env.dsl,
                                        "action": env.action,
                                        "decision_ns": send_now.saturating_sub(decision_start)
                                    }));
                                }
                            }
                        }
                    } else if streamed_json_ops == 0
                        && let Some(json_actions) = action_parse::try_parse_json_actions(&step_raw)
                    {
                        parse_errors = 0;
                        for action in json_actions {
                            if matches!(
                                action,
                                superfluid_protocol::dsl::Action::Click { .. }
                                    | superfluid_protocol::dsl::Action::DoubleClick { .. }
                                    | superfluid_protocol::dsl::Action::RightClick { .. }
                            ) {
                                had_interactive_click = true;
                            }
                            let (env, text) = dispatch(
                                action,
                                IntentTag::Act,
                                step_frame,
                                step_capture_ns,
                                &mut mem_for_actions,
                                &mut step_ack_rxs,
                            );
                            if let Some(text) = text {
                                let send_now = now_ns();
                                if first_action_ns.is_none() {
                                    first_action_ns = Some(send_now);
                                }
                                if let Some(dc) = &dc_opt {
                                    let _ = dc.send_text(text).await;
                                }
                                emitted += 1;
                                step_dsl_log.push(env.dsl.clone());
                                emitted_dsl.push(env.dsl.clone());
                                dashboard::record(json!({
                                    "ns": send_now,
                                    "event": "SERVER_SEND",
                                    "frame": step_frame,
                                    "epoch": epoch,
                                    "route": active_backend_name,
                                    "dsl": env.dsl,
                                    "action": env.action,
                                    "decision_ns": send_now.saturating_sub(decision_start)
                                }));
                            }
                        }
                    } else if streamed_json_ops == 0
                        && !step_raw.trim().is_empty()
                        && !step_raw.trim_start().starts_with('{')
                        && !step_raw.trim_start().starts_with('[')
                        && !step_raw.trim_start().starts_with("```")
                    {
                        // Plain-language conversational reply when the model omitted `{"tool":"say"}`.
                        let clean_say = step_raw.trim().chars().take(260).collect::<String>();
                        parse_errors = 0;
                        step_say_count += 1;
                        branches.push("say");
                        summaries.push(format!("overlay: {clean_say}"));
                        say_messages.push(clean_say);
                    }
                }

                // Explicit execution acknowledgement barrier: never conflate dispatch
                // with successful execution. Wait for `superfluid-client` ACKs when
                // we need to verify step outcomes or advance to a subsequent step.
                let mut ack_aborted_turn = false;
                let mut ack_tier2_blocked = false;
                let mut ack_track_aborted = false;
                let mut ack_failures: Vec<String> = Vec::new();
                let need_acks = !step_ack_rxs.is_empty()
                    && !cancel.is_cancelled()
                    && (continue_req.is_some()
                        || !step_observations.is_empty()
                        || (use_unified_tools && had_interactive_click));
                if need_acks {
                    let planned_wait_ms: u64 = step_ack_rxs
                        .iter()
                        .filter_map(|(dsl, _)| dsl.strip_prefix("W ")?.trim().parse::<u64>().ok())
                        .sum();
                    let ack_budget_ms = 3500u64.saturating_add(planned_wait_ms.min(10_000));
                    let deadline =
                        tokio::time::Instant::now() + Duration::from_millis(ack_budget_ms);
                    for (act_dsl, rx) in step_ack_rxs.drain(..) {
                        let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
                        if rem.is_zero() {
                            ack_failures.push(format!("{act_dsl} -> ack_timeout"));
                            continue;
                        }
                        let res = tokio::select! {
                            _ = cancel.cancelled() => {
                                ack_aborted_turn = true;
                                break;
                            }
                            r = timeout(rem, rx) => r,
                        };
                        match res {
                            Ok(Ok(ActionOutcome::Executed { .. })) => {}
                            Ok(Ok(ActionOutcome::Dropped { reason })) => {
                                if matches!(
                                    reason.as_str(),
                                    "user_takeover"
                                        | "user_takeover_paused"
                                        | "killswitch_stopped"
                                        | "stale_epoch"
                                        | "cancelled"
                                        | "cancelled_mid_action"
                                ) {
                                    ack_aborted_turn = true;
                                } else if reason == "tier2_requires_confirmation" {
                                    ack_tier2_blocked = true;
                                } else if reason == "track_abort" {
                                    ack_track_aborted = true;
                                }
                                ack_failures.push(format!("{act_dsl} -> dropped({reason})"));
                            }
                            Ok(Ok(ActionOutcome::Failed { detail })) => {
                                ack_failures.push(format!("{act_dsl} -> failed({detail})"));
                            }
                            Ok(Err(_)) => {
                                ack_failures.push(format!("{act_dsl} -> client_disconnected"));
                                ack_aborted_turn = true;
                            }
                            Err(_) => {
                                ack_failures.push(format!("{act_dsl} -> ack_timeout"));
                            }
                        }
                    }
                    if ack_aborted_turn {
                        break;
                    }
                    if !ack_failures.is_empty() {
                        let fail_note = if ack_failures.len() > 3 {
                            format!(
                                "EXECUTION NOT COMPLETED: {} (+{} more ops aborted/timed out)",
                                ack_failures[..2].join("; "),
                                ack_failures.len() - 2
                            )
                        } else {
                            format!("EXECUTION NOT COMPLETED: {}", ack_failures.join("; "))
                        };
                        step_summaries.push(fail_note.clone());
                        summaries.push(fail_note);
                        if ack_tier2_blocked {
                            let msg = "Blocked by safety firewall: action requires explicit Tier 2 confirmation."
                                .to_string();
                            say_messages.push(msg);
                            break;
                        }
                        if ack_track_aborted && continue_req.is_none() && step + 1 < max_steps {
                            continue_req = Some((
                                200,
                                Some(
                                    "Previous click aborted because the target moved or the screen changed; re-locate on the fresh frame."
                                        .into(),
                                ),
                            ));
                        }
                    }
                }

                // Deterministic continuation policy (unit-tested in `task_state.rs`).
                if !cancel.is_cancelled() && !ack_aborted_turn && !ack_tier2_blocked {
                    continue_req =
                        task_state::decide_continuation(&task_state::ContinuationInput {
                            step,
                            max_steps,
                            explicit_continue: continue_req,
                            saw_noop_tool,
                            step_say_count,
                            had_page_transition,
                            step_dsl_log: &step_dsl_log,
                            active_plan: active_plan.as_deref(),
                            pending_next_note: pending_next_note.as_deref(),
                            original_goal: &effective_goal,
                        });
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
                            step_history.push(task_state::compact_step_entry(
                                step + 1,
                                &current_page_label,
                                &step_dsl_log,
                                &step_summaries,
                            ));
                            let delta = prompts::canvas_next_chunk_message(
                                step + 1,
                                &step_summaries,
                                note.as_deref(),
                            );
                            let safe_assistant = task_state::compact_assistant_turn(
                                &step_dsl_log,
                                &step_summaries,
                                active_plan.as_deref(),
                                note.as_deref(),
                                &step_raw,
                            );
                            chain_turns.push(backend::ChainTurn::text(safe_assistant, delta));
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
                        step_history.push(task_state::compact_step_entry(
                            step + 1,
                            &current_page_label,
                            &step_dsl_log,
                            &step_summaries,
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

                        // Event-driven settle wait: `ActionAck` already confirmed client
                        // execution completed. For `open_url`/app/desktop transitions, wait
                        // until the screen both changes AND stabilizes (no new frame for
                        // ~560 ms) so cold-starting browsers and heavy pages finish initial
                        // paint before Step 2 observes them—eliminating premature blank-tab
                        // observations without hardcoded URL guards. Cancellable in <5 ms.
                        let is_pure_wait =
                            step_emitted == 0 && step_dsl_log.is_empty() && !had_page_transition;
                        let fast_elapsed_since_click = streamed_click_sent_ns
                            .map(|t| now_ns().saturating_sub(t) / 1_000_000)
                            .unwrap_or(0);
                        let min_settle_ms = if fast_loop && !had_page_transition && !is_pure_wait {
                            65u64.saturating_sub(fast_elapsed_since_click)
                        } else if had_page_transition {
                            2200
                        } else if is_pure_wait {
                            wait_ms.clamp(500, 3000)
                        } else if had_type_or_enter {
                            450
                        } else if had_scroll {
                            380
                        } else {
                            65
                        };
                        let max_wait_ms = if fast_loop && !had_page_transition && !is_pure_wait {
                            220u64
                                .saturating_sub(fast_elapsed_since_click)
                                .max(min_settle_ms)
                        } else if had_page_transition {
                            wait_ms.clamp(3600, 4800)
                        } else if is_pure_wait {
                            min_settle_ms
                        } else if had_type_or_enter {
                            wait_ms.clamp(650, 950)
                        } else if had_scroll {
                            wait_ms.clamp(500, 850)
                        } else {
                            wait_ms.clamp(220, 420)
                        };
                        // Anchor against the latest frame captured BEFORE the action executed
                        // (not `step_frame` from before the LLM call) so we never grab a stale
                        // pre-click frame when waiting for the post-click visual update.
                        let prev_frame_id = pre_action_fid.unwrap_or(step_frame);
                        tokio::select! {
                            _ = cancel.cancelled() => break,
                            _ = tokio::time::sleep(Duration::from_millis(min_settle_ms)) => {}
                        }
                        if cancel.is_cancelled() {
                            break;
                        }
                        let mut extra_waited = 0u64;
                        let budget = max_wait_ms.saturating_sub(min_settle_ms);
                        if had_page_transition {
                            let mut last_seen_fid = plan_latest
                                .lock()
                                .unwrap()
                                .as_ref()
                                .map_or(prev_frame_id, |(fid, _, _)| *fid);
                            let mut quiet_ms = 0u64;
                            while extra_waited < budget {
                                let cur_fid = plan_latest
                                    .lock()
                                    .unwrap()
                                    .as_ref()
                                    .map_or(prev_frame_id, |(fid, _, _)| *fid);
                                if cur_fid != last_seen_fid {
                                    last_seen_fid = cur_fid;
                                    quiet_ms = 0;
                                } else if last_seen_fid != prev_frame_id {
                                    quiet_ms += 80;
                                    if quiet_ms >= 640 {
                                        break;
                                    }
                                }
                                tokio::select! {
                                    _ = cancel.cancelled() => break,
                                    _ = tokio::time::sleep(Duration::from_millis(80)) => {}
                                }
                                extra_waited += 80;
                            }
                        } else {
                            let poll_ms = if fast_loop { 8 } else { 25 };
                            while extra_waited < budget {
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
                                    _ = tokio::time::sleep(Duration::from_millis(poll_ms)) => {}
                                }
                                extra_waited += poll_ms;
                            }
                        }
                        let waited = min_settle_ms + extra_waited;
                        if cancel.is_cancelled() {
                            break;
                        }
                        if fast_loop {
                            // Fast reactive visual loop: grab newest clean frame directly,
                            // skip heavy BGRX analysis, AT-SPI scans, and growing step_history
                            // so KV prefix cache stays warm (~85% hit) and stale click coords
                            // never bias subsequent targets.
                            if let Some((nfid, ncap, njpeg)) = plan_latest.lock().unwrap().clone()
                                && !njpeg.is_empty()
                            {
                                if nfid == prev_frame_id {
                                    stagnant_steps += 1;
                                } else {
                                    stagnant_steps = 0;
                                }
                                step_frame = nfid;
                                step_capture_ns = ncap;
                                dashboard::preview(njpeg.clone());
                                step_jpeg = njpeg;
                            }
                            running_prompt = compact_root_prompt.clone();
                            chain_turns.clear();
                            continue;
                        }

                        // Pull the newest live screen frame + fresh HUD overlay + OS snapshot.
                        let mut fresh_hud_line = String::new();
                        let mut fresh_modal_hint: Option<String> = None;
                        let mut fresh_modal_clipped = false;
                        let mut fresh_thumb_pct: Option<u8> = None;
                        let mut visual_effect: Option<String> = None;
                        let latest_snap = plan_latest.lock().unwrap().clone();
                        if let Some((nfid, ncap, njpeg)) = latest_snap
                            && !njpeg.is_empty()
                        {
                            let frame_unchanged = nfid == prev_frame_id;
                            step_frame = nfid;
                            step_capture_ns = ncap;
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
                            } else if coord_ruler_enabled || !had_page_transition {
                                let last_click_xy = if had_page_transition {
                                    None
                                } else {
                                    step_dsl_log.iter().rev().find_map(|op| {
                                        let rest = op
                                            .strip_prefix("C ")
                                            .or_else(|| op.strip_prefix("D "))
                                            .or_else(|| op.strip_prefix("R "))?;
                                        let mut it = rest.split_whitespace();
                                        let x: u16 = it.next()?.parse().ok()?;
                                        let y: u16 = it.next()?.parse().ok()?;
                                        Some((x, y))
                                    })
                                };
                                if coord_ruler_enabled || last_click_xy.is_some() {
                                    let nj_clone = njpeg.clone();
                                    tokio::task::spawn_blocking(move || {
                                        ui_snapshot::stamp_frame_markers_jpeg(
                                            &nj_clone,
                                            coord_ruler_enabled,
                                            last_click_xy,
                                        )
                                        .map(|j| (j, Vec::new()))
                                    })
                                    .await
                                    .ok()
                                    .flatten()
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                            let nj_for_snap = njpeg.clone();
                            let fresh_snap = tokio::task::spawn_blocking(move || {
                                let mut dec = turbojpeg::Decompressor::new().ok()?;
                                let hdr = dec.read_header(&nj_for_snap).ok()?;
                                let mut buf = vec![0u8; hdr.width * hdr.height * 4];
                                dec.decompress(
                                    &nj_for_snap,
                                    turbojpeg::Image {
                                        pixels: &mut buf,
                                        width: hdr.width,
                                        height: hdr.height,
                                        pitch: hdr.width * 4,
                                        format: turbojpeg::PixelFormat::BGRX,
                                    },
                                )
                                .ok()?;
                                Some((
                                    ui_snapshot::analyze_bgrx(&buf, hdr.width, hdr.height),
                                    ui_snapshot::detect_scrollbar_thumb_pct(
                                        &buf, hdr.width, hdr.height,
                                    ),
                                ))
                            })
                            .await
                            .ok()
                            .flatten();
                            if let Some((fsnap, thumb_pct)) = fresh_snap {
                                fresh_thumb_pct = thumb_pct;
                                *snap_elements.lock().unwrap() = fsnap.elements;
                                let fl = fsnap.luma_320x180;
                                if let Some(modal) = ui_snapshot::detect_modal_overlay(&fl) {
                                    active_modal_rect = Some(modal.rect);
                                    fresh_modal_clipped = modal.clipped_bottom;
                                    fresh_modal_hint = Some(ui_snapshot::format_modal_hint(&modal));
                                } else {
                                    active_modal_rect = None;
                                }
                                let dirty_opt = step_luma.as_ref().and_then(|before| {
                                    ui_snapshot::compute_content_dirty_region(before, &fl)
                                });
                                let anchor_dirty = anchor_luma.as_ref().and_then(|anc| {
                                    ui_snapshot::compute_content_dirty_region(anc, &fl)
                                });
                                // Pure scroll steps must visibly move viewport content (>=2.5%);
                                // clicks/typing use a finer 0.8% floor so small inputs register
                                // while 1%-2% cursor/chat-widget flicker never fakes scroll motion.
                                let step_threshold =
                                    if had_scroll && !had_interactive_click && !had_type_or_enter {
                                        0.025
                                    } else {
                                        0.008
                                    };
                                let step_stagnant = frame_unchanged
                                    || dirty_opt
                                        .as_ref()
                                        .is_none_or(|d| d.changed_frac < step_threshold);
                                let anchor_stagnant = frame_unchanged
                                    || anchor_dirty.as_ref().is_none_or(|d| d.changed_frac < 0.015);
                                let is_wait_only = step_dsl_log.iter().all(|d| d.starts_with("W "));
                                if !had_page_transition && !is_wait_only {
                                    // Require anchor drift on scroll/no-op steps so 2-step flicker
                                    // cannot reset stagnation, while allowing localized interactive
                                    // clicks/edits (>=0.8% change, e.g. checkboxes or canvas targets)
                                    // to register real progress.
                                    let is_scroll_only =
                                        had_scroll && !had_interactive_click && !had_type_or_enter;
                                    if step_stagnant || (is_scroll_only && anchor_stagnant) {
                                        stagnant_steps += 1;
                                    } else {
                                        stagnant_steps = 0;
                                        // Genuine major view change (e.g. modal dismissed or new page section)
                                        // grants a fresh supervisor budget for the next sub-task.
                                        if dirty_opt
                                            .as_ref()
                                            .is_some_and(|d| d.changed_frac >= 0.35)
                                        {
                                            supervisor_consults = 0;
                                        }
                                        anchor_luma = Some(fl.clone());
                                        active_supervisor_guidance = None;
                                    }
                                } else {
                                    stagnant_steps = 0;
                                    anchor_luma = Some(fl.clone());
                                    active_supervisor_guidance = None;
                                }
                                if step_stagnant {
                                    if !had_page_transition {
                                        visual_effect = Some(
                                            "NONE (screen unchanged — previous action had no visible effect; adjust target coords, scroll inside the active container/page, or zoom out)"
                                                .to_string(),
                                        );
                                    }
                                } else if let Some(d) = dirty_opt {
                                    visual_effect = Some(format!(
                                        "changed {:.0}% of screen{}",
                                        d.changed_frac * 100.0,
                                        if d.is_scene_cut {
                                            " (view transition)"
                                        } else {
                                            ""
                                        }
                                    ));
                                }
                                if let (Some(last_hist), Some(ve)) =
                                    (step_history.last_mut(), visual_effect.as_deref())
                                {
                                    let short_ve = if ve.starts_with("NONE") {
                                        "visual: NONE"
                                    } else {
                                        ve
                                    };
                                    last_hist.push_str(&format!(" -> {short_ve}"));
                                }
                                step_luma = Some(fl.clone());
                                prev_luma = Some(fl);
                            }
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
                        let need_fresh_os = had_page_transition
                            || had_type_or_enter
                            || stagnant_steps > 0
                            || (step + 1) % 5 == 0;
                        let fresh_os = if need_fresh_os {
                            let sh_next = plan_shell.clone();
                            tokio::task::spawn_blocking(move || sh_next.snapshot_for_llm())
                                .await
                                .unwrap_or_default()
                        } else {
                            String::new()
                        };
                        if !fresh_os.is_empty() {
                            current_page_label = task_state::extract_page_label(&fresh_os);
                        }
                        if let Some(fapp) = fresh_os
                            .lines()
                            .find_map(|l| l.strip_prefix("focused: "))
                            .and_then(|l| l.split(" | ").next())
                        {
                            step_focused_is_browser = looks_browser(fapp);
                        }

                        // Master Control Supervisor: when the fast Actor loops or stalls,
                        // consult a high-resolution thinking model with full state & history
                        // to return a structured JSON diagnosis + guidance (or stop/ask_user)
                        // rather than blindly aborting with a generic popup.
                        let should_consult_supervisor = (loop_repeat_count >= 2
                            || stagnant_steps >= 2)
                            && supervisor_consults < 2
                            && !cancel.is_cancelled();
                        if should_consult_supervisor {
                            supervisor_consults += 1;
                            let trigger = if loop_repeat_count >= 2 {
                                format!(
                                    "actor repeated same/ping-pong action {loop_repeat_count} times"
                                )
                            } else {
                                format!(
                                    "screen stayed visually stagnant for {stagnant_steps} consecutive steps"
                                )
                            };
                            let sup_prompt = prompts::supervisor_review_message(
                                &prompt_for_trace,
                                &fresh_os,
                                fresh_modal_hint.as_deref(),
                                &step_history,
                                &chain_memos,
                                &trigger,
                            );
                            let sup_req = PlanRequest {
                                epoch,
                                frame: step_frame,
                                resolution: step_res,
                                jpeg: step_jpeg.clone(),
                                hot_frames: Vec::new(),
                                user_prompt: sup_prompt,
                                episodic_summary: String::new(),
                                recalled_context: Vec::new(),
                                system_prompt: Some(Arc::from(prompts::SUPERVISOR_SYSTEM)),
                                chain_turns: Vec::new(),
                                escalate_model: true,
                                media_resolution_override: Some("MEDIA_RESOLUTION_HIGH"),
                                thinking_budget_override: Some(1024),
                            };
                            let (sup_tx, mut sup_rx) = mpsc::channel::<String>(16);
                            let sup_b = b_base.clone();
                            let sup_c = cancel.clone();
                            let sup_start = now_ns();
                            let sup_task =
                                tokio::spawn(
                                    async move { sup_b.stream(sup_req, sup_tx, sup_c).await },
                                );
                            let mut sup_raw = String::new();
                            while let Some(chunk) = sup_rx.recv().await {
                                if cancel.is_cancelled() {
                                    break;
                                }
                                if sup_raw.len() < 4096 {
                                    sup_raw.push_str(&chunk);
                                }
                            }
                            if let Ok(Ok(sup_u)) = sup_task.await {
                                total_usage.prompt_tokens += sup_u.prompt_tokens;
                                total_usage.completion_tokens += sup_u.completion_tokens;
                                total_usage.cached_tokens += sup_u.cached_tokens;
                                total_usage.estimated_cost_usd += sup_u.estimated_cost_usd;
                                has_usage = true;
                            }
                            let sup_ms = (now_ns().saturating_sub(sup_start)) as f64 / 1e6;
                            if let Some(verdict) = tools::parse_supervisor_verdict(&sup_raw) {
                                dashboard::record(json!({
                                    "ns": now_ns(),
                                    "event": "SUPERVISOR_VERDICT",
                                    "component": "server",
                                    "epoch": epoch,
                                    "step": step + 1,
                                    "consult": supervisor_consults,
                                    "latency_ms": (sup_ms * 10.0).round() / 10.0,
                                    "decision": format!("{:?}", verdict.decision),
                                    "diagnosis": verdict.diagnosis,
                                    "guidance": verdict.guidance,
                                    "avoid": verdict.avoid,
                                    "user_message": verdict.user_message
                                }));
                                match verdict.decision {
                                    tools::SupervisorDecision::Stop
                                    | tools::SupervisorDecision::AskUser => {
                                        let msg = verdict
                                            .user_message
                                            .filter(|m| !m.is_empty())
                                            .unwrap_or_else(|| {
                                                if verdict.diagnosis.is_empty() {
                                                    "Paused: unable to make further progress — please take over."
                                                        .into()
                                                } else {
                                                    verdict.diagnosis.clone()
                                                }
                                            });
                                        summaries.push(format!("supervisor stop: {msg}"));
                                        say_messages.push(msg);
                                        break;
                                    }
                                    tools::SupervisorDecision::Guide => {
                                        let avoid_line = if verdict.avoid.is_empty() {
                                            String::new()
                                        } else {
                                            format!("\nDo NOT repeat: {}", verdict.avoid.join("; "))
                                        };
                                        active_supervisor_guidance = Some(format!(
                                            "MASTER CONTROL SUPERVISOR GUIDANCE:\nDiagnosis: {}\nNew strategy to execute NOW: {}{}",
                                            verdict.diagnosis, verdict.guidance, avoid_line
                                        ));
                                        // Give the Actor a clean stall budget to apply the new strategy.
                                        stagnant_steps = 0;
                                        loop_repeat_count = 0;
                                    }
                                }
                            }
                        } else if loop_repeat_count >= 3 || stagnant_steps >= 4 {
                            let msg = "Stopped: unable to make progress after supervisor guidance — please take over."
                                .to_string();
                            summaries.push(msg.clone());
                            say_messages.push(msg);
                            break;
                        }
                        // Append-only KV-cache prefix: preserve `(assistant, user + fresh_image)`
                        // dialogue across re-observations while pruning older image payloads to
                        // keep at most `max_chain_images` live screenshots in context.
                        let last_click_note = if !had_page_transition {
                            step_dsl_log.iter().rev().find_map(|op| {
                                let rest = op
                                    .strip_prefix("C ")
                                    .or_else(|| op.strip_prefix("D "))
                                    .or_else(|| op.strip_prefix("R "))?;
                                let mut it = rest.split_whitespace();
                                let x: u16 = it.next()?.parse().ok()?;
                                let y: u16 = it.next()?.parse().ok()?;
                                Some(format!(" (red crosshair marks prior click at {x} {y})"))
                            })
                        } else {
                            None
                        };
                        let annotated_effect = match (visual_effect.as_ref(), last_click_note) {
                            (Some(v), Some(c)) => Some(format!("{v}{c}")),
                            (Some(v), None) => Some(v.clone()),
                            (None, Some(c)) => Some(c.trim().to_string()),
                            (None, None) => None,
                        };
                        dashboard::record(json!({
                            "ns": now_ns(),
                            "event": "CHAIN_STEP",
                            "component": "server",
                            "epoch": epoch,
                            "step": step + 2,
                            "mode": "reobserve_fresh",
                            "frame": step_frame,
                            "wait_ms": waited,
                            "stagnant_steps": stagnant_steps,
                            "modal_detected": fresh_modal_hint.is_some(),
                            "visual_effect": visual_effect,
                            "note": note,
                            "completed": step_summaries
                        }));
                        // Update tracked viewport scroll/zoom state (unit-tested in `task_state.rs`).
                        let visual_moved = visual_effect
                            .as_deref()
                            .is_some_and(|v| v.starts_with("changed "));
                        viewport.apply_step(had_page_transition, &step_dsl_log, visual_moved);
                        let viewport_line =
                            viewport.format_line(fresh_modal_clipped, fresh_thumb_pct);
                        let next_reobserve = prompts::reobserve_message(
                            step + 1,
                            &fresh_os,
                            &fresh_hud_line,
                            &viewport_line,
                            fresh_modal_hint.as_deref(),
                            active_supervisor_guidance.as_deref(),
                            &effective_goal,
                            active_plan.as_deref(),
                            &step_history,
                            &chain_memos,
                            note.as_deref(),
                            annotated_effect.as_deref(),
                            loop_repeat_count,
                            stagnant_steps,
                        );
                        let safe_assistant = task_state::compact_assistant_turn(
                            &step_dsl_log,
                            &step_summaries,
                            active_plan.as_deref(),
                            note.as_deref(),
                            &step_raw,
                        );
                        chain_turns.push(backend::ChainTurn::with_image(
                            safe_assistant,
                            next_reobserve.clone(),
                            step_jpeg.clone(),
                        ));
                        compact_chain_turns(
                            &mut root_jpeg,
                            &mut chain_turns,
                            max_chain_images,
                            max_chain_turns,
                        );
                        running_prompt = next_reobserve;
                        continue;
                    }
                    chain_turns.push(backend::ChainTurn::text(
                        step_raw.clone(),
                        prompts::cmd_output_message(step + 1, &step_observations),
                    ));
                    continue;
                }

                // Post-action visual verification & unexpected modal loopback:
                // only for pure button clicks (never search/type+Enter steps) and at
                // most once per turn. Wait 380 ms for the click to land and settle so
                // hover/cursor jitter doesn't false-trigger, then check if a localized
                // foreground dialog/popup (6%–35% non-scene-cut delta) appeared.
                let pre_modal_end_ns = now_ns();
                let cur_step_sig = if step_dsl_log.is_empty() {
                    step_summaries.join(" | ")
                } else {
                    step_dsl_log.join(", ")
                };
                let repeated_click = !cur_step_sig.is_empty() && step_sigs.contains(&cur_step_sig);
                if !cancel.is_cancelled()
                    && use_unified_tools
                    && had_interactive_click
                    && step_dsl_log.len() == 1
                    && !had_type_or_enter
                    && !had_page_transition
                    && !had_canvas_drag
                    && !repeated_click
                    && step_say_count == 0
                    && modal_checks < 1
                    && step + 1 < max_steps
                    && let Some(before_luma) = step_luma.clone()
                {
                    let prev_frame_id = step_frame;
                    let settle_ms = 380u64;
                    tokio::select! {
                        _ = cancel.cancelled() => {},
                        _ = tokio::time::sleep(Duration::from_millis(settle_ms)) => {}
                    }
                    let modal_snap = if !cancel.is_cancelled() {
                        plan_latest.lock().unwrap().clone()
                    } else {
                        None
                    };
                    if let Some((nfid, ncap, njpeg)) = modal_snap
                        && nfid != prev_frame_id
                        && !njpeg.is_empty()
                    {
                        let nj_clone = njpeg.clone();
                        let decoded_modal = tokio::task::spawn_blocking(move || {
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
                            let luma =
                                ui_snapshot::downscale_bgrx_to_luma(&buf, hdr.width, hdr.height);
                            Some(([hdr.width, hdr.height], luma))
                        })
                        .await
                        .ok()
                        .flatten();

                        if let Some((nres, after_luma)) = decoded_modal {
                            step_luma = Some(after_luma.clone());
                            if let Some(dirty) =
                                ui_snapshot::compute_dirty_region(&before_luma, &after_luma)
                                && !dirty.is_scene_cut
                                && (0.06..=0.35).contains(&dirty.changed_frac)
                            {
                                modal_checks += 1;
                                step_history.push(task_state::compact_step_entry(
                                    step + 1,
                                    &current_page_label,
                                    &step_dsl_log,
                                    &step_summaries,
                                ));
                                step_frame = nfid;
                                step_capture_ns = ncap;
                                step_res = nres;
                                let last_click_xy = step_dsl_log.iter().rev().find_map(|op| {
                                    let rest = op
                                        .strip_prefix("C ")
                                        .or_else(|| op.strip_prefix("D "))
                                        .or_else(|| op.strip_prefix("R "))?;
                                    let mut it = rest.split_whitespace();
                                    let x: u16 = it.next()?.parse().ok()?;
                                    let y: u16 = it.next()?.parse().ok()?;
                                    Some((x, y))
                                });
                                let next_jpeg = if coord_ruler_enabled || last_click_xy.is_some() {
                                    let nj_r = njpeg.clone();
                                    tokio::task::spawn_blocking(move || {
                                        ui_snapshot::stamp_frame_markers_jpeg(
                                            &nj_r,
                                            coord_ruler_enabled,
                                            last_click_xy,
                                        )
                                    })
                                    .await
                                    .ok()
                                    .flatten()
                                    .unwrap_or(njpeg)
                                } else {
                                    njpeg
                                };
                                dashboard::preview(next_jpeg.clone());
                                step_jpeg = next_jpeg;
                                step_hud_targets.clear();
                                step_luma = Some(after_luma.clone());
                                prev_luma = Some(after_luma);
                                let sh_next = plan_shell.clone();
                                let fresh_os =
                                    tokio::task::spawn_blocking(move || sh_next.snapshot_for_llm())
                                        .await
                                        .unwrap_or_default();
                                current_page_label = task_state::extract_page_label(&fresh_os);
                                dashboard::record(json!({
                                    "ns": now_ns(),
                                    "event": "CHAIN_STEP",
                                    "component": "server",
                                    "epoch": epoch,
                                    "step": step + 2,
                                    "mode": "post_click_modal_check",
                                    "frame": step_frame,
                                    "wait_ms": settle_ms,
                                    "dirty_rect": dirty.rect,
                                    "changed_frac": (dirty.changed_frac * 1000.0).round() / 1000.0
                                }));
                                let check_msg = prompts::post_click_check_message(
                                    step + 1,
                                    &fresh_os,
                                    &effective_goal,
                                    &step_history,
                                    &chain_memos,
                                    dirty.rect,
                                    dirty.changed_frac * 100.0,
                                    &cur_step_sig,
                                );
                                let safe_assistant = task_state::compact_assistant_turn(
                                    &step_dsl_log,
                                    &step_summaries,
                                    active_plan.as_deref(),
                                    None,
                                    &step_raw,
                                );
                                chain_turns.push(backend::ChainTurn::with_image(
                                    safe_assistant,
                                    check_msg.clone(),
                                    step_jpeg.clone(),
                                ));
                                compact_chain_turns(
                                    &mut root_jpeg,
                                    &mut chain_turns,
                                    max_chain_images,
                                    max_chain_turns,
                                );
                                running_prompt = check_msg;
                                continue;
                            }
                        }
                    }
                }
                turn_end_ns = Some(pre_modal_end_ns);
                break;
            }
            let usage = has_usage.then_some(total_usage);

            // Persist paused multi-step task context when a turn stops on a `SAY`
            // checkpoint/question so the user's follow-up (`"yes"`, `"continue"`, etc.)
            // resumes seamlessly instead of losing the plan, memos, and history.
            if use_unified_tools && !is_early_clause && !cancel.is_cancelled() {
                if !say_messages.is_empty()
                    && (active_plan.is_some()
                        || !step_history.is_empty()
                        || effective_goal.split_whitespace().count() >= 5)
                {
                    paused_task = Some(task_state::PausedTaskState {
                        original_goal: effective_goal.clone(),
                        active_plan: active_plan.clone(),
                        chain_memos: chain_memos.clone(),
                        step_history: step_history.clone(),
                        last_say: say_messages.last().cloned().unwrap_or_default(),
                        paused_at: std::time::Instant::now(),
                    });
                } else if emitted > 0 {
                    paused_task = None;
                }
            }

            // Detect whether this turn produced an observable visual or tool effect
            // so `screen_cache` and session episodic memory never parrot failed clicks.
            let has_tool_effect = branches.iter().any(|b| {
                matches!(
                    *b,
                    "launched_url"
                        | "launched_direct"
                        | "switched_window"
                        | "switched_desktop"
                        | "run_cmd"
                )
            });
            let visual_changed = if let (Some(a), Some(b)) = (&anchor_luma, &step_luma) {
                ui_snapshot::compute_dirty_region(a, b)
                    .is_some_and(|d| d.is_scene_cut || d.changed_frac >= 0.008)
            } else {
                false
            };
            let turn_had_effect = has_tool_effect || visual_changed;
            let turn_no_visual_change = !emitted_dsl.is_empty() && !turn_had_effect;

            // Record action notes on the cached screen entry with explicit effect flag.
            if let Some(sid) = active_screen_id
                && !emitted_dsl.is_empty()
                && !is_early_clause
                && !cancel.is_cancelled()
            {
                screen_cache.record_note(
                    sid,
                    prompt_for_trace.clone(),
                    emitted_dsl.clone(),
                    turn_had_effect,
                );
            }

            // Append a concise semantic summary of this completed turn to the
            // long-lived Session Episodic Timeline (so the agent recalls what
            // happened 20+ min ago without leaking raw DSL coordinates).
            if use_unified_tools
                && !is_early_clause
                && !cancel.is_cancelled()
                && !prompt_for_trace.trim().is_empty()
            {
                let outcome_text = if !summaries.is_empty() {
                    summaries.join("; ")
                } else if !say_messages.is_empty() {
                    format!("replied: {}", say_messages.join(" "))
                } else if !emitted_dsl.is_empty() {
                    let safe_ops: Vec<String> = emitted_dsl
                        .iter()
                        .take(3)
                        .map(|op| {
                            let p: Vec<&str> = op.split_whitespace().collect();
                            match p.as_slice() {
                                ["C", x, y] => format!("clicked ({x}, {y})"),
                                ["D", x, y] => format!("double-clicked ({x}, {y})"),
                                ["R", x, y] => format!("right-clicked ({x}, {y})"),
                                ["K", chord] => format!("pressed {chord}"),
                                ["S", dx, dy] => format!("scrolled ({dx}, {dy})"),
                                ["T", ..] => "typed text".into(),
                                _ => op.clone(),
                            }
                        })
                        .collect();
                    safe_ops.join(", ")
                } else {
                    String::new()
                };
                if !outcome_text.is_empty() {
                    let app_opt = (!focused_app_hint.is_empty() && focused_app_hint != "unknown")
                        .then(|| focused_app_hint.clone());
                    plan_memory.lock().unwrap().record_turn_outcome(
                        now_ns(),
                        app_opt,
                        prompt_for_trace.clone(),
                        outcome_text,
                        turn_no_visual_change,
                    );
                }
            }

            let decision_ns = turn_end_ns
                .unwrap_or_else(now_ns)
                .saturating_sub(decision_start);
            let first_action_ms = first_action_ns
                .map(|ns| (ns.saturating_sub(decision_start) as f64 / 1e6 * 10.0).round() / 10.0);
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
                if let Some(fms) = first_action_ms {
                    trace["first_action_ms"] = json!(fms);
                }
                if modal_checks > 0 {
                    trace["modal_checks"] = json!(modal_checks);
                }
                if let Some(last_say) = say_messages.last() {
                    dashboard::record(json!({
                        "ns": now_ns(),
                        "event": "OVERLAY_SAY",
                        "frame": i,
                        "epoch": epoch,
                        "text": last_say,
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
                if let Some(rec) = &plan_recorder {
                    rec.record_turn(
                        &prompt_for_trace,
                        decision_ns as f64 / 1e6,
                        usage.map_or(0.0, |u| u.estimated_cost_usd),
                    );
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
                if let Some(fms) = first_action_ms {
                    resp["first_action_ms"] = json!(fms);
                }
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
    if let Some(rec) = &recorder {
        rec.finish();
    }
    session.finish(result.is_ok())?;
    result
}

/// Prune older image payloads from an append-only multi-step chain so at most
/// `max_images` live screenshots stay in context while preserving text history
/// (hysteresis cap at `max_turns`). Keeps Turn 0 + recent turns byte-identical
/// while below `max_images` for maximum KV/prompt prefix cache hits.
fn compact_chain_turns(
    root_jpeg: &mut Bytes,
    chain_turns: &mut Vec<backend::ChainTurn>,
    max_images: usize,
    max_turns: usize,
) {
    if chain_turns.len() > max_turns {
        let drop_n = chain_turns.len() - max_turns;
        chain_turns.drain(..drop_n);
        if !root_jpeg.is_empty() {
            *root_jpeg = Bytes::new();
        }
    }
    // Strip duplicated verbose desktop/history blocks from older turns — the
    // newest turn already carries the complete fresh snapshot and step history.
    let older_end = chain_turns.len().saturating_sub(1);
    for turn in &mut chain_turns[..older_end] {
        if turn.user.len() > 140 {
            turn.user = "[Earlier step re-observed — see latest snapshot and step history below]"
                .to_string();
        }
    }
    let mut kept_images = 0usize;
    for turn in chain_turns.iter_mut().rev() {
        if turn.jpeg.is_some() {
            if kept_images < max_images {
                kept_images += 1;
            } else {
                turn.jpeg = None;
            }
        }
    }
    if !root_jpeg.is_empty() && kept_images >= max_images {
        *root_jpeg = Bytes::new();
    }
}

/// Decode a JPEG frame into a `(bgrx, width, height)` buffer on a blocking thread.
async fn decode_jpeg_bgrx(jpeg: Bytes) -> Result<(Vec<u8>, usize, usize)> {
    tokio::task::spawn_blocking(move || -> Result<(Vec<u8>, usize, usize)> {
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
        Ok((buf, header.width, header.height))
    })
    .await?
}

/// Dispatch one deterministic action over WebRTC and wait for its `ActionAck`.
async fn send_zero_llm_action(
    dc: &Arc<RTCDataChannel>,
    acks: &Arc<ActionAckTracker>,
    epoch: u64,
    frame: u64,
    capture_ns: u64,
    action: superfluid_protocol::dsl::Action,
) -> Result<ActionOutcome> {
    let dsl = action.to_dsl();
    let (action_id, rx) = acks.register();
    let env = ActionEnvelope {
        action_id,
        epoch,
        frame,
        capture_ns,
        server_sent_ns: now_ns(),
        intent: IntentTag::Act,
        committed: true,
        dsl,
        duration_ms: 0,
        action,
    };
    let text = serde_json::to_string(&ServerMessage::Action(env))?;
    dc.send_text(text).await?;
    match timeout(Duration::from_millis(900), rx).await {
        Ok(Ok(outcome)) => Ok(outcome),
        Ok(Err(_)) => bail!("action ack channel closed"),
        Err(_) => bail!("timed out waiting for ActionAck"),
    }
}

type LatestFrameSlot = Arc<Mutex<Option<(u64, u64, Bytes)>>>;

/// Poll `latest_frame` at 8 ms intervals for the first frame newer than `prev_fid`.
async fn wait_fresh_frame(
    latest_frame: &LatestFrameSlot,
    prev_fid: u64,
    max_wait_ms: u64,
) -> Option<(u64, u64, Bytes)> {
    let deadline = tokio::time::Instant::now() + Duration::from_millis(max_wait_ms);
    while tokio::time::Instant::now() < deadline {
        if let Some((fid, cap_ns, jpeg)) = latest_frame.lock().unwrap().clone()
            && fid != prev_fid
            && !jpeg.is_empty()
        {
            return Some((fid, cap_ns, jpeg));
        }
        sleep(Duration::from_millis(8)).await;
    }
    None
}

/// Zero-LLM deterministic clipped-dialog classifier and auto-revealer.
///
/// 1. Detects whether a foreground dialog is bottom-clipped (`y2 >= 930`).
/// 2. Moves the pointer to the dialog center and settles cursor paint.
/// 3. Captures `before`, fires a 1-notch scroll probe (`S 0 -1`), and immediately
///    catches the first fresh frame (`<= 190 ms`) before fast-fading 3-4 px overlay
///    scrollbars vanish (`220-300 ms`).
/// 4. Classifies `ScrollableInner`, `ScrollableOuter`, or `FixedUnscrollable` purely
///    from pre/post BGRX pixels and executes deterministic scrolling or `Ctrl+-` zoom-out
///    until the bottom button/edge is revealed.
async fn reveal_clipped_modal_zero_llm(
    latest_frame: LatestFrameSlot,
    dc_slot: Arc<Mutex<Option<Arc<RTCDataChannel>>>>,
    epoch_ctrl: Arc<EpochController>,
    acks: Arc<ActionAckTracker>,
) -> Result<Value> {
    let dc = dc_slot
        .lock()
        .unwrap()
        .clone()
        .ok_or_else(|| anyhow::anyhow!("no active client data channel"))?;
    let (_fid0, _cap0, jpeg0) = latest_frame
        .lock()
        .unwrap()
        .clone()
        .filter(|(_, _, j)| !j.is_empty())
        .ok_or_else(|| anyhow::anyhow!("no frame received yet"))?;

    let (bgrx0, w, h) = decode_jpeg_bgrx(jpeg0).await?;
    let initial_modal = tokio::task::spawn_blocking(move || {
        let snap = ui_snapshot::analyze_bgrx(&bgrx0, w, h);
        ui_snapshot::detect_modal_overlay(&snap.luma_320x180)
    })
    .await?;

    let modal = initial_modal.unwrap_or(ui_snapshot::ModalOverlay {
        // Fallback: probe the active content viewport even if no framed dialog border
        // was cleanly separated from a chaotic/borderless page.
        rect: [120, 180, 880, 980],
        clipped_bottom: true,
        dimmed_backdrop: false,
    });

    let (epoch, _cancel) = epoch_ctrl.begin_turn();
    let res = reveal_clipped_modal_in_epoch(&latest_frame, &dc, &acks, epoch, modal).await;
    epoch_ctrl.finish_turn(epoch);
    res
}

/// Core deterministic clipped-dialog probe and reveal operating inside an existing turn
/// `epoch` so it can be invoked either standalone (`POST /reveal_modal`) or automatically
/// inside the live multi-step planner loop without preempting the active turn.
async fn reveal_clipped_modal_in_epoch(
    latest_frame: &LatestFrameSlot,
    dc: &Arc<RTCDataChannel>,
    acks: &Arc<ActionAckTracker>,
    epoch: u64,
    modal: ui_snapshot::ModalOverlay,
) -> Result<Value> {
    let t0 = now_ns();
    let (fid0, cap0, _jpeg0) = latest_frame
        .lock()
        .unwrap()
        .clone()
        .filter(|(_, _, j)| !j.is_empty())
        .ok_or_else(|| anyhow::anyhow!("no frame received yet"))?;
    let cx = ((modal.rect[0] as u32 + modal.rect[2] as u32) / 2) as u16;
    let cy = ((modal.rect[1] as u32 + modal.rect[3] as u32) / 2) as u16;

    // Settle pointer inside the container BEFORE grabbing the probe baseline frame so
    // cursor movement never triggers a premature frame diff or masks the scrollbar.
    let _ = send_zero_llm_action(
        dc,
        acks,
        epoch,
        fid0,
        cap0,
        superfluid_protocol::dsl::Action::Move { x: cx, y: cy },
    )
    .await?;
    let _ = wait_fresh_frame(latest_frame, fid0, 90).await;
    sleep(Duration::from_millis(25)).await;

    let (fid_before, cap_before, jpeg_before) = latest_frame
        .lock()
        .unwrap()
        .clone()
        .filter(|(_, _, j)| !j.is_empty())
        .ok_or_else(|| anyhow::anyhow!("missing pre-probe frame"))?;
    let (before_bgrx, bw, bh) = decode_jpeg_bgrx(jpeg_before).await?;

    // 1-notch scroll probe + fast ephemeral-scrollbar capture (catches 120-260ms fade at peak opacity).
    let probe_t0 = now_ns();
    let _ = send_zero_llm_action(
        dc,
        acks,
        epoch,
        fid_before,
        cap_before,
        superfluid_protocol::dsl::Action::Scroll { dx: 0, dy: -1 },
    )
    .await?;

    let mut last_fid = fid_before;
    let mut last_cap = cap_before;
    let mut after_bgrx = before_bgrx.clone();
    let mut probe_frames_checked = 0usize;
    let mut outcome = ui_snapshot::ModalProbeOutcome {
        kind: ui_snapshot::ModalScrollKind::FixedUnscrollable,
        scrollbar: None,
        inner_dy_px: 0,
        outer_dy_px: 0,
        inner_changed_frac: 0.0,
        outer_changed_frac: 0.0,
        recommended_notches: 0,
    };

    // Inspect up to 2 fresh frames within 190 ms in case the first frame was a cursor blink.
    let probe_deadline = tokio::time::Instant::now() + Duration::from_millis(190);
    while probe_frames_checked < 2 && tokio::time::Instant::now() < probe_deadline {
        let rem = probe_deadline
            .saturating_duration_since(tokio::time::Instant::now())
            .as_millis() as u64;
        let Some((fid_a, cap_a, jpeg_a)) = wait_fresh_frame(latest_frame, last_fid, rem).await
        else {
            break;
        };
        last_fid = fid_a;
        last_cap = cap_a;
        probe_frames_checked += 1;
        let (cand_bgrx, cw, ch) = decode_jpeg_bgrx(jpeg_a).await?;
        if cw != bw || ch != bh {
            continue;
        }
        let b_clone = before_bgrx.clone();
        let a_clone = cand_bgrx.clone();
        let res = tokio::task::spawn_blocking(move || {
            ui_snapshot::classify_modal_probe(&b_clone, &a_clone, bw, bh, &modal)
        })
        .await?;
        after_bgrx = cand_bgrx;
        outcome = res;
        if outcome.scrollbar.is_some()
            || outcome.kind != ui_snapshot::ModalScrollKind::FixedUnscrollable
        {
            break;
        }
    }

    // If the center probe did not scroll (e.g. Windows InstallShield wizard with left
    // graphic sidebar + right-shifted recessed EULA scrollbox), try ONE fast offset probe
    // inside the lower-right interior before declaring FixedUnscrollable.
    if outcome.kind == ui_snapshot::ModalScrollKind::FixedUnscrollable {
        let mw_n = modal.rect[2].saturating_sub(modal.rect[0]);
        let mh_n = modal.rect[3].saturating_sub(modal.rect[1]);
        let alt_x = (cx + mw_n / 6).min(modal.rect[2].saturating_sub(24));
        let alt_y = (cy + mh_n / 8).min(modal.rect[3].saturating_sub(40));
        let _ = send_zero_llm_action(
            dc,
            acks,
            epoch,
            last_fid,
            last_cap,
            superfluid_protocol::dsl::Action::Move { x: alt_x, y: alt_y },
        )
        .await?;
        let _ = wait_fresh_frame(latest_frame, last_fid, 70).await;
        sleep(Duration::from_millis(20)).await;
        let b2_snap = latest_frame.lock().unwrap().clone();
        if let Some((fid_b2, cap_b2, jpeg_b2)) = b2_snap
            && !jpeg_b2.is_empty()
        {
            let (b2_bgrx, b2w, b2h) = decode_jpeg_bgrx(jpeg_b2).await?;
            let _ = send_zero_llm_action(
                dc,
                acks,
                epoch,
                fid_b2,
                cap_b2,
                superfluid_protocol::dsl::Action::Scroll { dx: 0, dy: -1 },
            )
            .await?;
            last_fid = fid_b2;
            last_cap = cap_b2;
            if let Some((fid_a2, cap_a2, jpeg_a2)) =
                wait_fresh_frame(latest_frame, last_fid, 150).await
            {
                last_fid = fid_a2;
                last_cap = cap_a2;
                probe_frames_checked += 1;
                let (a2_bgrx, a2w, a2h) = decode_jpeg_bgrx(jpeg_a2).await?;
                if a2w == b2w && a2h == b2h && b2w == bw && b2h == bh {
                    let b_cl = b2_bgrx.clone();
                    let a_cl = a2_bgrx.clone();
                    let res2 = tokio::task::spawn_blocking(move || {
                        ui_snapshot::classify_modal_probe(&b_cl, &a_cl, bw, bh, &modal)
                    })
                    .await?;
                    if res2.kind != ui_snapshot::ModalScrollKind::FixedUnscrollable {
                        after_bgrx = a2_bgrx;
                        outcome = res2;
                    }
                }
            }
        }
    }
    let probe_ms = now_ns().saturating_sub(probe_t0) as f64 / 1e6;

    // Never zoom out if the detected dialog isn't actually clipped at the bottom edge.
    if outcome.kind == ui_snapshot::ModalScrollKind::FixedUnscrollable && !modal.clipped_bottom {
        return Ok(json!({
            "ok": true,
            "status": "modal_not_clipped",
            "modal_rect": modal.rect,
            "clipped_bottom_before": false,
            "clipped_bottom_after": false,
            "kind": outcome.kind.as_str(),
            "probe_ms": (probe_ms * 10.0).round() / 10.0,
            "total_ms": (now_ns().saturating_sub(t0) as f64 / 1e6 * 10.0).round() / 10.0,
        }));
    }

    let mut total_notches: i32 = 1; // probe notch already sent
    let mut zoom_steps: u32 = 0;
    let mut cur_bgrx = after_bgrx;
    let mut clipped_after = modal.clipped_bottom;

    let mx1 = ((modal.rect[0] as usize) * bw) / 1000;
    let my1 = ((modal.rect[1] as usize) * bh) / 1000;
    let mx2 = ((modal.rect[2] as usize) * bw) / 1000;
    let my2 = ((modal.rect[3] as usize) * bh) / 1000;
    let mw = mx2.saturating_sub(mx1);
    let mh = my2.saturating_sub(my1);

    match outcome.kind {
        ui_snapshot::ModalScrollKind::ScrollableInner
        | ui_snapshot::ModalScrollKind::ScrollableOuter => {
            let is_outer = outcome.kind == ui_snapshot::ModalScrollKind::ScrollableOuter;
            let calibrated =
                outcome.scrollbar.is_some() && outcome.inner_dy_px.max(outcome.outer_dy_px) >= 16;
            let mut remaining = (outcome.recommended_notches as i32).max(2);
            let max_total_notches = 42i32;

            for chunk_idx in 0..8 {
                if total_notches >= max_total_notches {
                    break;
                }
                let max_burst = if calibrated && chunk_idx == 0 { 14 } else { 8 };
                let chunk = remaining
                    .clamp(2, max_burst)
                    .min(max_total_notches - total_notches);
                if chunk <= 0 {
                    break;
                }
                let _ = send_zero_llm_action(
                    dc,
                    acks,
                    epoch,
                    last_fid,
                    last_cap,
                    superfluid_protocol::dsl::Action::Scroll {
                        dx: 0,
                        dy: -(chunk as i16),
                    },
                )
                .await?;
                total_notches += chunk;
                remaining = (remaining - chunk).max(0);

                // Wait for scrolled frame to arrive and finish smooth-scroll deceleration.
                if let Some((nfid, ncap, njpeg)) =
                    wait_fresh_frame(latest_frame, last_fid, 150).await
                {
                    last_fid = nfid;
                    last_cap = ncap;
                    // Let smooth-scroll settle after the main burst so follow-up check
                    // does not mistake deceleration tail for extra remaining content.
                    sleep(Duration::from_millis(if chunk_idx == 0 { 90 } else { 55 })).await;
                    let latest_snap = latest_frame.lock().unwrap().clone();
                    let final_jpeg = if let Some((ffid, fcap, fjpeg)) = latest_snap
                        && ffid != last_fid
                        && !fjpeg.is_empty()
                    {
                        last_fid = ffid;
                        last_cap = fcap;
                        fjpeg
                    } else {
                        njpeg
                    };
                    let (next_bgrx, nw, nh) = decode_jpeg_bgrx(final_jpeg).await?;
                    if nw == bw && nh == bh {
                        let prev_b = cur_bgrx.clone();
                        let next_b = next_bgrx.clone();
                        let (dy, cf, after_modal) = tokio::task::spawn_blocking(move || {
                            let (dy, cf) = ui_snapshot::estimate_region_scroll_dy(
                                &prev_b,
                                &next_b,
                                bw,
                                bh,
                                mx1 + mw / 12,
                                my1 + (mh / 6).max(36),
                                mx2.saturating_sub(mw / 12),
                                my2.saturating_sub(8),
                            );
                            let snap = ui_snapshot::analyze_bgrx(&next_b, bw, bh);
                            let m_after = ui_snapshot::detect_modal_overlay(&snap.luma_320x180);
                            (dy, cf, m_after)
                        })
                        .await?;
                        cur_bgrx = next_bgrx;
                        if is_outer {
                            clipped_after = after_modal.is_some_and(|m| m.clipped_bottom);
                            if !clipped_after {
                                break;
                            }
                        }
                        if dy == 0 && cf < 0.008 {
                            break;
                        }
                        if remaining == 0 {
                            // If a calibrated jump already covered the estimated distance, run
                            // at most a compact 4-notch verify chunk until content stops moving.
                            remaining = if calibrated { 4 } else { 6 };
                        }
                    }
                } else {
                    break;
                }
            }
            if !is_outer {
                clipped_after = false;
            }
        }
        ui_snapshot::ModalScrollKind::FixedUnscrollable => {
            total_notches = 1;
            let mut focused_header = false;
            for _step in 0..4 {
                let _ = send_zero_llm_action(
                    dc,
                    acks,
                    epoch,
                    last_fid,
                    last_cap,
                    superfluid_protocol::dsl::Action::Key {
                        chord: "PrimaryMod+minus".into(),
                    },
                )
                .await?;
                zoom_steps += 1;

                // Wait for browser zoom reflow + compositor frame to settle before re-checking
                // `clipped_bottom` so we stop at the minimum zoom needed (no over-zooming).
                if let Some((nfid, ncap, njpeg)) =
                    wait_fresh_frame(latest_frame, last_fid, 220).await
                {
                    last_fid = nfid;
                    last_cap = ncap;
                    sleep(Duration::from_millis(85)).await;
                    let zoom_snap = latest_frame.lock().unwrap().clone();
                    let final_jpeg = if let Some((ffid, fcap, fjpeg)) = zoom_snap
                        && ffid != last_fid
                        && !fjpeg.is_empty()
                    {
                        last_fid = ffid;
                        last_cap = fcap;
                        fjpeg
                    } else {
                        njpeg
                    };
                    let (next_bgrx, nw, nh) = decode_jpeg_bgrx(final_jpeg).await?;
                    if nw == bw && nh == bh {
                        let next_b = next_bgrx.clone();
                        let after_modal = tokio::task::spawn_blocking(move || {
                            let snap = ui_snapshot::analyze_bgrx(&next_b, bw, bh);
                            ui_snapshot::detect_modal_overlay(&snap.luma_320x180)
                        })
                        .await?;
                        cur_bgrx = next_bgrx;
                        clipped_after = after_modal.is_some_and(|m| m.clipped_bottom);
                        if !clipped_after {
                            break;
                        }
                    }
                } else if !focused_header {
                    focused_header = true;
                    let hy = (modal.rect[1] + 28).min(modal.rect[3].saturating_sub(20));
                    let _ = send_zero_llm_action(
                        dc,
                        acks,
                        epoch,
                        last_fid,
                        last_cap,
                        superfluid_protocol::dsl::Action::Click { x: cx, y: hy },
                    )
                    .await?;
                    sleep(Duration::from_millis(60)).await;
                } else {
                    break;
                }
            }
        }
    }

    let _ = cur_bgrx;
    let total_ms = now_ns().saturating_sub(t0) as f64 / 1e6;
    let sb_json = outcome.scrollbar.map(|s| {
        json!({
            "location": s.location.as_str(),
            "x_px": s.x_px,
            "track_top": s.track_top,
            "track_len": s.track_len,
            "thumb_top": s.thumb_top,
            "thumb_len": s.thumb_len,
            "height_ratio": (s.height_ratio * 100.0).round() / 100.0,
            "remaining_viewports": (s.remaining_viewports * 100.0).round() / 100.0,
            "detected_via_diff": s.detected_via_diff,
        })
    });

    Ok(json!({
        "ok": true,
        "status": "revealed",
        "modal_rect": modal.rect,
        "clipped_bottom_before": modal.clipped_bottom,
        "clipped_bottom_after": clipped_after,
        "kind": outcome.kind.as_str(),
        "scrollbar": sb_json,
        "inner_dy_px": outcome.inner_dy_px,
        "outer_dy_px": outcome.outer_dy_px,
        "inner_changed_frac": (outcome.inner_changed_frac * 1000.0).round() / 1000.0,
        "outer_changed_frac": (outcome.outer_changed_frac * 1000.0).round() / 1000.0,
        "recommended_notches": outcome.recommended_notches,
        "total_notches": total_notches,
        "zoom_steps": zoom_steps,
        "probe_frames_checked": probe_frames_checked,
        "probe_ms": (probe_ms * 10.0).round() / 10.0,
        "total_ms": (total_ms * 10.0).round() / 10.0,
    }))
}
