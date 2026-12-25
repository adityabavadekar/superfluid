//! Dashboard and HTTP signaling server.
//! Binds `0.0.0.0` so the UI can be viewed from a phone on the local network;
//! `/frame` requires a per-session nonce from same-origin `/config` (and
//! `Sec-Fetch-Site: same-origin` whenever the browser sends it).

use anyhow::Result;
use axum::{
    Json, Router,
    body::Bytes as BodyBytes,
    extract::{DefaultBodyLimit, Path, Query, State},
    http::{HeaderMap, StatusCode, header},
    response::Html,
    routing::{get, post},
};
use bytes::Bytes;
use serde_json::{Value, json};
use std::{
    collections::{HashMap, VecDeque},
    io::{BufWriter, Write},
    sync::{Arc, LazyLock, Mutex, OnceLock},
};
use superfluid_protocol::{
    VERSION, now_ns,
    signal::{AnswerResponse, OfferRequest},
    telemetry,
};

pub type SignalHandler = Arc<
    dyn Fn(
            OfferRequest,
        ) -> superfluid_protocol::transport::BoxFuture<'static, Result<AnswerResponse>>
        + Send
        + Sync,
>;

/// Options passed from HTTP `/intent` to the server intent dispatcher.
#[derive(Debug, Clone, Copy, Default)]
pub struct IntentOpts {
    pub live: bool,
    /// True when triggered speculatively on `EagerEndOfTurn` (buffer actions, zero OS side effects until commit).
    pub speculative: bool,
    /// Random mic turn identifier for opt-in, exact-transcript previews.
    pub speech_turn: Option<u64>,
    /// True when triggered mid-sentence on a stabilized prefix clause (reversible navigation only).
    pub early_clause: bool,
}

pub type IntentHandler = Arc<
    dyn Fn(String, IntentOpts) -> superfluid_protocol::transport::BoxFuture<'static, Result<Value>>
        + Send
        + Sync,
>;

pub type VoiceHandler = Arc<
    dyn Fn(
            Bytes,
            Option<String>,
            bool,
        ) -> superfluid_protocol::transport::BoxFuture<'static, Result<Value>>
        + Send
        + Sync,
>;

pub type PreemptHandler = Arc<
    dyn Fn(String, Option<u64>) -> superfluid_protocol::transport::BoxFuture<'static, Result<Value>>
        + Send
        + Sync,
>;

pub type PrefillHandler = Arc<
    dyn Fn() -> superfluid_protocol::transport::BoxFuture<'static, Result<Value>> + Send + Sync,
>;

pub type RevealModalHandler = Arc<
    dyn Fn() -> superfluid_protocol::transport::BoxFuture<'static, Result<Value>> + Send + Sync,
>;

#[derive(Default)]
struct Journal {
    next: u64,
    lines: VecDeque<Arc<str>>,
    sink: Option<BufWriter<Box<dyn Write + Send>>>,
}

static EVENTS: LazyLock<Mutex<Journal>> = LazyLock::new(Default::default);
static IMAGE: Mutex<Bytes> = Mutex::new(Bytes::new());
/// Unguessable per-run nonce returned by `/config`; never logged.
static PREVIEW_KEY: OnceLock<String> = OnceLock::new();

pub struct Handlers {
    pub signal: SignalHandler,
    pub intent: IntentHandler,
    pub voice: VoiceHandler,
    pub preempt: PreemptHandler,
    pub prefill: PrefillHandler,
    pub reveal_modal: RevealModalHandler,
}

#[derive(Clone)]
struct AppState {
    config: Value,
    signal: SignalHandler,
    intent: IntentHandler,
    voice: VoiceHandler,
    preempt: PreemptHandler,
    prefill: PrefillHandler,
    reveal_modal: RevealModalHandler,
}

pub fn preview(data: Bytes) {
    *IMAGE.lock().unwrap() = data;
}

pub fn record(event: Value) {
    let line: Arc<str> = event.to_string().into();
    let mut j = EVENTS.lock().unwrap();
    if let Some(file) = &mut j.sink {
        let _ = writeln!(file, "{line}");
        if matches!(event["event"].as_str(), Some("STOP" | "ERROR")) {
            let _ = file.flush();
        }
    }
    j.next += 1;
    if j.lines.len() == 24000 {
        j.lines.pop_front();
    }
    j.lines.push_back(line);
    drop(j);
    telemetry::record(event);
}

async fn events(Path(after): Path<u64>) -> ([(header::HeaderName, &'static str); 2], String) {
    let (next, lines, missed) = {
        let j = EVENTS.lock().unwrap();
        let first = j.next - j.lines.len() as u64;
        let skip = after.saturating_sub(first) as usize;
        (
            j.next,
            j.lines.iter().skip(skip).cloned().collect::<Vec<_>>(),
            first.saturating_sub(after),
        )
    };
    let body = format!(
        r#"{{"next":{next},"now":{},"missed":{missed},"events":[{}]}}"#,
        now_ns(),
        lines.join(",")
    );
    (
        [
            (header::CONTENT_TYPE, "application/json"),
            (header::CACHE_CONTROL, "no-store"),
        ],
        body,
    )
}

async fn frame(
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
) -> Result<([(header::HeaderName, &'static str); 2], Bytes), StatusCode> {
    if let Some(site) = headers.get("sec-fetch-site").and_then(|v| v.to_str().ok())
        && site != "same-origin"
        && site != "none"
    {
        return Err(StatusCode::FORBIDDEN);
    }
    let expected = PREVIEW_KEY.get().map(String::as_str);
    if query.get("k").map(String::as_str) != expected || expected.is_none() {
        return Err(StatusCode::FORBIDDEN);
    }
    let bytes = IMAGE.lock().unwrap().clone();
    if bytes.is_empty() {
        return Err(StatusCode::NO_CONTENT);
    }
    Ok((
        [
            (header::CONTENT_TYPE, "image/jpeg"),
            (header::CACHE_CONTROL, "no-store"),
        ],
        bytes,
    ))
}

async fn config(State(state): State<AppState>) -> Json<Value> {
    Json(state.config)
}

async fn signal_offer(
    State(state): State<AppState>,
    Json(offer): Json<OfferRequest>,
) -> Result<Json<AnswerResponse>, (StatusCode, String)> {
    (state.signal)(offer)
        .await
        .map(Json)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
}

async fn submit_intent(
    State(state): State<AppState>,
    Json(body): Json<Value>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let text = body["prompt"]
        .as_str()
        .ok_or_else(|| (StatusCode::BAD_REQUEST, "missing 'prompt' string".into()))?
        .to_string();
    let live = body["live"].as_bool().unwrap_or(false);
    let speculative = body["speculative"].as_bool().unwrap_or(false);
    let early_clause = body["early_clause"].as_bool().unwrap_or(false);
    if !speculative
        && !early_clause
        && let Some(provider) = body["stt_provider"].as_str().filter(|s| !s.is_empty())
    {
        let model = body["stt_model"].as_str().unwrap_or("");
        let stt_ms = body["stt_ms"].as_f64().unwrap_or(0.0).max(0.0);
        let stt_ns = (stt_ms * 1e6) as u64;
        record(json!({
            "ns": now_ns(),
            "event": "STT_RESULT",
            "provider": provider,
            "model": model,
            "transcript": text,
            "stt_ms": (stt_ms * 10.0).round() / 10.0,
            "stt_ns": stt_ns,
            "live": live
        }));
    }
    (state.intent)(
        text,
        IntentOpts {
            live,
            speculative,
            speech_turn: body["speech_turn"].as_u64(),
            early_clause,
        },
    )
    .await
    .map(Json)
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
}

async fn submit_voice(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
    body: BodyBytes,
) -> Result<Json<Value>, (StatusCode, String)> {
    if body.is_empty() {
        return Err((StatusCode::BAD_REQUEST, "empty audio body".into()));
    }
    let ct = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let live = query
        .get("live")
        .is_some_and(|v| matches!(v.as_str(), "1" | "true" | "yes"))
        || headers
            .get("x-superfluid-live")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| matches!(v, "1" | "true" | "yes"));
    (state.voice)(body, ct, live)
        .await
        .map(Json)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
}

async fn submit_overlay(Json(body): Json<Value>) -> Result<Json<Value>, (StatusCode, String)> {
    if let Some(status) = body["status"].as_str() {
        let thinking = body["thinking"].as_bool().unwrap_or(false);
        record(json!({
            "ns": now_ns(),
            "event": "OVERLAY_STATUS",
            "status": status.trim(),
            "thinking": thinking
        }));
        return Ok(json!({"ok": true, "status": status.trim(), "thinking": thinking}).into());
    }
    let text = body["text"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            (
                StatusCode::BAD_REQUEST,
                "missing 'text' or 'status' string".into(),
            )
        })?
        .to_string();
    let ttl_ms = body["ttl_ms"].as_u64().unwrap_or(8000).clamp(1000, 30_000);
    record(json!({
        "ns": now_ns(),
        "event": "OVERLAY_SAY",
        "text": text,
        "ttl_ms": ttl_ms
    }));
    Ok(json!({"ok": true, "text": text, "ttl_ms": ttl_ms}).into())
}

async fn submit_preempt(
    State(state): State<AppState>,
    body: Option<Json<Value>>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let speech_turn = body.as_ref().and_then(|Json(v)| v["speech_turn"].as_u64());
    let reason = body
        .and_then(|Json(v)| v["reason"].as_str().map(str::to_string))
        .unwrap_or_else(|| "voice_barge_in".into());
    (state.preempt)(reason, speech_turn)
        .await
        .map(Json)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
}

/// Capture and pre-warm the local screen baseline (TurboJPEG decode, UI snapshot,
/// and OS window list) the instant speech begins (`StartOfTurn`), at `$0` API cost.
async fn submit_prefill(
    State(state): State<AppState>,
) -> Result<Json<Value>, (StatusCode, String)> {
    (state.prefill)()
        .await
        .map(Json)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
}

/// Deterministic zero-LLM clipped modal probe & auto-reveal (catches ephemeral
/// 3-4px fading overlay scrollbars and reveals hidden bottom dialog buttons).
async fn submit_reveal_modal(
    State(state): State<AppState>,
) -> Result<Json<Value>, (StatusCode, String)> {
    (state.reveal_modal)()
        .await
        .map(Json)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
}

/// Accept structured lifecycle/health/error telemetry from companion services
/// (`superfluid-mic`, `superfluid-hud`, launchers) and write them into the active
/// session's `logs/superfluid.jsonl`. Never log secrets or raw media bytes.
async fn submit_telemetry(
    Json(mut body): Json<Value>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let Some(obj) = body.as_object_mut() else {
        return Err((
            StatusCode::BAD_REQUEST,
            "telemetry body must be JSON object".into(),
        ));
    };
    let event = obj
        .get("event")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| (StatusCode::BAD_REQUEST, "missing 'event' string".into()))?
        .to_string();
    obj.entry("ns").or_insert_with(|| json!(now_ns()));
    obj.entry("component").or_insert_with(|| json!("service"));
    record(body);
    Ok(json!({"ok": true, "event": event}).into())
}

pub async fn start(
    port: u16,
    decision_ms: u64,
    backend_name: &str,
    stt_enabled: bool,
    jsonl: bool,
    handlers: Handlers,
) -> Result<std::net::SocketAddr> {
    let listener = tokio::net::TcpListener::bind(("0.0.0.0", port)).await?;
    let addr = listener.local_addr()?;
    let key = PREVIEW_KEY
        .get_or_init(|| format!("{:016x}", rand::random::<u64>()))
        .clone();
    let state = AppState {
        config: json!({
            "version": VERSION,
            "screen": true,
            "decision": decision_ms,
            "backend": backend_name,
            "stt": stt_enabled,
            "session": rand::random::<u32>(),
            "dedup": true,
            "preview_key": key
        }),
        signal: handlers.signal,
        intent: handlers.intent,
        voice: handlers.voice,
        preempt: handlers.preempt,
        prefill: handlers.prefill,
        reveal_modal: handlers.reveal_modal,
    };
    let app = Router::new()
        .route(
            "/",
            get(|| async { Html(include_str!("../../../web/index.html")) }),
        )
        .route(
            "/app.js",
            get(|| async {
                (
                    [(header::CONTENT_TYPE, "text/javascript")],
                    include_str!("../../../web/app.js"),
                )
            }),
        )
        .route(
            "/style.css",
            get(|| async {
                (
                    [(header::CONTENT_TYPE, "text/css")],
                    include_str!("../../../web/style.css"),
                )
            }),
        )
        .route("/config", get(config))
        .route("/events/{after}", get(events))
        .route("/frame", get(frame))
        .route("/signal/offer", post(signal_offer))
        .route("/intent", post(submit_intent))
        .route("/preempt", post(submit_preempt))
        .route("/prefill", post(submit_prefill))
        .route("/reveal_modal", post(submit_reveal_modal))
        .route("/overlay", post(submit_overlay))
        .route("/telemetry", post(submit_telemetry))
        .route(
            "/voice",
            post(submit_voice).layer(DefaultBodyLimit::max(4 * 1024 * 1024)),
        )
        .with_state(state);
    if jsonl {
        EVENTS.lock().unwrap().sink = Some(BufWriter::new(Box::new(std::io::stdout())));
    }
    eprintln!("Dashboard   http://{addr}/    •    Ctrl+C to stop");
    tokio::spawn(async move {
        if let Err(e) = axum::serve(listener, app).await {
            log::error!("Dashboard failed: {e}");
            eprintln!("Dashboard failed: {e}");
        }
    });
    Ok(addr)
}
