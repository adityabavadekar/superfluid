//! Signaling payloads and WebRTC control messages shared by client and server.

use crate::dsl::{Action, IntentTag};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// HTTP `POST /signal/offer` body sent by the client during connection setup.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OfferRequest {
    pub sdp: String,
    pub candidates: Vec<String>,
    /// Client wall-clock time (`unix_ms`) used only for rough cross-process log alignment.
    pub client_unix_ms: u64,
}

/// HTTP response returned by the server's signaling handler.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnswerResponse {
    pub sdp: String,
    pub candidates: Vec<String>,
    pub session_id: String,
    pub decision_ms: u64,
    pub server_elapsed_ns: u64,
}

/// Metadata accompanying an action streamed from server to client.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionEnvelope {
    /// Monotonic intent epoch that produced this action.
    pub epoch: u64,
    /// Historical frame ID the planner looked at when emitting this action.
    pub frame: u64,
    /// Client's original capture timestamp (`now_ns` on client epoch).
    pub capture_ns: u64,
    /// Server send timestamp (`now_ns` on server epoch).
    pub server_sent_ns: u64,
    /// Intent classification tag preceding the action.
    pub intent: IntentTag,
    /// True once `EndOfTurn` is confirmed; false on speculative `EagerEndOfTurn`.
    #[serde(default = "default_committed")]
    pub committed: bool,
    /// Compact single-line DSL form of the action.
    pub dsl: String,
    /// Simulated or planned duration hint in milliseconds (0 for immediate).
    pub duration_ms: u64,
    /// Parsed action ready for validation/tracking/actuation.
    pub action: Action,
}

fn default_committed() -> bool {
    true
}

/// Control messages sent from server to client over the data channel (JSON text).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ServerMessage {
    Action(ActionEnvelope),
    Cancel { epoch: u64, reason: String },
}

/// Control messages sent from client to server over the data channel (JSON text).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientMessage {
    /// Forward a metadata event (no pixels/tokens) for the server's dashboard & JSONL log.
    Event { payload: Value },
    /// Bump the server's intent epoch and cancel stale in-flight work.
    Preempt { epoch: u64, reason: String },
    /// Forward a voice/intent trigger (with optional deictic frame ID and commit flag).
    Intent {
        epoch: u64,
        frame: Option<u64>,
        intent: IntentTag,
        committed: bool,
        prompt: String,
    },
    /// One-shot monotonic clock offset (`server_ns - client_ns`) estimated during signaling.
    ClockSync { server_minus_client_ns: i64 },
}
