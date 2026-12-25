//! Pluggable streaming inference backend abstraction.
//!
//! Implementations emit compact newline-delimited DSL tokens incrementally
//! (`ACT\nC 500 300\n`) and must abort promptly when `cancel` fires.

pub mod action_parse;
pub mod gemini;
pub mod openai_compat;
pub mod pool;

use anyhow::Result;
use bytes::Bytes;
use std::sync::Arc;
use superfluid_protocol::transport::BoxFuture;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// One append-only `(assistant, user)` continuation turn inside a multi-step task.
/// Older turns may drop their `jpeg` payload (keeping text intact) so KV prefix caches
/// stay warm while visual token count stays strictly bounded.
#[derive(Clone)]
pub struct ChainTurn {
    pub assistant: String,
    pub user: String,
    pub jpeg: Option<Bytes>,
}

impl ChainTurn {
    pub fn text(assistant: String, user: String) -> Self {
        Self {
            assistant,
            user,
            jpeg: None,
        }
    }

    pub fn with_image(assistant: String, user: String, jpeg: Bytes) -> Self {
        Self {
            assistant,
            user,
            jpeg: (!jpeg.is_empty()).then_some(jpeg),
        }
    }
}

/// Request context passed to a [`StreamingBackend`] for one planning turn.
#[allow(dead_code)]
#[derive(Clone)]
pub struct PlanRequest {
    pub epoch: u64,
    pub frame: u64,
    pub resolution: [usize; 2],
    pub jpeg: Bytes,
    /// Up to 3 latest frames from hot visual working memory.
    pub hot_frames: Vec<Bytes>,
    /// Active user command / intent text.
    pub user_prompt: String,
    /// Compact rolling episodic ledger text.
    pub episodic_summary: String,
    /// On-demand recalled snippets from cold archive memory (empty on normal turns).
    pub recalled_context: Vec<String>,
    /// Optional static system prompt override (includes OS-specific guidance, built once at startup).
    pub system_prompt: Option<Arc<str>>,
    /// Append-only multi-step continuation turns preserving KV/prompt cache prefix hits.
    pub chain_turns: Vec<ChainTurn>,
    /// When true (e.g. after 2 stagnant steps), prefer higher-capability models over
    /// the fastest default tier so stuck visual tasks recover cleanly.
    pub escalate_model: bool,
    /// Optional per-request Gemini media resolution override (e.g. `"MEDIA_RESOLUTION_HIGH"`
    /// for Master Control Supervisor diagnosis vs default `"MEDIA_RESOLUTION_MEDIUM"`).
    pub media_resolution_override: Option<&'static str>,
    /// Optional per-request Gemini `thinkingBudget` override (e.g. `1024` for Supervisor review).
    pub thinking_budget_override: Option<u32>,
}

/// Optional token/cost accounting returned by a live VLM backend.
#[derive(Debug, Clone, Copy, Default)]
pub struct UsageStats {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
    pub estimated_cost_usd: f64,
}

/// Token-streaming planner interface implemented by local VLM and commercial API backends.
pub trait StreamingBackend: Send + Sync {
    fn name(&self) -> &'static str;
    /// Whether this backend should stay at strict `0 FPS` when no intent is active.
    fn requires_active_intent(&self) -> bool {
        true
    }
    /// Stream compact DSL text chunks into `chunks` until completion or cancellation.
    fn stream<'a>(
        &'a self,
        req: PlanRequest,
        chunks: mpsc::Sender<String>,
        cancel: CancellationToken,
    ) -> BoxFuture<'a, Result<UsageStats>>;
}
