//! Pluggable streaming inference backend abstraction.
//!
//! Implementations emit compact newline-delimited DSL tokens incrementally
//! (`ACT\nC 500 300\n`) and must abort promptly when `cancel` fires.

pub mod action_parse;
pub mod gemini;
pub mod mock;
pub mod openai_compat;
pub mod pool;
pub mod prompt;

use anyhow::Result;
use bytes::Bytes;
use superfluid_protocol::transport::BoxFuture;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Request context passed to a [`StreamingBackend`] for one planning turn.
#[allow(dead_code)]
pub struct PlanRequest {
    pub epoch: u64,
    pub frame: u64,
    pub resolution: [usize; 2],
    pub jpeg: Bytes,
    /// Up to 3 latest frames from hot visual working memory.
    pub hot_frames: Vec<Bytes>,
    /// Active user command / intent text (empty during mock background ticks).
    pub user_prompt: String,
    /// Compact rolling episodic ledger text.
    pub episodic_summary: String,
    /// On-demand recalled snippets from cold archive memory (empty on normal turns).
    pub recalled_context: Vec<String>,
    /// Optional system prompt override (used by the branching LLM planner).
    pub system_prompt: Option<&'static str>,
    /// Multi-step continuation turns `(assistant_raw, user_delta)` appended after
    /// the locked initial `[image + user_prompt]` turn to maximize KV/prompt cache hits.
    pub chain_turns: Vec<(String, String)>,
}

/// Optional token/cost accounting returned by a live VLM backend.
#[derive(Debug, Clone, Copy, Default)]
pub struct UsageStats {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
    pub estimated_cost_usd: f64,
}

/// Token-streaming planner interface implemented by mock, local VLM and
/// commercial API backends.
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
