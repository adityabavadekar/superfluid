//! Zero-cost deterministic mock backend for baseline end-to-end validation
//! and preemption testing without spending API tokens.

use super::{PlanRequest, StreamingBackend, UsageStats};
use anyhow::Result;
use std::time::Duration;
use superfluid_protocol::{dsl::Action, transport::BoxFuture};
use tokio::{sync::mpsc, time::sleep};
use tokio_util::sync::CancellationToken;

pub struct MockBackend {
    pub decision_ms: u64,
}

impl StreamingBackend for MockBackend {
    fn name(&self) -> &'static str {
        "mock"
    }

    fn requires_active_intent(&self) -> bool {
        false
    }

    fn stream<'a>(
        &'a self,
        _req: PlanRequest,
        chunks: mpsc::Sender<String>,
        cancel: CancellationToken,
    ) -> BoxFuture<'a, Result<UsageStats>> {
        Box::pin(async move {
            tokio::select! {
                _ = cancel.cancelled() => return Ok(UsageStats::default()),
                _ = sleep(Duration::from_millis(self.decision_ms)) => {}
            }
            let action = if rand::random() {
                Action::Click {
                    x: rand::random_range(0..=1000),
                    y: rand::random_range(0..=1000),
                }
            } else {
                Action::Move {
                    x: rand::random_range(0..=1000),
                    y: rand::random_range(0..=1000),
                }
            };
            let _ = chunks.send("ACT\n".to_string()).await;
            let _ = chunks.send(format!("{}\n", action.to_dsl())).await;
            Ok(UsageStats::default())
        })
    }
}
