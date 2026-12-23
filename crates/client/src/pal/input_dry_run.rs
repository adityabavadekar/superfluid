//! Safe default [`InputActuator`] that simulates action timing without
//! injecting any OS input events.

use super::InputActuator;
use anyhow::Result;
use std::time::Duration;
use superfluid_protocol::{dsl::Action, now_ns, transport::BoxFuture};
use tokio::time::sleep;

pub struct DryRunActuator;

impl InputActuator for DryRunActuator {
    fn name(&self) -> &'static str {
        "dry_run"
    }

    fn execute<'a>(
        &'a self,
        _action: &'a Action,
        duration_hint_ms: u64,
    ) -> BoxFuture<'a, Result<u64>> {
        Box::pin(async move {
            let begin = now_ns();
            if duration_hint_ms > 0 {
                sleep(Duration::from_millis(duration_hint_ms)).await;
            }
            Ok(now_ns() - begin)
        })
    }
}
