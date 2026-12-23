//! Preemptible planner coordinator built around a monotonic `IntentEpoch` and
//! per-turn `CancellationToken`.
//!
//! Explicit preempt signals cancel stale in-flight decisions immediately,
//! eliminating head-of-line wait behind superseded turns.

use std::sync::{
    Mutex,
    atomic::{AtomicU64, Ordering},
};
use tokio_util::sync::CancellationToken;

/// Tracks the current intent epoch and lets callers cancel superseded turns.
pub struct EpochController {
    epoch: AtomicU64,
    active: Mutex<Option<(u64, CancellationToken)>>,
}

impl Default for EpochController {
    fn default() -> Self {
        Self::new()
    }
}

impl EpochController {
    pub fn new() -> Self {
        Self {
            epoch: AtomicU64::new(0),
            active: Mutex::new(None),
        }
    }

    #[allow(dead_code)]
    pub fn current(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    /// Begin a fresh planning turn on a new token, cancelling any earlier one.
    pub fn begin_turn(&self) -> (u64, CancellationToken) {
        let token = CancellationToken::new();
        let next = self.epoch.fetch_add(1, Ordering::AcqRel) + 1;
        if let Some((_, prev)) = self.active.lock().unwrap().replace((next, token.clone())) {
            prev.cancel();
        }
        (next, token)
    }

    /// Activate an epoch already reserved by `preempt` without bumping it again.
    /// If a newer turn has already superseded `epoch`, returns an already-cancelled token.
    pub fn activate_turn(&self, epoch: u64) -> (u64, CancellationToken) {
        let token = CancellationToken::new();
        let mut slot = self.active.lock().unwrap();
        if epoch < self.epoch.load(Ordering::Acquire) {
            token.cancel();
            return (epoch, token);
        }
        if let Some((_, prev)) = slot.replace((epoch, token.clone())) {
            prev.cancel();
        }
        (epoch, token)
    }

    /// Advance at least to `epoch` and cancel the active in-flight turn.
    pub fn preempt(&self, min_epoch: u64) -> u64 {
        let next = self
            .epoch
            .fetch_max(min_epoch, Ordering::AcqRel)
            .max(min_epoch)
            + 1;
        self.epoch.store(next, Ordering::Release);
        if let Some((_, prev)) = self.active.lock().unwrap().take() {
            prev.cancel();
        }
        next
    }

    /// Clear the active slot only if `epoch` is still the current turn.
    pub fn finish_turn(&self, epoch: u64) {
        let mut slot = self.active.lock().unwrap();
        if slot.as_ref().is_some_and(|(cur, _)| *cur == epoch) {
            *slot = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{PlanRequest, StreamingBackend, mock::MockBackend};
    use tokio::sync::mpsc;

    #[tokio::test]
    async fn preempt_cancels_inflight_mock_decision() -> anyhow::Result<()> {
        let ctrl = EpochController::new();
        let backend = MockBackend { decision_ms: 5_000 };
        let (e1, t1) = ctrl.begin_turn();
        let (tx, mut rx) = mpsc::channel(4);
        let handle = tokio::spawn(async move {
            backend
                .stream(
                    PlanRequest {
                        epoch: e1,
                        frame: 1,
                        resolution: [640, 360],
                        jpeg: bytes::Bytes::new(),
                        hot_frames: Vec::new(),
                        user_prompt: String::new(),
                        episodic_summary: String::new(),
                        recalled_context: Vec::new(),
                        system_prompt: None,
                        chain_turns: Vec::new(),
                    },
                    tx,
                    t1,
                )
                .await
        });
        let e2 = ctrl.preempt(e1);
        assert!(e2 > e1);
        handle.await??;
        assert!(rx.recv().await.is_none(), "cancelled turn emitted output");
        Ok(())
    }
}
