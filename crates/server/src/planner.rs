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

    /// Begin a fresh planning turn on a strictly newer epoch, cancelling any earlier one.
    pub fn begin_turn(&self) -> (u64, CancellationToken) {
        let token = CancellationToken::new();
        let mut slot = self.active.lock().unwrap();
        let next = self
            .epoch
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                Some(cur.saturating_add(1))
            })
            .unwrap()
            + 1;
        if let Some((_, prev)) = slot.replace((next, token.clone())) {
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

    /// Atomically advance strictly past `max(current, min_epoch)` and cancel any
    /// active in-flight turn. Linearizable under concurrent preemptions: epochs
    /// can never collide or regress.
    pub fn preempt(&self, min_epoch: u64) -> u64 {
        let mut slot = self.active.lock().unwrap();
        let prev_epoch = self
            .epoch
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                Some(cur.max(min_epoch).saturating_add(1))
            })
            .unwrap();
        let next = prev_epoch.max(min_epoch).saturating_add(1);
        if let Some((_, prev)) = slot.take() {
            prev.cancel();
        }
        next
    }

    /// A speculative partial may use an idle planner, never interrupt an active
    /// decision on the strength of a classifier label alone.
    pub fn reserve_idle_preview(&self) -> Option<u64> {
        let slot = self.active.lock().unwrap();
        if slot.is_some() {
            return None;
        }
        let next = self.current().checked_add(1)?;
        self.epoch.store(next, Ordering::Release);
        Some(next)
    }

    /// Discard an uncommitted preview, including a queued turn. Since no input
    /// has been released, the client needs no Cancel. Never cancel a newer epoch.
    pub fn discard_preview(&self, epoch: u64) -> bool {
        let mut slot = self.active.lock().unwrap();
        if self.current() != epoch {
            return false;
        }
        self.epoch.store(epoch.saturating_add(1), Ordering::Release);
        if let Some((_, token)) = slot.take() {
            token.cancel();
        }
        true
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

    #[test]
    fn preview_is_scoped_and_cannot_interrupt_a_newer_task() {
        let ctrl = EpochController::new();
        let first = ctrl.reserve_idle_preview().unwrap();
        assert!(ctrl.discard_preview(first));
        assert!(ctrl.activate_turn(first).1.is_cancelled());
        let second = ctrl.reserve_idle_preview().unwrap();
        let (_, token) = ctrl.activate_turn(second);
        assert!(ctrl.reserve_idle_preview().is_none());
        assert!(!ctrl.discard_preview(first));
        assert!(!token.is_cancelled());
        assert!(ctrl.discard_preview(second));
        assert!(token.is_cancelled());
    }

    #[tokio::test]
    async fn preempt_wakes_inflight_turn() {
        let ctrl = EpochController::new();
        let (epoch, token) = ctrl.begin_turn();
        let waiter = tokio::spawn(token.cancelled_owned());
        assert!(ctrl.preempt(epoch) > epoch);
        tokio::time::timeout(std::time::Duration::from_secs(1), waiter)
            .await
            .expect("preemption must wake the pending turn")
            .unwrap();
    }

    #[test]
    fn concurrent_preempts_are_strictly_unique_and_monotonic() {
        use std::{collections::HashSet, sync::Arc, thread};
        let ctrl = Arc::new(EpochController::new());
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let c = ctrl.clone();
                thread::spawn(move || {
                    let mut out = Vec::with_capacity(200);
                    for _ in 0..200 {
                        let cur = c.current();
                        let next = c.preempt(cur);
                        assert!(next > cur);
                        out.push(next);
                    }
                    out
                })
            })
            .collect();
        let mut all = HashSet::new();
        for h in handles {
            for ep in h.join().unwrap() {
                assert!(all.insert(ep), "duplicate epoch emitted: {ep}");
            }
        }
        assert_eq!(all.len(), 8 * 200);
        assert_eq!(ctrl.current(), (8 * 200) as u64);
    }
}
