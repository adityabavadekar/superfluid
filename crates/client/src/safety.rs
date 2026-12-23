//! Deterministic three-tier policy firewall and 500 ms idempotency
//! deduplication cache.
//!
//! Runs locally on the client immediately before OS input injection so
//! indirect visual prompt injection or speculative double-emissions can never
//! execute destructive commands or double-click toggles.

use std::{
    collections::VecDeque,
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
    time::Duration,
};
use superfluid_protocol::dsl::{Action, IntentTag};

/// Double-Escape killswitch window (inspired by `localdive` & `munim-computer-use`).
const DOUBLE_ESC_WINDOW_NS: u64 = Duration::from_millis(700).as_nanos() as u64;

/// Lock-free emergency stop and human-takeover pause gate checked before every
/// actuation step.
#[derive(Default)]
pub struct KillSwitch {
    stopped: AtomicBool,
    paused: AtomicBool,
    last_escape_ns: AtomicU64,
}

#[allow(dead_code)]
impl KillSwitch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }

    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Acquire)
    }

    pub fn stop(&self) {
        self.stopped.store(true, Ordering::Release);
    }

    pub fn pause(&self) {
        if !self.is_stopped() {
            self.paused.store(true, Ordering::Release);
        }
    }

    pub fn resume(&self) {
        self.paused.store(false, Ordering::Release);
    }

    /// Record an Escape press. Two presses within 700 ms trip the hard stop.
    pub fn record_escape(&self, now_ns: u64) -> bool {
        let prev = self.last_escape_ns.swap(now_ns, Ordering::AcqRel);
        if prev != 0 && now_ns.saturating_sub(prev) <= DOUBLE_ESC_WINDOW_NS {
            self.stop();
            true
        } else {
            false
        }
    }
}

/// Sliding window inside which duplicate actions in the same epoch are dropped.
const IDEMPOTENCY_WINDOW_NS: u64 = Duration::from_millis(500).as_nanos() as u64;
/// Coordinate quantization bucket (normalized `0..=1000` units).
const COORD_BUCKET: u16 = 16;

/// Risk classification assigned deterministically to each action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafetyTier {
    /// Read-only / low-risk (move, scroll, wait, noop). Allowed even on speculation.
    Tier0,
    /// Standard desktop interaction (click, type, normal key). Requires committed epoch.
    Tier1,
    /// High-impact / privileged (destructive chords or commands). Requires confirmation.
    Tier2,
}

/// Decision returned by [`PolicyFirewall::evaluate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FirewallDecision {
    Allow {
        tier: SafetyTier,
    },
    Duplicate {
        tier: SafetyTier,
    },
    Blocked {
        tier: SafetyTier,
        reason: &'static str,
    },
}

/// Pluggable local safety gate run before every [`InputActuator`](crate::pal::InputActuator) call.
pub trait PolicyFirewall: Send + Sync {
    fn evaluate(
        &mut self,
        epoch: u64,
        intent: IntentTag,
        committed: bool,
        action: &Action,
        now_ns: u64,
    ) -> FirewallDecision;
}

#[derive(Clone, PartialEq, Eq)]
struct DedupKey {
    epoch: u64,
    verb: &'static str,
    qx: u16,
    qy: u16,
}

/// Deterministic 3-tier firewall with bounded sliding deduplication cache.
pub struct TieredFirewall {
    recent: VecDeque<(u64, DedupKey)>,
    allow_tier2: bool,
}

impl TieredFirewall {
    pub fn new(allow_tier2: bool) -> Self {
        Self {
            recent: VecDeque::with_capacity(64),
            allow_tier2,
        }
    }

    pub fn classify(action: &Action) -> SafetyTier {
        match action {
            Action::Move { .. } | Action::Scroll { .. } | Action::Wait { .. } | Action::Noop => {
                SafetyTier::Tier0
            }
            Action::Key { chord } => {
                let lower = chord.to_ascii_lowercase();
                if matches!(
                    lower.as_str(),
                    "ctrl+alt+delete"
                        | "ctrl+alt+backspace"
                        | "alt+f4"
                        | "super+l"
                        | "primarymod+q"
                ) {
                    SafetyTier::Tier2
                } else {
                    SafetyTier::Tier1
                }
            }
            Action::Type { text } => {
                let lower = text.to_ascii_lowercase();
                if [
                    "rm -rf", "sudo ", "mkfs", "dd if=", "shutdown", "reboot", "| sh", "| bash",
                ]
                .iter()
                .any(|pat| lower.contains(pat))
                {
                    SafetyTier::Tier2
                } else {
                    SafetyTier::Tier1
                }
            }
            Action::Click { .. }
            | Action::DoubleClick { .. }
            | Action::RightClick { .. }
            | Action::Drag { .. } => SafetyTier::Tier1,
        }
    }

    fn key(epoch: u64, action: &Action) -> DedupKey {
        let (x, y) = match action {
            Action::Move { x, y }
            | Action::Click { x, y }
            | Action::DoubleClick { x, y }
            | Action::RightClick { x, y } => (*x, *y),
            _ => (0, 0),
        };
        DedupKey {
            epoch,
            verb: action.verb(),
            qx: x / COORD_BUCKET,
            qy: y / COORD_BUCKET,
        }
    }
}

impl PolicyFirewall for TieredFirewall {
    fn evaluate(
        &mut self,
        epoch: u64,
        intent: IntentTag,
        committed: bool,
        action: &Action,
        now_ns: u64,
    ) -> FirewallDecision {
        let tier = Self::classify(action);
        if intent != IntentTag::Act {
            return FirewallDecision::Blocked {
                tier,
                reason: "non_act_intent",
            };
        }
        if tier == SafetyTier::Tier2 && !self.allow_tier2 {
            return FirewallDecision::Blocked {
                tier,
                reason: "tier2_requires_confirmation",
            };
        }
        if tier == SafetyTier::Tier1 && !committed {
            return FirewallDecision::Blocked {
                tier,
                reason: "speculative_tier1_blocked",
            };
        }

        // Evict entries older than 500 ms.
        let cutoff = now_ns.saturating_sub(IDEMPOTENCY_WINDOW_NS);
        while self.recent.front().is_some_and(|(ts, _)| *ts < cutoff) {
            self.recent.pop_front();
        }
        // Only deduplicate pointer clicks within 500 ms (prevents double-clicking
        // toggles on speculative replays). Sequential `Key` and `Type` actions in
        // a multi-step command (`Ctrl+l` -> `Type URL` -> `Enter`) must NEVER be
        // collapsed as duplicates.
        let is_pointer_click = matches!(
            action,
            Action::Click { .. } | Action::DoubleClick { .. } | Action::RightClick { .. }
        );
        if is_pointer_click {
            let key = Self::key(epoch, action);
            if self.recent.iter().any(|(_, k)| k == &key) {
                return FirewallDecision::Duplicate { tier };
            }
            if self.recent.len() == 64 {
                self.recent.pop_front();
            }
            self.recent.push_back((now_ns, key));
        }

        FirewallDecision::Allow { tier }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enforces_three_tiers_and_blocks_asides() {
        let mut fw = TieredFirewall::new(false);
        assert_eq!(
            fw.evaluate(
                1,
                IntentTag::Aside,
                true,
                &Action::Click { x: 10, y: 10 },
                0
            ),
            FirewallDecision::Blocked {
                tier: SafetyTier::Tier1,
                reason: "non_act_intent"
            }
        );
        assert_eq!(
            fw.evaluate(1, IntentTag::Act, false, &Action::Move { x: 50, y: 50 }, 0),
            FirewallDecision::Allow {
                tier: SafetyTier::Tier0
            }
        );
        assert_eq!(
            fw.evaluate(1, IntentTag::Act, false, &Action::Click { x: 50, y: 50 }, 0),
            FirewallDecision::Blocked {
                tier: SafetyTier::Tier1,
                reason: "speculative_tier1_blocked"
            }
        );
        assert_eq!(
            fw.evaluate(
                1,
                IntentTag::Act,
                true,
                &Action::Type {
                    text: "rm -rf /".into()
                },
                0
            ),
            FirewallDecision::Blocked {
                tier: SafetyTier::Tier2,
                reason: "tier2_requires_confirmation"
            }
        );
        assert_eq!(
            fw.evaluate(
                1,
                IntentTag::Act,
                true,
                &Action::Key {
                    chord: "Alt+F4".into()
                },
                0
            ),
            FirewallDecision::Blocked {
                tier: SafetyTier::Tier2,
                reason: "tier2_requires_confirmation"
            }
        );
    }

    #[test]
    fn deduplicates_identical_clicks_within_500ms() {
        let mut fw = TieredFirewall::new(false);
        let click = Action::Click { x: 100, y: 200 };
        assert!(matches!(
            fw.evaluate(7, IntentTag::Act, true, &click, 1_000_000_000),
            FirewallDecision::Allow { .. }
        ));
        assert!(matches!(
            fw.evaluate(7, IntentTag::Act, true, &click, 1_250_000_000),
            FirewallDecision::Duplicate { .. }
        ));
        // After 500 ms window expires, the same action is allowed again.
        assert!(matches!(
            fw.evaluate(7, IntentTag::Act, true, &click, 1_600_000_000),
            FirewallDecision::Allow { .. }
        ));
        // Different epoch is always distinct.
        assert!(matches!(
            fw.evaluate(8, IntentTag::Act, true, &click, 1_650_000_000),
            FirewallDecision::Allow { .. }
        ));
    }

    #[test]
    fn killswitch_trips_on_double_escape_and_pauses() {
        let ks = KillSwitch::new();
        assert!(!ks.record_escape(1_000_000_000));
        assert!(!ks.is_stopped());
        // Outside 700 ms window: resets instead of tripping.
        assert!(!ks.record_escape(2_000_000_000));
        assert!(!ks.is_stopped());
        ks.pause();
        assert!(ks.is_paused());
        ks.resume();
        assert!(!ks.is_paused());
        // Inside 700 ms window: trips hard stop.
        assert!(ks.record_escape(2_300_000_000));
        assert!(ks.is_stopped());
    }
}
