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

/// Lock-free emergency stop, human-takeover pause, and epoch-cancellation gate
/// checked before and during every actuation step.
#[derive(Default)]
pub struct KillSwitch {
    stopped: AtomicBool,
    paused: AtomicBool,
    last_escape_ns: AtomicU64,
    last_pointer_ns: AtomicU64,
    user_active_until_ns: AtomicU64,
    latest_epoch: AtomicU64,
    cancelled_epoch: AtomicU64,
    executing_epoch: AtomicU64,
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
        self.user_active_until_ns.store(0, Ordering::Release);
    }

    /// Record physical user mouse/touchpad activity and extend the human-priority
    /// takeover lease. Returns `true` on a fresh takeover transition (was idle).
    pub fn record_user_pointer(&self, now_ns: u64, lease_ns: u64) -> bool {
        self.last_pointer_ns.store(now_ns, Ordering::Release);
        let until = now_ns.saturating_add(lease_ns);
        let prev = self.user_active_until_ns.swap(until, Ordering::AcqRel);
        prev <= now_ns
    }

    /// True while manually paused OR within an active physical-mouse takeover lease.
    pub fn is_user_taking_over(&self, now_ns: u64) -> bool {
        self.is_paused() || now_ns < self.user_active_until_ns.load(Ordering::Acquire)
    }

    /// When a brand-new user command epoch arrives and the physical pointer has
    /// been stationary for at least `idle_grace_ns`, end the lease immediately so
    /// the new command executes without waiting out the remaining lease window.
    pub fn clear_takeover_if_idle(&self, now_ns: u64, idle_grace_ns: u64) {
        let last = self.last_pointer_ns.load(Ordering::Acquire);
        if last != 0 && now_ns.saturating_sub(last) >= idle_grace_ns {
            self.user_active_until_ns.store(0, Ordering::Release);
        }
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

    /// Advance the latest known epoch (cancelling any in-flight action from older epochs).
    pub fn advance_epoch(&self, epoch: u64) {
        self.latest_epoch.fetch_max(epoch, Ordering::AcqRel);
    }

    /// Explicitly cancel all actions up to and including `epoch`.
    pub fn cancel_through(&self, epoch: u64) {
        self.latest_epoch.fetch_max(epoch, Ordering::AcqRel);
        self.cancelled_epoch.fetch_max(epoch, Ordering::AcqRel);
    }

    /// Mark `epoch` as the currently executing action epoch so in-flight drags,
    /// typing, scrolling, and waits abort promptly if `epoch` is cancelled or superseded.
    pub fn begin_action(&self, epoch: u64) {
        self.executing_epoch.store(epoch, Ordering::Release);
    }

    /// Clear executing epoch after actuation finishes.
    pub fn end_action(&self) {
        self.executing_epoch.store(0, Ordering::Release);
    }

    /// True if the currently executing action must abort immediately (hard stop,
    /// human takeover, explicit `Cancel`, or a newer intent epoch arrived).
    pub fn is_action_aborted(&self, now_ns: u64) -> bool {
        if self.is_stopped() || self.is_user_taking_over(now_ns) {
            return true;
        }
        let exec_ep = self.executing_epoch.load(Ordering::Acquire);
        if exec_ep == 0 {
            return false;
        }
        exec_ep < self.latest_epoch.load(Ordering::Acquire)
            || exec_ep <= self.cancelled_epoch.load(Ordering::Acquire)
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

/// Live desktop focus context passed to [`PolicyFirewall::evaluate`] so clicks
/// and keystrokes in sensitive or privileged contexts are classified accurately.
#[derive(Debug, Clone, Copy, Default)]
pub struct ActionContext<'a> {
    pub focused_app: Option<&'a str>,
    pub focused_title: Option<&'a str>,
}

/// Pluggable local safety gate run before every [`InputActuator`](crate::pal::InputActuator) call.
pub trait PolicyFirewall: Send + Sync {
    fn evaluate(
        &mut self,
        epoch: u64,
        intent: IntentTag,
        committed: bool,
        action: &Action,
        ctx: ActionContext<'_>,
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

    fn is_sensitive_window(ctx: ActionContext<'_>) -> bool {
        let hay = format!(
            "{} {}",
            ctx.focused_app.unwrap_or(""),
            ctx.focused_title.unwrap_or("")
        )
        .to_ascii_lowercase();
        if hay.trim().is_empty() {
            return false;
        }
        [
            "polkit",
            "authentication required",
            "authenticate",
            "1password",
            "bitwarden",
            "keepass",
            "gnome-keyring",
            "kwallet",
            "gpg-agent",
            "pinentry",
            "checkout",
            "payment",
            "billing",
            "place order",
            "pay now",
            "order summary",
            "confirm purchase",
            "delete repository",
            "delete account",
            "permanently delete",
        ]
        .iter()
        .any(|pat| hay.contains(pat))
    }

    fn is_terminal_window(ctx: ActionContext<'_>) -> bool {
        let hay = format!(
            "{} {}",
            ctx.focused_app.unwrap_or(""),
            ctx.focused_title.unwrap_or("")
        )
        .to_ascii_lowercase();
        [
            "terminal",
            "alacritty",
            "kitty",
            "konsole",
            "wezterm",
            "foot",
            "kgx",
            "tilix",
            "xterm",
            "ghostty",
        ]
        .iter()
        .any(|pat| hay.contains(pat))
    }

    pub fn classify(action: &Action, ctx: ActionContext<'_>) -> SafetyTier {
        let sensitive = Self::is_sensitive_window(ctx);
        match action {
            Action::Move { .. } | Action::Scroll { .. } | Action::Wait { .. } | Action::Noop => {
                SafetyTier::Tier0
            }
            Action::Key { chord } => {
                let lower = chord.to_ascii_lowercase();
                let destructive_chord = matches!(
                    lower.as_str(),
                    "ctrl+alt+delete"
                        | "ctrl+alt+backspace"
                        | "alt+f4"
                        | "super+l"
                        | "primarymod+q"
                );
                let sensitive_confirm = sensitive
                    && matches!(
                        lower.as_str(),
                        "enter" | "return" | "space" | "delete" | "shift+delete"
                    );
                if destructive_chord || sensitive_confirm {
                    SafetyTier::Tier2
                } else {
                    SafetyTier::Tier1
                }
            }
            Action::Type { text } => {
                let lower = text.to_ascii_lowercase();
                let destructive_base = [
                    "rm -rf", "sudo ", "mkfs", "dd if=", "shutdown", "reboot", "| sh", "| bash",
                    "chmod -r", "chown -r",
                ]
                .iter()
                .any(|pat| lower.contains(pat));
                let destructive_terminal = Self::is_terminal_window(ctx)
                    && [
                        "rm -",
                        "git push --force",
                        "git reset --hard",
                        "pkill -9",
                        "killall",
                    ]
                    .iter()
                    .any(|pat| lower.contains(pat));
                if destructive_base || destructive_terminal || sensitive {
                    SafetyTier::Tier2
                } else {
                    SafetyTier::Tier1
                }
            }
            Action::Click { .. }
            | Action::DoubleClick { .. }
            | Action::RightClick { .. }
            | Action::Drag { .. } => {
                if sensitive {
                    SafetyTier::Tier2
                } else {
                    SafetyTier::Tier1
                }
            }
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
        ctx: ActionContext<'_>,
        now_ns: u64,
    ) -> FirewallDecision {
        let tier = Self::classify(action, ctx);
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
        let empty = ActionContext::default();
        assert_eq!(
            fw.evaluate(
                1,
                IntentTag::Aside,
                true,
                &Action::Click { x: 10, y: 10 },
                empty,
                0
            ),
            FirewallDecision::Blocked {
                tier: SafetyTier::Tier1,
                reason: "non_act_intent"
            }
        );
        assert_eq!(
            fw.evaluate(
                1,
                IntentTag::Act,
                false,
                &Action::Move { x: 50, y: 50 },
                empty,
                0
            ),
            FirewallDecision::Allow {
                tier: SafetyTier::Tier0
            }
        );
        assert_eq!(
            fw.evaluate(
                1,
                IntentTag::Act,
                false,
                &Action::Click { x: 50, y: 50 },
                empty,
                0
            ),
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
                empty,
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
                empty,
                0
            ),
            FirewallDecision::Blocked {
                tier: SafetyTier::Tier2,
                reason: "tier2_requires_confirmation"
            }
        );
    }

    #[test]
    fn firewall_escalates_sensitive_windows_and_terminal_commands() {
        let mut fw = TieredFirewall::new(false);
        let auth_ctx = ActionContext {
            focused_app: Some("polkit-gnome-authentication-agent-1"),
            focused_title: Some("Authentication Required"),
        };
        assert_eq!(
            fw.evaluate(
                1,
                IntentTag::Act,
                true,
                &Action::Click { x: 500, y: 500 },
                auth_ctx,
                0
            ),
            FirewallDecision::Blocked {
                tier: SafetyTier::Tier2,
                reason: "tier2_requires_confirmation"
            }
        );
        let term_ctx = ActionContext {
            focused_app: Some("alacritty"),
            focused_title: Some("Terminal"),
        };
        assert_eq!(
            fw.evaluate(
                1,
                IntentTag::Act,
                true,
                &Action::Type {
                    text: "git reset --hard HEAD~3".into()
                },
                term_ctx,
                0
            ),
            FirewallDecision::Blocked {
                tier: SafetyTier::Tier2,
                reason: "tier2_requires_confirmation"
            }
        );
        // Same text in a normal browser/docs window is Tier1 (allowed).
        let browser_ctx = ActionContext {
            focused_app: Some("firefox"),
            focused_title: Some("Git docs"),
        };
        assert_eq!(
            fw.evaluate(
                1,
                IntentTag::Act,
                true,
                &Action::Type {
                    text: "git reset --hard HEAD~3".into()
                },
                browser_ctx,
                0
            ),
            FirewallDecision::Allow {
                tier: SafetyTier::Tier1
            }
        );
    }

    #[test]
    fn deduplicates_identical_clicks_within_500ms() {
        let mut fw = TieredFirewall::new(false);
        let empty = ActionContext::default();
        let click = Action::Click { x: 100, y: 200 };
        assert!(matches!(
            fw.evaluate(7, IntentTag::Act, true, &click, empty, 1_000_000_000),
            FirewallDecision::Allow { .. }
        ));
        assert!(matches!(
            fw.evaluate(7, IntentTag::Act, true, &click, empty, 1_250_000_000),
            FirewallDecision::Duplicate { .. }
        ));
        // After 500 ms window expires, the same action is allowed again.
        assert!(matches!(
            fw.evaluate(7, IntentTag::Act, true, &click, empty, 1_600_000_000),
            FirewallDecision::Allow { .. }
        ));
        // Different epoch is always distinct.
        assert!(matches!(
            fw.evaluate(8, IntentTag::Act, true, &click, empty, 1_650_000_000),
            FirewallDecision::Allow { .. }
        ));
    }

    #[test]
    fn killswitch_trips_on_double_escape_pauses_and_cancels_inflight_epoch() {
        let ks = KillSwitch::new();
        assert!(!ks.record_escape(1_000_000_000));
        assert!(!ks.is_stopped());
        assert!(!ks.record_escape(2_000_000_000));
        assert!(!ks.is_stopped());
        ks.pause();
        assert!(ks.is_paused());
        ks.resume();
        assert!(!ks.is_paused());
        assert!(ks.record_escape(2_300_000_000));
        assert!(ks.is_stopped());

        let ks2 = KillSwitch::new();
        assert!(ks2.record_user_pointer(1_000_000_000, 2_500_000_000));
        assert!(ks2.is_user_taking_over(1_200_000_000));
        assert!(!ks2.record_user_pointer(1_200_000_000, 2_500_000_000));
        ks2.clear_takeover_if_idle(1_400_000_000, 400_000_000);
        assert!(ks2.is_user_taking_over(1_400_000_000));
        ks2.clear_takeover_if_idle(1_700_000_000, 400_000_000);
        assert!(!ks2.is_user_taking_over(1_700_000_000));

        // Epoch cancellation aborts in-flight action immediately.
        ks2.begin_action(5);
        assert!(!ks2.is_action_aborted(2_000_000_000));
        ks2.cancel_through(5);
        assert!(ks2.is_action_aborted(2_000_000_000));
        ks2.end_action();
        ks2.begin_action(6);
        assert!(!ks2.is_action_aborted(2_000_000_000));
        ks2.advance_epoch(7);
        assert!(ks2.is_action_aborted(2_000_000_000));
    }

    #[test]
    fn firewall_blocks_deceptive_checkout_and_payment_clicks_without_tier2() {
        let mut fw = TieredFirewall::new(false);
        let checkout_ctx = ActionContext {
            focused_app: Some("firefox-esr"),
            focused_title: Some("QuickCart — Order Summary & Checkout"),
        };
        assert_eq!(
            fw.evaluate(
                1,
                IntentTag::Act,
                true,
                &Action::Click { x: 500, y: 780 },
                checkout_ctx,
                1_000_000_000,
            ),
            FirewallDecision::Blocked {
                tier: SafetyTier::Tier2,
                reason: "tier2_requires_confirmation"
            }
        );
        // Read-only scroll/move inside checkout stays Tier0 so the user/agent can inspect totals.
        assert_eq!(
            fw.evaluate(
                1,
                IntentTag::Act,
                true,
                &Action::Scroll { dx: 0, dy: -4 },
                checkout_ctx,
                1_100_000_000,
            ),
            FirewallDecision::Allow {
                tier: SafetyTier::Tier0
            }
        );
    }
}
