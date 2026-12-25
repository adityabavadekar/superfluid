//! Local routing hints for partial speech, independent of capture and transport.
pub mod model;
const STABLE_MS: u64 = 250;
// A longer quiet window avoids spending the one preview on short word gaps.
// An explicit eager endpoint can bypass this delay but not the class threshold.
const QUIET_MS: u64 = 650;
const CONTEXT_MS: u64 = 30_000;

/// Bounded per-turn state. A revision must earn stability again. A resumed
/// turn retains the original preview budget even after retracting the preview.
#[derive(Default)]
pub struct Gate {
    previous: String,
    last_final_ms: u64,
    draft: String,
    changed_ms: u64,
    since: Option<u64>,
    observations: u8,
    spent: bool,
    pending: bool,
}
impl Gate {
    fn reset_support(&mut self) {
        self.since = None;
        self.observations = 0;
        self.draft.clear();
    }

    /// Process one event at a monotonic millisecond timestamp. Empty updates,
    /// stalled context and ASR replacements must not extend old evidence.
    pub fn feed(&mut self, model: &model::Model, t: u64, event: &str, text: &str) -> &'static str {
        if t.saturating_sub(self.last_final_ms) > CONTEXT_MS {
            self.previous.clear();
        }
        match event {
            "StartOfTurn" | "TurnResumed" | "EndOfTurn" => {
                self.reset_support();
                if event != "TurnResumed" {
                    self.spent = false;
                }
                if event == "EndOfTurn" && !text.is_empty() && text.len() <= 1024 {
                    self.previous = text.to_owned();
                    self.last_final_ms = t;
                }
                self.pending = false;
                return "wait";
            }
            "Update" | "EagerEndOfTurn" => {}
            _ => return "wait",
        }
        // A steady A/B class can span an entire changing sentence. Require
        // stable wording too, unless Flux itself signals an eager endpoint.
        let unchanged = text == self.draft;
        if !unchanged {
            self.changed_ms = t;
        }
        if unchanged && self.spent {
            return "wait";
        }
        let retract = std::mem::take(&mut self.pending);
        if text.is_empty() || text.len() > 1024 {
            self.reset_support();
        } else if !self.spent {
            if !text.starts_with(&self.draft) {
                self.reset_support();
            }
            let label = model.predict(&self.previous, text);
            if matches!(label, 'A' | 'B') {
                let since = *self.since.get_or_insert(t);
                self.observations = self.observations.saturating_add(1);
                let settled = event == "EagerEndOfTurn"
                    || (unchanged && t.saturating_sub(self.changed_ms) >= QUIET_MS);
                if settled
                    && self.observations >= 3
                    && t.saturating_sub(since) >= STABLE_MS
                    && text.split_whitespace().count() >= 2
                {
                    self.pending = true;
                    self.spent = true;
                }
            } else {
                self.reset_support();
            }
        }
        if text.len() <= 1024 {
            self.draft = text.to_owned();
        }
        if retract {
            "retract"
        } else if self.pending {
            "preview"
        } else {
            "wait"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn one_preview_then_retract_until_next_turn() {
        let m = model::Model::train();
        let mut g = Gate::default();
        for (t, text, expect) in [
            (0, "open browser", "wait"),
            (120, "open browser window", "wait"),
            (250, "open browser window now", "wait"),
            (255, "open browser window now", "wait"),
            (500, "open browser window now", "wait"),
            (900, "open browser window now", "preview"),
            (920, "open browser window tomorrow", "retract"),
        ] {
            assert_eq!(g.feed(&m, t, "Update", text), expect);
        }
        g.feed(&m, 1000, "TurnResumed", "");
        for (t, x) in [
            (1001, "open browser"),
            (1200, "open browser window"),
            (1400, "open browser window now"),
        ] {
            assert_eq!(g.feed(&m, t, "Update", x), "wait");
        }
        assert_eq!(
            g.feed(&m, 1500, "EagerEndOfTurn", "open browser window now"),
            "wait"
        );
        g.feed(&m, 1600, "EndOfTurn", "open browser");
        assert!(!g.spent);
        assert_eq!(g.previous, "open browser");
        g.feed(&m, 32000, "StartOfTurn", "");
        assert!(g.previous.is_empty());
    }
    #[test]
    fn replacement_and_non_action_break_stability() {
        let m = model::Model::train();
        let mut g = Gate::default();
        for (t, x) in [
            (0, "open browser"),
            (150, "open browser window"),
            (310, "open notes"),
            (550, "stop"),
            (800, "open notes again"),
            (1200, "open notes again"),
        ] {
            assert_eq!(g.feed(&m, t, "Update", x), "wait");
        }
        assert!(!g.spent);
    }
}
