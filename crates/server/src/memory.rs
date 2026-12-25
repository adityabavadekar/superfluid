//! Three-tier agent memory and session-isolated image deduplication cache.
//!
//! Keeps hot-path KV prefill / TTFT flat by bounding visual history to the
//! latest 3 frames while preserving long-horizon cross-app context (e.g.,
//! reading headlines in a browser, switching to fullscreen Notepad, and then
//! asking "copy all those news headlines into notepad"):
//! - **Hot visual working memory:** rolling last 3 JPEG frames.
//! - **Structured episodic ledger:** compact receipts + salient extracted text.
//! - **Local cold archive (on-demand recall):** bounded trajectory index queried
//!   only when an utterance contains an unresolved reference.
//!
//! Credential/password entries are filtered out before entering episodic or
//! archive storage.

use bytes::Bytes;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};

pub const HOT_VISUAL_LIMIT: usize = 3;
const EPISODIC_LIMIT: usize = 48;
const ARCHIVE_LIMIT: usize = 256;
const IMAGE_CACHE_LIMIT: usize = 128;
const SESSION_HISTORY_LIMIT: usize = 32;

/// One completed agent turn stored in the session episodic timeline so the
/// agent can recall what happened 20+ minutes ago without raw-DSL poisoning.
#[derive(Debug, Clone)]
pub struct SessionTurn {
    pub ts_ns: u64,
    pub app: Option<String>,
    pub goal: String,
    pub outcome: String,
    pub no_visual_change: bool,
}

/// One frame retained in hot visual memory.
#[derive(Clone)]
#[allow(dead_code)]
pub struct HotFrame {
    pub id: u64,
    pub ts_ns: u64,
    pub cache_key: String,
    pub jpeg: Bytes,
}

/// Compact receipt / salient fact stored in the episodic ledger.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct EpisodeEntry {
    pub ts_ns: u64,
    pub frame: u64,
    pub app: Option<String>,
    pub kind: &'static str,
    pub text: String,
}

/// Pluggable memory interface used by the planner.
pub trait MemoryStore: Send + Sync {
    /// Push a newly observed frame into hot visual memory (evicting past 3).
    fn push_frame(&mut self, id: u64, ts_ns: u64, jpeg: Bytes) -> String;
    /// Record an episodic receipt or salient text snippet (skips credentials).
    fn record_episode(
        &mut self,
        ts_ns: u64,
        frame: u64,
        app: Option<String>,
        kind: &'static str,
        text: String,
    );
    /// Return up to 3 latest visual frames for the hot prompt.
    fn hot_frames(&self) -> Vec<HotFrame>;
    /// Compact rolling text summary (zero extra LLM calls).
    fn episodic_summary(&self, max_entries: usize) -> String;
    /// On-demand local recall for unresolved long-horizon references.
    fn recall(&self, query: &str, limit: usize) -> Vec<EpisodeEntry>;
    /// Record one completed user turn and its semantic outcome (never raw DSL).
    fn record_turn_outcome(
        &mut self,
        _ts_ns: u64,
        _app: Option<String>,
        _goal: String,
        _outcome: String,
        _no_visual_change: bool,
    ) {
    }
    /// Compact oldest->newest overview of completed session turns for cross-turn recall.
    fn session_history(&self, _now_ns: u64, _max_entries: usize) -> String {
        String::new()
    }
}

/// Returns true when a user command likely references earlier off-screen context
/// or past session activity.
pub fn needs_recall(prompt: &str) -> bool {
    let lower = prompt.to_ascii_lowercase();
    [
        "those",
        "these",
        "earlier",
        "previous",
        "before",
        "remember",
        "above",
        "headlines",
        "same ",
        "back to",
        "what was",
        "what did we",
        "did we do",
        "till now",
        "so far",
        "history",
        "recap",
        "summary",
        "ago",
        "last time",
        "session",
        "go back",
    ]
    .iter()
    .any(|kw| lower.contains(kw))
}

/// Human-readable relative age (`"15s ago"`, `"18m ago"`, `"1h 5m ago"`).
fn format_age_ns(now_ns: u64, ts_ns: u64) -> String {
    let secs = now_ns.saturating_sub(ts_ns) / 1_000_000_000;
    if secs < 60 {
        format!("{secs}s ago")
    } else if secs < 3600 {
        format!("{}m ago", secs / 60)
    } else {
        let h = secs / 3600;
        let m = (secs % 3600) / 60;
        if m == 0 {
            format!("{h}h ago")
        } else {
            format!("{h}h {m}m ago")
        }
    }
}

fn truncate_clean(s: &str, max_chars: usize) -> String {
    let flat = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= max_chars {
        return flat;
    }
    let mut out: String = flat.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}

fn looks_sensitive(app: Option<&str>, text: &str) -> bool {
    let t = text.to_ascii_lowercase();
    let a = app.unwrap_or("").to_ascii_lowercase();
    [
        "password",
        "passphrase",
        "secret",
        "api_key",
        "api key",
        "token",
        "otp",
        "2fa",
        "1password",
        "bitwarden",
        "keepass",
    ]
    .iter()
    .any(|pat| t.contains(pat) || a.contains(pat))
}

/// Compute a short hex SHA-256 content key (`cache://<sha256>`).
pub fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

/// Default bounded in-memory implementation of [`MemoryStore`] with LRU image dedup.
pub struct TieredMemory {
    hot: VecDeque<HotFrame>,
    episodic: VecDeque<EpisodeEntry>,
    archive: VecDeque<EpisodeEntry>,
    session_turns: VecDeque<SessionTurn>,
    image_cache: HashMap<String, Bytes>,
    image_order: VecDeque<String>,
}

impl Default for TieredMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl TieredMemory {
    pub fn new() -> Self {
        Self {
            hot: VecDeque::with_capacity(HOT_VISUAL_LIMIT),
            episodic: VecDeque::with_capacity(EPISODIC_LIMIT),
            archive: VecDeque::with_capacity(ARCHIVE_LIMIT),
            session_turns: VecDeque::with_capacity(SESSION_HISTORY_LIMIT),
            image_cache: HashMap::new(),
            image_order: VecDeque::with_capacity(IMAGE_CACHE_LIMIT),
        }
    }

    #[allow(dead_code)]
    pub fn cached_image(&self, key: &str) -> Option<&Bytes> {
        self.image_cache.get(key)
    }

    fn cache_put(&mut self, key: String, jpeg: Bytes) {
        if self.image_cache.contains_key(&key) {
            return;
        }
        if self.image_order.len() == IMAGE_CACHE_LIMIT
            && let Some(oldest) = self.image_order.pop_front()
        {
            self.image_cache.remove(&oldest);
        }
        self.image_order.push_back(key.clone());
        self.image_cache.insert(key, jpeg);
    }
}

impl MemoryStore for TieredMemory {
    fn push_frame(&mut self, id: u64, ts_ns: u64, jpeg: Bytes) -> String {
        let cache_key = sha256_hex(&jpeg);
        self.cache_put(cache_key.clone(), jpeg.clone());
        if self.hot.len() == HOT_VISUAL_LIMIT {
            self.hot.pop_front();
        }
        self.hot.push_back(HotFrame {
            id,
            ts_ns,
            cache_key: cache_key.clone(),
            jpeg,
        });
        cache_key
    }

    fn record_episode(
        &mut self,
        ts_ns: u64,
        frame: u64,
        app: Option<String>,
        kind: &'static str,
        text: String,
    ) {
        if text.trim().is_empty() || looks_sensitive(app.as_deref(), &text) {
            return;
        }
        let entry = EpisodeEntry {
            ts_ns,
            frame,
            app,
            kind,
            text,
        };
        if self.episodic.len() == EPISODIC_LIMIT {
            self.episodic.pop_front();
        }
        self.episodic.push_back(entry.clone());
        if self.archive.len() == ARCHIVE_LIMIT {
            self.archive.pop_front();
        }
        self.archive.push_back(entry);
    }

    fn hot_frames(&self) -> Vec<HotFrame> {
        self.hot.iter().cloned().collect()
    }

    fn episodic_summary(&self, max_entries: usize) -> String {
        // Exclude raw `action` DSL lines (`C 750 490`, etc.) so greedy decoding
        // never parrots prior failed click coordinates on the next turn.
        let filtered: Vec<&EpisodeEntry> = self
            .episodic
            .iter()
            .filter(|e| e.kind != "action")
            .collect();
        let skip = filtered.len().saturating_sub(max_entries);
        let mut lines = Vec::new();
        for e in filtered.into_iter().skip(skip) {
            let app = e.app.as_deref().unwrap_or("-");
            lines.push(format!("[f#{} {} {}] {}", e.frame, app, e.kind, e.text));
        }
        lines.join("\n")
    }

    fn record_turn_outcome(
        &mut self,
        ts_ns: u64,
        app: Option<String>,
        goal: String,
        outcome: String,
        no_visual_change: bool,
    ) {
        let g = truncate_clean(&goal, 110);
        let o = truncate_clean(&outcome, 160);
        if g.is_empty() || o.is_empty() {
            return;
        }
        if looks_sensitive(app.as_deref(), &g) || looks_sensitive(app.as_deref(), &o) {
            return;
        }
        if self.session_turns.len() == SESSION_HISTORY_LIMIT {
            self.session_turns.pop_front();
        }
        self.session_turns.push_back(SessionTurn {
            ts_ns,
            app: app.clone(),
            goal: g.clone(),
            outcome: o.clone(),
            no_visual_change,
        });
        // Also archive the semantic turn summary so keyword recall finds past tasks.
        self.record_episode(ts_ns, 0, app, "turn", format!("\"{g}\" -> {o}"));
    }

    fn session_history(&self, now_ns: u64, max_entries: usize) -> String {
        if self.session_turns.is_empty() || max_entries == 0 {
            return String::new();
        }
        let skip = self.session_turns.len().saturating_sub(max_entries);
        let mut lines = Vec::new();
        for t in self.session_turns.iter().skip(skip) {
            let age = format_age_ns(now_ns, t.ts_ns);
            let app_tag = t
                .app
                .as_deref()
                .filter(|a| !a.is_empty() && *a != "unknown")
                .map(|a| format!(" [{a}]"))
                .unwrap_or_default();
            let flag = if t.no_visual_change {
                " [NO visual change — do NOT repeat same target]"
            } else {
                ""
            };
            lines.push(format!(
                "- {age}{app_tag}: \"{}\" -> {}{flag}",
                t.goal, t.outcome
            ));
        }
        lines.join("\n")
    }

    fn recall(&self, query: &str, limit: usize) -> Vec<EpisodeEntry> {
        let terms: Vec<String> = query
            .to_ascii_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| {
                t.len() >= 3
                    && !matches!(
                        *t,
                        "the" | "and" | "all" | "for" | "into" | "those" | "these" | "copy" | "now"
                    )
            })
            .map(String::from)
            .collect();

        let mut scored: Vec<(usize, usize, &EpisodeEntry)> = self
            .archive
            .iter()
            .enumerate()
            .filter_map(|(idx, e)| {
                let hay =
                    format!("{} {}", e.app.as_deref().unwrap_or(""), e.text).to_ascii_lowercase();
                let score = if terms.is_empty() {
                    1
                } else {
                    terms.iter().filter(|t| hay.contains(t.as_str())).count()
                };
                (score > 0).then_some((score, idx, e))
            })
            .collect();
        // Highest keyword overlap first, then most recent.
        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        scored
            .into_iter()
            .take(limit)
            .map(|(_, _, e)| e.clone())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recalls_nasa_headlines_after_window_covered_and_hot_evicted() {
        let mut mem = TieredMemory::new();
        mem.record_episode(
            1,
            10,
            Some("Chrome".into()),
            "a11y_snapshot",
            "NASA news headlines: Artemis II launch window; Europa Clipper arrives; Mars sample return update".into(),
        );
        // Simulate opening fullscreen Notepad and pushing 12 newer screenshots,
        // completely evicting the Chrome frame from the 3-frame hot window.
        for i in 11..=22u64 {
            mem.push_frame(i, i * 100, Bytes::from(vec![i as u8; 32]));
        }
        mem.record_episode(
            23,
            22,
            Some("Notepad".into()),
            "window",
            "Notepad fullscreen".into(),
        );
        assert_eq!(mem.hot_frames().len(), HOT_VISUAL_LIMIT);
        assert!(mem.hot_frames().iter().all(|f| f.id >= 20));

        let prompt = "okay now copy all those news headlines in notepad";
        assert!(needs_recall(prompt));
        let hits = mem.recall(prompt, 3);
        assert!(!hits.is_empty());
        assert!(hits[0].text.contains("Artemis II"));
    }

    #[test]
    fn excludes_sensitive_credential_entries() {
        let mut mem = TieredMemory::new();
        mem.record_episode(
            1,
            1,
            Some("1Password".into()),
            "a11y_snapshot",
            "bank login secret".into(),
        );
        mem.record_episode(
            2,
            2,
            Some("Browser".into()),
            "text",
            "my password is hunter2".into(),
        );
        assert!(mem.recall("bank", 5).is_empty());
        assert!(mem.recall("password", 5).is_empty());
    }

    #[test]
    fn session_history_preserves_20min_context_and_filters_raw_dsl_actions() {
        let mut mem = TieredMemory::new();
        let sec = 1_000_000_000u64;
        mem.record_episode(10 * sec, 1, None, "action", "C 750 490".into());
        assert!(
            !mem.episodic_summary(5).contains("C 750 490"),
            "raw DSL coordinates must never leak into Recent context"
        );

        mem.record_turn_outcome(
            60 * sec,
            Some("firefox".into()),
            "open hacker news".into(),
            "opened https://news.ycombinator.com".into(),
            false,
        );
        mem.record_turn_outcome(
            (21 * 60) * sec,
            Some("firefox".into()),
            "click the first link".into(),
            "clicked target (750, 490)".into(),
            true,
        );

        let now = (21 * 60 + 15) * sec;
        let hist = mem.session_history(now, 10);
        assert!(hist.contains("20m ago [firefox]: \"open hacker news\""));
        assert!(hist.contains("15s ago [firefox]: \"click the first link\""));
        assert!(hist.contains("NO visual change"));
        assert!(needs_recall("what did we do till now?"));
        assert!(needs_recall("give me a recap of our session history"));
    }
}
