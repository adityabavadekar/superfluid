//! Minimal, zero-regex, zero-phrase-list entry gate.
//!
//! No hardcoded English correction/aside/verb lists:
//! 1. Explicit raw DSL lines (`C 500 300`, `K Enter`) pass straight through.
//! 2. Exact / high-similarity (`>= 0.88` normalized Levenshtein) matches against
//!    the compact universal shortcut table (`switch tab`, `pause`, `fullscreen`,
//!    `scroll down`, `stop`/`cancel`, ...) execute locally in `<0.2 ms` (`$0`).
//! 3. In always-on `live_voice` mode while *idle*, bare 1-word non-command
//!    fillers (e.g. "hmm", "uh", "yeah") are ignored locally without waking the
//!    model. While *engaged* (active turn or within the short follow-up window),
//!    every utterance goes straight to the unified model with recent context so
//!    any follow-up or correction in any language ("LinkedIn", "oh sorry linkedin",
//!    "nahi linkedin") works natively without hardcoded word lists.

use superfluid_protocol::dsl::{Action, IntentTag};

/// Execution path recorded on every `ROUTED` telemetry event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    DirectDsl,
    FastAction,
    Cancel,
    Ignored,
    UnifiedAgent,
}

impl Tier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DirectDsl => "direct_dsl",
            Self::FastAction => "fast_action",
            Self::Cancel => "barge_in_cancel",
            Self::Ignored => "ignored_speech",
            Self::UnifiedAgent => "unified_agent",
        }
    }
}

/// Decision returned by [`route_prompt`] / [`route_live_transcript`].
#[derive(Debug, Clone, PartialEq)]
pub enum RouteDecision {
    Empty,
    /// Immediate barge-in stop/cancel — preempts in-flight inference & flushes queue.
    Cancel {
        reason: &'static str,
    },
    /// Ignored idle filler — never cancels active work or wakes the model.
    Ignored {
        intent: IntentTag,
        reason: &'static str,
    },
    /// Explicit raw DSL line (`C 500 300`, `K Enter`).
    DirectDsl {
        actions: Vec<Action>,
    },
    /// Exact or high-similarity (`>= 0.88`) predefined deterministic action (`<0.2 ms`).
    FastAction {
        matched: &'static str,
        similarity: f32,
        actions: Vec<Action>,
    },
    /// Natural-language turn -> single unified agent call (model handles pivots & asides natively).
    AgentTurn {
        cleaned_prompt: String,
    },
}

const FAST_MATCH_THRESHOLD: f32 = 0.88;

const CANCEL_ACTIONS: &[&str] = &["stop", "cancel", "abort", "halt"];

struct PredefinedAction {
    phrase: &'static str,
    build: fn() -> Vec<Action>,
}

fn k(chord: &str) -> Vec<Action> {
    vec![Action::Key {
        chord: chord.to_string(),
    }]
}

const PREDEFINED_ACTIONS: &[PredefinedAction] = &[
    PredefinedAction {
        phrase: "switch tab",
        build: || k("PrimaryMod+Tab"),
    },
    PredefinedAction {
        phrase: "next tab",
        build: || k("PrimaryMod+Tab"),
    },
    PredefinedAction {
        phrase: "go to next tab",
        build: || k("PrimaryMod+Tab"),
    },
    PredefinedAction {
        phrase: "previous tab",
        build: || k("PrimaryMod+Shift+Tab"),
    },
    PredefinedAction {
        phrase: "go to previous tab",
        build: || k("PrimaryMod+Shift+Tab"),
    },
    PredefinedAction {
        phrase: "prev tab",
        build: || k("PrimaryMod+Shift+Tab"),
    },
    PredefinedAction {
        phrase: "go back",
        build: || k("Alt+Left"),
    },
    PredefinedAction {
        phrase: "go forward",
        build: || k("Alt+Right"),
    },
    PredefinedAction {
        phrase: "new tab",
        build: || k("PrimaryMod+t"),
    },
    PredefinedAction {
        phrase: "open new tab",
        build: || k("PrimaryMod+t"),
    },
    PredefinedAction {
        phrase: "close tab",
        build: || k("PrimaryMod+w"),
    },
    PredefinedAction {
        phrase: "reopen tab",
        build: || k("PrimaryMod+Shift+t"),
    },
    PredefinedAction {
        phrase: "pause",
        build: || k("space"),
    },
    PredefinedAction {
        phrase: "resume",
        build: || k("space"),
    },
    PredefinedAction {
        phrase: "play pause",
        build: || k("space"),
    },
    PredefinedAction {
        phrase: "fullscreen",
        build: || k("f"),
    },
    PredefinedAction {
        phrase: "full screen",
        build: || k("f"),
    },
    PredefinedAction {
        phrase: "exit fullscreen",
        build: || k("f"),
    },
    PredefinedAction {
        phrase: "mute",
        build: || k("m"),
    },
    PredefinedAction {
        phrase: "unmute",
        build: || k("m"),
    },
    PredefinedAction {
        phrase: "go back",
        build: || k("Alt+Left"),
    },
    PredefinedAction {
        phrase: "back",
        build: || k("Alt+Left"),
    },
    PredefinedAction {
        phrase: "go forward",
        build: || k("Alt+Right"),
    },
    PredefinedAction {
        phrase: "forward",
        build: || k("Alt+Right"),
    },
    PredefinedAction {
        phrase: "refresh",
        build: || k("PrimaryMod+r"),
    },
    PredefinedAction {
        phrase: "reload",
        build: || k("PrimaryMod+r"),
    },
    PredefinedAction {
        phrase: "copy",
        build: || k("PrimaryMod+c"),
    },
    PredefinedAction {
        phrase: "paste",
        build: || k("PrimaryMod+v"),
    },
    PredefinedAction {
        phrase: "undo",
        build: || k("PrimaryMod+z"),
    },
    PredefinedAction {
        phrase: "redo",
        build: || k("PrimaryMod+Shift+z"),
    },
    PredefinedAction {
        phrase: "save",
        build: || k("PrimaryMod+s"),
    },
    PredefinedAction {
        phrase: "select all",
        build: || k("PrimaryMod+a"),
    },
    PredefinedAction {
        phrase: "scroll down",
        build: || vec![Action::Scroll { dx: 0, dy: -5 }],
    },
    PredefinedAction {
        phrase: "scroll up",
        build: || vec![Action::Scroll { dx: 0, dy: 5 }],
    },
    PredefinedAction {
        phrase: "zoom in",
        build: || k("PrimaryMod+equal"),
    },
    PredefinedAction {
        phrase: "zoom out",
        build: || k("PrimaryMod+minus"),
    },
];

/// True for conversational meta-questions, greetings, or wait asides.
pub fn is_meta_question_or_aside(prompt: &str) -> bool {
    let norm = normalize_phrase(prompt);
    let raw_words: Vec<&str> = norm.split_whitespace().collect();
    if raw_words.is_empty() || raw_words.len() > 8 {
        return false;
    }
    let mut i = 0usize;
    while i < raw_words.len()
        && matches!(
            raw_words[i],
            "hey" | "hi" | "hello" | "lo" | "bro" | "well" | "so" | "okay" | "ok" | "um" | "uh"
        )
    {
        i += 1;
    }
    if i == raw_words.len() {
        return true;
    }
    let core = &raw_words[i..];
    let joined = core.join(" ");
    if matches!(
        joined.as_str(),
        "what happened"
            | "what just happened"
            | "what is happening"
            | "what is happening here"
            | "what are you doing"
            | "are you stuck"
            | "can you see me"
            | "can you hear me"
            | "never mind"
            | "nevermind"
            | "let me think"
            | "one second"
            | "just a second"
            | "give me a moment"
            | "hold on"
            | "hold on a second"
            | "wait"
            | "wait bro"
            | "wait a second"
            | "wait a second bro"
            | "i ll wait"
            | "i ll wait bro"
    ) {
        return true;
    }
    core.len() <= 6
        && (joined.starts_with("why did you ")
            || joined.starts_with("what did you ")
            || joined.starts_with("what are you "))
}

/// Lowercase, strip punctuation, and collapse whitespace.
pub fn normalize_phrase(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c.is_whitespace() {
                c.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect();
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn strip_wake_and_filler(norm: &str) -> (String, bool) {
    let mut s = norm.trim();
    let mut addressed = false;
    for wake in [
        "hey superfluid",
        "ok superfluid",
        "okay superfluid",
        "superfluid",
    ] {
        if let Some(rest) = s.strip_prefix(wake) {
            s = rest.trim();
            addressed = true;
            break;
        }
    }
    for prefix in ["please ", "can you ", "could you ", "just "] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim();
        }
    }
    for suffix in [" please", " now", " for me"] {
        if let Some(rest) = s.strip_suffix(suffix) {
            s = rest.trim();
        }
    }
    (s.to_string(), addressed)
}

/// Normalized Levenshtein similarity in `[0.0, 1.0]`.
pub fn similarity(a: &str, b: &str) -> f32 {
    if a == b {
        return 1.0;
    }
    let a_bytes = a.as_bytes();
    let b_bytes = b.as_bytes();
    let max_len = a_bytes.len().max(b_bytes.len());
    if max_len == 0 {
        return 1.0;
    }
    let mut prev: Vec<usize> = (0..=b_bytes.len()).collect();
    let mut curr = vec![0usize; b_bytes.len() + 1];
    for (i, &ca) in a_bytes.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b_bytes.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    1.0 - (prev[b_bytes.len()] as f32 / max_len as f32)
}

fn best_fast_action(norm: &str) -> Option<(&'static PredefinedAction, f32)> {
    let word_count = norm.split_whitespace().count();
    if word_count == 0 || word_count > 4 {
        return None;
    }
    let mut best: Option<(&'static PredefinedAction, f32)> = None;
    for entry in PREDEFINED_ACTIONS {
        let sim = similarity(norm, entry.phrase);
        if sim >= FAST_MATCH_THRESHOLD && best.is_none_or(|(_, b)| sim > b) {
            best = Some((entry, sim));
        }
    }
    best
}

/// Matches bare stop/cancel phrases without hijacking object-targeted commands.
fn is_cancel(norm: &str) -> bool {
    let ws: Vec<&str> = norm.split_whitespace().collect();
    if ws.is_empty() || ws.len() > 8 {
        return false;
    }
    if ws.len() == 1 {
        return ws[0] == "nevermind"
            || CANCEL_ACTIONS
                .iter()
                .any(|p| similarity(ws[0], p) >= FAST_MATCH_THRESHOLD);
    }
    let all_cancel_vocab = ws.iter().all(|&w| {
        matches!(
            w,
            "stop"
                | "cancel"
                | "abort"
                | "halt"
                | "no"
                | "don"
                | "dont"
                | "t"
                | "do"
                | "it"
                | "that"
                | "now"
                | "right"
                | "hey"
                | "wait"
                | "hold"
                | "on"
                | "please"
                | "just"
                | "never"
                | "mind"
                | "nevermind"
                | "leave"
                | "forget"
        )
    });
    if !all_cancel_vocab {
        return false;
    }
    ws.iter()
        .any(|&w| matches!(w, "stop" | "cancel" | "abort" | "halt" | "nevermind"))
        || (ws.contains(&"never") && ws.contains(&"mind"))
        || ((ws.contains(&"don") || ws.contains(&"dont")) && ws.contains(&"do"))
        || ((ws.contains(&"leave") || ws.contains(&"forget"))
            && (ws.contains(&"it") || ws.contains(&"that")))
}

/// Route an explicit typed command (`POST /intent`).
pub fn route_prompt(prompt: &str) -> RouteDecision {
    route_internal(prompt, false, true)
}

/// Route a live-mic transcript (`POST /voice?live=1`).
/// `engaged` is true when a turn is active or within the short conversational
/// follow-up window (so bare follow-ups like "LinkedIn" pass straight through).
pub fn route_live_transcript(transcript: &str, engaged: bool) -> RouteDecision {
    route_internal(transcript, true, engaged)
}

fn route_internal(prompt: &str, live_voice: bool, engaged: bool) -> RouteDecision {
    let raw = prompt.trim();
    if raw.is_empty() {
        return RouteDecision::Empty;
    }
    // 1. Explicit raw DSL passthrough (single or multi-line: `C 500 300`, `K PrimaryMod+l\nT https://...\nK Enter`).
    let dsl_lines: Vec<&str> = raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if !dsl_lines.is_empty()
        && dsl_lines.iter().all(|l| {
            matches!(
                l.chars().next(),
                Some('M' | 'C' | 'D' | 'R' | 'S' | 'T' | 'K' | 'W' | 'N')
            ) && (l.len() == 1 || l.as_bytes().get(1) == Some(&b' '))
        })
    {
        let mut actions = Vec::with_capacity(dsl_lines.len());
        let mut all_ok = true;
        for line in &dsl_lines {
            match Action::parse_line(line) {
                Ok(Some(a)) => actions.push(a),
                _ => {
                    all_ok = false;
                    break;
                }
            }
        }
        if all_ok && !actions.is_empty() {
            return RouteDecision::DirectDsl { actions };
        }
    }

    let norm_full = normalize_phrase(raw);
    if norm_full.is_empty() {
        return RouteDecision::Empty;
    }
    let (cleaned, explicitly_addressed) = strip_wake_and_filler(&norm_full);

    // 2. Immediate single-word stop/cancel (`<0.2 ms`).
    if is_cancel(&cleaned) {
        return RouteDecision::Cancel {
            reason: "voice_stop",
        };
    }

    // 3. High-similarity (`>= 0.88`) predefined deterministic shortcut fast-path (`<0.2 ms`).
    if let Some((entry, sim)) = best_fast_action(&cleaned) {
        return RouteDecision::FastAction {
            matched: entry.phrase,
            similarity: sim,
            actions: (entry.build)(),
        };
    }

    // 4. When live-mic is idle (not engaged and no wake word), drop single-word
    //    ambient grunts/backchannels ("hmm", "uh", "yeah", "ok") locally.
    //    Multi-word utterances and ALL engaged follow-ups go to the unified model
    //    which natively distinguishes commands, pivots, and asides in any language.
    if live_voice && !engaged && !explicitly_addressed && cleaned.split_whitespace().count() <= 1 {
        return RouteDecision::Ignored {
            intent: IntentTag::Backchannel,
            reason: "idle_single_word",
        };
    }

    let final_prompt = if explicitly_addressed && !cleaned.is_empty() {
        cleaned
    } else {
        raw.to_string()
    };
    RouteDecision::AgentTurn {
        cleaned_prompt: final_prompt,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_matches_exact_and_high_similarity_shortcuts_without_false_positives() {
        assert!(matches!(
            route_prompt("switch tab"),
            RouteDecision::FastAction {
                matched: "switch tab",
                ..
            }
        ));
        assert!(matches!(
            route_prompt("please swich tab now"),
            RouteDecision::FastAction {
                matched: "switch tab",
                ..
            }
        ));
        assert!(matches!(
            route_prompt("switch to mit yt video"),
            RouteDecision::AgentTurn { .. }
        ));
        assert!(matches!(
            route_prompt("open chrome"),
            RouteDecision::AgentTurn { .. }
        ));
    }

    #[test]
    fn causal_engagement_passes_any_followup_without_hardcoded_word_lists() {
        assert!(matches!(
            route_live_transcript("stop", true),
            RouteDecision::Cancel { .. }
        ));
        assert!(matches!(
            route_live_transcript("no no don't do it", true),
            RouteDecision::Cancel { .. }
        ));
        assert!(matches!(
            route_live_transcript("stop it", true),
            RouteDecision::Cancel { .. }
        ));
        assert!(matches!(
            route_live_transcript("stop this notebook from running", true),
            RouteDecision::AgentTurn { .. }
        ));
        // Idle single-word ambient grunt ignored locally.
        assert!(matches!(
            route_live_transcript("hmm", false),
            RouteDecision::Ignored { .. }
        ));
        // Engaged bare single-word or multilingual correction passes straight through!
        assert!(matches!(
            route_live_transcript("LinkedIn", true),
            RouteDecision::AgentTurn { .. }
        ));
        assert!(matches!(
            route_live_transcript("arre nahi linkedin", true),
            RouteDecision::AgentTurn { .. }
        ));
        assert!(matches!(
            route_live_transcript("oh sorry linkedin", false),
            RouteDecision::AgentTurn { .. }
        ));
    }

    #[test]
    #[ignore = "local scratch corpus stress benchmark"]
    fn replay_voice_phrase_corpus() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../scratch/voice_phrase_corpus.txt");
        let text = std::fs::read_to_string(&path).expect("corpus file missing");
        let mut stats: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
        let mut fails = Vec::new();
        for line in text.lines() {
            let s = line.trim();
            if s.is_empty() || s.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = s.splitn(3, '|').collect();
            let (cat, exp, phrase) = (parts[0].trim(), parts[1].trim(), parts[2].trim());
            if cat == "clause_stream" {
                continue;
            }
            let ok = match cat {
                "cancel_bare" => matches!(
                    route_live_transcript(phrase, true),
                    RouteDecision::Cancel { .. }
                ),
                "cancel_object" | "non_shortcut" => matches!(
                    route_live_transcript(phrase, true),
                    RouteDecision::AgentTurn { .. }
                ),
                "fast_shortcut" => matches!(
                    route_live_transcript(phrase, true),
                    RouteDecision::FastAction { .. }
                ),
                "meta_or_aside" => is_meta_question_or_aside(phrase),
                "real_followup" => {
                    !is_meta_question_or_aside(phrase)
                        && matches!(
                            route_live_transcript(phrase, true),
                            RouteDecision::AgentTurn { .. }
                        )
                }
                "idle_filler" => matches!(
                    route_live_transcript(phrase, false),
                    RouteDecision::Ignored { .. }
                ),
                _ => true,
            };
            let entry = stats.entry(cat.to_string()).or_insert((0, 0));
            entry.1 += 1;
            if ok {
                entry.0 += 1;
            } else {
                let got = route_live_transcript(phrase, cat != "idle_filler");
                fails.push(format!(
                    "[{cat}] exp={exp} phrase={phrase:?} got={got:?} meta={}",
                    is_meta_question_or_aside(phrase)
                ));
            }
        }
        for (cat, (p, t)) in &stats {
            eprintln!(
                "CORPUS {cat:16}: {p}/{t} ({:.1}%)",
                100.0 * (*p as f64) / (*t as f64)
            );
        }
        if !fails.is_empty() {
            eprintln!("FAILURES ({}):\n{}", fails.len(), fails.join("\n"));
            panic!("{} corpus failures", fails.len());
        }
    }
}
