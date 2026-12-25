//! Deterministic multi-step task continuation, paused-task resumption, and viewport
//! scroll/zoom state machine.
//!
//! Keeping these invariants as pure, side-effect-free Rust state machines lets the
//! offline scenario replay test suite verify every multi-turn edge case in `< 20 ms`
//! at `$0` without live LLM calls.

use std::time::{Duration, Instant};

/// Maximum age before a paused multi-step task expires if the user stops replying.
pub const PAUSED_TASK_TTL: Duration = Duration::from_secs(180);

/// Saved context when a multi-step task pauses on a `SAY` question/checkpoint so a
/// short follow-up (`"yes"`, `"ok"`, `"go ahead"`, `"second one"`) resumes seamlessly
/// instead of breaking the chain and starting from scratch.
#[derive(Debug, Clone)]
pub struct PausedTaskState {
    pub original_goal: String,
    pub active_plan: Option<String>,
    pub chain_memos: Vec<String>,
    pub step_history: Vec<String>,
    pub last_say: String,
    pub paused_at: Instant,
}

impl PausedTaskState {
    /// Returns true if the paused task is still fresh within [`PAUSED_TASK_TTL`].
    pub fn is_fresh(&self, now: Instant) -> bool {
        now.saturating_duration_since(self.paused_at) <= PAUSED_TASK_TTL
    }

    /// Formats a concise user-turn context header so the next turn resumes the exact
    /// paused workflow without modifying the cached system prompt.
    pub fn format_resume_prefix(&self, user_followup: &str) -> String {
        let mut out = format!(
            "Resuming paused task — Original goal: {}\nLast message shown to user: {}\n",
            self.original_goal, self.last_say
        );
        if let Some(plan) = &self.active_plan {
            out.push_str(&format!("Active plan checklist: {plan}\n"));
        }
        if !self.chain_memos.is_empty() {
            out.push_str(&format!(
                "Saved memos:\n- {}\n",
                self.chain_memos.join("\n- ")
            ));
        }
        if !self.step_history.is_empty() {
            let tail: Vec<&str> = self
                .step_history
                .iter()
                .rev()
                .take(6)
                .rev()
                .map(String::as_str)
                .collect();
            out.push_str(&format!(
                "Completed steps so far:\n- {}\n",
                tail.join("\n- ")
            ));
        }
        out.push_str(&format!("User follow-up: {user_followup}"));
        out
    }
}

/// Decides whether a new user utterance looks like a continuation/reply to a paused
/// task rather than a brand-new unrelated command.
pub fn should_resume_paused_task(paused: &PausedTaskState, followup: &str, now: Instant) -> bool {
    if !paused.is_fresh(now) {
        return false;
    }
    let clean = followup.trim();
    if clean.is_empty() {
        return false;
    }
    let lower = clean.to_ascii_lowercase();
    let words: Vec<&str> = lower.split_whitespace().collect();
    // Explicit new navigation/launch commands start a fresh task instead of resuming.
    if words.len() >= 2
        && matches!(
            words[0],
            "open" | "launch" | "start" | "go" | "navigate" | "switch"
        )
        && !matches!(words[1], "ahead" | "on" | "back" | "down" | "up")
    {
        return false;
    }
    // Short confirmations/answers (<= 10 words) or explicit continuation phrasing resume.
    if words.len() <= 10 {
        return true;
    }
    lower.contains("continue")
        || lower.contains("resume")
        || lower.contains("go ahead")
        || lower.contains("keep going")
        || lower.contains("yes")
        || lower.contains("done")
}

/// Deterministic viewport scroll & zoom state tracked across a multi-step task.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ViewportState {
    /// Net vertical wheel notches from load (negative = scrolled down, positive = up).
    pub scroll_net_y: i32,
    /// True once a downward scroll stops moving content pixels.
    pub hit_bottom: bool,
    /// True once an upward scroll stops moving content pixels or `Home` was pressed.
    pub hit_top: bool,
    /// Net browser zoom steps (`-1` = one zoom-out, `+1` = one zoom-in).
    pub zoom_steps: i32,
}

impl ViewportState {
    /// Update viewport state after one step completes.
    pub fn apply_step(
        &mut self,
        had_page_transition: bool,
        step_dsl_log: &[String],
        visual_moved: bool,
    ) {
        if had_page_transition {
            self.scroll_net_y = 0;
            self.hit_bottom = false;
            self.hit_top = false;
            return;
        }
        let mut last_scroll_dy: Option<i32> = None;
        for op in step_dsl_log {
            if let Some(rest) = op.strip_prefix("S ") {
                if let Some(dy_s) = rest.split_whitespace().nth(1)
                    && let Ok(dy) = dy_s.parse::<i32>()
                {
                    self.scroll_net_y = (self.scroll_net_y + dy).clamp(-200, 200);
                    last_scroll_dy = Some(dy);
                }
            } else if let Some(chord) = op.strip_prefix("K ") {
                let c = chord.trim().to_ascii_lowercase();
                if matches!(
                    c.as_str(),
                    "primarymod+minus" | "ctrl+minus" | "primarymod+-" | "ctrl+-"
                ) {
                    self.zoom_steps = (self.zoom_steps - 1).clamp(-5, 5);
                } else if matches!(
                    c.as_str(),
                    "primarymod+plus"
                        | "ctrl+plus"
                        | "primarymod+="
                        | "ctrl+="
                        | "primarymod+equal"
                ) {
                    self.zoom_steps = (self.zoom_steps + 1).clamp(-5, 5);
                } else if matches!(c.as_str(), "primarymod+0" | "ctrl+0") {
                    self.zoom_steps = 0;
                } else if c == "home" {
                    self.scroll_net_y = 0;
                    self.hit_top = true;
                    self.hit_bottom = false;
                }
            }
        }
        if let Some(dy) = last_scroll_dy {
            if !visual_moved {
                if dy < 0 {
                    self.hit_bottom = true;
                } else if dy > 0 {
                    self.hit_top = true;
                    self.scroll_net_y = 0;
                }
            } else {
                self.hit_bottom = false;
                self.hit_top = false;
            }
        }
    }

    /// Format a concise, example-free `Viewport:` line for the next observation prompt.
    pub fn format_line(&self, modal_clipped: bool, thumb_pct: Option<u8>) -> String {
        let scroll_desc = if self.hit_bottom {
            format!(
                "AT BOTTOM (net {} notches; reached end of scrollable area)",
                self.scroll_net_y
            )
        } else if self.hit_top || (self.scroll_net_y == 0 && thumb_pct.is_none()) {
            "at top (0 notches — more content may exist further down)".to_string()
        } else if self.scroll_net_y < 0 {
            format!(
                "down ~{} notches from top (more content below — keep scrolling down until AT BOTTOM to explore the full page, or scroll up to return)",
                -self.scroll_net_y
            )
        } else {
            format!("up ~{} notches from start", self.scroll_net_y)
        };
        let thumb_desc = thumb_pct
            .map(|p| format!(" • scrollbar≈{p}%"))
            .unwrap_or_default();
        let zoom_desc = match self.zoom_steps.cmp(&0) {
            std::cmp::Ordering::Less => {
                format!(
                    "zoomed out ({} steps; reset zoom to return)",
                    self.zoom_steps
                )
            }
            std::cmp::Ordering::Greater => {
                format!(
                    "zoomed in (+{} steps; reset zoom to return)",
                    self.zoom_steps
                )
            }
            std::cmp::Ordering::Equal => {
                "default (can zoom out if content is clipped/crowded, or zoom in for tiny targets)"
                    .to_string()
            }
        };
        let clip_desc = if modal_clipped {
            " | clipped at bottom — scroll container or zoom out"
        } else {
            ""
        };
        format!("Viewport: scroll={scroll_desc}{thumb_desc} | zoom={zoom_desc}{clip_desc}")
    }
}

/// Extract a compact page/window group label (e.g. `firefox-esr: Pune to Bengaluru Bus`)
/// from a `snapshot_for_llm()` block so multi-step history groups actions by the
/// actual page/view they ran on.
pub fn extract_page_label(os_snapshot: &str) -> String {
    let Some(focused) = os_snapshot
        .lines()
        .find_map(|l| l.strip_prefix("focused: "))
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return "desktop".to_string();
    };
    let (app, title) = match focused.split_once('|') {
        Some((a, t)) => (a.trim(), t.trim()),
        None => (focused, ""),
    };
    if app.eq_ignore_ascii_case("unknown")
        && (title.is_empty() || title.eq_ignore_ascii_case("unknown"))
    {
        return "desktop".to_string();
    }
    let clean_title = title
        .strip_suffix(" — Mozilla Firefox")
        .or_else(|| title.strip_suffix(" - Mozilla Firefox"))
        .or_else(|| title.strip_suffix(" - Google Chrome"))
        .or_else(|| title.strip_suffix(" - Chromium"))
        .unwrap_or(title)
        .trim();
    let label = if clean_title.is_empty() || clean_title.eq_ignore_ascii_case("unknown") {
        app.to_string()
    } else if app.is_empty() || app.eq_ignore_ascii_case("unknown") {
        clean_title.to_string()
    } else {
        format!("{app}: {clean_title}")
    };
    truncate_chars(&label, 48)
}

/// Build one concise, bounded `step_history` entry tagged with its active page/window
/// label so older steps can later be deterministically grouped and summarized by page.
pub fn compact_step_entry(
    step_num: usize,
    page_label: &str,
    step_dsl_log: &[String],
    step_summaries: &[String],
) -> String {
    let page = if page_label.trim().is_empty() {
        "desktop"
    } else {
        page_label.trim()
    };
    let ops_part = if step_dsl_log.is_empty() {
        String::new()
    } else if step_dsl_log.len() <= 6 {
        step_dsl_log.join(", ")
    } else {
        format!(
            "{} (+{} more)",
            step_dsl_log[..5].join(", "),
            step_dsl_log.len() - 5
        )
    };
    // Filter out redundant boilerplate (`4 ops`, `continue after 500ms: ...`) while
    // preserving meaningful tool outcomes (`opened https://...`, `EXECUTION NOT COMPLETED`).
    let mut notes: Vec<String> = Vec::new();
    for s in step_summaries {
        let t = s.trim();
        if t.is_empty()
            || t.starts_with("continue after ")
            || (t.ends_with(" ops") && t.split_whitespace().count() == 2)
        {
            continue;
        }
        notes.push(truncate_chars(t, 120));
    }
    let body = match (ops_part.is_empty(), notes.is_empty()) {
        (false, true) => ops_part,
        (true, false) => notes.join(" | "),
        (false, false) => format!("{ops_part} ({})", notes.join(" | ")),
        (true, true) => "noop".to_string(),
    };
    format!("Step {step_num} [{page}]: {body}")
}

/// Format multi-step history into a bounded, page-grouped summary:
/// - Steps older than `max_recent` are collapsed by contiguous `[page]` group into
///   one concise plain-text summary line per visited page/view (no stale raw coords).
/// - The newest `max_recent` steps are grouped under their `[page]` headers with
///   concrete ops and visual effects so the model has full precision on the live view.
pub fn format_grouped_step_history(history: &[String], max_recent: usize) -> String {
    if history.is_empty() {
        return "- (none yet)".to_string();
    }
    let keep = max_recent.max(1);
    let split = history.len().saturating_sub(keep);
    let older = &history[..split];
    let recent = &history[split..];

    let mut out = String::new();
    if !older.is_empty() {
        // Group older entries by contiguous page label.
        let mut groups: Vec<(String, Vec<(usize, &str)>)> = Vec::new();
        for (idx, line) in older.iter().enumerate() {
            let (step_no, page, body) = parse_history_line(line, idx + 1);
            if let Some(last) = groups.last_mut()
                && last.0 == page
            {
                last.1.push((step_no, body));
            } else {
                groups.push((page.to_string(), vec![(step_no, body)]));
            }
        }
        let max_groups = 6usize;
        let skip_groups = groups.len().saturating_sub(max_groups);
        out.push_str("Earlier pages (compact summary):\n");
        if skip_groups > 0 {
            out.push_str(&format!(
                "- ({skip_groups} earlier page group(s) omitted)\n"
            ));
        }
        for (page, items) in &groups[skip_groups..] {
            let first_s = items.first().map(|(n, _)| *n).unwrap_or(1);
            let last_s = items.last().map(|(n, _)| *n).unwrap_or(first_s);
            let range = if first_s == last_s {
                format!("Step {first_s}")
            } else {
                format!("Steps {first_s}-{last_s} ({} steps)", items.len())
            };
            let summary = summarize_page_group(items);
            out.push_str(&format!("- [{page}] {range}: {summary}\n"));
        }
        out.push_str("Recent steps:\n");
    }

    let mut last_page: Option<&str> = None;
    for (idx, line) in recent.iter().enumerate() {
        let (step_no, page, body) = parse_history_line(line, split + idx + 1);
        if last_page != Some(page) {
            out.push_str(&format!("Page [{page}]:\n"));
            last_page = Some(page);
        }
        out.push_str(&format!("  - Step {step_no}: {body}\n"));
    }
    out.trim_end().to_string()
}

/// Produce a bounded, loop-safe assistant turn string for `chain_turns` so a
/// degenerated 1,500-token repetition output can never poison subsequent steps.
pub fn compact_assistant_turn(
    step_dsl_log: &[String],
    step_summaries: &[String],
    active_plan: Option<&str>,
    next_note: Option<&str>,
    raw: &str,
) -> String {
    let trimmed = raw.trim();
    if !trimmed.is_empty() && trimmed.len() <= 500 && trimmed.lines().count() <= 14 {
        return trimmed.to_string();
    }
    let mut lines: Vec<String> = Vec::new();
    for op in step_dsl_log.iter().take(12) {
        lines.push(op.clone());
    }
    if lines.is_empty() {
        for s in step_summaries.iter().take(3) {
            let t = s.trim();
            if !t.is_empty() && !t.starts_with("continue after ") {
                lines.push(truncate_chars(t, 120));
            }
        }
    }
    if let Some(p) = active_plan.filter(|p| !p.trim().is_empty()) {
        lines.push(format!("PLAN {}", truncate_chars(p.trim(), 160)));
    }
    if let Some(n) = next_note.filter(|n| !n.trim().is_empty()) {
        lines.push(format!("NEXT {}", truncate_chars(n.trim(), 160)));
    }
    if lines.is_empty() {
        truncate_chars(trimmed, 300)
    } else {
        truncate_chars(&lines.join("\n"), 500)
    }
}

fn parse_history_line(line: &str, fallback_step: usize) -> (usize, &str, &str) {
    if let Some(rest) = line.strip_prefix("Step ")
        && let Some((num_s, after_num)) = rest.split_once(' ')
        && let Ok(num) = num_s.trim_end_matches(':').parse::<usize>()
    {
        if let Some(after_open) = after_num.strip_prefix('[')
            && let Some((page, body)) = after_open.split_once("]: ")
        {
            return (num, page, body);
        }
        return (num, "page", after_num.trim_start_matches(": "));
    }
    (fallback_step, "page", line)
}

fn summarize_page_group(items: &[(usize, &str)]) -> String {
    let mut opened: Vec<String> = Vec::new();
    let mut typed: Vec<String> = Vec::new();
    let mut clicks = 0usize;
    let mut scrolls = 0usize;
    let mut aborted = 0usize;
    let mut transitioned = false;

    for &(_, body) in items {
        let lower = body.to_ascii_lowercase();
        if lower.contains("view transition") {
            transitioned = true;
        }
        if lower.contains("execution not completed") || lower.contains("aborted") {
            aborted += 1;
        }
        if let Some(idx) = body.find("opened ") {
            let url = body[idx + 7..]
                .split_whitespace()
                .next()
                .unwrap_or("")
                .trim_end_matches(&[')', ',', '.'][..]);
            if !url.is_empty() && !opened.iter().any(|u| u == url) && opened.len() < 2 {
                opened.push(url.to_string());
            }
        }
        // Extract ops section before any `(` summary or `->` visual effect.
        let ops_part = body
            .split(" -> ")
            .next()
            .unwrap_or(body)
            .split(" (")
            .next()
            .unwrap_or(body);
        for tok in ops_part.split(", ") {
            let t = tok.trim();
            if let Some(val) = t.strip_prefix("T ") {
                let v = truncate_chars(val.trim(), 28);
                if !v.is_empty() && !typed.iter().any(|x| x == &v) && typed.len() < 4 {
                    typed.push(v);
                }
            } else if t.starts_with("C ") || t.starts_with("D ") || t.starts_with("R ") {
                clicks += 1;
            } else if t.starts_with("S ") {
                scrolls += 1;
            }
        }
    }

    let mut parts: Vec<String> = Vec::new();
    if !opened.is_empty() {
        parts.push(format!("opened {}", opened.join(", ")));
    }
    if !typed.is_empty() {
        let quoted: Vec<String> = typed.iter().map(|s| format!("\"{s}\"")).collect();
        parts.push(format!("typed {}", quoted.join(", ")));
    }
    if clicks > 0 {
        parts.push(format!("{clicks} click(s)"));
    }
    if scrolls > 0 {
        parts.push(format!("{scrolls} scroll(s)"));
    }
    if aborted > 0 {
        parts.push(format!("{aborted} incomplete"));
    }
    if parts.is_empty() {
        parts.push("navigated/interacted".to_string());
    }
    if transitioned {
        parts.push("-> view transition".to_string());
    }
    parts.join("; ")
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

/// Inputs to the deterministic step-continuation policy.
pub struct ContinuationInput<'a> {
    pub step: usize,
    pub max_steps: usize,
    pub explicit_continue: Option<(u64, Option<String>)>,
    pub saw_noop_tool: bool,
    pub step_say_count: usize,
    pub had_page_transition: bool,
    pub step_dsl_log: &'a [String],
    pub active_plan: Option<&'a str>,
    pub pending_next_note: Option<&'a str>,
    pub original_goal: &'a str,
}

/// Returns whether a step is pure viewport adjustment (zoom/scroll/hover/wait only).
pub fn is_viewport_only_ops(ops: &[String]) -> bool {
    !ops.is_empty()
        && ops.iter().all(|d| {
            d.starts_with("S ")
                || d.starts_with("M ")
                || d.starts_with("W ")
                || d.strip_prefix("K ").is_some_and(|c| {
                    let k = c.trim().to_ascii_lowercase();
                    matches!(
                        k.as_str(),
                        "primarymod+minus"
                            | "ctrl+minus"
                            | "primarymod+-"
                            | "ctrl+-"
                            | "primarymod+plus"
                            | "ctrl+plus"
                            | "primarymod+="
                            | "ctrl+="
                            | "primarymod+0"
                            | "ctrl+0"
                            | "home"
                    )
                })
        })
}

/// Deterministic continuation decision for a completed step:
/// - Always honors explicit `NEXT` / `continue` (even if the step also emitted `SAY`
///   narration while acting).
/// - Prevents compact VLMs from prematurely dropping multi-step workflows when they
///   omit `NEXT` on an intermediate navigation/click/viewport step.
/// - Cleanly stops on explicit `NOOP` or terminal `SAY` (without `NEXT` and without
///   actions), allowing the caller to snapshot [`PausedTaskState`].
pub fn decide_continuation(inp: &ContinuationInput<'_>) -> Option<(u64, Option<String>)> {
    if inp.step + 1 >= inp.max_steps {
        return None;
    }
    if inp.explicit_continue.is_some() {
        return inp.explicit_continue.clone();
    }
    if inp.saw_noop_tool {
        return None;
    }
    let did_step_work = !inp.step_dsl_log.is_empty() || inp.had_page_transition;
    // A pure `SAY` with no UI actions and no explicit `NEXT` pauses for the user
    // (or reports completion). However, `SAY` paired with active UI/nav work in an
    // unfinished chain is live narration and should NOT break the chain!
    if inp.step_say_count > 0 && !did_step_work {
        return None;
    }
    let has_unfinished_chain = inp.active_plan.is_some()
        || inp.pending_next_note.is_some()
        || (inp.step == 0
            && inp.had_page_transition
            && inp.original_goal.split_whitespace().count() >= 5);
    let viewport_only_mid_chain =
        (inp.step > 0 || inp.pending_next_note.is_some()) && is_viewport_only_ops(inp.step_dsl_log);

    if did_step_work && (has_unfinished_chain || viewport_only_mid_chain) {
        let wait_ms = if inp.had_page_transition { 1500 } else { 400 };
        let note = inp
            .pending_next_note
            .map(str::to_string)
            .or_else(|| inp.active_plan.map(str::to_string))
            .or_else(|| Some(inp.original_goal.to_string()));
        return Some((wait_ms, note));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::{self, PlannerTool};
    use serde_json::Value;

    /// Offline deterministic replay test suite backed by `tests/fixtures/agent_scenarios.json`.
    /// Runs every historical failure mode we hit in `< 20 ms` at `$0` with zero live LLM calls.
    #[test]
    fn offline_scenario_dataset_replay() {
        let raw = include_str!("../tests/fixtures/agent_scenarios.json");
        let suite: Value = serde_json::from_str(raw).expect("valid agent_scenarios.json");
        let scenarios = suite["scenarios"].as_array().expect("scenarios array");
        assert!(
            scenarios.len() >= 10,
            "expected at least 10 regression scenarios"
        );

        for sc in scenarios {
            let id = sc["id"].as_str().unwrap();
            let goal = sc["goal"].as_str().unwrap();
            let mut active_plan: Option<String> = None;
            let mut memos: Vec<String> = Vec::new();
            let mut pending_next: Option<String> = None;
            let mut vp = ViewportState::default();

            let steps = sc["steps"].as_array().unwrap();
            for (idx, st) in steps.iter().enumerate() {
                let model_out = st["model_output"].as_str().unwrap();
                let parsed = tools::parse_tool_calls_with_hud(model_out, &[]).unwrap_or_default();
                if let Some(p) = tools::extract_step_plan(model_out) {
                    active_plan = Some(p);
                }
                if let Some(m) = tools::extract_step_memo(model_out)
                    && !memos.contains(&m)
                {
                    memos.push(m);
                }

                let mut explicit_continue = None;
                let mut saw_noop = false;
                let mut say_count = 0usize;
                let mut had_nav = false;
                let mut dsl_log: Vec<String> = Vec::new();
                for call in &parsed {
                    match call {
                        PlannerTool::Continue { wait_ms, note } => {
                            explicit_continue = Some((*wait_ms, note.clone()));
                        }
                        PlannerTool::Noop => saw_noop = true,
                        PlannerTool::Say { .. } => say_count += 1,
                        PlannerTool::OpenUrl { .. }
                        | PlannerTool::SwitchOrLaunch { .. }
                        | PlannerTool::SwitchDesktop { .. } => had_nav = true,
                        PlannerTool::RawActions { actions, .. } => {
                            for a in actions {
                                dsl_log.push(a.to_dsl());
                            }
                        }
                        _ => {}
                    }
                }

                let cont = decide_continuation(&ContinuationInput {
                    step: idx,
                    max_steps: 20,
                    explicit_continue,
                    saw_noop_tool: saw_noop,
                    step_say_count: say_count,
                    had_page_transition: had_nav,
                    step_dsl_log: &dsl_log,
                    active_plan: active_plan.as_deref(),
                    pending_next_note: pending_next.as_deref(),
                    original_goal: goal,
                });

                if let Some(exp_cont) = st["expect_continue"].as_bool() {
                    assert_eq!(
                        cont.is_some(),
                        exp_cont,
                        "scenario '{id}' step {idx}: expected continue={exp_cont}, got {cont:?} (parsed={parsed:?})"
                    );
                }
                if let Some(exp_ops) = st["expect_dsl"].as_array() {
                    let expected: Vec<String> = exp_ops
                        .iter()
                        .map(|v| v.as_str().unwrap().to_string())
                        .collect();
                    assert_eq!(
                        dsl_log, expected,
                        "scenario '{id}' step {idx}: DSL mismatch"
                    );
                }
                if let Some(exp_say) = st["expect_say"].as_bool() {
                    assert_eq!(
                        say_count > 0,
                        exp_say,
                        "scenario '{id}' step {idx}: say mismatch"
                    );
                }
                if let Some(exp_plan_sub) = st["expect_plan_contains"].as_str() {
                    assert!(
                        active_plan
                            .as_deref()
                            .is_some_and(|p| p.contains(exp_plan_sub)),
                        "scenario '{id}' step {idx}: plan {active_plan:?} missing {exp_plan_sub:?}"
                    );
                }
                if let Some(exp_memo_sub) = st["expect_memo_contains"].as_str() {
                    assert!(
                        memos.iter().any(|m| m.contains(exp_memo_sub)),
                        "scenario '{id}' step {idx}: memos {memos:?} missing {exp_memo_sub:?}"
                    );
                }

                let visual_moved = st["visual_moved"].as_bool().unwrap_or(true);
                vp.apply_step(had_nav, &dsl_log, visual_moved);
                if let Some(exp_vp_sub) = st["expect_viewport_contains"].as_str() {
                    let line = vp.format_line(false, None);
                    assert!(
                        line.contains(exp_vp_sub),
                        "scenario '{id}' step {idx}: viewport '{line}' missing '{exp_vp_sub}'"
                    );
                }
                if let Some(forbid_vp) = st["forbid_viewport_contains"].as_str() {
                    let line = vp.format_line(false, None);
                    assert!(
                        !line.contains(forbid_vp),
                        "scenario '{id}' step {idx}: viewport '{line}' must NOT contain '{forbid_vp}'"
                    );
                }

                pending_next = cont.and_then(|(_, n)| n);
            }
        }
    }

    #[test]
    fn paused_task_resumes_on_followup_and_resets_on_new_command() {
        let now = Instant::now();
        let paused = PausedTaskState {
            original_goal: "Find AC sleeper buses from Pune to Bengaluru on 15 Jan 2027".into(),
            active_plan: Some("1. Open buses 2. Filter AC sleeper 3. Pick cheapest".into()),
            chain_memos: vec!["Found 3 buses under 1400".into()],
            step_history: vec!["Step 1: [OPEN https://example.com]".into()],
            last_say: "Should I pick the 1199 INR lower berth?".into(),
            paused_at: now,
        };
        assert!(should_resume_paused_task(&paused, "yes", now));
        assert!(should_resume_paused_task(&paused, "ok go ahead", now));
        assert!(should_resume_paused_task(
            &paused,
            "pick the second one",
            now
        ));
        assert!(!should_resume_paused_task(
            &paused,
            "open youtube and play music",
            now
        ));
        assert!(!should_resume_paused_task(
            &paused,
            "yes",
            now + Duration::from_secs(200)
        ));
        let prefix = paused.format_resume_prefix("yes");
        assert!(prefix.contains("Resuming paused task"));
        assert!(prefix.contains("Active plan checklist"));
        assert!(prefix.contains("Found 3 buses under 1400"));
        assert!(prefix.ends_with("User follow-up: yes"));
    }

    #[test]
    fn groups_and_compacts_long_step_history_by_page() {
        assert_eq!(
            extract_page_label(
                "focused: firefox-esr | Pune to Bengaluru Bus - Mozilla Firefox\nwindows: 1"
            ),
            "firefox-esr: Pune to Bengaluru Bus"
        );
        assert_eq!(extract_page_label("focused: unknown | unknown"), "desktop");

        let mut hist = Vec::new();
        hist.push(format!(
            "{} -> changed 92% of screen (view transition)",
            compact_step_entry(
                1,
                "desktop",
                &[],
                &[
                    "opened https://www.redbus.in in browser".into(),
                    "continue after 1500ms: search".into()
                ]
            )
        ));
        for s in 2..=14 {
            let ops = if s == 2 {
                vec![
                    "C 150 650".into(),
                    "T Pune".into(),
                    "C 350 650".into(),
                    "T Bengaluru".into(),
                ]
            } else {
                vec!["C 550 480".into(), "W 1000".into()]
            };
            let ve = if s == 14 {
                "changed 84% of screen (view transition)"
            } else {
                "changed 10% of screen"
            };
            hist.push(format!(
                "{} -> {ve}",
                compact_step_entry(
                    s,
                    "firefox-esr: Bus Booking Online",
                    &ops,
                    &["2 ops".into()]
                )
            ));
        }
        for s in 15..=29 {
            hist.push(format!(
                "{} -> visual: NONE",
                compact_step_entry(
                    s,
                    "firefox-esr: Pune to Bengaluru Bus",
                    &["C 100 830".into(), "W 1000".into()],
                    &["2 ops".into()]
                )
            ));
        }

        let formatted = format_grouped_step_history(&hist, 6);
        assert!(formatted.contains("Earlier pages (compact summary):"));
        assert!(formatted.contains("[desktop] Step 1: opened https://www.redbus.in"));
        assert!(formatted.contains(
            "[firefox-esr: Bus Booking Online] Steps 2-14 (13 steps): typed \"Pune\", \"Bengaluru\""
        ));
        assert!(formatted.contains("-> view transition"));
        assert!(formatted.contains("Page [firefox-esr: Pune to Bengaluru Bus]:"));
        assert!(formatted.contains("Step 29: C 100 830, W 1000 -> visual: NONE"));
        // Stale homepage raw coordinates must NOT leak into the Step-30 prompt.
        assert!(!formatted.contains("C 150 650"));
        assert!(!formatted.contains("C 550 480"));
        assert!(
            formatted.len() < 1200,
            "formatted history too large: {} bytes",
            formatted.len()
        );
    }

    #[test]
    fn compacts_oversized_degenerated_assistant_turn() {
        let short = "C 150 400\nT Pune\nNEXT pick Pune";
        assert_eq!(compact_assistant_turn(&[], &[], None, None, short), short);

        let giant = "C 500 740\nW 1000\n".repeat(120);
        let compact = compact_assistant_turn(
            &["C 500 740".into(), "W 1000".into()],
            &[],
            Some("1. Filter AC sleeper"),
            Some("Select lower berth"),
            &giant,
        );
        assert!(compact.len() <= 500);
        assert!(compact.contains("C 500 740"));
        assert!(compact.contains("PLAN 1. Filter AC sleeper"));
        assert!(compact.contains("NEXT Select lower berth"));
    }
}
