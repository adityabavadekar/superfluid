//! Model output parsers (`PlannerTool` and streaming `"ops"` extraction).

use crate::json_repair;
use crate::ui_snapshot::HudTarget;
use serde_json::Value;
use superfluid_protocol::dsl::{Action, COORD_MAX};

#[allow(unused_imports)]
pub use crate::prompts::UNIFIED_SYSTEM as UNIFIED_AGENT_PROMPT;

/// Semantic tool or input batch parsed from model output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlannerTool {
    SwitchOrLaunch {
        app: String,
        window_id: Option<String>,
    },
    SwitchDesktop {
        target: String,
    },
    OpenUrl {
        url: String,
        browser: Option<String>,
    },
    OpenLauncher,
    Key {
        chord: String,
    },
    Type {
        text: String,
    },
    Scroll {
        direction: String,
    },
    Wait {
        ms: u64,
    },
    Click {
        x: u16,
        y: u16,
    },
    DoubleClick {
        x: u16,
        y: u16,
    },
    RightClick {
        x: u16,
        y: u16,
    },
    Drag {
        x1: u16,
        y1: u16,
        x2: u16,
        y2: u16,
    },
    /// Compact DSL batch (`{"ops":["C x y",...]}`).
    RawActions {
        actions: Vec<Action>,
        plan: Option<String>,
    },
    RunCmd {
        cmd: String,
    },
    /// Re-observe and continue remaining sub-tasks in the next step.
    Continue {
        wait_ms: u64,
        note: Option<String>,
    },
    Say {
        text: String,
    },
    Noop,
}

/// Incremental SSE parser that emits each completed `"ops"`/`"actions"` string as an [`Action`].
#[derive(Debug, Default)]
pub struct StreamingJsonOpsParser {
    buf: String,
    scan_pos: usize,
    state: StreamOpsState,
    emitted: usize,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum StreamOpsState {
    #[default]
    SeekingKey,
    ExpectColon,
    ExpectBracket,
    InArray,
    Done,
}

impl StreamingJsonOpsParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of actions already emitted incrementally during this stream.
    #[cfg(test)]
    pub fn emitted_count(&self) -> usize {
        self.emitted
    }

    /// Feed the next SSE chunk and return any newly completed [`Action`]s.
    pub fn push(&mut self, chunk: &str, hud: &[HudTarget]) -> Vec<Action> {
        if self.state == StreamOpsState::Done || chunk.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(chunk);
        let mut out = Vec::new();
        loop {
            match self.state {
                StreamOpsState::SeekingKey => {
                    let bytes = self.buf.as_bytes();
                    let Some(rel) = bytes[self.scan_pos..]
                        .iter()
                        .position(|&b| b == b'"' || b == b'\'')
                    else {
                        self.scan_pos = bytes.len();
                        break;
                    };
                    let q_pos = self.scan_pos + rel;
                    let q = bytes[q_pos];
                    let Some(end_q) = find_closing_quote(bytes, q_pos + 1, q) else {
                        self.scan_pos = q_pos;
                        break;
                    };
                    let key = &self.buf[q_pos + 1..end_q];
                    self.scan_pos = end_q + 1;
                    if key == "ops" || key == "actions" {
                        self.state = StreamOpsState::ExpectColon;
                    }
                }
                StreamOpsState::ExpectColon => {
                    self.skip_ws();
                    let bytes = self.buf.as_bytes();
                    if self.scan_pos >= bytes.len() {
                        break;
                    }
                    if bytes[self.scan_pos] == b':' {
                        self.scan_pos += 1;
                        self.state = StreamOpsState::ExpectBracket;
                    } else {
                        self.state = StreamOpsState::SeekingKey;
                    }
                }
                StreamOpsState::ExpectBracket => {
                    self.skip_ws();
                    let bytes = self.buf.as_bytes();
                    if self.scan_pos >= bytes.len() {
                        break;
                    }
                    if bytes[self.scan_pos] == b'[' {
                        self.scan_pos += 1;
                        self.state = StreamOpsState::InArray;
                    } else {
                        self.state = StreamOpsState::SeekingKey;
                    }
                }
                StreamOpsState::InArray => {
                    self.skip_ws_and_commas();
                    let bytes = self.buf.as_bytes();
                    if self.scan_pos >= bytes.len() {
                        break;
                    }
                    let b = bytes[self.scan_pos];
                    if b == b']' {
                        self.scan_pos += 1;
                        self.state = StreamOpsState::Done;
                        break;
                    }
                    if b == b'"' || b == b'\'' {
                        match extract_delimited_string(&self.buf, self.scan_pos, false) {
                            DelimitedStr::Complete {
                                raw_inner,
                                next_pos,
                            } => {
                                let unescaped = unescape_json_fragment(&raw_inner);
                                if let Some(act) = resolve_hud_op(&unescaped, hud) {
                                    self.emitted += 1;
                                    out.push(act);
                                }
                                self.scan_pos = next_pos;
                            }
                            DelimitedStr::NeedMore => break,
                            DelimitedStr::Abort => {
                                self.state = StreamOpsState::Done;
                                break;
                            }
                        }
                    } else if b == b'{' {
                        // Accept brace-wrapped op strings `{"C x y"}`; defer structured tool objects to post-EOF.
                        let mut p = self.scan_pos + 1;
                        while p < bytes.len() && bytes[p].is_ascii_whitespace() {
                            p += 1;
                        }
                        if p >= bytes.len() {
                            break;
                        }
                        if bytes[p] != b'"' && bytes[p] != b'\'' {
                            self.state = StreamOpsState::Done;
                            break;
                        }
                        match extract_delimited_string(&self.buf, p, true) {
                            DelimitedStr::Complete {
                                raw_inner,
                                next_pos,
                            } => {
                                let unescaped = unescape_json_fragment(&raw_inner);
                                if let Some(act) = resolve_hud_op(&unescaped, hud) {
                                    self.emitted += 1;
                                    out.push(act);
                                }
                                self.scan_pos = next_pos;
                            }
                            DelimitedStr::NeedMore => break,
                            DelimitedStr::Abort => {
                                self.state = StreamOpsState::Done;
                                break;
                            }
                        }
                    } else {
                        self.state = StreamOpsState::Done;
                        break;
                    }
                }
                StreamOpsState::Done => break,
            }
        }
        out
    }

    fn skip_ws(&mut self) {
        let bytes = self.buf.as_bytes();
        while self.scan_pos < bytes.len() && bytes[self.scan_pos].is_ascii_whitespace() {
            self.scan_pos += 1;
        }
    }

    fn skip_ws_and_commas(&mut self) {
        let bytes = self.buf.as_bytes();
        while self.scan_pos < bytes.len()
            && (bytes[self.scan_pos].is_ascii_whitespace() || bytes[self.scan_pos] == b',')
        {
            self.scan_pos += 1;
        }
    }
}

enum DelimitedStr {
    Complete { raw_inner: String, next_pos: usize },
    NeedMore,
    Abort,
}

fn find_closing_quote(bytes: &[u8], mut i: usize, q: u8) -> Option<usize> {
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i += 2;
            continue;
        }
        if bytes[i] == q {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Reads a quoted string starting at `q_pos` once its closing quote is followed by a delimiter.
fn extract_delimited_string(buf: &str, q_pos: usize, brace_wrapped: bool) -> DelimitedStr {
    let bytes = buf.as_bytes();
    let q = bytes[q_pos];
    let mut search = q_pos + 1;
    while let Some(end_q) = find_closing_quote(bytes, search, q) {
        let mut after = end_q + 1;
        while after < bytes.len() && bytes[after].is_ascii_whitespace() {
            after += 1;
        }
        if after >= bytes.len() {
            return DelimitedStr::NeedMore;
        }
        let delim = bytes[after];
        if brace_wrapped {
            if delim == b'}' {
                return DelimitedStr::Complete {
                    raw_inner: buf[q_pos + 1..end_q].to_string(),
                    next_pos: after + 1,
                };
            }
            if delim == b':' {
                return DelimitedStr::Abort;
            }
        } else if delim == b',' || delim == b']' {
            return DelimitedStr::Complete {
                raw_inner: buf[q_pos + 1..end_q].to_string(),
                next_pos: end_q + 1,
            };
        }
        // Unescaped inner quote inside string literal; keep searching.
        search = end_q + 1;
    }
    DelimitedStr::NeedMore
}

fn unescape_json_fragment(raw: &str) -> String {
    if !raw.contains('\\') {
        return raw.to_string();
    }
    if let Ok(s) = serde_json::from_str::<String>(&format!("\"{raw}\"")) {
        return s;
    }
    raw.replace("\\\"", "\"")
        .replace("\\'", "'")
        .replace("\\\\", "\\")
        .replace("\\n", "\n")
        .replace("\\t", "\t")
}

/// Parses JSON tool objects or arrays from model output.
#[allow(dead_code)]
pub fn parse_tool_calls(raw: &str) -> Option<Vec<PlannerTool>> {
    parse_tool_calls_with_hud(raw, &[])
}

/// Parses tool calls with JSON repair, HUD `#id` resolution, Zero-JSON 1-line verbs, and last-resort op salvage.
pub fn parse_tool_calls_with_hud(raw: &str, hud: &[HudTarget]) -> Option<Vec<PlannerTool>> {
    let trimmed = raw.trim();
    if !trimmed.starts_with('{') && !trimmed.starts_with('[') && !trimmed.starts_with("```") {
        let dsl = parse_dsl_tool_calls(trimmed, hud);
        if !dsl.is_empty() {
            return Some(dsl);
        }
    }
    let mut out = Vec::new();
    for val in json_repair::parse_repaired_values(raw) {
        out.extend(parse_value_tools(&val, hud));
    }
    if !out.is_empty() {
        return Some(out);
    }
    let dsl = parse_dsl_tool_calls(trimmed, hud);
    if !dsl.is_empty() {
        return Some(dsl);
    }

    let salvaged = salvage_ops_from_mangled(raw, hud);
    (!salvaged.is_empty()).then_some(salvaged)
}

/// Parses Zero-JSON 1-line verb responses (`OPEN`, `APP`, `DESK`, `CMD`, `SAY`, `NOOP`, `NEXT`,
/// and compact UI ops `C/D/R/M/G/K/T/W/S`).
/// Guard against LLM token-repetition degeneration loops (e.g. emitting
/// `C 500 740 / W 1000` 144 times in a single step, flooding the client queue).
/// Truncates 1-op/2-op cycles after 2 repeats and caps any non-canvas step to
/// 16 ops (24 ops when canvas drags are present).
fn sanitize_degenerated_ops(mut acts: Vec<Action>) -> Vec<Action> {
    let has_drag = acts.iter().any(|a| matches!(a, Action::Drag { .. }));
    let cap = if has_drag { 24 } else { 16 };
    let mut clean: Vec<Action> = Vec::with_capacity(acts.len().min(cap));
    let mut dsls: Vec<String> = Vec::with_capacity(acts.len().min(cap));
    for act in acts.drain(..) {
        if clean.len() >= cap {
            break;
        }
        let d = act.to_dsl();
        // Allow up to 3 identical scrolls/keys, but break any 1-op or 2-op click/wait cycle.
        let n = dsls.len();
        let is_click_or_wait = matches!(
            act,
            Action::Click { .. }
                | Action::DoubleClick { .. }
                | Action::RightClick { .. }
                | Action::Wait { .. }
        );
        if is_click_or_wait {
            let repeat_1 = n >= 2 && dsls[n - 1] == d && dsls[n - 2] == d;
            let repeat_2 =
                n >= 4 && dsls[n - 2] == d && dsls[n - 4] == d && dsls[n - 1] == dsls[n - 3];
            if repeat_1 || repeat_2 {
                break;
            }
        }
        dsls.push(d);
        clean.push(act);
    }
    clean
}

pub fn parse_dsl_tool_calls(raw: &str, hud: &[HudTarget]) -> Vec<PlannerTool> {
    let mut out = Vec::new();
    let mut actions = Vec::new();
    let flush_actions = |acts: &mut Vec<Action>, out: &mut Vec<PlannerTool>| {
        if !acts.is_empty() {
            let safe = sanitize_degenerated_ops(std::mem::take(acts));
            if !safe.is_empty() {
                out.push(PlannerTool::RawActions {
                    actions: safe,
                    plan: None,
                });
            }
        }
    };
    for raw_line in raw.lines() {
        let mut l = raw_line
            .trim()
            .trim_start_matches(['-', '*'])
            .trim()
            .trim_matches('`');
        if l.is_empty() {
            continue;
        }
        // Compact VLMs often emit `<op> NEXT <remaining>` on a single line; split
        // off the trailing `NEXT` clause cleanly so multi-step chaining never drops.
        let mut inline_next: Option<&str> = None;
        let upper = l.to_ascii_uppercase();
        if !upper.starts_with("NEXT")
            && !upper.starts_with("SAY ")
            && !upper.starts_with("T ")
            && !upper.starts_with("PLAN ")
            && !upper.starts_with("MEMO ")
            && let Some(pos) = l.find(" NEXT ")
        {
            inline_next = Some(l[pos + 6..].trim());
            l = l[..pos].trim();
        }
        let in_say = actions.is_empty() && matches!(out.last(), Some(PlannerTool::Say { .. }));
        let (raw_verb, rest) = match l.split_once(char::is_whitespace) {
            Some((v, r)) => (v.trim_end_matches(':'), r.trim()),
            None => (l.trim_end_matches(':'), ""),
        };
        // Inside a multi-line SAY block (e.g. prose/table lines starting with
        // "Launch window: ..." or "Next pass: ..."), only an uppercase DSL verb
        // should terminate SAY and start a new tool call.
        let verb = if in_say && raw_verb.bytes().any(|b| b.is_ascii_lowercase()) {
            String::new()
        } else {
            raw_verb.to_ascii_uppercase()
        };
        match verb.as_str() {
            "OPEN" if !rest.is_empty() => {
                flush_actions(&mut actions, &mut out);
                let url = rest
                    .trim_matches(|c| matches!(c, '<' | '>' | '"' | '\''))
                    .to_string();
                out.push(PlannerTool::OpenUrl { url, browser: None });
            }
            "APP" | "LAUNCH" if !rest.is_empty() => {
                flush_actions(&mut actions, &mut out);
                out.push(PlannerTool::SwitchOrLaunch {
                    app: rest
                        .trim_matches(|c| matches!(c, '<' | '>' | '"' | '\''))
                        .to_string(),
                    window_id: None,
                });
            }
            "DESK" | "DESKTOP" if !rest.is_empty() => {
                flush_actions(&mut actions, &mut out);
                out.push(PlannerTool::SwitchDesktop {
                    target: rest.to_ascii_lowercase(),
                });
            }
            "CMD" if !rest.is_empty() => {
                flush_actions(&mut actions, &mut out);
                out.push(PlannerTool::RunCmd {
                    cmd: rest.to_string(),
                });
            }
            "SAY" if !rest.is_empty() => {
                flush_actions(&mut actions, &mut out);
                out.push(PlannerTool::Say {
                    text: rest.to_string(),
                });
            }
            "NOOP" => {
                flush_actions(&mut actions, &mut out);
                out.push(PlannerTool::Noop);
            }
            "MEMO" | "PLAN" => {
                // Cross-step memory / plan checklist extracted separately.
            }
            "NEXT" => {
                flush_actions(&mut actions, &mut out);
                let has_nav = out.iter().any(|t| {
                    matches!(
                        t,
                        PlannerTool::OpenUrl { .. }
                            | PlannerTool::SwitchOrLaunch { .. }
                            | PlannerTool::SwitchDesktop { .. }
                    )
                });
                out.push(PlannerTool::Continue {
                    wait_ms: if has_nav { 1500 } else { 500 },
                    note: (!rest.is_empty())
                        .then(|| rest.trim_matches(|c| matches!(c, '<' | '>')).to_string()),
                });
            }
            _ => {
                if let Some(act) = resolve_hud_op(l, hud) {
                    actions.push(act);
                } else if actions.is_empty()
                    && let Some(PlannerTool::Say { text }) = out.last_mut()
                {
                    // Preserve multi-line SAY continuations (e.g. Markdown tables/lists).
                    text.push('\n');
                    text.push_str(l);
                }
            }
        }
        if let Some(next_rest) = inline_next {
            flush_actions(&mut actions, &mut out);
            let has_nav = out.iter().any(|t| {
                matches!(
                    t,
                    PlannerTool::OpenUrl { .. }
                        | PlannerTool::SwitchOrLaunch { .. }
                        | PlannerTool::SwitchDesktop { .. }
                )
            });
            out.push(PlannerTool::Continue {
                wait_ms: if has_nav { 1500 } else { 500 },
                note: (!next_rest.is_empty()).then(|| {
                    next_rest
                        .trim_matches(|c| matches!(c, '<' | '>'))
                        .to_string()
                }),
            });
        }
    }
    flush_actions(&mut actions, &mut out);
    out
}

fn resolve_hud_op(line: &str, hud: &[HudTarget]) -> Option<Action> {
    let trimmed = line.trim().trim_matches(|c| matches!(c, '{' | '}' | ';'));
    if trimmed.is_empty() {
        return None;
    }
    // HUD `#id` target reference.
    if let Some((verb, rest)) = trimmed.split_once(char::is_whitespace)
        && let Some(id_str) = rest.trim().strip_prefix('#')
        && let Ok(id) = id_str.trim().parse::<usize>()
        && let Some(t) = hud.iter().find(|h| h.id == id)
    {
        return match verb.to_ascii_lowercase().as_str() {
            "c" | "click" => Some(Action::Click { x: t.cx, y: t.cy }),
            "d" | "double_click" | "dblclick" => Some(Action::DoubleClick { x: t.cx, y: t.cy }),
            "r" | "right_click" => Some(Action::RightClick { x: t.cx, y: t.cy }),
            "m" | "move" => Some(Action::Move { x: t.cx, y: t.cy }),
            _ => None,
        };
    }
    if let Ok(Some(act)) = Action::parse_line(trimmed) {
        return Some(act);
    }
    // Relaxed verb syntax fallback (`click 100 200`, `C 100, 200`, etc.).
    let (verb_raw, rest_raw) = trimmed.split_once(|c: char| c.is_whitespace() || c == '(')?;
    let verb = verb_raw.trim().to_ascii_lowercase();
    let rest = rest_raw.trim();
    let nums = |s: &str| -> Vec<i32> {
        s.split(|c: char| !c.is_ascii_digit() && c != '-')
            .filter(|t| !t.is_empty() && *t != "-")
            .filter_map(|t| t.parse::<i32>().ok())
            .collect()
    };
    let clamp_coord =
        |v: i32| -> Option<u16> { (0..=COORD_MAX as i32).contains(&v).then_some(v as u16) };
    match verb.as_str() {
        "c" | "click" | "left_click" => {
            let n = nums(rest);
            if n.len() >= 2 {
                return Some(Action::Click {
                    x: clamp_coord(n[0])?,
                    y: clamp_coord(n[1])?,
                });
            }
        }
        "d" | "double_click" | "dblclick" => {
            let n = nums(rest);
            if n.len() >= 2 {
                return Some(Action::DoubleClick {
                    x: clamp_coord(n[0])?,
                    y: clamp_coord(n[1])?,
                });
            }
        }
        "r" | "right_click" => {
            let n = nums(rest);
            if n.len() >= 2 {
                return Some(Action::RightClick {
                    x: clamp_coord(n[0])?,
                    y: clamp_coord(n[1])?,
                });
            }
        }
        "m" | "move" => {
            let n = nums(rest);
            if n.len() >= 2 {
                return Some(Action::Move {
                    x: clamp_coord(n[0])?,
                    y: clamp_coord(n[1])?,
                });
            }
        }
        "g" | "drag" => {
            let n = nums(rest);
            if n.len() >= 4 {
                return Some(Action::Drag {
                    x1: clamp_coord(n[0])?,
                    y1: clamp_coord(n[1])?,
                    x2: clamp_coord(n[2])?,
                    y2: clamp_coord(n[3])?,
                });
            }
        }
        "s" | "scroll" => {
            let n = nums(rest);
            if n.len() >= 2 {
                return Some(Action::Scroll {
                    dx: n[0].clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                    dy: n[1].clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                });
            }
        }
        "w" | "wait" => {
            let n = nums(rest);
            if let Some(&ms) = n.first()
                && ms >= 0
            {
                return Some(Action::Wait {
                    duration_ms: (ms as u64).min(10_000),
                });
            }
        }
        "k" | "key" | "hotkey" | "press" => {
            let chord = rest.trim_matches(|c| matches!(c, ')' | '"' | '\''));
            if !chord.is_empty() {
                return Some(Action::Key {
                    chord: chord.to_string(),
                });
            }
        }
        "t" | "type" | "type_text" => {
            let text = rest.trim_matches(|c| matches!(c, ')' | '"' | '\''));
            if !text.is_empty() {
                return Some(Action::Type {
                    text: text.to_string(),
                });
            }
        }
        _ => {}
    }
    None
}

/// Extracts quoted DSL ops or `open_url` targets when JSON parsing fails.
fn salvage_ops_from_mangled(raw: &str, hud: &[HudTarget]) -> Vec<PlannerTool> {
    let mut actions = Vec::new();
    let bytes = raw.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let q = bytes[i];
        if q == b'"' || q == b'\'' {
            let start = i + 1;
            let mut j = start;
            while j < bytes.len() {
                if bytes[j] == b'\\' && j + 1 < bytes.len() {
                    j += 2;
                    continue;
                }
                if bytes[j] == q {
                    break;
                }
                j += 1;
            }
            if j > start && j - start <= 96 {
                let candidate = &raw[start..j];
                // Require canonical single-letter verb + space so prose isn't parsed as ops.
                let first = candidate.as_bytes()[0];
                let second = candidate.as_bytes().get(1).copied();
                if matches!(first, b'C' | b'D' | b'R' | b'G' | b'K' | b'W' | b'S' | b'T')
                    && second == Some(b' ')
                    && let Some(act) = resolve_hud_op(candidate, hud)
                {
                    actions.push(act);
                }
            }
            i = j + 1;
            continue;
        }
        i += 1;
    }
    if !actions.is_empty() {
        return vec![PlannerTool::RawActions {
            actions,
            plan: Some("salvaged ops".into()),
        }];
    }
    // Recover mixed tool/ops envelopes such as `{"ops":["open_url","url":"https://..."]}`.
    let lower = raw.to_ascii_lowercase();
    if (lower.contains("open_url") || lower.contains("goto_url"))
        && let Some(start) = raw.find("https://").or_else(|| raw.find("http://"))
    {
        let tail = &raw[start..];
        let end = tail
            .find(['"', '\'', ' ', ',', ']', '}', '\n', '\r'])
            .unwrap_or(tail.len());
        let url = tail[..end].trim();
        if url.len() > 8 {
            return vec![PlannerTool::OpenUrl {
                url: url.to_string(),
                browser: None,
            }];
        }
    }
    Vec::new()
}

/// Extracts optional cross-step `"plan"` text from a JSON response or `PLAN <text>` DSL line.
pub fn extract_step_plan(raw: &str) -> Option<String> {
    for line in raw.lines() {
        let l = line
            .trim()
            .trim_start_matches(['-', '*'])
            .trim()
            .trim_matches('`');
        if let Some((verb, rest)) = l.split_once(char::is_whitespace)
            && verb.trim_end_matches(':').eq_ignore_ascii_case("PLAN")
        {
            let p = rest.trim();
            if !p.is_empty() {
                return Some(p.chars().take(400).collect::<String>());
            }
        }
    }
    let pick = |v: &Value| {
        v["plan"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.chars().take(400).collect::<String>())
    };
    for val in json_repair::parse_repaired_values(raw) {
        if let Value::Object(_) = &val
            && let Some(p) = pick(&val)
        {
            return Some(p);
        }
    }
    None
}

/// Extracts optional cross-step `"memo"` text from a JSON response or `MEMO <text>` DSL line.
pub fn extract_step_memo(raw: &str) -> Option<String> {
    for line in raw.lines() {
        let l = line
            .trim()
            .trim_start_matches(['-', '*'])
            .trim()
            .trim_matches('`');
        if let Some((verb, rest)) = l.split_once(char::is_whitespace)
            && verb.trim_end_matches(':').eq_ignore_ascii_case("MEMO")
        {
            let m = rest.trim();
            if !m.is_empty() {
                return Some(m.chars().take(600).collect::<String>());
            }
        }
    }
    let pick = |v: &Value| {
        v["memo"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.chars().take(600).collect::<String>())
    };
    for val in json_repair::parse_repaired_values(raw) {
        match &val {
            Value::Object(_) => {
                if let Some(m) = pick(&val) {
                    return Some(m);
                }
            }
            Value::Array(arr) => {
                if let Some(m) = arr.iter().find_map(pick) {
                    return Some(m);
                }
            }
            _ => {}
        }
    }
    None
}

fn is_terminal_next(s: &str) -> bool {
    let lower = s.trim().to_ascii_lowercase();
    lower.is_empty()
        || matches!(
            lower.as_str(),
            "none"
                | "done"
                | "finished"
                | "complete"
                | "completed"
                | "null"
                | "n/a"
                | "-"
                | "nothing"
                | "stop"
        )
}

/// Expands one JSON tool object or array of tool objects into [`PlannerTool`] items.
fn parse_value_tools(val: &Value, hud: &[HudTarget]) -> Vec<PlannerTool> {
    let items: Vec<&Value> = match val {
        Value::Array(arr) => arr.iter().collect(),
        Value::Object(_) => vec![val],
        _ => return Vec::new(),
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let mut had_nav_tool = false;
        let ops_val = if !item["ops"].is_null() {
            Some(&item["ops"])
        } else if !item["actions"].is_null() {
            Some(&item["actions"])
        } else if !item["op"].is_null() {
            Some(&item["op"])
        } else {
            None
        };
        if let Some(ov) = ops_val {
            let plan = item["plan"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let mut batch: Vec<Action> = Vec::new();
            let op_entries: Vec<&Value> = match ov {
                Value::Array(arr) => arr.iter().collect(),
                Value::String(_) | Value::Object(_) => vec![ov],
                _ => Vec::new(),
            };
            for op in op_entries {
                if let Some(line) = op.as_str()
                    && let Some(act) = resolve_hud_op(line, hud)
                {
                    batch.push(act);
                } else if op.is_object() {
                    if let Some(t) = parse_one(op, hud) {
                        if !batch.is_empty() {
                            out.push(PlannerTool::RawActions {
                                actions: std::mem::take(&mut batch),
                                plan: plan.clone(),
                            });
                        }
                        out.push(t);
                    } else if let Some(m) = op.as_object()
                        && m.len() == 1
                        && let Some((k, v)) = m.iter().next()
                    {
                        // Handle weird single-entry object like `{"C": "185 530"}` or `{"C 185 530": null}`.
                        let joined = match v.as_str() {
                            Some(vs) if !vs.is_empty() => format!("{k} {vs}"),
                            _ => k.clone(),
                        };
                        if let Some(act) = resolve_hud_op(&joined, hud) {
                            batch.push(act);
                        }
                    }
                }
            }
            if !batch.is_empty() {
                out.push(PlannerTool::RawActions {
                    actions: batch,
                    plan,
                });
            }
        }
        let parsed_tool = parse_one(item, hud).or_else(|| {
            item["tool"]
                .is_object()
                .then(|| parse_one(&item["tool"], hud))
                .flatten()
        });
        if let Some(tool) = parsed_tool {
            had_nav_tool = matches!(
                tool,
                PlannerTool::OpenUrl { .. }
                    | PlannerTool::SwitchOrLaunch { .. }
                    | PlannerTool::SwitchDesktop { .. }
            );
            out.push(tool);
        }
        if let Some(s) = item["say"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            && !out.iter().any(|t| matches!(t, PlannerTool::Say { .. }))
        {
            out.push(PlannerTool::Say {
                text: s.to_string(),
            });
        }
        let next_note_owned: Option<String> = match &item["next"] {
            Value::String(s) => {
                let t = s.trim();
                (!is_terminal_next(t)).then(|| t.to_string())
            }
            Value::Object(m) if !m.is_empty() => Some(
                m.get("plan")
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
                    .unwrap_or_else(|| serde_json::to_string(&item["next"]).unwrap_or_default()),
            ),
            _ => None,
        };
        if let Some(next_note) = next_note_owned
            && !out
                .iter()
                .any(|t| matches!(t, PlannerTool::Continue { .. }))
        {
            let default_wait = if had_nav_tool { 1500 } else { 500 };
            let wait_ms = json_u64(&item["wait_ms"])
                .unwrap_or(default_wait)
                .clamp(0, 3500);
            out.push(PlannerTool::Continue {
                wait_ms,
                note: Some(next_note),
            });
        }
    }
    out
}

fn json_f64(v: &Value) -> Option<f64> {
    v.as_f64()
        .or_else(|| v.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
}

fn json_u64(v: &Value) -> Option<u64> {
    v.as_u64()
        .or_else(|| v.as_str().and_then(|s| s.trim().parse::<u64>().ok()))
}

fn parse_coords(v: &Value) -> Option<(u16, u16)> {
    let pair = |key: &str| -> Option<(f64, f64)> {
        let arr = v[key].as_array()?;
        if arr.len() >= 2 {
            Some((json_f64(&arr[0])?, json_f64(&arr[1])?))
        } else {
            None
        }
    };
    let (x, y) = if let (Some(x), Some(y)) = (json_f64(&v["x"]), json_f64(&v["y"])) {
        (x, y)
    } else {
        pair("coordinate")
            .or_else(|| pair("coords"))
            .or_else(|| pair("pos"))
            .or_else(|| pair("point"))?
    };
    if !(0.0..=COORD_MAX as f64).contains(&x) || !(0.0..=COORD_MAX as f64).contains(&y) {
        return None;
    }
    Some((x.round() as u16, y.round() as u16))
}

fn parse_drag_coords(v: &Value) -> Option<(u16, u16, u16, u16)> {
    let x1 = json_f64(&v["x1"]).or_else(|| json_f64(&v["from"][0]))?;
    let y1 = json_f64(&v["y1"]).or_else(|| json_f64(&v["from"][1]))?;
    let x2 = json_f64(&v["x2"]).or_else(|| json_f64(&v["to"][0]))?;
    let y2 = json_f64(&v["y2"]).or_else(|| json_f64(&v["to"][1]))?;
    for c in [x1, y1, x2, y2] {
        if !(0.0..=COORD_MAX as f64).contains(&c) {
            return None;
        }
    }
    Some((
        x1.round() as u16,
        y1.round() as u16,
        x2.round() as u16,
        y2.round() as u16,
    ))
}

fn parse_coords_or_hud(v: &Value, hud: &[HudTarget]) -> Option<(u16, u16)> {
    if let Some(id) = v["id"].as_u64().or_else(|| {
        v["id"]
            .as_str()
            .and_then(|s| s.trim().trim_start_matches('#').parse::<u64>().ok())
    }) && let Some(t) = hud.iter().find(|h| h.id == id as usize)
    {
        return Some((t.cx, t.cy));
    }
    parse_coords(v)
}

fn parse_one(v: &Value, hud: &[HudTarget]) -> Option<PlannerTool> {
    if let Some(s) = v["say"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
        return Some(PlannerTool::Say {
            text: s.to_string(),
        });
    }
    let tool = v["tool"]
        .as_str()
        .or_else(|| v["action"].as_str())
        .or_else(|| v["type"].as_str())?
        .to_ascii_lowercase();
    match tool.as_str() {
        "switch_or_launch" | "open_app" | "launch_app" | "switch_window" | "focus_window" => {
            let app = v["app"]
                .as_str()
                .or_else(|| v["target"].as_str())
                .or_else(|| v["name"].as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            let window_id = v["window_id"]
                .as_str()
                .or_else(|| v["id"].as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            if app.is_empty() && window_id.is_none() {
                return None;
            }
            Some(PlannerTool::SwitchOrLaunch { app, window_id })
        }
        "switch_desktop" | "change_desktop" | "switch_workspace" | "workspace" => {
            let target = v["target"]
                .as_str()
                .or_else(|| v["direction"].as_str())
                .or_else(|| v["desktop"].as_str())
                .map(|s| s.trim().to_ascii_lowercase())
                .or_else(|| v["desktop"].as_u64().map(|n| n.to_string()))
                .or_else(|| v["target"].as_u64().map(|n| n.to_string()))
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "next".to_string());
            Some(PlannerTool::SwitchDesktop { target })
        }
        "open_url" | "goto_url" => {
            let url = v["url"].as_str()?.trim().to_string();
            let browser = v["browser"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            (!url.is_empty()).then_some(PlannerTool::OpenUrl { url, browser })
        }
        "open_launcher" | "launcher" => Some(PlannerTool::OpenLauncher),
        "key" | "hotkey" | "press" => {
            let chord = if let Some(s) = v["chord"].as_str().or_else(|| v["key"].as_str()) {
                s.to_string()
            } else {
                let arr = v["keys"].as_array()?;
                arr.iter()
                    .filter_map(|k| k.as_str())
                    .collect::<Vec<_>>()
                    .join("+")
            };
            (!chord.trim().is_empty()).then_some(PlannerTool::Key { chord })
        }
        "type" | "type_text" => {
            let text = v["text"].as_str()?.to_string();
            (!text.is_empty()).then_some(PlannerTool::Type { text })
        }
        "scroll" => Some(PlannerTool::Scroll {
            direction: v["direction"]
                .as_str()
                .unwrap_or("down")
                .to_ascii_lowercase(),
        }),
        "wait" => Some(PlannerTool::Wait {
            ms: v["ms"].as_u64().unwrap_or(300),
        }),
        "click" | "left_click" => {
            let (x, y) = parse_coords_or_hud(v, hud)?;
            Some(PlannerTool::Click { x, y })
        }
        "double_click" => {
            let (x, y) = parse_coords_or_hud(v, hud)?;
            Some(PlannerTool::DoubleClick { x, y })
        }
        "right_click" => {
            let (x, y) = parse_coords_or_hud(v, hud)?;
            Some(PlannerTool::RightClick { x, y })
        }
        "drag" | "mouse_drag" | "draw" => {
            let (x1, y1, x2, y2) = parse_drag_coords(v)?;
            Some(PlannerTool::Drag { x1, y1, x2, y2 })
        }
        "run_cmd" | "run_shell" | "run_bash" | "shell" => {
            let cmd = v["cmd"]
                .as_str()
                .or_else(|| v["command"].as_str())?
                .trim()
                .to_string();
            (!cmd.is_empty()).then_some(PlannerTool::RunCmd { cmd })
        }
        "continue" | "reobserve" | "next_step" => {
            let wait_ms = v["wait_ms"]
                .as_u64()
                .or_else(|| v["ms"].as_u64())
                .unwrap_or(1400)
                .clamp(200, 3500);
            let note = v["note"]
                .as_str()
                .or_else(|| v["goal"].as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            Some(PlannerTool::Continue { wait_ms, note })
        }
        "say" | "ask" | "overlay" | "reply" => {
            let text = v["text"]
                .as_str()
                .or_else(|| v["message"].as_str())?
                .trim()
                .to_string();
            (!text.is_empty()).then_some(PlannerTool::Say { text })
        }
        "noop" | "aside" | "none" | "done" => Some(PlannerTool::Noop),
        _ => None,
    }
}

/// High-level verdict emitted by the Master Control Supervisor when the fast Actor stalls.
/// Strictly strategic (no raw click coordinates or executable commands).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SupervisorDecision {
    Guide,
    Stop,
    AskUser,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SupervisorVerdict {
    pub diagnosis: String,
    pub decision: SupervisorDecision,
    pub guidance: String,
    pub avoid: Vec<String>,
    pub user_message: Option<String>,
}

/// Parse a structured JSON verdict from the Master Control Supervisor, tolerating
/// markdown fences or minor LLM JSON glitches.
pub fn parse_supervisor_verdict(raw: &str) -> Option<SupervisorVerdict> {
    let val = json_repair::parse_repaired(raw)?;
    let obj = val.as_object()?;
    let diagnosis = obj
        .get("diagnosis")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    let dec_str = obj
        .get("decision")
        .and_then(|v| v.as_str())
        .unwrap_or("guide")
        .trim()
        .to_ascii_lowercase();
    let decision = match dec_str.as_str() {
        "stop" | "abort" | "halt" | "done" => SupervisorDecision::Stop,
        "ask_user" | "ask" | "handoff" | "confirm" => SupervisorDecision::AskUser,
        _ => SupervisorDecision::Guide,
    };
    let guidance = obj
        .get("guidance")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    let avoid = obj
        .get("avoid")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.trim().to_string()))
                .filter(|s| !s.is_empty())
                .take(6)
                .collect()
        })
        .unwrap_or_default();
    let user_message = obj
        .get("user_message")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    if diagnosis.is_empty() && guidance.is_empty() && user_message.is_none() {
        return None;
    }
    Some(SupervisorVerdict {
        diagnosis,
        decision,
        guidance,
        avoid,
        user_message,
    })
}

/// Convert a simple scroll direction into a Superfluid DSL action.
pub fn scroll_action(direction: &str) -> Action {
    match direction {
        "up" => Action::Scroll { dx: 0, dy: 5 },
        "left" => Action::Scroll { dx: -5, dy: 0 },
        "right" => Action::Scroll { dx: 5, dy: 0 },
        _ => Action::Scroll { dx: 0, dy: -5 },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_single_multi_step_and_say_tools() {
        let one = parse_tool_calls(
            r#"{"tool":"switch_or_launch","app":"google-chrome","window_id":"{123}"}"#,
        )
        .unwrap();
        assert_eq!(
            one,
            vec![PlannerTool::SwitchOrLaunch {
                app: "google-chrome".into(),
                window_id: Some("{123}".into()),
            }]
        );

        let multi = parse_tool_calls(
            r#"[{"tool":"switch_or_launch","app":"notepad"},{"tool":"wait","ms":300},{"tool":"type","text":"hello"}]"#,
        )
        .unwrap();
        assert_eq!(multi.len(), 3);

        let say =
            parse_tool_calls(r#"{"tool":"say","text":"You are connected to Wi-Fi."}"#).unwrap();
        assert_eq!(
            say,
            vec![PlannerTool::Say {
                text: "You are connected to Wi-Fi.".into()
            }]
        );

        let drag = parse_tool_calls(
            r#"[{"tool":"key","chord":"o"},{"tool":"drag","x1":350,"y1":350,"x2":600,"y2":600}]"#,
        )
        .unwrap();
        assert_eq!(
            drag,
            vec![
                PlannerTool::Key { chord: "o".into() },
                PlannerTool::Drag {
                    x1: 350,
                    y1: 350,
                    x2: 600,
                    y2: 600,
                }
            ]
        );

        // Resilient recovery on stray trailing quote after number (`"y2":500"`).
        let glitchy = parse_tool_calls(
            r#"[{"tool":"key","chord":"r"},{"tool":"drag","x1":600,"y1":400,"x2":750,"y2":500"},{"tool":"continue","wait_ms":1500,"note":"verify"}]"#,
        )
        .unwrap();
        assert_eq!(glitchy.len(), 3);
        assert_eq!(
            glitchy[1],
            PlannerTool::Drag {
                x1: 600,
                y1: 400,
                x2: 750,
                y2: 500
            }
        );

        let verdict = parse_supervisor_verdict(
            r#"```json
            {"diagnosis":"Actor keeps clicking a decoy button.","decision":"guide","guidance":"Read the fine print below and interact with the real control.","avoid":["large green decoy"],"user_message":""}
            ```"#,
        )
        .expect("supervisor verdict parsed");
        assert_eq!(verdict.decision, SupervisorDecision::Guide);
        assert_eq!(verdict.avoid, vec!["large green decoy"]);
        assert!(verdict.user_message.is_none());

        let dsl = parse_tool_calls("OPEN https://example.com/search?a=1&b=2\nNEXT verify loaded")
            .expect("dsl parsed");
        assert_eq!(
            dsl,
            vec![
                PlannerTool::OpenUrl {
                    url: "https://example.com/search?a=1&b=2".into(),
                    browser: None,
                },
                PlannerTool::Continue {
                    wait_ms: 1500,
                    note: Some("verify loaded".into()),
                },
            ]
        );
        // Inline `C x y NEXT ...` on a single line must preserve both click and continuation.
        let inline_dsl =
            parse_tool_calls("C 680 600 NEXT Start the game.").expect("inline dsl parsed");
        assert_eq!(inline_dsl.len(), 2);
        assert!(matches!(
            &inline_dsl[0],
            PlannerTool::RawActions { actions, .. }
                if actions.len() == 1 && actions[0].to_dsl() == "C 680 600"
        ));
        assert!(matches!(
            &inline_dsl[1],
            PlannerTool::Continue { note: Some(n), .. } if n == "Start the game."
        ));
        // Trailing colons (`PLAN:`, `MEMO:`, `NEXT:`) emitted by VLMs must parse cleanly.
        let colon_dsl =
            "PLAN: 1. Open site 2. Scroll\nMEMO: foo, bar\nC 500 500\nS 0 -5\nNEXT: Keep scrolling";
        let parsed_colon = parse_tool_calls(colon_dsl).expect("colon dsl parsed");
        assert_eq!(parsed_colon.len(), 2);
        assert_eq!(
            extract_step_plan(colon_dsl).as_deref(),
            Some("1. Open site 2. Scroll")
        );
        assert_eq!(extract_step_memo(colon_dsl).as_deref(), Some("foo, bar"));

        // Truncated JSON array recovery (e.g. hit maxOutputTokens mid-diagram).
        let truncated = parse_tool_calls(
            r#"[{"tool":"key","chord":"r"},{"tool":"drag","x1":200,"y1":300,"x2":350,"y2":400},{"tool":"ty"#,
        )
        .unwrap();
        assert_eq!(truncated.len(), 2);

        // Token-optimized compact envelope (`plan` + `ops` + `next`).
        let compact = parse_tool_calls(
            r#"{"plan":"3-tier bank","ops":["K r","G 120 350 260 450","D 190 400","T Client","K Escape"],"next":"Gateway+DB"}"#,
        )
        .unwrap();
        assert_eq!(compact.len(), 2);
        assert!(matches!(
            &compact[0],
            PlannerTool::RawActions { actions, plan: Some(p) } if actions.len() == 5 && p == "3-tier bank"
        ));
        assert!(matches!(
            &compact[1],
            PlannerTool::Continue { note: Some(n), .. } if n == "Gateway+DB"
        ));

        // Mixed ops:[] + tool:say must preserve `say`.
        let mixed_say = parse_tool_calls(
            r#"{"plan":"respond","ops":[],"next":"finished","tool":"say","text":"Haha, thanks!"}"#,
        )
        .unwrap();
        assert_eq!(
            mixed_say,
            vec![PlannerTool::Say {
                text: "Haha, thanks!".into()
            }]
        );

        // `next` attached directly to `open_url` + cross-step `memo` extraction.
        let nav_next = r#"{"tool":"open_url","url":"https://keep.google.com","memo":"Subject: parse5 advisory","next":"paste memo into new note"}"#;
        let parsed_nav = parse_tool_calls(nav_next).unwrap();
        assert_eq!(parsed_nav.len(), 2);
        assert!(
            matches!(&parsed_nav[0], PlannerTool::OpenUrl { url, .. } if url == "https://keep.google.com")
        );
        assert!(
            matches!(&parsed_nav[1], PlannerTool::Continue { wait_ms: 1500, note: Some(n) } if n == "paste memo into new note")
        );
        assert_eq!(
            extract_step_memo(nav_next).as_deref(),
            Some("Subject: parse5 advisory")
        );

        // Brace-wrapped op string quirk from Gemini 3.1 Flash Lite (`[{"C 185 530"}]`).
        let brace_op =
            r#"{"plan":"Navigate to profile","ops":[{"C 185 530"}],"memo":"clicked profile"}"#;
        let parsed_brace = parse_tool_calls(brace_op).unwrap();
        assert_eq!(parsed_brace.len(), 1);
        assert!(matches!(
            &parsed_brace[0],
            PlannerTool::RawActions { actions, .. } if actions.len() == 1 && actions[0].to_dsl() == "C 185 530"
        ));
    }

    #[test]
    fn stress_test_damaged_llm_json_and_randomized_corruptions() {
        let hud = vec![
            HudTarget {
                id: 14,
                role: "btn",
                rect: [736, 480, 792, 517],
                cx: 764,
                cy: 498,
            },
            HudTarget {
                id: 7,
                role: "input",
                rect: [228, 104, 420, 130],
                cx: 324,
                cy: 117,
            },
        ];

        // 1. 38 handcrafted brutal real-world damaged LLM outputs.
        let cases: &[(&str, &str)] = &[
            // Exact Gemini 3.1 Flash Lite brace-wrapped ops
            (
                "brace_single_op",
                r#"{"plan":"Profile","ops":[{"C 185 530"}]}"#,
            ),
            (
                "brace_multi_ops",
                r#"{"plan":"Type","ops":[{"C 185 530"}, {"T hello"}, {"K Enter"}]}"#,
            ),
            (
                "brace_single_quoted",
                r#"{'plan':'Profile','ops':[{'C 185 530'}]}"#,
            ),
            ("brace_kv_op", r#"{"ops":[{"C":"185 530"},{"K":"Enter"}]}"#),
            // Markdown fences + prose wrappers
            (
                "fenced_json",
                "Sure! Here is the next action:\n```json\n{\"ops\":[\"C 500 300\"]}\n```\nHope that helps!",
            ),
            (
                "unclosed_fence",
                "```json\n{\"ops\":[\"C 500 300\"],\"next\":\"verify\"",
            ),
            (
                "prose_with_curly",
                "Note: use {coords} carefully -> {\"ops\":[\"C 500 300\"]}",
            ),
            // Single quotes & unquoted keys & smart quotes
            (
                "single_quotes",
                "{'tool':'open_url','url':'https://mail.google.com','next':'read mail'}",
            ),
            (
                "unquoted_keys",
                r#"{plan: "Click Submit", ops: ["C 875 970"], next: "verify"}"#,
            ),
            ("smart_quotes", "“plan”: “Click”, {“ops”: [“C 875 970”]}"),
            (
                "equals_sep",
                r#"{"tool"="open_url","url"="https://keep.google.com","next"="paste"}"#,
            ),
            // Unescaped inner quotes & raw newlines
            (
                "unescaped_inner_quotes_say",
                r#"{"tool":"say","text":"The email says "parse5" is vulnerable in your repo."}"#,
            ),
            (
                "unescaped_inner_quotes_plan",
                r#"{"plan":"Click "Submit" button","ops":["C 875 970"]}"#,
            ),
            (
                "raw_newline_in_string",
                "{\"tool\":\"say\",\"text\":\"Line 1\nLine 2\"}",
            ),
            // Commas & comments & Python literals
            (
                "trailing_commas",
                r#"{"plan":"Click","ops":["C 100 200", "K Enter",],}"#,
            ),
            (
                "missing_commas",
                r#"{"plan":"Click" "ops":["C 100 200" "K Enter"] "next":"check"}"#,
            ),
            ("double_commas", r#"{"ops":["C 100 200",, "K Enter"]}"#),
            (
                "js_comments",
                "{\n// click profile\n\"ops\": [\"C 185 530\"] /* done */\n}",
            ),
            (
                "python_literals",
                r#"{"plan": None, "ops": ["C 185 530"], "done": True, "next": None}"#,
            ),
            // Stray quotes on numbers & stringified numbers
            (
                "stray_quote_after_num",
                r#"{"tool":"drag","x1":100,"y1":200,"x2":300,"y2":400"}"#,
            ),
            (
                "stringified_coords",
                r#"{"tool":"click","x":"185","y":"530"}"#,
            ),
            (
                "stringified_drag",
                r#"{"tool":"drag","x1":"100","y1":"200","x2":"300","y2":"400"}"#,
            ),
            ("pos_array_coords", r#"{"action":"click","pos":[185,530]}"#),
            (
                "type_alias_click",
                r#"{"type":"click","coordinate":["185","530"]}"#,
            ),
            // Truncation at every possible boundary
            (
                "trunc_mid_op_str",
                r#"{"plan":"Draw","ops":["K r","G 100 200 260 320","D 180 260","T Cli"#,
            ),
            (
                "trunc_mid_array",
                r#"{"plan":"Draw","ops":["K r","G 100 200 260 320""#,
            ),
            (
                "trunc_mid_say",
                r#"{"tool":"say","text":"This email is about parse5 security"#,
            ),
            (
                "trunc_tool_array",
                r#"[{"tool":"open_url","url":"https://excalidraw.com"},{"tool":"continue","wait_ms":1500,"note":"draw"#,
            ),
            (
                "missing_closing_braces",
                r#"{"plan":"Click","ops":["C 185 530""#,
            ),
            // Concatenated NDJSON objects (no outer array)
            (
                "ndjson_two_tools",
                "{\"tool\":\"open_url\",\"url\":\"https://mail.google.com\"}\n{\"tool\":\"continue\",\"wait_ms\":1500,\"note\":\"open first\"}",
            ),
            // Schema aliases & relaxed DSL syntax
            (
                "actions_alias",
                r#"{"plan":"Click","actions":["C 185 530"]}"#,
            ),
            ("scalar_ops_str", r#"{"ops":"C 185 530"}"#),
            (
                "comma_coords_op",
                r#"{"ops":["C 185, 530", "G 100, 200, 300, 400"]}"#,
            ),
            (
                "paren_coords_op",
                r#"{"ops":["C (185, 530)", "click 200 300", "key Enter", "wait 150"]}"#,
            ),
            ("hud_id_brace_op", r#"{"ops":[{"C #14"}, {"D #7"}]}"#),
            (
                "nested_next_obj",
                r#"{"tool":"open_url","url":"https://keep.google.com","next":{"plan":"paste memo","ops":["C 400 200"]}}"#,
            ),
            ("extra_trailing_braces", r#"{"ops":["C 185 530"]}}}}"#),
            (
                "mixed_ops_open_url",
                r#"{"ops":["open_url","url":"https://rdxp.net"],"plan":"Navigating to rdxp.net"}"#,
            ),
            // Catastrophically broken JSON -> last-resort op salvage
            (
                "catastrophic_mangled",
                r#"{[[[broken::: "C 185 530" ??? "K Enter" %%%"#,
            ),
        ];

        let t0 = std::time::Instant::now();
        for (name, input) in cases {
            let parsed = parse_tool_calls_with_hud(input, &hud);
            assert!(
                parsed.is_some() && !parsed.as_ref().unwrap().is_empty(),
                "FAILED handcrafted case '{name}': input={input}"
            );
        }

        // Verify exact semantic values on key tricky cases.
        let inner_q = parse_tool_calls_with_hud(
            r#"{"tool":"say","text":"The email says "parse5" is vulnerable."}"#,
            &hud,
        )
        .unwrap();
        assert_eq!(
            inner_q,
            vec![PlannerTool::Say {
                text: r#"The email says "parse5" is vulnerable."#.into()
            }]
        );
        let hud_brace = parse_tool_calls_with_hud(r#"{"ops":[{"C #14"},{"D #7"}]}"#, &hud).unwrap();
        assert!(matches!(
            &hud_brace[0],
            PlannerTool::RawActions { actions, .. }
                if actions.len() == 2
                && actions[0].to_dsl() == "C 764 498"
                && actions[1].to_dsl() == "D 324 117"
        ));

        // 2. 200 deterministic pseudo-random multi-corruption stress trials.
        let templates = [
            r#"{"plan":"Click profile","ops":["C 185 530"],"next":"open settings"}"#,
            r#"{"plan":"Draw client","ops":["K r","G 120 350 260 450","D 190 400","T Client","K Escape"],"next":"Server"}"#,
            r#"{"tool":"open_url","url":"https://keep.google.com","memo":"Subject: parse5","next":"create note"}"#,
            r#"{"tool":"say","text":"You are on desktop 5."}"#,
            r#"[{"tool":"key","chord":"o"},{"tool":"drag","x1":350,"y1":350,"x2":600,"y2":600}]"#,
        ];
        let mut seed: u64 = 0x5EED_CAFE_1234_5678;
        let mut next_rand = || -> u64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed >> 16
        };

        let mut recovered = 0usize;
        const TRIALS: usize = 200;
        for trial in 0..TRIALS {
            let mut s = templates[trial % templates.len()].to_string();
            let mask = next_rand();
            if mask & 1 != 0 {
                // Wrap first op string in braces (`"C 185 530"` -> `{"C 185 530"}`)
                s = s.replacen("\"C 185 530\"", "{\"C 185 530\"}", 1);
                s = s.replacen("\"K r\"", "{\"K r\"}", 1);
            }
            if mask & 2 != 0 {
                // Add trailing commas before `]` and `}`
                s = s.replace(']', ",]").replace('}', ",}");
            }
            if mask & 4 != 0 {
                // Convert double quotes to single quotes
                s = s.replace('"', "'");
            } else if mask & 8 != 0 {
                // Convert double quotes to Unicode smart quotes
                s = s.replace('"', "“");
            }
            if mask & 16 != 0 {
                // Wrap in markdown fence + prose
                s = format!("Here is the JSON:\n```json\n{s}\n```\nDone.");
            }
            if mask & 32 != 0 {
                // Inject JS comment after opening brace
                s = s.replacen('{', "{ // model comment\n", 1);
            }
            if mask & 64 != 0 {
                // Drop closing `}` (simulate truncation)
                if let Some(last) = s.rfind('}') {
                    s.truncate(last);
                }
            }
            if mask & 128 != 0 {
                // Inject stray quote after number `600` -> `600"`
                s = s.replace("600}", "600\"}").replace("600,}", "600\",}");
            }
            if mask & 256 != 0 {
                // Remove commas between `"key":"val"` pairs
                s = s.replace("\",\"", "\" \"").replace("','", "' '");
            }
            if let Some(tools) = parse_tool_calls_with_hud(&s, &hud)
                && !tools.is_empty()
            {
                recovered += 1;
            } else {
                panic!("Stress trial #{trial} (mask={mask:#x}) failed to recover:\n{s}");
            }
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(recovered, TRIALS);
        eprintln!(
            "JSON_REPAIR_STRESS: {}/{} handcrafted + {}/{} randomized multi-corruption trials recovered (100.0%) in {:.2} ms ({:.1} us/case)",
            cases.len(),
            cases.len(),
            recovered,
            TRIALS,
            elapsed_ms,
            (elapsed_ms * 1000.0) / (cases.len() + TRIALS) as f64
        );
    }

    #[test]
    fn streaming_json_ops_emits_before_eof() {
        let hud = vec![HudTarget {
            id: 14,
            role: "btn",
            rect: [750, 490, 780, 506],
            cx: 764,
            cy: 498,
        }];
        let mut p = StreamingJsonOpsParser::new();
        // Chunk 1: partial key + first op still open
        assert!(p.push(r#"{"plan":"Draw","ops":["K"#, &hud).is_empty());
        // Chunk 2: closes "K r" with comma AND starts second op (ending with its closing quote)
        let a1 = p.push(r#" r","G 120 350 260 450""#, &hud);
        assert_eq!(a1.len(), 1);
        assert_eq!(a1[0].to_dsl(), "K r");
        // Chunk 3: comma arrives -> emits Drag immediately before EOF, then #14 and escaped T
        let a2 = p.push(r#","C #14","T hello \"world\""],"next":"Server"}"#, &hud);
        assert_eq!(a2.len(), 3);
        assert_eq!(a2[0].to_dsl(), "G 120 350 260 450");
        assert_eq!(a2[1].to_dsl(), "C 764 498");
        assert_eq!(a2[2].to_dsl(), "T hello \"world\"");
        assert_eq!(p.emitted_count(), 4);

        // Byte-by-byte stream with brace-wrapped op and markdown fence
        let mut p2 = StreamingJsonOpsParser::new();
        let stream =
            "```json\n{\"plan\":\"click ops\",\"ops\":[{\"C 185 530\"}, \"K Enter\"]}\n```";
        let mut collected = Vec::new();
        for ch in stream.chars() {
            let s = ch.to_string();
            collected.extend(p2.push(&s, &hud));
        }
        assert_eq!(collected.len(), 2);
        assert_eq!(collected[0].to_dsl(), "C 185 530");
        assert_eq!(collected[1].to_dsl(), "K Enter");

        // Structured object inside ops aborts cleanly without dropping post-EOF handling
        let mut p3 = StreamingJsonOpsParser::new();
        let a3 = p3.push(r#"{"ops":["K r",{"tool":"click","x":10,"y":20}]}"#, &hud);
        assert_eq!(a3.len(), 1);
        assert_eq!(a3[0].to_dsl(), "K r");
    }

    #[test]
    fn dsl_parser_preserves_mixed_case_verb_words_inside_multiline_say() {
        let raw =
            "SAY Summary:\nLaunch window: 09:00 UTC\nOpen slots: 4\nNext pass: 14:00 UTC\nNOOP";
        let tools = parse_dsl_tool_calls(raw, &[]);
        assert_eq!(tools.len(), 2);
        match &tools[0] {
            PlannerTool::Say { text } => {
                assert!(text.contains("Launch window: 09:00 UTC"));
                assert!(text.contains("Open slots: 4"));
                assert!(text.contains("Next pass: 14:00 UTC"));
            }
            other => panic!("expected Say, got {other:?}"),
        }
        assert_eq!(tools[1], PlannerTool::Noop);
    }

    #[test]
    fn dsl_parser_truncates_degenerated_click_wait_repetition_loops() {
        let mut raw = String::new();
        for _ in 0..72 {
            raw.push_str("C 500 740\nW 1000\n");
        }
        let tools = parse_dsl_tool_calls(&raw, &[]);
        assert_eq!(tools.len(), 1);
        match &tools[0] {
            PlannerTool::RawActions { actions, .. } => {
                assert!(
                    actions.len() <= 4,
                    "expected cycle breaker to truncate 144-op loop, got {} ops",
                    actions.len()
                );
            }
            other => panic!("expected RawActions, got {other:?}"),
        }
    }
}
