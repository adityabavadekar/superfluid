//! Unified single-pass agent tools and system prompt.
//!
//! Every natural-language turn runs through ONE model call (no separate LLM router).
//! The model receives rich desktop context (`os`, `focused`, `open_windows`,
//! deterministic minified UI snapshot, any `screen_cache_hit` with estimated scale
//! and prior notes, episodic memory, and the screen image when visual pixels are
//! attached) and emits either:
//! - One JSON tool object or a sequential JSON array of tools (for OS branching,
//!   app launches, URLs, overlay `say` replies, or multi-step sequences), OR
//! - Compact two-line streaming DSL (`ACT\nC 500 300`) for instant visual clicks.

use crate::json_repair;
use crate::ui_snapshot::HudTarget;
use serde_json::Value;
use superfluid_protocol::dsl::{Action, COORD_MAX};

/// Unified system prompt giving the single active model full OS context, tools,
/// overlay replies, and pixel coordinates in one pass (~420 tokens, compact for low TTFT).
pub const UNIFIED_AGENT_PROMPT: &str = "\
You are Superfluid, a fast real-time computer-use agent. Reply with ONLY compact single-line JSON (no prose, no markdown). Coords 0..1000 (x=left->right, y=top->bottom).

1) Input batch (`ops` MUST be plain strings, NEVER objects like {\"C ...\"}):
{\"plan\":\"brief plan\",\"ops\":[\"C 185 530\"],\"memo\":\"optional cross-app text\",\"next\":\"remaining sub-tasks (OMIT if done)\"}
Ops: C x y (click), D x y (double-click), R x y (right-click), G x1 y1 x2 y2 (drag), K chord (PrimaryMod+t|PrimaryMod+plus|PrimaryMod+minus|PrimaryMod+0|Alt+Left|Enter|Escape|o|r|a|space), T text, W ms, S dx dy (wheel: S 0 -5=down, S 0 5=up). Use C #id only if `HUD targets` are listed.

2) OS / Semantic tools (any tool may include \"memo\" and \"next\"):
- {\"tool\":\"switch_or_launch\",\"app\":\"<app>\",\"window_id\":\"<id from windows>\",\"next\":\"optional\"}
- {\"tool\":\"switch_desktop\",\"target\":\"next|prev|1|2|...|show\"}
- {\"tool\":\"open_url\",\"url\":\"https://...\",\"next\":\"optional\"}
- {\"tool\":\"search\",\"query\":\"...\",\"engine\":\"google|youtube\",\"next\":\"optional\"}
- {\"tool\":\"run_cmd\",\"cmd\":\"<read-only cmd>\"}
- {\"tool\":\"say\",\"text\":\"...\"} (ALWAYS use for chat/answers — never emit empty ops alone) / {\"tool\":\"aside\"}

Rules:
1. Check screen first: if target tab/button is visible, click it (`{\"ops\":[\"C x y\"]}`). Never press PrimaryMod+w unless asked to close a tab.
2. Use `open_url` for websites (Gmail, Keep, GitHub, Excalidraw, LinkedIn, YouTube), `switch_or_launch` for apps, `switch_desktop` for virtual desktops, `Alt+Left` for browser back.
3. Multi-task: execute step 1, put ALL remaining sub-tasks in `\"next\"` (omit `\"next\"` when finished — never write \"done\"/\"none\"). Carry text across apps via `\"memo\"` instead of tab ping-pong. Never repeat Completed steps.
4. Canvas (Excalidraw/Figma): K o=circle, K r=rect, K a=arrow, G x1 y1 x2 y2=drag; <=12 ops/step + `\"next\"`. Label shapes: D cx cy -> W 100 -> K PrimaryMod+a -> T label -> K Escape.
5. Collapsing lists (e.g. Accept buttons): click ONE + `\"next\"` to re-observe. On self-corrections, execute only the corrected intent.";

/// High-level semantic tool returned by the unified agent.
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
    Search {
        query: String,
        engine: String,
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
    /// Token-optimized compact DSL batch (`{"plan":"...","ops":["K r","G ..."]}`).
    RawActions {
        actions: Vec<Action>,
        plan: Option<String>,
    },
    RunCmd {
        cmd: String,
    },
    /// Pause for UI settle, capture a fresh frame, and autonomously continue
    /// the same goal in the next step without making the user repeat themselves.
    Continue {
        wait_ms: u64,
        note: Option<String>,
    },
    Say {
        text: String,
    },
    Aside,
}

/// Parse a single JSON tool object or JSON array of tool objects from model output.
///
/// Recovers gracefully from minor LLM formatting glitches inside large multi-step
/// arrays (e.g. a stray quote after a numeric coordinate like `"y2":500"`) by
/// falling back to per-object extraction so a single typo never discards an
/// entire 15-step diagram or workflow.
#[allow(dead_code)]
pub fn parse_tool_calls(raw: &str) -> Option<Vec<PlannerTool>> {
    parse_tool_calls_with_hud(raw, &[])
}

/// Parse tool calls while resolving any HUD target references (`C #14`, `D #14`,
/// `{"tool":"click","id":14}`) directly to their exact measured `(cx, cy)` centers.
///
/// Layered recovery pipeline (never silently drops valid model intent):
/// 1. Fast path + pure-Rust forgiving [`json_repair::parse_repaired_values`] (recovers
///    markdown fences, truncated JSON, brace-wrapped ops `[{"C 185 530"}]`, single quotes,
///    unquoted keys, unescaped inner quotes, stray number quotes, missing/trailing commas,
///    comments, Python `True`/`False`/`None`, and NDJSON multi-objects).
/// 2. Last-resort semantic salvage for catastrophically mangled outputs (`"C 185 530"`,
///    `"G 100 200 300 400"`, `"url":"https://..."`).
pub fn parse_tool_calls_with_hud(raw: &str, hud: &[HudTarget]) -> Option<Vec<PlannerTool>> {
    let mut out = Vec::new();
    for val in json_repair::parse_repaired_values(raw) {
        out.extend(parse_value_tools(&val, hud));
    }
    if !out.is_empty() {
        return Some(out);
    }

    // Last-resort salvage: scan raw text for quoted DSL ops or bare tool URLs.
    let salvaged = salvage_ops_from_mangled(raw, hud);
    (!salvaged.is_empty()).then_some(salvaged)
}

fn resolve_hud_op(line: &str, hud: &[HudTarget]) -> Option<Action> {
    let trimmed = line.trim().trim_matches(|c| matches!(c, '{' | '}' | ';'));
    if trimmed.is_empty() {
        return None;
    }
    // 1. Direct HUD `#id` reference (`C #14`, `D #14`, `R #14`, `M #14`, `click #14`).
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
    // 2. Canonical DSL line (`C 185 530`, `G 100 200 300 400`, `T hello`, `K Enter`).
    if let Ok(Some(act)) = Action::parse_line(trimmed) {
        return Some(act);
    }
    // 3. Relaxed LLM variants: `C 185, 530`, `C (185, 530)`, `click 185 530`, `drag 100,200,300,400`,
    //    `type hello`, `key PrimaryMod+t`, `wait 200`, `scroll 0 -5`.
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

/// Last-resort salvage when JSON structure is destroyed beyond repair:
/// extracts any valid quoted DSL ops (`"C 185 530"`, `"K Enter"`) or explicit `https://` URLs.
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
                // Only salvage unambiguous canonical DSL verbs (`C `, `D `, `R `, `G `, `K `, `W `, `S `, `T `)
                // so prose sentences don't accidentally trigger actions.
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
    Vec::new()
}

/// Extract optional cross-step `"memo"` string from a raw JSON tool response
/// so information read in one app/tab (e.g. an email body) carries forward cleanly.
pub fn extract_step_memo(raw: &str) -> Option<String> {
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

/// Expand either a single JSON object (including compact `{"plan","ops","next","say"}`
/// envelopes) or a JSON array of tool objects into [`PlannerTool`] steps.
fn parse_value_tools(val: &Value, hud: &[HudTarget]) -> Vec<PlannerTool> {
    let items: Vec<&Value> = match val {
        Value::Array(arr) => arr.iter().collect(),
        Value::Object(_) => vec![val],
        _ => return Vec::new(),
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let mut had_nav_tool = false;
        // Support compact token-efficient envelope: `ops` (or alias `actions` / scalar `op` / `ops`).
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
        // Also honor `"tool"` even when the model included `"ops":[]` alongside `"tool":"say"` / `"open_url"`,
        // including nested `"tool":{"tool":"say","text":"..."}` objects emitted by some models.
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
                    | PlannerTool::Search { .. }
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
        // Honor `"next"` on ANY object (`ops`, `open_url`, `switch_or_launch`, `search`, etc.)
        // while ignoring terminal sentinel strings like `"done"` or `"none"`.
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
        "search" => {
            let query = v["query"].as_str()?.trim().to_string();
            let engine = v["engine"]
                .as_str()
                .unwrap_or("google")
                .to_ascii_lowercase();
            (!query.is_empty()).then_some(PlannerTool::Search { query, engine })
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
        "aside" | "noop" | "none" | "done" => Some(PlannerTool::Aside),
        _ => None,
    }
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
}
