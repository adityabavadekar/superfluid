//! Tolerant fallback parser for JSON / `<tool_call>` GUI-VLA outputs
//! (`MAI-UI-2B`, `Holo-3.1`, `UI-TARS`) when a model does not emit raw
//! Superfluid line-delimited DSL.

use serde_json::Value;
use superfluid_protocol::dsl::{Action, COORD_MAX};

/// Try to parse a complete model output string as a JSON GUI action object
/// (optionally wrapped in ```` ```json ```` fences or `<tool_call>` tags).
/// Also tolerates two real quirks observed in `MAI-UI-2B`:
/// - stray trailing quote after coordinate array: `"coordinate":[79,48]"`
/// - shorthand array directly on `"click"`: `{"action":"click":[670,341]}`
pub fn try_parse_json_actions(raw: &str) -> Option<Vec<Action>> {
    let stripped = extract_json_slice(raw).unwrap_or(raw);
    let repaired = repair_common_quirks(stripped);
    let val: Value = serde_json::from_str(&repaired)
        .ok()
        .or_else(|| crate::json_repair::parse_repaired(&repaired))?;
    let args = if let Some(inner) = val.get("arguments") {
        inner
    } else {
        &val
    };
    let verb = args["action"].as_str()?.to_ascii_lowercase();
    match verb.as_str() {
        "click" | "left_click" => {
            let (x, y) = parse_coords(args.get("coordinate").or_else(|| args.get("click")))
                .or_else(|| parse_coords(args.get("point")))?;
            Some(vec![Action::Click { x, y }])
        }
        "double_click" => {
            let (x, y) = parse_coords(args.get("coordinate").or_else(|| args.get("point")))?;
            Some(vec![Action::DoubleClick { x, y }])
        }
        "right_click" => {
            let (x, y) = parse_coords(args.get("coordinate").or_else(|| args.get("point")))?;
            Some(vec![Action::RightClick { x, y }])
        }
        "move" | "hover" => {
            let (x, y) = parse_coords(args.get("coordinate").or_else(|| args.get("point")))?;
            Some(vec![Action::Move { x, y }])
        }
        "type" | "input" => {
            let text = args["text"].as_str()?;
            if text.is_empty() {
                return None;
            }
            Some(vec![Action::Type {
                text: text.to_string(),
            }])
        }
        "key" | "press" => {
            let key = args["key"].as_str().or_else(|| args["keys"].as_str())?;
            Some(vec![Action::Key {
                chord: canonicalize_key(key),
            }])
        }
        "hotkey" => {
            let keys = args["keys"].as_array()?;
            let chord = keys
                .iter()
                .filter_map(|k| k.as_str())
                .map(canonicalize_key)
                .collect::<Vec<_>>()
                .join("+");
            if chord.is_empty() {
                return None;
            }
            Some(vec![Action::Key { chord }])
        }
        "scroll" => {
            let dir = args["direction"].as_str().unwrap_or("down");
            let (dx, dy) = match dir.to_ascii_lowercase().as_str() {
                "up" => (0, 5),
                "down" => (0, -5),
                "left" => (-5, 0),
                "right" => (5, 0),
                _ => (0, -5),
            };
            Some(vec![Action::Scroll { dx, dy }])
        }
        "wait" => Some(vec![Action::Wait {
            duration_ms: args["ms"].as_u64().unwrap_or(300),
        }]),
        "noop" | "none" | "stop" | "done" => Some(vec![Action::Noop]),
        _ => None,
    }
}

fn extract_json_slice(raw: &str) -> Option<&str> {
    let trimmed = raw.trim();
    let inner = if let Some(s) = trimmed.find("<tool_call>")
        && let Some(e) = trimmed[s + 11..].find("</tool_call>")
    {
        &trimmed[s + 11..s + 11 + e]
    } else {
        trimmed
    };
    let start = inner.find('{')?;
    let end = inner.rfind('}')?;
    if end >= start {
        Some(&inner[start..=end])
    } else {
        None
    }
}

fn repair_common_quirks(s: &str) -> String {
    // Fix `"coordinate":[79,48]"` -> `"coordinate":[79,48]`
    let out = s.replace("]\"}}", "]}}").replace("]\"}", "]}");
    // Fix shorthand `{"action":"click":[670,341]}` -> `{"action":"click","coordinate":[670,341]}`
    if let Some(pos) = out.find("\"click\":[") {
        let mut fixed = String::with_capacity(out.len() + 16);
        fixed.push_str(&out[..pos]);
        fixed.push_str("\"click\",\"coordinate\":[");
        fixed.push_str(&out[pos + "\"click\":[".len()..]);
        return fixed;
    }
    out
}

fn parse_coords(v: Option<&Value>) -> Option<(u16, u16)> {
    let arr = v?.as_array()?;
    if arr.len() != 2 {
        return None;
    }
    let x = arr[0].as_f64()?;
    let y = arr[1].as_f64()?;
    if !x.is_finite()
        || !y.is_finite()
        || !(0.0..=COORD_MAX as f64).contains(&x)
        || !(0.0..=COORD_MAX as f64).contains(&y)
    {
        return None;
    }
    Some((x.round() as u16, y.round() as u16))
}

fn canonicalize_key(k: &str) -> String {
    match k.trim().to_ascii_lowercase().as_str() {
        "ctrl" | "control" | "cmd" | "primarymod" => "PrimaryMod".into(),
        "esc" => "Escape".into(),
        "return" => "Enter".into(),
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_mai_ui_quirks_and_standard_json() {
        assert_eq!(
            try_parse_json_actions(r#"{"action":"click","coordinate":[79,48]"}"#),
            Some(vec![Action::Click { x: 79, y: 48 }])
        );
        assert_eq!(
            try_parse_json_actions(r#"{"action":"click":[670,341]}"#),
            Some(vec![Action::Click { x: 670, y: 341 }])
        );
        assert_eq!(
            try_parse_json_actions("```json\n{\"action\":\"click\",\"coordinate\":[945,283]}\n```"),
            Some(vec![Action::Click { x: 945, y: 283 }])
        );
        assert_eq!(
            try_parse_json_actions(
                "<tool_call>{\"name\":\"gui\",\"arguments\":{\"action\":\"hotkey\",\"keys\":[\"ctrl\",\"t\"]}}</tool_call>"
            ),
            Some(vec![Action::Key {
                chord: "PrimaryMod+t".into()
            }])
        );
        assert_eq!(
            try_parse_json_actions(r#"{"action":"noop"}"#),
            Some(vec![Action::Noop])
        );
    }
}
