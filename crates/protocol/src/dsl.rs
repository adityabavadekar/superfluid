//! Ultra-compact line-delimited action DSL designed for streaming VLM emission.
//!
//! Each command occupies one newline-terminated line using 4–5 tokens on
//! average (versus 20–30 tokens for verbose JSON tool calls). Coordinates are
//! normalized to `0..=1000` so scaling, DPI, and multi-monitor layouts stay
//! decoupled from model output.
//!
//! Grammar:
//! - `M x y`      Move cursor
//! - `C x y`      Left click
//! - `D x y`      Double left click
//! - `R x y`      Right click
//! - `G x1 y1 x2 y2` Drag from `(x1, y1)` to `(x2, y2)` with left button held
//! - `S dx dy`    Scroll delta
//! - `T text`     Type UTF-8 text (verbatim after the single space)
//! - `K chord`    Press canonical key chord (e.g. `PrimaryMod+L`, `Enter`)
//! - `W ms`       Wait milliseconds
//! - `N`          No-op (aside/idle)

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::fmt;

/// Normalized coordinate ceiling (inclusive).
pub const COORD_MAX: u16 = 1000;

/// Single-token intent classification emitted ahead of actions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum IntentTag {
    /// Device-directed desktop command.
    Act,
    /// Non-directed side-speech (commentary/chat/self-talk); no-op.
    Aside,
    /// Short conversational acknowledgment ("uh-huh", "nice"); never cancels.
    Backchannel,
}

impl IntentTag {
    pub fn parse(token: &str) -> Option<Self> {
        match token.trim() {
            "ACT" => Some(Self::Act),
            "ASIDE" => Some(Self::Aside),
            "BACKCHANNEL" => Some(Self::Backchannel),
            _ => None,
        }
    }
}

/// One discrete action parsed from the streaming line-delimited DSL.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Action {
    Move { x: u16, y: u16 },
    Click { x: u16, y: u16 },
    DoubleClick { x: u16, y: u16 },
    RightClick { x: u16, y: u16 },
    Drag { x1: u16, y1: u16, x2: u16, y2: u16 },
    Scroll { dx: i16, dy: i16 },
    Type { text: String },
    Key { chord: String },
    Wait { duration_ms: u64 },
    Noop,
}

impl Action {
    /// Coarse action verb used for logging, idempotency buckets, and policies.
    pub fn verb(&self) -> &'static str {
        match self {
            Self::Move { .. } => "move",
            Self::Click { .. } => "click",
            Self::DoubleClick { .. } => "double_click",
            Self::RightClick { .. } => "right_click",
            Self::Drag { .. } => "drag",
            Self::Scroll { .. } => "scroll",
            Self::Type { .. } => "type",
            Self::Key { .. } => "key",
            Self::Wait { .. } => "wait",
            Self::Noop => "noop",
        }
    }

    /// Parse one trimmed DSL line. Blank lines and `#` comments yield `Ok(None)`.
    pub fn parse_line(line: &str) -> Result<Option<Self>> {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            return Ok(None);
        }
        let (verb, rest) = match trimmed.split_once(' ') {
            Some((v, r)) => (v, r),
            None => (trimmed, ""),
        };
        let action = match verb {
            "M" => {
                let (x, y) = parse_coord_pair(rest)?;
                Self::Move { x, y }
            }
            "C" => {
                let (x, y) = parse_coord_pair(rest)?;
                Self::Click { x, y }
            }
            "D" => {
                let (x, y) = parse_coord_pair(rest)?;
                Self::DoubleClick { x, y }
            }
            "R" => {
                let (x, y) = parse_coord_pair(rest)?;
                Self::RightClick { x, y }
            }
            "G" => {
                let (x1, y1, x2, y2) = parse_coord_quad(rest)?;
                Self::Drag { x1, y1, x2, y2 }
            }
            "S" => {
                let mut parts = rest.split_whitespace();
                let dx: i16 = parts
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("missing scroll dx"))?
                    .parse()?;
                let dy: i16 = parts
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("missing scroll dy"))?
                    .parse()?;
                ensure!(parts.next().is_none(), "unexpected extra scroll token");
                Self::Scroll { dx, dy }
            }
            "T" => {
                let raw = rest.trim();
                ensure!(!raw.is_empty(), "empty text payload");
                // Small VLMs frequently quote text payloads (e.g. `T "aditya"`).
                let unquoted = raw
                    .strip_prefix('"')
                    .and_then(|s| s.strip_suffix('"'))
                    .or_else(|| raw.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
                    .unwrap_or(rest);
                ensure!(!unquoted.is_empty(), "empty text payload");
                Self::Type {
                    text: unquoted.to_string(),
                }
            }
            "K" => {
                let chord = rest.trim();
                ensure!(!chord.is_empty(), "empty key chord");
                Self::Key {
                    chord: chord.to_string(),
                }
            }
            "W" => {
                let duration_ms: u64 = rest.trim().parse()?;
                Self::Wait { duration_ms }
            }
            "N" => {
                ensure!(rest.trim().is_empty(), "unexpected argument to N");
                Self::Noop
            }
            other => bail!("unknown DSL verb: {other}"),
        };
        Ok(Some(action))
    }

    /// Encode this action back into its single-line DSL representation.
    pub fn to_dsl(&self) -> String {
        self.to_string()
    }
}

fn parse_coord_pair(rest: &str) -> Result<(u16, u16)> {
    let mut parts = rest.split_whitespace();
    let x_f: f64 = parts
        .next()
        .ok_or_else(|| anyhow::anyhow!("missing x coordinate"))?
        .parse()?;
    let y_f: f64 = parts
        .next()
        .ok_or_else(|| anyhow::anyhow!("missing y coordinate"))?
        .parse()?;
    ensure!(parts.next().is_none(), "unexpected extra coordinate token");
    ensure!(
        x_f.is_finite()
            && y_f.is_finite()
            && (0.0..=COORD_MAX as f64).contains(&x_f)
            && (0.0..=COORD_MAX as f64).contains(&y_f),
        "coordinate out of 0..=1000"
    );
    Ok((x_f.round() as u16, y_f.round() as u16))
}

fn parse_coord_quad(rest: &str) -> Result<(u16, u16, u16, u16)> {
    let mut parts = rest.split_whitespace();
    let mut vals = [0u16; 4];
    for slot in &mut vals {
        let f: f64 = parts
            .next()
            .ok_or_else(|| anyhow::anyhow!("missing drag coordinate"))?
            .parse()?;
        ensure!(
            f.is_finite() && (0.0..=COORD_MAX as f64).contains(&f),
            "coordinate out of 0..=1000"
        );
        *slot = f.round() as u16;
    }
    ensure!(parts.next().is_none(), "unexpected extra drag token");
    Ok((vals[0], vals[1], vals[2], vals[3]))
}

impl fmt::Display for Action {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Move { x, y } => write!(f, "M {x} {y}"),
            Self::Click { x, y } => write!(f, "C {x} {y}"),
            Self::DoubleClick { x, y } => write!(f, "D {x} {y}"),
            Self::RightClick { x, y } => write!(f, "R {x} {y}"),
            Self::Drag { x1, y1, x2, y2 } => write!(f, "G {x1} {y1} {x2} {y2}"),
            Self::Scroll { dx, dy } => write!(f, "S {dx} {dy}"),
            Self::Type { text } => write!(f, "T {text}"),
            Self::Key { chord } => write!(f, "K {chord}"),
            Self::Wait { duration_ms } => write!(f, "W {duration_ms}"),
            Self::Noop => write!(f, "N"),
        }
    }
}

/// Incremental parser that emits each action the instant its newline arrives.
#[derive(Default)]
pub struct DslStreamParser {
    buffer: String,
    intent: Option<IntentTag>,
}

impl DslStreamParser {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn intent(&self) -> Option<IntentTag> {
        self.intent
    }

    /// Push a partial token chunk and return every newly completed action.
    pub fn push(&mut self, chunk: &str) -> Result<Vec<Action>> {
        self.buffer.push_str(chunk);
        let mut out = Vec::new();
        while let Some(pos) = self.buffer.find('\n') {
            let line = self.buffer[..pos].to_string();
            self.buffer.drain(..=pos);
            let trimmed = line.trim();
            if self.intent.is_none() {
                if let Some(tag) = IntentTag::parse(trimmed) {
                    self.intent = Some(tag);
                    continue;
                }
                // Accept inline prefix emitted by small VLMs (e.g. `ACT C 500 500`).
                if let Some((head, tail)) = trimmed.split_once(' ')
                    && let Some(tag) = IntentTag::parse(head)
                {
                    self.intent = Some(tag);
                    if let Some(action) = Action::parse_line(tail)? {
                        out.push(action);
                    }
                    continue;
                }
            }
            if let Some(action) = Action::parse_line(&line)? {
                out.push(action);
            }
        }
        Ok(out)
    }

    /// Flush any trailing unterminated line at stream end.
    pub fn finish(&mut self) -> Result<Vec<Action>> {
        let mut out = Vec::new();
        let rest = std::mem::take(&mut self.buffer);
        let trimmed = rest.trim();
        if !trimmed.is_empty() {
            if self.intent.is_none() {
                if let Some(tag) = IntentTag::parse(trimmed) {
                    self.intent = Some(tag);
                } else if let Some((head, tail)) = trimmed.split_once(' ')
                    && let Some(tag) = IntentTag::parse(head)
                {
                    self.intent = Some(tag);
                    if let Some(action) = Action::parse_line(tail)? {
                        out.push(action);
                    }
                } else if let Some(action) = Action::parse_line(trimmed)? {
                    out.push(action);
                }
            } else if let Some(action) = Action::parse_line(trimmed)? {
                out.push(action);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_bounds() -> Result<()> {
        let samples = [
            Action::Move { x: 0, y: 1000 },
            Action::Click { x: 512, y: 384 },
            Action::DoubleClick { x: 10, y: 20 },
            Action::RightClick { x: 99, y: 88 },
            Action::Drag {
                x1: 200,
                y1: 300,
                x2: 650,
                y2: 550,
            },
            Action::Scroll { dx: 0, dy: -120 },
            Action::Type {
                text: "hello world".into(),
            },
            Action::Key {
                chord: "PrimaryMod+L".into(),
            },
            Action::Wait { duration_ms: 40 },
            Action::Noop,
        ];
        for action in samples {
            let line = action.to_dsl();
            assert_eq!(Action::parse_line(&line)?, Some(action));
        }
        assert!(Action::parse_line("C 1001 50").is_err());
        assert_eq!(
            Action::parse_line("C 496.5 497.5")?,
            Some(Action::Click { x: 497, y: 498 })
        );
        assert!(Action::parse_line("Z 1 2").is_err());
        assert_eq!(Action::parse_line("   ")?, None);
        assert_eq!(Action::parse_line("# comment")?, None);
        Ok(())
    }

    #[test]
    fn strips_outer_quotes_from_type_action() -> Result<()> {
        assert_eq!(
            Action::parse_line("T \"aditya\"")?,
            Some(Action::Type {
                text: "aditya".into()
            })
        );
        assert_eq!(
            Action::parse_line("T 'hello world'")?,
            Some(Action::Type {
                text: "hello world".into()
            })
        );
        assert_eq!(
            Action::parse_line("T plain text")?,
            Some(Action::Type {
                text: "plain text".into()
            })
        );
        Ok(())
    }

    #[test]
    fn incremental_streaming_parser() -> Result<()> {
        let mut p = DslStreamParser::new();
        assert!(p.push("AC")?.is_empty());
        assert!(p.push("T\nC 10")?.is_empty());
        assert_eq!(p.intent(), Some(IntentTag::Act));
        let first = p.push("0 200\nK Primary")?;
        assert_eq!(first, vec![Action::Click { x: 100, y: 200 }]);
        let rest = p.push("Mod+Enter")?;
        assert!(rest.is_empty());
        assert_eq!(
            p.finish()?,
            vec![Action::Key {
                chord: "PrimaryMod+Enter".into()
            }]
        );
        // Inline single-line intent prefix (common from small local VLMs).
        let mut inline = DslStreamParser::new();
        assert_eq!(
            inline.push("ACT C 500 500\n")?,
            vec![Action::Click { x: 500, y: 500 }]
        );
        assert_eq!(inline.intent(), Some(IntentTag::Act));
        Ok(())
    }
}
