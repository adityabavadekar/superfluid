//! Client-side Linux AT-SPI2 semantic accessibility tree provider with
//! window-scoped cached handles (`A11yProvider` PAL implementation).
//!
//! Design invariants (from `docs/dev/COMPUTER_USE_LATENCY_RESEARCH.md` and `AGENTS.md`):
//! - Runs strictly on `superfluid-client` (never on the server).
//! - Connects lazily to the user session AT-SPI2 bus via `org.a11y.Bus.GetAddress`.
//! - Never reads text, values, or children of password fields (`ROLE_PASSWORD_TEXT = 40`).
//! - Bounded BFS walk (`<= 220` nodes, `<= 10` depth, `<= 80 ms` wall-clock cap) so
//!   capture and input execution never block.
//! - Caches opaque `(bus, path)` handles scoped to the focused window and refreshes
//!   names/extents in-place before re-walking, cutting repeat lookup latency ~2–3x.

use super::{A11yElement, A11yProvider};
use anyhow::Result;
use std::{
    collections::VecDeque,
    sync::Mutex,
    time::{Duration, Instant},
};
use zbus::{blocking::Connection, zvariant::OwnedObjectPath};

/// `ATSPI_ROLE_PASSWORD_TEXT` numeric code (checked alongside role name so localized
/// role strings can never leak password fields).
const ROLE_PASSWORD_TEXT: u32 = 40;
/// `ATSPI_STATE_ACTIVE`, `ATSPI_STATE_FOCUSED`, `ATSPI_STATE_SHOWING`, `ATSPI_STATE_VISIBLE`.
const STATE_ACTIVE: u32 = 1;
const STATE_FOCUSED: u32 = 12;
const STATE_SHOWING: u32 = 25;
const STATE_VISIBLE: u32 = 30;
/// `ATSPI_COORD_TYPE_SCREEN = 0`.
const COORD_TYPE_SCREEN: u32 = 0;

const WALK_BUDGET: Duration = Duration::from_millis(80);
const CACHE_TTL: Duration = Duration::from_millis(1200);
const MAX_BFS_NODES: usize = 220;
const MAX_BFS_DEPTH: usize = 10;
const MAX_REPORTED_ELEMENTS: usize = 36;

#[derive(Debug, Clone)]
struct CachedHandle {
    bus: String,
    path: String,
    role: &'static str,
    secure: bool,
}

#[derive(Debug, Clone)]
struct WindowHandleCache {
    window_key: String,
    window_title: String,
    handles: Vec<CachedHandle>,
    captured_at: Instant,
}

struct AtspiInner {
    conn: Option<Connection>,
    last_connect_fail: Option<Instant>,
    cache: Option<WindowHandleCache>,
}

/// Linux AT-SPI2 implementation of [`A11yProvider`] with lazy D-Bus connection and
/// window-scoped handle caching.
pub struct LinuxA11y {
    inner: Mutex<AtspiInner>,
}

impl Default for LinuxA11y {
    fn default() -> Self {
        Self::new()
    }
}

impl LinuxA11y {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(AtspiInner {
                conn: None,
                last_connect_fail: None,
                cache: None,
            }),
        }
    }

    fn connect_atspi() -> Result<Connection> {
        let session = Connection::session()?;
        let reply = session.call_method(
            Some("org.a11y.Bus"),
            "/org/a11y/bus",
            Some("org.a11y.Bus"),
            "GetAddress",
            &(),
        )?;
        let addr: String = reply.body().deserialize()?;
        let trimmed = addr.trim();
        if trimmed.is_empty() {
            anyhow::bail!("empty AT-SPI2 bus address");
        }
        let conn = zbus::blocking::connection::Builder::address(trimmed)?.build()?;
        Ok(conn)
    }

    fn with_conn<T>(
        &self,
        f: impl FnOnce(&Connection, &mut Option<WindowHandleCache>) -> T,
    ) -> Option<T> {
        let mut guard = self.inner.lock().ok()?;
        if guard.conn.is_none() {
            if guard
                .last_connect_fail
                .is_some_and(|t| t.elapsed() < Duration::from_secs(10))
            {
                return None;
            }
            match Self::connect_atspi() {
                Ok(c) => guard.conn = Some(c),
                Err(_) => {
                    guard.last_connect_fail = Some(Instant::now());
                    return None;
                }
            }
        }
        let AtspiInner { conn, cache, .. } = &mut *guard;
        conn.as_ref().map(|c| f(c, cache))
    }
}

impl A11yProvider for LinuxA11y {
    fn snapshot_elements(&self, screen_w: u32, screen_h: u32) -> Result<Vec<A11yElement>> {
        let Some((_title, els)) = self.with_conn(|conn, cache| {
            query_focused_elements(conn, cache, screen_w.max(1), screen_h.max(1))
        }) else {
            return Ok(Vec::new());
        };
        Ok(els)
    }

    fn snapshot_text(&self, screen_w: u32, screen_h: u32) -> Result<Option<String>> {
        let Some((title, els)) = self.with_conn(|conn, cache| {
            query_focused_elements(conn, cache, screen_w.max(1), screen_h.max(1))
        }) else {
            return Ok(None);
        };
        Ok(format_elements_for_llm(title.as_deref(), &els))
    }

    fn invalidate_cache(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.cache = None;
        }
    }
}

/// Normalize AT-SPI2 role strings into concise interactive categories.
/// Returns `Some((role, is_secure))` for interactive controls, or `None` for containers/text.
pub fn classify_interactive_role(role_id: u32, role_name: &str) -> Option<(&'static str, bool)> {
    if role_id == ROLE_PASSWORD_TEXT || role_name.eq_ignore_ascii_case("password text") {
        return Some(("password", true));
    }
    let lower = role_name.to_ascii_lowercase();
    let role = match lower.as_str() {
        "push button" | "toggle button" | "button" => "button",
        "text" | "entry" | "editbar" | "spin button" => "input",
        "link" => "link",
        "page tab" => "tab",
        "check box" | "check menu item" => "checkbox",
        "radio button" | "radio menu item" => "radio",
        "combo box" => "combobox",
        "menu item" => "menuitem",
        _ => return None,
    };
    Some((role, false))
}

fn has_state(states: &[u32], bit: u32) -> bool {
    states
        .get((bit / 32) as usize)
        .is_some_and(|w| (w & (1u32 << (bit % 32))) != 0)
}

/// Normalize a screen pixel rectangle `(x, y, w, h)` to `0..=1000` `(cx, cy, [x1,y1,x2,y2])`.
pub fn normalize_extents(
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    screen_w: u32,
    screen_h: u32,
) -> Option<(u16, u16, [u16; 4])> {
    if w <= 2 || h <= 2 || screen_w == 0 || screen_h == 0 {
        return None;
    }
    let sw = screen_w as f32;
    let sh = screen_h as f32;
    let x1 = x.clamp(0, screen_w as i32) as f32;
    let y1 = y.clamp(0, screen_h as i32) as f32;
    let x2 = (x + w).clamp(0, screen_w as i32) as f32;
    let y2 = (y + h).clamp(0, screen_h as i32) as f32;
    if x2 - x1 < 2.0 || y2 - y1 < 2.0 {
        return None;
    }
    let nx1 = ((x1 / sw) * 1000.0).round().clamp(0.0, 1000.0) as u16;
    let ny1 = ((y1 / sh) * 1000.0).round().clamp(0.0, 1000.0) as u16;
    let nx2 = ((x2 / sw) * 1000.0).round().clamp(0.0, 1000.0) as u16;
    let ny2 = ((y2 / sh) * 1000.0).round().clamp(0.0, 1000.0) as u16;
    let cx = ((nx1 as u32 + nx2 as u32) / 2) as u16;
    let cy = ((ny1 as u32 + ny2 as u32) / 2) as u16;
    Some((cx, cy, [nx1, ny1, nx2, ny2]))
}

/// Format visible interactive controls into a compact `< 2 KB` prompt section.
pub fn format_elements_for_llm(
    focused_title: Option<&str>,
    elements: &[A11yElement],
) -> Option<String> {
    if elements.is_empty() && focused_title.is_none_or(|t| t.trim().is_empty()) {
        return None;
    }
    let mut out = String::new();
    if let Some(title) = focused_title
        && !title.trim().is_empty()
    {
        let short: String = title.trim().chars().take(72).collect();
        out.push_str(&format!("a11y_focused: {short}\n"));
    }
    if !elements.is_empty() {
        out.push_str("a11y_elements (focused window, 0..1000 coords):\n");
        for el in elements.iter().take(MAX_REPORTED_ELEMENTS) {
            let focus_mark = if el.focused { "*" } else { "" };
            if el.role == "password" || el.name.is_empty() {
                out.push_str(&format!(
                    "  [{}] @({},{}){}\n",
                    el.role, el.cx, el.cy, focus_mark
                ));
            } else {
                let clean: String = el
                    .name
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .chars()
                    .take(44)
                    .collect();
                out.push_str(&format!(
                    "  [{}] \"{}\" @({},{}){}\n",
                    el.role, clean, el.cx, el.cy, focus_mark
                ));
            }
            if out.len() >= 1900 {
                break;
            }
        }
    }
    (!out.is_empty()).then_some(out)
}

fn get_children(conn: &Connection, bus: &str, path: &str) -> Vec<(String, String)> {
    let Ok(reply) = conn.call_method(
        Some(bus),
        path,
        Some("org.a11y.atspi.Accessible"),
        "GetChildren",
        &(),
    ) else {
        return Vec::new();
    };
    let Ok(items) = reply.body().deserialize::<Vec<(String, OwnedObjectPath)>>() else {
        return Vec::new();
    };
    items
        .into_iter()
        .filter(|(b, _)| !b.is_empty())
        .map(|(b, p)| (b, p.to_string()))
        .collect()
}

fn get_states(conn: &Connection, bus: &str, path: &str) -> Vec<u32> {
    conn.call_method(
        Some(bus),
        path,
        Some("org.a11y.atspi.Accessible"),
        "GetState",
        &(),
    )
    .ok()
    .and_then(|r| r.body().deserialize::<Vec<u32>>().ok())
    .unwrap_or_default()
}

fn get_name(conn: &Connection, bus: &str, path: &str) -> String {
    conn.call_method(
        Some(bus),
        path,
        Some("org.freedesktop.DBus.Properties"),
        "Get",
        &("org.a11y.atspi.Accessible", "Name"),
    )
    .ok()
    .and_then(|r| {
        r.body()
            .deserialize::<zbus::zvariant::OwnedValue>()
            .ok()
            .and_then(|v| String::try_from(v).ok())
    })
    .unwrap_or_default()
}

fn get_role(conn: &Connection, bus: &str, path: &str) -> (u32, String) {
    let role_id = conn
        .call_method(
            Some(bus),
            path,
            Some("org.a11y.atspi.Accessible"),
            "GetRole",
            &(),
        )
        .ok()
        .and_then(|r| r.body().deserialize::<u32>().ok())
        .unwrap_or(0);
    let role_name = conn
        .call_method(
            Some(bus),
            path,
            Some("org.a11y.atspi.Accessible"),
            "GetRoleName",
            &(),
        )
        .ok()
        .and_then(|r| r.body().deserialize::<String>().ok())
        .unwrap_or_default();
    (role_id, role_name)
}

fn get_extents(conn: &Connection, bus: &str, path: &str) -> Option<(i32, i32, i32, i32)> {
    conn.call_method(
        Some(bus),
        path,
        Some("org.a11y.atspi.Component"),
        "GetExtents",
        &(COORD_TYPE_SCREEN,),
    )
    .ok()
    .and_then(|r| r.body().deserialize::<(i32, i32, i32, i32)>().ok())
}

/// Find the currently active top-level application window `(bus, path, title)`.
fn find_active_window(conn: &Connection, deadline: Instant) -> Option<(String, String, String)> {
    let apps = get_children(
        conn,
        "org.a11y.atspi.Registry",
        "/org/a11y/atspi/accessible/root",
    );
    for (app_bus, app_path) in apps {
        if Instant::now() >= deadline {
            break;
        }
        let wins = get_children(conn, &app_bus, &app_path);
        for (w_bus, w_path) in wins {
            if Instant::now() >= deadline {
                break;
            }
            let states = get_states(conn, &w_bus, &w_path);
            if has_state(&states, STATE_ACTIVE) {
                let title = get_name(conn, &w_bus, &w_path);
                return Some((w_bus, w_path, title));
            }
        }
    }
    None
}

fn query_focused_elements(
    conn: &Connection,
    cache: &mut Option<WindowHandleCache>,
    screen_w: u32,
    screen_h: u32,
) -> (Option<String>, Vec<A11yElement>) {
    let deadline = Instant::now() + WALK_BUDGET;
    let Some((win_bus, win_path, win_title)) = find_active_window(conn, deadline) else {
        *cache = None;
        return (None, Vec::new());
    };
    let win_key = format!("{win_bus}:{win_path}");

    // Fast path: refresh cached handles in-place when focused window is unchanged and fresh.
    if let Some(c) = cache.as_ref()
        && c.window_key == win_key
        && c.captured_at.elapsed() <= CACHE_TTL
        && !c.handles.is_empty()
    {
        let mut refreshed = Vec::with_capacity(c.handles.len());
        let mut valid_hits = 0usize;
        for h in &c.handles {
            if Instant::now() >= deadline {
                break;
            }
            let states = get_states(conn, &h.bus, &h.path);
            if !has_state(&states, STATE_SHOWING) || !has_state(&states, STATE_VISIBLE) {
                continue;
            }
            let Some((x, y, w, h_px)) = get_extents(conn, &h.bus, &h.path) else {
                continue;
            };
            let Some((cx, cy, rect)) = normalize_extents(x, y, w, h_px, screen_w, screen_h) else {
                continue;
            };
            let name = if h.secure {
                String::new()
            } else {
                get_name(conn, &h.bus, &h.path)
            };
            valid_hits += 1;
            refreshed.push(A11yElement {
                handle: format!("{}:{}", h.bus, h.path),
                role: h.role,
                name,
                cx,
                cy,
                rect,
                focused: has_state(&states, STATE_FOCUSED),
            });
        }
        if valid_hits > 0 {
            return (Some(c.window_title.clone()), refreshed);
        }
    }

    // Bounded BFS walk of the active window's visible subtree.
    let mut elements = Vec::new();
    let mut cached_handles = Vec::new();
    let mut queue: VecDeque<(String, String, usize)> = VecDeque::new();
    queue.push_back((win_bus, win_path, 0));
    let mut visited = 0usize;

    while let Some((bus, path, depth)) = queue.pop_front() {
        if visited >= MAX_BFS_NODES
            || elements.len() >= MAX_REPORTED_ELEMENTS
            || Instant::now() >= deadline
        {
            break;
        }
        visited += 1;
        let states = get_states(conn, &bus, &path);
        if depth > 0 && !has_state(&states, STATE_SHOWING) {
            continue;
        }
        let (role_id, role_name) = get_role(conn, &bus, &path);
        if let Some((norm_role, secure)) = classify_interactive_role(role_id, &role_name) {
            if let Some((x, y, w, h_px)) = get_extents(conn, &bus, &path)
                && let Some((cx, cy, rect)) = normalize_extents(x, y, w, h_px, screen_w, screen_h)
            {
                let name = if secure {
                    String::new()
                } else {
                    get_name(conn, &bus, &path)
                };
                if secure || !name.trim().is_empty() || matches!(norm_role, "input" | "combobox") {
                    cached_handles.push(CachedHandle {
                        bus: bus.clone(),
                        path: path.clone(),
                        role: norm_role,
                        secure,
                    });
                    elements.push(A11yElement {
                        handle: format!("{bus}:{path}"),
                        role: norm_role,
                        name,
                        cx,
                        cy,
                        rect,
                        focused: has_state(&states, STATE_FOCUSED),
                    });
                }
            }
            // Never walk children of password fields.
            if secure {
                continue;
            }
        }
        if depth < MAX_BFS_DEPTH {
            for (cb, cp) in get_children(conn, &bus, &path).into_iter().take(48) {
                queue.push_back((cb, cp, depth + 1));
            }
        }
    }

    *cache = Some(WindowHandleCache {
        window_key: win_key,
        window_title: win_title.clone(),
        handles: cached_handles,
        captured_at: Instant::now(),
    });
    (Some(win_title), elements)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_roles_and_redacts_passwords() {
        assert_eq!(
            classify_interactive_role(0, "push button"),
            Some(("button", false))
        );
        assert_eq!(
            classify_interactive_role(0, "entry"),
            Some(("input", false))
        );
        assert_eq!(classify_interactive_role(0, "link"), Some(("link", false)));
        assert_eq!(
            classify_interactive_role(0, "page tab"),
            Some(("tab", false))
        );
        assert_eq!(
            classify_interactive_role(ROLE_PASSWORD_TEXT, "entry"),
            Some(("password", true))
        );
        assert_eq!(
            classify_interactive_role(0, "password text"),
            Some(("password", true))
        );
        assert_eq!(classify_interactive_role(0, "panel"), None);
    }

    #[test]
    fn normalizes_extents_and_formats_compact_prompt_block() {
        let (cx, cy, rect) = normalize_extents(640, 400, 128, 40, 1280, 800).unwrap();
        assert_eq!((cx, cy), (550, 525));
        assert_eq!(rect, [500, 500, 600, 550]);
        assert!(normalize_extents(10, 10, 1, 1, 1280, 800).is_none());

        let els = vec![
            A11yElement {
                handle: ":1.42:/node/1".into(),
                role: "input",
                name: "From".into(),
                cx: 175,
                cy: 735,
                rect: [100, 710, 250, 760],
                focused: true,
            },
            A11yElement {
                handle: ":1.42:/node/2".into(),
                role: "password",
                name: "never-shown".into(),
                cx: 300,
                cy: 400,
                rect: [200, 380, 400, 420],
                focused: false,
            },
        ];
        let text = format_elements_for_llm(Some("Firefox — IRCTC"), &els).unwrap();
        assert!(text.contains("a11y_focused: Firefox — IRCTC"));
        assert!(text.contains("[input] \"From\" @(175,735)*"));
        assert!(text.contains("[password] @(300,400)"));
        assert!(!text.contains("never-shown"));
    }
}
