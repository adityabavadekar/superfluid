//! Pure-Rust click-through overlay HUD (`superfluid-hud`).

mod font;
mod render;

use anyhow::{Context, Result};
use clap::Parser;
use render::{Canvas, HudState};
use serde_json::Value;
use std::{
    io::{Read, Write},
    net::TcpStream,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

#[derive(Parser, Debug)]
#[command(
    name = "superfluid-hud",
    version,
    about = "Click-through overlay HUD for Superfluid"
)]
struct Args {
    /// Superfluid server base URL (e.g. `http://127.0.0.1:8787`).
    #[arg(long, default_value = "http://127.0.0.1:8787")]
    server: String,
    /// Optional demo speech bubble text (renders locally without server).
    #[arg(long)]
    demo_text: Option<String>,
    /// Auto-exit after N seconds in demo mode.
    #[arg(long, default_value_t = 0.0)]
    demo_seconds: f64,
    /// Show demo active cursor & click ripple.
    #[arg(long)]
    demo_cursor: bool,
}

fn http_get_json(host_port: &str, path: &str, timeout: Duration) -> Result<Value> {
    let mut stream = TcpStream::connect(host_port)
        .with_context(|| format!("failed to connect to {host_port}"))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\nAccept: application/json\r\n\r\n"
    );
    stream.write_all(req.as_bytes())?;
    let mut raw = Vec::with_capacity(4096);
    stream.read_to_end(&mut raw)?;
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .context("malformed HTTP response")?;
    let headers = std::str::from_utf8(&raw[..split]).unwrap_or("");
    let body = &raw[split + 4..];
    let decoded = if headers
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        decode_chunked(body)
    } else {
        body.to_vec()
    };
    let val: Value = serde_json::from_slice(&decoded)?;
    Ok(val)
}

fn decode_chunked(mut data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    while let Some(pos) = data.windows(2).position(|w| w == b"\r\n") {
        let len_str = std::str::from_utf8(&data[..pos]).unwrap_or("").trim();
        let len_hex = len_str.split(';').next().unwrap_or("");
        let Ok(n) = usize::from_str_radix(len_hex, 16) else {
            break;
        };
        data = &data[pos + 2..];
        if n == 0 || data.len() < n {
            break;
        }
        out.extend_from_slice(&data[..n]);
        data = &data[n..];
        if data.starts_with(b"\r\n") {
            data = &data[2..];
        }
    }
    out
}

fn parse_host_port(server: &str) -> String {
    let stripped = server
        .trim()
        .strip_prefix("http://")
        .or_else(|| server.trim().strip_prefix("https://"))
        .unwrap_or(server.trim());
    let host_port = stripped.split('/').next().unwrap_or("127.0.0.1:8787");
    if host_port.contains(':') {
        host_port.to_string()
    } else {
        format!("{host_port}:80")
    }
}

fn apply_server_event(st: &mut HudState, mic_active: &mut bool, ev: &Value, now_s: f64) {
    let et = ev["event"].as_str().unwrap_or("");
    match et {
        "OVERLAY_STATUS" => {
            let txt = ev["status"].as_str().unwrap_or("").trim();
            let thinking = ev["thinking"].as_bool().unwrap_or(false);
            if !txt.is_empty() {
                if !thinking {
                    *mic_active = true;
                }
                st.status_text = txt.to_string();
                st.status_thinking = thinking;
                st.status_visible = true;
            } else {
                *mic_active = false;
                st.status_visible = false;
            }
        }
        "OVERLAY_SAY" => {
            let txt = ev["text"].as_str().unwrap_or("").trim();
            let ttl_ms = ev["ttl_ms"].as_u64().unwrap_or(8000);
            if !txt.is_empty() {
                // Preserve explicit newlines for Markdown tables, headings, and lists.
                let cleaned = txt
                    .lines()
                    .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
                    .filter(|l| !l.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n");
                if !cleaned.is_empty() {
                    st.bubble_text = Some(cleaned);
                    st.bubble_expires_s = now_s + (ttl_ms as f64) / 1000.0;
                }
                if *mic_active {
                    st.status_text = "Listening".into();
                    st.status_thinking = false;
                    st.status_visible = true;
                }
            }
        }
        "ACTION_START" => {
            st.status_text = "Acting".into();
            st.status_thinking = true;
            st.status_visible = true;
            if let Some(act) = ev["action"].as_object() {
                let kind = act.get("kind").and_then(Value::as_str).unwrap_or("");
                match kind {
                    "click" | "double_click" | "right_click" | "move" => {
                        if let (Some(x), Some(y)) = (
                            act.get("x").and_then(Value::as_f64),
                            act.get("y").and_then(Value::as_f64),
                        ) {
                            let nx = (x as f32 / 1000.0).clamp(0.0, 1.0);
                            let ny = (y as f32 / 1000.0).clamp(0.0, 1.0);
                            st.cursor_x = nx;
                            st.cursor_y = ny;
                            st.target_x = nx;
                            st.target_y = ny;
                            if kind != "move" {
                                st.ripples.push((nx, ny, now_s));
                            }
                            st.cursor_visible = true;
                            st.cursor_active = true;
                            st.cursor_hide_at_s = st.cursor_hide_at_s.max(now_s + 2.0);
                        }
                    }
                    "drag" => {
                        if let (Some(x1), Some(y1), Some(x2), Some(y2)) = (
                            act.get("x1").and_then(Value::as_f64),
                            act.get("y1").and_then(Value::as_f64),
                            act.get("x2").and_then(Value::as_f64),
                            act.get("y2").and_then(Value::as_f64),
                        ) {
                            let sx = (x1 as f32 / 1000.0).clamp(0.0, 1.0);
                            let sy = (y1 as f32 / 1000.0).clamp(0.0, 1.0);
                            let ex = (x2 as f32 / 1000.0).clamp(0.0, 1.0);
                            let ey = (y2 as f32 / 1000.0).clamp(0.0, 1.0);
                            st.cursor_x = sx;
                            st.cursor_y = sy;
                            st.target_x = ex;
                            st.target_y = ey;
                            st.drag_trail = Some((sx, sy, ex, ey, now_s));
                            st.ripples.push((ex, ey, now_s));
                            st.cursor_visible = true;
                            st.cursor_active = true;
                            st.cursor_hide_at_s = st.cursor_hide_at_s.max(now_s + 2.2);
                        }
                    }
                    _ => {}
                }
            }
        }
        "DECISION_START" => {
            if ev["prompt"].as_str().is_some_and(|p| !p.trim().is_empty()) {
                st.status_text = "Thinking".into();
                st.status_thinking = true;
                st.status_visible = true;
            }
        }
        "VLM_RESPONSE" => {
            if let Some(arr) = ev["say"].as_array() {
                let parts: Vec<&str> = arr
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect();
                if let Some(&last) = parts.last() {
                    // When the final reply is a structured Markdown/multiline report, display it
                    // cleanly on its own instead of gluing earlier mid-task status lines onto its header.
                    let display = if last.contains('\n') || last.starts_with('|') {
                        last.to_string()
                    } else {
                        parts.join("\n")
                    };
                    st.bubble_text = Some(display);
                    st.bubble_expires_s = now_s + 8.5;
                }
            }
            st.cursor_active = false;
            st.cursor_hide_at_s = now_s + 1.0;
            if *mic_active {
                st.status_text = "Listening".into();
                st.status_thinking = false;
            } else {
                st.status_text = "Ready".into();
                st.status_thinking = false;
            }
            st.status_visible = true;
        }
        "USER_TAKEOVER" => {
            st.cursor_active = false;
            st.cursor_visible = false;
            st.ripples.clear();
        }
        "KILLSWITCH_STOP" => {
            st.cursor_active = false;
            st.cursor_hide_at_s = now_s + 0.5;
            st.status_text = "Stopped (2x Esc)".into();
            st.status_thinking = false;
            st.status_visible = true;
        }
        "PREEMPT" => {
            st.cursor_active = false;
            st.status_text = "Listening".into();
            st.status_thinking = false;
            st.status_visible = true;
        }
        "STT_RESULT" if ev["live"].as_bool().unwrap_or(false) => {
            *mic_active = true;
            st.status_text = "Listening".into();
            st.status_thinking = false;
            st.status_visible = true;
        }
        _ => {}
    }
}

fn spawn_poll_thread(
    server: String,
    state: Arc<Mutex<HudState>>,
    dirty: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    t0: Instant,
) {
    let host_port = parse_host_port(&server);
    thread::spawn(move || {
        let mut cursor: u64 = 0;
        let mut session: Option<String> = None;
        let mut mic_active = false;
        while !stop.load(Ordering::Relaxed) {
            if session.is_none() {
                match http_get_json(&host_port, "/config", Duration::from_secs(2)) {
                    Ok(cfg) => {
                        session = Some(cfg["session"].as_str().unwrap_or("active").to_string());
                        cursor = 0;
                        if !mic_active && let Ok(mut st) = state.lock() {
                            st.status_text = "Ready".into();
                            st.status_thinking = false;
                            st.status_visible = true;
                            dirty.store(true, Ordering::Release);
                        }
                    }
                    Err(_) => {
                        thread::sleep(Duration::from_millis(600));
                        continue;
                    }
                }
            }
            match http_get_json(
                &host_port,
                &format!("/events/{cursor}"),
                Duration::from_secs(3),
            ) {
                Ok(batch) => {
                    if let Some(nxt) = batch["next"].as_u64() {
                        cursor = nxt;
                    }
                    if let Some(events) = batch["events"].as_array()
                        && !events.is_empty()
                        && let Ok(mut st) = state.lock()
                    {
                        let now_s = t0.elapsed().as_secs_f64();
                        for ev in events {
                            apply_server_event(&mut st, &mut mic_active, ev, now_s);
                        }
                        dirty.store(true, Ordering::Release);
                    }
                }
                Err(_) => {
                    session = None;
                    thread::sleep(Duration::from_millis(500));
                    continue;
                }
            }
            thread::sleep(Duration::from_millis(40));
        }
    });
}

#[cfg(target_os = "linux")]
fn ensure_xwayland_env() {
    if std::env::var_os("DISPLAY").is_none() {
        // SAFETY: called once at startup before any threads are spawned.
        unsafe { std::env::set_var("DISPLAY", ":0") };
    }
    if std::env::var_os("XAUTHORITY").is_none()
        && let Ok(runtime_dir) = std::env::var("XDG_RUNTIME_DIR")
        && let Ok(entries) = std::fs::read_dir(&runtime_dir)
    {
        let mut auths: Vec<_> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with(".mutter-Xwaylandauth."))
            })
            .collect();
        auths.sort();
        if let Some(path) = auths.last() {
            // SAFETY: called once at startup before any threads are spawned.
            unsafe { std::env::set_var("XAUTHORITY", path) };
        }
    }
}

#[cfg(target_os = "linux")]
fn run_x11_overlay(
    state: Arc<Mutex<HudState>>,
    dirty: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    t0: Instant,
    demo_seconds: f64,
) -> Result<()> {
    use x11rb::connection::Connection;
    use x11rb::protocol::{
        shape::{self, SK, SO},
        xproto::*,
    };
    use x11rb::rust_connection::RustConnection;

    let (conn, screen_num) = RustConnection::connect(None)
        .context("failed to connect to X11/XWayland display (is DISPLAY/XAUTHORITY set?)")?;
    let screen = &conn.setup().roots[screen_num];
    let width = screen.width_in_pixels;
    let height = screen.height_in_pixels;

    let mut argb_visual: Option<Visualid> = None;
    for depth in &screen.allowed_depths {
        if depth.depth == 32 {
            for vis in &depth.visuals {
                if vis.class == VisualClass::TRUE_COLOR {
                    argb_visual = Some(vis.visual_id);
                    break;
                }
            }
        }
    }
    let visual = argb_visual.context("no 32-bit ARGB TrueColor visual available on display")?;

    let colormap = conn.generate_id()?;
    conn.create_colormap(ColormapAlloc::NONE, colormap, screen.root, visual)?;

    let win = conn.generate_id()?;
    let aux = CreateWindowAux::new()
        .background_pixel(0)
        .border_pixel(0)
        .override_redirect(1)
        .colormap(colormap);
    conn.create_window(
        32,
        win,
        screen.root,
        0,
        0,
        width,
        height,
        0,
        WindowClass::INPUT_OUTPUT,
        visual,
        &aux,
    )?;

    let _ = shape::rectangles(
        &conn,
        SO::SET,
        SK::INPUT,
        ClipOrdering::UNSORTED,
        win,
        0,
        0,
        &[],
    );

    let gc = conn.generate_id()?;
    conn.create_gc(gc, win, &CreateGCAux::new())?;

    conn.map_window(win)?;
    conn.configure_window(win, &ConfigureWindowAux::new().stack_mode(StackMode::ABOVE))?;
    conn.flush()?;

    let mut canvas = Canvas::new(width as usize, height as usize);
    let mut last_had_anim = true;
    let row_bytes = (width as usize) * 4;
    let max_chunk_rows = (192 * 1024 / row_bytes.max(1)).clamp(8, height as usize);

    while !stop.load(Ordering::Relaxed) {
        let now_s = t0.elapsed().as_secs_f64();
        if demo_seconds > 0.0 && now_s >= demo_seconds {
            break;
        }
        while conn.poll_for_event()?.is_some() {}

        let (snapshot, animating) = {
            let mut st = state.lock().unwrap();
            let had_bubble = st.bubble_text.is_some();
            st.tick(now_s);
            let expired_bubble = had_bubble && st.bubble_text.is_none();
            let anim = st.cursor_visible || !st.ripples.is_empty() || st.drag_trail.is_some();
            if expired_bubble {
                dirty.store(true, Ordering::Release);
            }
            (st.clone(), anim)
        };

        let need_draw = dirty.swap(false, Ordering::AcqRel) || animating || last_had_anim;
        if need_draw {
            canvas.render(&snapshot, now_s);
            let mut y = 0usize;
            while y < height as usize {
                let rows = max_chunk_rows.min(height as usize - y);
                let start = y * row_bytes;
                let end = (y + rows) * row_bytes;
                conn.put_image(
                    ImageFormat::Z_PIXMAP,
                    win,
                    gc,
                    width,
                    rows as u16,
                    0,
                    y as i16,
                    0,
                    32,
                    &canvas.pixels[start..end],
                )?;
                y += rows;
            }
            conn.configure_window(win, &ConfigureWindowAux::new().stack_mode(StackMode::ABOVE))?;
            conn.flush()?;
            last_had_anim = animating;
        }
        thread::sleep(Duration::from_millis(if animating { 16 } else { 50 }));
    }

    stop.store(true, Ordering::Relaxed);
    let _ = conn.unmap_window(win);
    let _ = conn.destroy_window(win);
    let _ = conn.flush();
    Ok(())
}

fn main() -> Result<()> {
    #[cfg(target_os = "linux")]
    ensure_xwayland_env();

    let args = Args::parse();
    let t0 = Instant::now();
    let state = Arc::new(Mutex::new(HudState::default()));
    let dirty = Arc::new(AtomicBool::new(true));
    let stop = Arc::new(AtomicBool::new(false));

    if args.demo_text.is_some() || args.demo_cursor {
        let mut st = state.lock().unwrap();
        st.status_text = "Thinking".into();
        st.status_thinking = true;
        if let Some(txt) = args.demo_text {
            st.bubble_text = Some(txt);
            st.bubble_expires_s = args.demo_seconds.max(5.0);
        }
        if args.demo_cursor {
            st.cursor_visible = true;
            st.cursor_active = true;
            st.cursor_x = 0.62;
            st.cursor_y = 0.44;
            st.target_x = 0.62;
            st.target_y = 0.44;
            st.ripples.push((0.62, 0.44, 0.0));
        }
    } else {
        spawn_poll_thread(args.server, state.clone(), dirty.clone(), stop.clone(), t0);
    }

    #[cfg(target_os = "linux")]
    {
        run_x11_overlay(state, dirty, stop, t0, args.demo_seconds)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (state, dirty, stop, t0);
        anyhow::bail!(
            "superfluid-hud native overlay is currently implemented for Linux X11/XWayland"
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn event_transitions_preserve_bulb_and_speech_semantics() {
        let mut st = HudState::default();
        let mut mic = false;
        assert!(!st.show_bulb());

        apply_server_event(
            &mut st,
            &mut mic,
            &json!({"event": "DECISION_START", "prompt": "open irctc"}),
            1.0,
        );
        assert_eq!(st.status_text, "Thinking");
        assert!(st.show_bulb());

        apply_server_event(
            &mut st,
            &mut mic,
            &json!({"event": "OVERLAY_SAY", "text": "Opening buses...", "ttl_ms": 5000}),
            1.5,
        );
        assert_eq!(st.bubble_text.as_deref(), Some("Opening buses..."));
        assert!(st.status_visible);

        apply_server_event(
            &mut st,
            &mut mic,
            &json!({"event": "ACTION_START", "action": {"kind": "click", "x": 500, "y": 400}}),
            2.0,
        );
        assert_eq!(st.status_text, "Acting");
        assert!(st.cursor_visible);
        assert_eq!(st.ripples.len(), 1);

        apply_server_event(&mut st, &mut mic, &json!({"event": "VLM_RESPONSE"}), 3.0);
        assert_eq!(st.status_text, "Ready");
        assert!(!st.show_bulb());
    }
}
