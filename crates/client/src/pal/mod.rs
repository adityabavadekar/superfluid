//! Platform Abstraction Layer (PAL) traits separating Superfluid's core
//! loops from OS-specific capture, audio, input injection and accessibility
//! backends.

#[cfg(target_os = "linux")]
pub mod a11y_linux;
pub mod capture_pinray;
pub mod input_dry_run;
#[cfg(target_os = "linux")]
pub mod input_linux;
#[cfg(target_os = "linux")]
pub mod shell_linux;
#[cfg(target_os = "linux")]
pub mod takeover_linux;

use anyhow::Result;
use pinray::VideoFrame;
use std::process::Command;
use superfluid_protocol::{
    dsl::Action,
    signal::{ShellRequest, ShellResponse, WindowInfo},
};

/// One captured desktop frame stamped on the client's monotonic clock.
pub struct CapturedFrame {
    pub id: u64,
    pub received_ns: u64,
    pub video: VideoFrame,
}

/// Pluggable visual frame producer (Wayland/X11, macOS ScreenCaptureKit,
/// Windows DXGI/WGC, or synthetic test sources).
/// Returns `(latest_frame_rx, health_events_rx)` so `force_send` on the
/// size-1 frame mailbox can never overwrite `SOURCE_GAP` or `SOURCE_STALL`.
pub trait FrameSource: Send + 'static {
    fn start(
        self: Box<Self>,
    ) -> (
        async_channel::Receiver<Result<CapturedFrame>>,
        async_channel::Receiver<FrameEvent>,
    );
}

/// Health and metadata events emitted alongside frames by any [`FrameSource`].
pub enum FrameEvent {
    Backend { name: String },
    Gap { reason: String },
    Stall { stalled_ms: u64 },
    Recovered { stalled_ms: u64 },
    Warning { detail: String },
}

/// Pluggable audio stream producer (Phase 4: mic + system loopback or WAV replay).
#[allow(dead_code)]
pub trait AudioSource: Send + 'static {
    fn sample_rate_hz(&self) -> u32;
}

/// Pluggable OS input actuator (dry-run by default; Phase 2 adds Linux uinput/libei/X11).
pub trait InputActuator: Send + Sync {
    fn name(&self) -> &'static str;
    /// Apply or simulate a single normalized DSL action. Returns elapsed execution ns.
    fn execute<'a>(
        &'a self,
        action: &'a Action,
        duration_hint_ms: u64,
    ) -> superfluid_protocol::transport::BoxFuture<'a, Result<u64>>;
}

/// One visible interactive element resolved from the OS accessibility tree,
/// normalized to Superfluid's `0..=1000` coordinate space.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct A11yElement {
    /// Opaque OS-scoped handle (`bus:path` on Linux AT-SPI2) for fast handle-cache refresh.
    pub handle: String,
    /// Normalized semantic role (`button`, `input`, `link`, `tab`, `checkbox`, `radio`, `combobox`, `menuitem`, `password`).
    pub role: &'static str,
    /// Visible accessible label (strictly empty for password fields).
    pub name: String,
    /// Normalized center X (`0..=1000`).
    pub cx: u16,
    /// Normalized center Y (`0..=1000`).
    pub cy: u16,
    /// Normalized bounding box `[x1, y1, x2, y2]` (`0..=1000`).
    pub rect: [u16; 4],
    /// Whether this control currently holds keyboard focus.
    pub focused: bool,
}

/// Optional accessibility tree boost (AT-SPI2 on Linux, AXUIElement on macOS, UIA on Windows).
/// Always runs strictly on the client behind this PAL boundary.
pub trait A11yProvider: Send + Sync {
    /// Query visible interactive controls in the focused window normalized to `screen_w x screen_h`.
    #[allow(dead_code)]
    fn snapshot_elements(&self, screen_w: u32, screen_h: u32) -> Result<Vec<A11yElement>>;
    /// Compact text summary of the focused window's interactive controls for the planner prompt.
    fn snapshot_text(&self, screen_w: u32, screen_h: u32) -> Result<Option<String>>;
    /// Invalidate cached window-scoped handles (e.g. on focus or layout change).
    fn invalidate_cache(&self) {}
}

/// Default no-op accessibility provider for pure-vision or unsupported environments.
#[allow(dead_code)]
pub struct NoopA11y;
impl A11yProvider for NoopA11y {
    fn snapshot_elements(&self, _screen_w: u32, _screen_h: u32) -> Result<Vec<A11yElement>> {
        Ok(Vec::new())
    }
    fn snapshot_text(&self, _screen_w: u32, _screen_h: u32) -> Result<Option<String>> {
        Ok(None)
    }
}

/// Client-side OS shell, window manager, launcher, and environment discovery PAL.
/// Always runs on the controlled machine (`superfluid-client`), never on the server.
pub trait ClientShell: Send + Sync {
    /// Short backend identifier for logs (`linux-dry-run`, `linux-shell`, `noop-shell`).
    fn name(&self) -> &'static str;
    /// Whether mutating OS shell actions (`launch_url`, `launch_app`, `focus_window`,
    /// `switch_desktop`, `open_launcher`) are armed.
    fn is_armed(&self) -> bool;
    /// OS label exposed to the planner LLM (`linux`, `macos`, `windows`).
    fn os_name(&self) -> &'static str {
        std::env::consts::OS
    }
    /// Dynamic one-line summary of discovered OS, desktop, launcher, and default apps.
    fn os_profile_summary(&self) -> String {
        format!("os={}", self.os_name())
    }
    /// OS-specific computer-use guidance injected into the planner system prompt.
    fn os_guidance(&self) -> String {
        match self.os_name() {
            "macos" => "OS guide (macOS): PrimaryMod=Cmd (Cmd+t/w/l/f/c/v/z/a, Cmd+Tab switch app, Cmd+Space Spotlight, Ctrl+Left/Right Spaces). Use switch_or_launch/open_url over icon hunting.".into(),
            "windows" => "OS guide (Windows): PrimaryMod=Ctrl (Ctrl+t/w/l/f/c/v/z/a, Alt+Tab switch window, Win+Ctrl+Left/Right virtual desktops, Super Start Menu). Use switch_or_launch/open_url over icon hunting.".into(),
            _ => "OS guide (Linux): PrimaryMod=Ctrl (Ctrl+t/w/l/f/c/v/z/a, Alt+Left/Right browser back/fwd, F11 fullscreen). Use switch_or_launch/switch_desktop/open_url over icon hunting.".into(),
        }
    }
    /// Snapshot open windows across desktops/workspaces on the client machine.
    fn list_windows(&self) -> Vec<WindowInfo>;
    /// Launch a URL via the client OS handler (`xdg-open`, `open`, `start`).
    fn launch_url(&self, url: &str) -> Result<bool>;
    /// Launch a desktop application on the client machine.
    fn launch_app(&self, app: &str) -> Result<bool>;
    /// Focus an open window by ID on the client machine.
    fn focus_window(&self, id: &str) -> Result<bool>;
    /// Current 1-indexed virtual desktop/workspace number if supported.
    fn current_desktop(&self) -> Option<u32> {
        None
    }
    /// Total number of virtual desktops/workspaces if supported.
    fn desktop_count(&self) -> Option<u32> {
        None
    }
    /// Switch virtual desktop/workspace directly via compositor IPC.
    fn switch_desktop(&self, _target: &str) -> Result<bool> {
        Ok(false)
    }
    /// Trigger the user's active OS app launcher directly via native IPC.
    fn open_launcher(&self) -> Result<bool> {
        Ok(false)
    }
    /// Shortcut actions to open the OS app launcher (fallback when IPC is unavailable).
    fn launcher_shortcut(&self) -> Vec<Action> {
        vec![Action::Key {
            chord: "Alt+space".into(),
        }]
    }
    /// Update known capture resolution (`width x height` pixels) so client-side
    /// accessibility providers normalize screen coordinates accurately to `0..=1000`.
    fn set_screen_size(&self, _w: u32, _h: u32) {}
    /// Optional compact semantic accessibility tree snippet for the focused window.
    fn a11y_snapshot_text(&self) -> Option<String> {
        None
    }
    /// Run a strictly read-only inspection command on the client machine.
    fn run_readonly_cmd(&self, _cmd: &str) -> Result<String> {
        anyhow::bail!("read-only command inspection is not implemented on this OS")
    }
    /// Compact live window & time snapshot injected into the planner prompt.
    fn snapshot_for_llm(&self) -> String {
        let windows = self.list_windows();
        let focused = windows.iter().find(|w| w.focused);
        let mut out = format!("os: {}\n", self.os_name());
        if let Some(d) = self.current_desktop() {
            match self.desktop_count().filter(|&n| n > 0) {
                Some(total) => out.push_str(&format!("desktop: {d}/{total}\n")),
                None => out.push_str(&format!("desktop: {d}\n")),
            }
        }
        match focused {
            Some(f) => out.push_str(&format!(
                "focused: {} | {} | id={}\n",
                f.app_id, f.title, f.id
            )),
            None => out.push_str("focused: unknown\n"),
        }
        out.push_str("windows:\n");
        if windows.is_empty() {
            out.push_str("  (none visible to shell backend)\n");
        } else {
            for w in windows.iter().take(8) {
                let mark = if w.focused { "*" } else { " " };
                let short_title: String = w.title.chars().take(48).collect();
                out.push_str(&format!(
                    "  {mark} id={} | app={} | title={}\n",
                    w.id, w.app_id, short_title
                ));
            }
        }
        if let Some(a11y) = self.a11y_snapshot_text() {
            out.push_str(&a11y);
        }
        if let Ok(t) = Command::new("date").arg("+%Y-%m-%d %H:%M:%S %Z").output()
            && t.status.success()
        {
            let ts = String::from_utf8_lossy(&t.stdout).trim().to_string();
            if !ts.is_empty() {
                out.push_str(&format!("local_time: {ts}\n"));
            }
        }
        out
    }
}

/// Dispatch one WebRTC [`ShellRequest`] against the local client [`ClientShell`].
pub fn dispatch_shell_request(shell: &dyn ClientShell, req: ShellRequest) -> ShellResponse {
    match req {
        ShellRequest::ListWindows => ShellResponse::Windows {
            windows: shell.list_windows(),
        },
        ShellRequest::LaunchUrl { url } => match shell.launch_url(&url) {
            Ok(ok) => ShellResponse::Bool { ok },
            Err(e) => ShellResponse::Error {
                message: e.to_string(),
            },
        },
        ShellRequest::LaunchApp { app } => match shell.launch_app(&app) {
            Ok(ok) => ShellResponse::Bool { ok },
            Err(e) => ShellResponse::Error {
                message: e.to_string(),
            },
        },
        ShellRequest::FocusWindow { id } => match shell.focus_window(&id) {
            Ok(ok) => ShellResponse::Bool { ok },
            Err(e) => ShellResponse::Error {
                message: e.to_string(),
            },
        },
        ShellRequest::CurrentDesktop => ShellResponse::Desktop {
            desktop: shell.current_desktop(),
        },
        ShellRequest::SwitchDesktop { target } => match shell.switch_desktop(&target) {
            Ok(ok) => ShellResponse::Bool { ok },
            Err(e) => ShellResponse::Error {
                message: e.to_string(),
            },
        },
        ShellRequest::OpenLauncher => match shell.open_launcher() {
            Ok(ok) => ShellResponse::Bool { ok },
            Err(e) => ShellResponse::Error {
                message: e.to_string(),
            },
        },
        ShellRequest::RunReadonlyCmd { cmd } => match shell.run_readonly_cmd(&cmd) {
            Ok(text) => ShellResponse::Text { text },
            Err(e) => ShellResponse::Error {
                message: e.to_string(),
            },
        },
        ShellRequest::SnapshotForLlm => ShellResponse::Text {
            text: shell.snapshot_for_llm(),
        },
    }
}

/// Safe fallback shell for platforms without a native shell PAL yet.
#[allow(dead_code)]
pub struct NoopClientShell;

impl ClientShell for NoopClientShell {
    fn name(&self) -> &'static str {
        "noop-shell"
    }
    fn is_armed(&self) -> bool {
        false
    }
    fn list_windows(&self) -> Vec<WindowInfo> {
        Vec::new()
    }
    fn launch_url(&self, _url: &str) -> Result<bool> {
        Ok(false)
    }
    fn launch_app(&self, _app: &str) -> Result<bool> {
        Ok(false)
    }
    fn focus_window(&self, _id: &str) -> Result<bool> {
        Ok(false)
    }
}
