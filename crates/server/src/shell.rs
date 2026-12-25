//! Server-side OS shell abstraction (`SystemShell`) and WebRTC RPC proxy
//! (`RemoteSystemShell`).
//!
//! `superfluid-server` NEVER inspects or mutates its own host OS. Every OS
//! query (`list_windows`, `snapshot_for_llm`, `run_readonly_cmd`) and every
//! armed side effect (`launch_url`, `launch_app`, `focus_window`,
//! `switch_desktop`, `open_launcher`) is sent over the active WebRTC data
//! channel to `superfluid-client`, where it executes on the controlled
//! machine behind the client's PAL boundary.

use crate::prompts::{DEFAULT_CLIENT_ENV, system_with_client_env};
use crate::tools::{PlannerTool, scroll_action};
use anyhow::{Result, anyhow, bail};
use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread,
    time::Duration,
};
use superfluid_protocol::{
    dsl::Action,
    signal::{ServerMessage, ShellRequest, ShellResponse, WindowInfo},
};
use webrtc::data_channel::RTCDataChannel;

/// High-level semantic skill outcome produced by executing a [`PlannerTool`].
#[derive(Debug, Clone)]
pub struct SkillOutcome {
    /// Exact branch taken (e.g. `switched_window`, `launched_direct`, `reused_empty_tab`).
    pub branch: &'static str,
    /// Human-readable summary logged in `ROUTED` telemetry.
    pub summary: String,
    /// Optional DSL actions to dispatch to `superfluid-client` over WebRTC.
    pub actions: Vec<Action>,
    /// Whether an OS side effect (launch/focus) actually executed.
    #[allow(dead_code)]
    pub executed_os: bool,
    /// Optional message/question emitted via `say` for the desktop/dashboard overlay.
    pub say: Option<String>,
    /// Optional live observation output (e.g. from `run_cmd`) that triggers an automatic
    /// chained follow-up step inside the same epoch so the agent completes the full flow.
    pub observation: Option<String>,
}

/// Pluggable OS window/app/URL/launcher interface used by the server planner.
/// In production this is backed by [`RemoteSystemShell`] (proxied over WebRTC
/// to the connected `superfluid-client`); unit tests inject `FakeShell`.
pub trait SystemShell: Send + Sync {
    /// Short backend identifier for logs (`remote-shell`, `remote-dry-run`, `remote-unconnected`).
    #[allow(dead_code)]
    fn name(&self) -> &'static str;
    /// OS label of the connected client (`linux`, `macos`, `windows`, `unknown`).
    fn os_name(&self) -> &'static str {
        "linux"
    }
    /// Snapshot open windows across desktops/workspaces on the client machine.
    fn list_windows(&self) -> Vec<WindowInfo>;
    /// Launch a URL via the client OS handler (`xdg-open`, `open`, `start`).
    fn launch_url(&self, url: &str) -> Result<bool>;
    /// Launch a desktop application on the client machine.
    fn launch_app(&self, app: &str) -> Result<bool>;
    /// Focus an open window by ID on the client machine.
    fn focus_window(&self, id: &str) -> Result<bool>;
    /// Current 1-indexed virtual desktop/workspace number on the client.
    #[allow(dead_code)]
    fn current_desktop(&self) -> Option<u32> {
        None
    }
    /// Switch virtual desktop/workspace directly via client compositor IPC.
    fn switch_desktop(&self, _target: &str) -> Result<bool> {
        Ok(false)
    }
    /// Dynamic one-line summary of the connected client's OS, desktop, launcher, and default apps.
    #[allow(dead_code)]
    fn os_profile_summary(&self) -> String {
        format!("os={}", self.os_name())
    }
    /// OS-specific computer-use guidance for the connected client.
    fn os_guidance(&self) -> String {
        DEFAULT_CLIENT_ENV.to_string()
    }
    /// Cached full static system prompt (`UNIFIED_SYSTEM + os_guidance`) for the active client.
    fn system_prompt(&self) -> Arc<str> {
        system_with_client_env(&self.os_guidance())
    }
    /// Trigger the client's active OS app launcher directly via native IPC.
    fn open_launcher(&self) -> Result<bool> {
        Ok(false)
    }
    /// Shortcut actions to open the client's OS app launcher (fallback when IPC is unavailable).
    fn launcher_shortcut(&self) -> Vec<Action> {
        vec![Action::Key {
            chord: "Alt+space".into(),
        }]
    }
    /// Run a strictly read-only inspection command on the client machine.
    fn run_readonly_cmd(&self, _cmd: &str) -> Result<String> {
        bail!("read-only command inspection requires a connected client")
    }
    /// Compact live window & time snapshot from the client machine.
    fn snapshot_for_llm(&self) -> String {
        format!(
            "os: {}
focused: unknown
windows:
  (no client connected)
",
            self.os_name()
        )
    }
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
struct RemoteClientInfo {
    connected: bool,
    os_name: &'static str,
    shell_name: String,
    armed_shell: bool,
    os_profile_summary: String,
    os_guidance: String,
    launcher_shortcut: Vec<Action>,
    system_prompt: Arc<str>,
}

impl Default for RemoteClientInfo {
    fn default() -> Self {
        let os_guidance = DEFAULT_CLIENT_ENV.to_string();
        let system_prompt = system_with_client_env(&os_guidance);
        Self {
            connected: false,
            os_name: "unknown",
            shell_name: "remote-unconnected".into(),
            armed_shell: false,
            os_profile_summary: "awaiting client connection".into(),
            os_guidance,
            launcher_shortcut: vec![Action::Key {
                chord: "Alt+space".into(),
            }],
            system_prompt,
        }
    }
}

fn static_os_label(os: &str) -> &'static str {
    match os.to_ascii_lowercase().as_str() {
        "linux" => "linux",
        "macos" | "darwin" => "macos",
        "windows" => "windows",
        _ => "unknown",
    }
}

/// Server-side [`SystemShell`] proxy that forwards every OS query and armed
/// shell action over the active WebRTC data channel to `superfluid-client`.
pub struct RemoteSystemShell {
    dc_slot: Arc<Mutex<Option<Arc<RTCDataChannel>>>>,
    rt: tokio::runtime::Handle,
    info: RwLock<RemoteClientInfo>,
    next_id: AtomicU64,
    pending: Arc<Mutex<HashMap<u64, mpsc::SyncSender<ShellResponse>>>>,
}

impl RemoteSystemShell {
    pub fn new(
        dc_slot: Arc<Mutex<Option<Arc<RTCDataChannel>>>>,
        rt: tokio::runtime::Handle,
    ) -> Self {
        Self {
            dc_slot,
            rt,
            info: RwLock::new(RemoteClientInfo::default()),
            next_id: AtomicU64::new(1),
            pending: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Update cached client OS profile & prebuilt system prompt when `ClientHello` arrives.
    pub fn handle_client_hello(
        &self,
        os_name: String,
        shell_name: String,
        armed_shell: bool,
        os_profile_summary: String,
        os_guidance: String,
        launcher_shortcut: Vec<Action>,
    ) {
        let system_prompt = system_with_client_env(&os_guidance);
        let is_gnome = os_profile_summary.to_ascii_lowercase().contains("gnome")
            || os_guidance.to_ascii_lowercase().contains("gnome");
        let is_alt_space_only = matches!(
            launcher_shortcut.as_slice(),
            [Action::Key { chord }] if chord.eq_ignore_ascii_case("Alt+space")
        );
        // Never fire `Alt+space` on GNOME — GNOME binds `<Alt>space` to the
        // Window Menu (first item: "Take Screenshot"), not an app launcher.
        let safe_launcher_shortcut =
            if launcher_shortcut.is_empty() || (is_gnome && is_alt_space_only) {
                vec![Action::Key {
                    chord: if is_gnome { "Super" } else { "Alt+space" }.into(),
                }]
            } else {
                launcher_shortcut
            };
        let mut guard = self.info.write().unwrap();
        *guard = RemoteClientInfo {
            connected: true,
            os_name: static_os_label(&os_name),
            shell_name,
            armed_shell,
            os_profile_summary,
            os_guidance,
            launcher_shortcut: safe_launcher_shortcut,
            system_prompt,
        };
    }

    /// Complete an in-flight RPC call when `ClientMessage::ShellResult` arrives.
    pub fn handle_shell_result(&self, id: u64, res: ShellResponse) {
        if let Some(tx) = self.pending.lock().unwrap().remove(&id) {
            let _ = tx.try_send(res);
        }
    }

    /// Wake any pending RPC waiters immediately when a client disconnects or is replaced.
    pub fn cancel_pending(&self) {
        self.pending.lock().unwrap().clear();
    }

    fn call(&self, req: ShellRequest, timeout: Duration) -> Result<ShellResponse> {
        let dc = self
            .dc_slot
            .lock()
            .unwrap()
            .clone()
            .ok_or_else(|| anyhow!("no client connected"))?;
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let text = serde_json::to_string(&ServerMessage::ShellCall { id, req })?;
        let (tx, rx) = mpsc::sync_channel(1);
        self.pending.lock().unwrap().insert(id, tx);

        let pending_send = self.pending.clone();
        self.rt.spawn(async move {
            if dc.send_text(text).await.is_err() {
                // Dropping the sender immediately wakes `rx.recv_timeout`.
                pending_send.lock().unwrap().remove(&id);
            }
        });

        match rx.recv_timeout(timeout) {
            Ok(resp) => Ok(resp),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                self.pending.lock().unwrap().remove(&id);
                bail!("client shell RPC timed out after {}ms", timeout.as_millis())
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                self.pending.lock().unwrap().remove(&id);
                bail!("client disconnected during shell RPC")
            }
        }
    }
}

impl SystemShell for RemoteSystemShell {
    fn name(&self) -> &'static str {
        let g = self.info.read().unwrap();
        if !g.connected {
            "remote-unconnected"
        } else if g.armed_shell {
            "remote-shell"
        } else {
            "remote-dry-run"
        }
    }

    fn os_name(&self) -> &'static str {
        self.info.read().unwrap().os_name
    }

    fn os_profile_summary(&self) -> String {
        self.info.read().unwrap().os_profile_summary.clone()
    }

    fn os_guidance(&self) -> String {
        self.info.read().unwrap().os_guidance.clone()
    }

    fn system_prompt(&self) -> Arc<str> {
        self.info.read().unwrap().system_prompt.clone()
    }

    fn launcher_shortcut(&self) -> Vec<Action> {
        self.info.read().unwrap().launcher_shortcut.clone()
    }

    fn list_windows(&self) -> Vec<WindowInfo> {
        match self.call(ShellRequest::ListWindows, Duration::from_millis(2500)) {
            Ok(ShellResponse::Windows { windows }) => windows,
            _ => Vec::new(),
        }
    }

    fn launch_url(&self, url: &str) -> Result<bool> {
        match self.call(
            ShellRequest::LaunchUrl {
                url: url.to_string(),
            },
            Duration::from_millis(2500),
        )? {
            ShellResponse::Bool { ok } => Ok(ok),
            ShellResponse::Error { message } => bail!("{message}"),
            _ => Ok(false),
        }
    }

    fn launch_app(&self, app: &str) -> Result<bool> {
        match self.call(
            ShellRequest::LaunchApp {
                app: app.to_string(),
            },
            Duration::from_millis(2500),
        )? {
            ShellResponse::Bool { ok } => Ok(ok),
            ShellResponse::Error { message } => bail!("{message}"),
            _ => Ok(false),
        }
    }

    fn focus_window(&self, id: &str) -> Result<bool> {
        match self.call(
            ShellRequest::FocusWindow { id: id.to_string() },
            Duration::from_millis(2500),
        )? {
            ShellResponse::Bool { ok } => Ok(ok),
            ShellResponse::Error { message } => bail!("{message}"),
            _ => Ok(false),
        }
    }

    fn current_desktop(&self) -> Option<u32> {
        match self.call(ShellRequest::CurrentDesktop, Duration::from_millis(1500)) {
            Ok(ShellResponse::Desktop { desktop }) => desktop,
            _ => None,
        }
    }

    fn switch_desktop(&self, target: &str) -> Result<bool> {
        match self.call(
            ShellRequest::SwitchDesktop {
                target: target.to_string(),
            },
            Duration::from_millis(2500),
        )? {
            ShellResponse::Bool { ok } => Ok(ok),
            ShellResponse::Error { message } => bail!("{message}"),
            _ => Ok(false),
        }
    }

    fn open_launcher(&self) -> Result<bool> {
        match self.call(ShellRequest::OpenLauncher, Duration::from_millis(2500))? {
            ShellResponse::Bool { ok } => Ok(ok),
            ShellResponse::Error { message } => bail!("{message}"),
            _ => Ok(false),
        }
    }

    fn run_readonly_cmd(&self, cmd: &str) -> Result<String> {
        match self.call(
            ShellRequest::RunReadonlyCmd {
                cmd: cmd.to_string(),
            },
            Duration::from_millis(6500),
        )? {
            ShellResponse::Text { text } => Ok(text),
            ShellResponse::Error { message } => bail!("{message}"),
            _ => bail!("unexpected shell response"),
        }
    }

    fn snapshot_for_llm(&self) -> String {
        match self.call(ShellRequest::SnapshotForLlm, Duration::from_millis(2500)) {
            Ok(ShellResponse::Text { text }) => text,
            _ => format!(
                "os: {}
focused: unknown
windows:
  (window list unavailable on this compositor — rely on screenshot)
",
                self.os_name()
            ),
        }
    }
}

/// True when a window title/app_id belongs to a desktop web browser.
pub fn is_browser(win: &WindowInfo) -> bool {
    let hay = format!("{} {}", win.app_id, win.title).to_ascii_lowercase();
    [
        "chrome", "chromium", "firefox", "brave", "vivaldi", "edge", "zen", "helium", "arc",
    ]
    .iter()
    .any(|k| hay.contains(k))
}

/// True when the active browser tab looks empty (safe to navigate in-place).
pub fn is_empty_tab_title(title: &str) -> bool {
    let t = title.trim().to_ascii_lowercase();
    t.is_empty()
        || t.starts_with("new tab")
        || t.starts_with("about:blank")
        || t.starts_with("start page")
        || t.starts_with("untitled")
        || matches!(
            t.as_str(),
            "google chrome" | "chromium" | "mozilla firefox" | "brave"
        )
}

fn find_matching_window<'a>(
    windows: &'a [WindowInfo],
    app: &str,
    window_id: Option<&str>,
) -> Option<&'a WindowInfo> {
    if let Some(id) = window_id
        && let Some(w) = windows.iter().find(|w| w.id == id)
    {
        return Some(w);
    }
    let needle = app.to_ascii_lowercase();
    if needle.is_empty() {
        return None;
    }
    // Prefer exact app_id match before fuzzy substring match (so "chrome"
    // picks `google-chrome` over unrelated tabs mentioning "chrome").
    windows
        .iter()
        .find(|w| w.app_id.to_ascii_lowercase() == needle)
        .or_else(|| {
            windows
                .iter()
                .find(|w| w.app_id.to_ascii_lowercase().contains(&needle))
        })
        .or_else(|| {
            windows
                .iter()
                .find(|w| w.title.to_ascii_lowercase().contains(&needle))
        })
}

/// Execute one branching [`PlannerTool`] against live window state.
pub fn execute_tool(tool: &PlannerTool, shell: &dyn SystemShell) -> SkillOutcome {
    match tool {
        PlannerTool::SwitchOrLaunch { app, window_id } => {
            let windows = shell.list_windows();
            if let Some(win) = find_matching_window(&windows, app, window_id.as_deref()) {
                if win.focused {
                    return SkillOutcome {
                        branch: "already_focused",
                        summary: format!("already focused on '{}' ({})", win.title, win.app_id),
                        actions: Vec::new(),
                        executed_os: false,
                        say: None,
                        observation: None,
                    };
                }
                let ok = shell.focus_window(&win.id).unwrap_or(false);
                // Take responsibility: verify the window actually gained focus when armed.
                let mut verified = false;
                if ok {
                    for attempt in 0..3 {
                        thread::sleep(Duration::from_millis(80));
                        let after = shell.list_windows();
                        if after.iter().any(|w| w.id == win.id && w.focused) {
                            verified = true;
                            break;
                        }
                        if attempt == 1 {
                            let _ = shell.focus_window(&win.id);
                        }
                    }
                }
                return SkillOutcome {
                    branch: if ok && verified {
                        "switched_window_verified"
                    } else if ok {
                        "switched_window"
                    } else {
                        "dry_run_switch_window"
                    },
                    summary: if ok {
                        format!(
                            "switched window to '{}' ({}) [verified={verified}]",
                            win.title, win.app_id
                        )
                    } else {
                        format!(
                            "dry-run: would switch to '{}' ({}) [--arm-input]",
                            win.title, win.app_id
                        )
                    },
                    actions: Vec::new(),
                    executed_os: ok,
                    say: None,
                    observation: None,
                };
            }
            // App is not visible in window list: try direct launch, then verify window appears & focus it.
            if shell.launch_app(app).unwrap_or(false) {
                let mut appeared = false;
                let mut saw_any_window = false;
                for _ in 0..6 {
                    thread::sleep(Duration::from_millis(150));
                    let after = shell.list_windows();
                    if !after.is_empty() {
                        saw_any_window = true;
                    }
                    if let Some(spawned) = find_matching_window(&after, app, None) {
                        if !spawned.focused {
                            let _ = shell.focus_window(&spawned.id);
                        }
                        appeared = true;
                        break;
                    }
                }
                let summary = if appeared {
                    format!("launched and focused '{app}' [visible=true]")
                } else if !saw_any_window {
                    format!(
                        "launch requested for '{app}' (window list unavailable on this compositor — verify on the fresh screenshot before relaunching)"
                    )
                } else {
                    format!("app '{app}' not running — launched directly [visible=false]")
                };
                return SkillOutcome {
                    branch: if appeared {
                        "launched_verified"
                    } else {
                        "launched_direct"
                    },
                    summary,
                    actions: Vec::new(),
                    executed_os: true,
                    say: None,
                    observation: None,
                };
            }
            let opened_native = shell.open_launcher().unwrap_or(false);
            let mut actions = if opened_native {
                Vec::new()
            } else {
                shell.launcher_shortcut()
            };
            actions.push(Action::Wait { duration_ms: 250 });
            actions.push(Action::Type { text: app.clone() });
            actions.push(Action::Key {
                chord: "Enter".into(),
            });
            SkillOutcome {
                branch: "os_launcher_fallback",
                summary: if opened_native {
                    format!("app '{app}' not running — opened native launcher to launch it")
                } else {
                    format!("app '{app}' not running — opening OS launcher to launch it")
                },
                actions,
                executed_os: opened_native,
                say: None,
                observation: None,
            }
        }
        PlannerTool::SwitchDesktop { target } => {
            let ok = shell.switch_desktop(target).unwrap_or(false);
            SkillOutcome {
                branch: if ok {
                    "switched_desktop"
                } else {
                    "dry_run_switch_desktop"
                },
                summary: if ok {
                    format!("switched desktop -> {target}")
                } else {
                    format!("dry-run: would switch desktop -> {target} [--arm-input]")
                },
                actions: Vec::new(),
                executed_os: ok,
                say: None,
                observation: None,
            }
        }
        PlannerTool::OpenUrl { url, browser } => {
            let low = url.to_ascii_lowercase();
            if !(low.starts_with("http://") || low.starts_with("https://"))
                || low.contains("placeholder")
                || url.contains('<')
                || url.contains('>')
            {
                return SkillOutcome {
                    branch: "invalid_url_skipped",
                    summary: format!("skipped invalid/placeholder url '{url}'"),
                    actions: Vec::new(),
                    executed_os: false,
                    say: None,
                    observation: None,
                };
            }
            let windows = shell.list_windows();
            let target_browser = browser
                .as_deref()
                .and_then(|b| find_matching_window(&windows, b, None))
                .or_else(|| windows.iter().find(|w| w.focused && is_browser(w)))
                .or_else(|| windows.iter().find(|w| is_browser(w)));
            if let Some(browser) = target_browser {
                // If a non-browser window (e.g. terminal or editor) is currently focused,
                // NEVER blindly send Ctrl+L/Ctrl+T + Type URL unless the browser window
                // actually gains verified focus! Prefer OS URL handler (`xdg-open`) or
                // verified focus switch so URLs never leak into a terminal as `^L`.
                if !browser.focused {
                    let focused_ok = shell.focus_window(&browser.id).unwrap_or(false);
                    let mut verified = false;
                    if focused_ok {
                        for _ in 0..4 {
                            thread::sleep(Duration::from_millis(80));
                            if shell
                                .list_windows()
                                .iter()
                                .any(|w| w.id == browser.id && w.focused)
                            {
                                verified = true;
                                break;
                            }
                        }
                    }
                    if !verified {
                        // Safe OS-level open: opens directly in default browser without
                        // typing a single keystroke into whatever terminal/app is focused.
                        let ok = shell.launch_url(url).unwrap_or(false);
                        return SkillOutcome {
                            branch: if ok {
                                "launched_url_safe"
                            } else {
                                "dry_run_launch_url"
                            },
                            summary: if ok {
                                format!("launched {url} via OS URL handler (browser not focused)")
                            } else {
                                format!(
                                    "dry-run: would open {url} via OS URL handler [--arm-input]"
                                )
                            },
                            actions: Vec::new(),
                            executed_os: ok,
                            say: None,
                            observation: None,
                        };
                    }
                    let mut actions = vec![Action::Wait { duration_ms: 150 }];
                    let branch = if is_empty_tab_title(&browser.title) {
                        actions.push(Action::Key {
                            chord: "PrimaryMod+l".into(),
                        });
                        "focused_browser_reuse_tab"
                    } else {
                        actions.push(Action::Key {
                            chord: "PrimaryMod+t".into(),
                        });
                        "focused_browser_new_tab"
                    };
                    actions.push(Action::Wait { duration_ms: 140 });
                    actions.push(Action::Type { text: url.clone() });
                    actions.push(Action::Wait { duration_ms: 40 });
                    actions.push(Action::Key {
                        chord: "Enter".into(),
                    });
                    return SkillOutcome {
                        branch,
                        summary: format!("open {url} ({branch} on '{}')", browser.app_id),
                        actions,
                        executed_os: true,
                        say: None,
                        observation: None,
                    };
                }
                let mut actions = Vec::new();
                let branch = if is_empty_tab_title(&browser.title) {
                    actions.push(Action::Key {
                        chord: "PrimaryMod+l".into(),
                    });
                    "reused_empty_tab"
                } else {
                    actions.push(Action::Key {
                        chord: "PrimaryMod+t".into(),
                    });
                    "opened_new_tab"
                };
                actions.push(Action::Wait { duration_ms: 140 });
                actions.push(Action::Type { text: url.clone() });
                actions.push(Action::Wait { duration_ms: 40 });
                actions.push(Action::Key {
                    chord: "Enter".into(),
                });
                return SkillOutcome {
                    branch,
                    summary: format!("open {url} ({branch} on '{}')", browser.app_id),
                    actions,
                    executed_os: false,
                    say: None,
                    observation: None,
                };
            }
            let ok = shell.launch_url(url).unwrap_or(false);
            SkillOutcome {
                branch: if ok {
                    "launched_url"
                } else {
                    "dry_run_launch_url"
                },
                summary: if ok {
                    format!("opened {url} in browser")
                } else {
                    format!("dry-run: would open {url} in browser [--arm-shell]")
                },
                actions: Vec::new(),
                executed_os: ok,
                say: None,
                observation: None,
            }
        }
        PlannerTool::OpenLauncher => {
            let opened_native = shell.open_launcher().unwrap_or(false);
            SkillOutcome {
                branch: if opened_native {
                    "open_launcher_native"
                } else {
                    "open_launcher"
                },
                summary: if opened_native {
                    "opened active OS launcher via native IPC".into()
                } else {
                    "opening OS launcher".into()
                },
                actions: if opened_native {
                    Vec::new()
                } else {
                    shell.launcher_shortcut()
                },
                executed_os: opened_native,
                say: None,
                observation: None,
            }
        }
        PlannerTool::Key { chord } => SkillOutcome {
            branch: "key",
            summary: format!("press {chord}"),
            actions: vec![Action::Key {
                chord: chord.clone(),
            }],
            executed_os: false,
            say: None,
            observation: None,
        },
        PlannerTool::Type { text } => SkillOutcome {
            branch: "type",
            summary: format!("type {} chars", text.len()),
            actions: vec![Action::Type { text: text.clone() }],
            executed_os: false,
            say: None,
            observation: None,
        },
        PlannerTool::Scroll { direction } => SkillOutcome {
            branch: "scroll",
            summary: format!("scroll {direction}"),
            actions: vec![scroll_action(direction)],
            executed_os: false,
            say: None,
            observation: None,
        },
        PlannerTool::Wait { ms } => SkillOutcome {
            branch: "wait",
            summary: format!("wait {ms} ms"),
            actions: vec![Action::Wait { duration_ms: *ms }],
            executed_os: false,
            say: None,
            observation: None,
        },
        PlannerTool::Click { x, y } => SkillOutcome {
            branch: "click",
            summary: format!("click {x} {y}"),
            actions: vec![Action::Click { x: *x, y: *y }],
            executed_os: false,
            say: None,
            observation: None,
        },
        PlannerTool::DoubleClick { x, y } => SkillOutcome {
            branch: "double_click",
            summary: format!("double_click {x} {y}"),
            actions: vec![Action::DoubleClick { x: *x, y: *y }],
            executed_os: false,
            say: None,
            observation: None,
        },
        PlannerTool::RightClick { x, y } => SkillOutcome {
            branch: "right_click",
            summary: format!("right_click {x} {y}"),
            actions: vec![Action::RightClick { x: *x, y: *y }],
            executed_os: false,
            say: None,
            observation: None,
        },
        PlannerTool::Drag { x1, y1, x2, y2 } => SkillOutcome {
            branch: "drag",
            summary: format!("drag {x1} {y1} -> {x2} {y2}"),
            actions: vec![Action::Drag {
                x1: *x1,
                y1: *y1,
                x2: *x2,
                y2: *y2,
            }],
            executed_os: false,
            say: None,
            observation: None,
        },
        PlannerTool::RawActions { actions, plan } => SkillOutcome {
            branch: "ops_batch",
            summary: match plan {
                Some(p) => format!("plan({p}) -> {} ops", actions.len()),
                None => format!("{} ops", actions.len()),
            },
            actions: actions.clone(),
            executed_os: false,
            say: None,
            observation: None,
        },
        PlannerTool::RunCmd { cmd } => match shell.run_readonly_cmd(cmd) {
            Ok(out) => SkillOutcome {
                branch: "run_cmd",
                summary: format!("ran `{cmd}` ({} bytes)", out.len()),
                actions: Vec::new(),
                executed_os: true,
                say: None,
                observation: Some(format!("$ {cmd}\n{out}")),
            },
            Err(e) => SkillOutcome {
                branch: "run_cmd_blocked",
                summary: format!("blocked `{cmd}`: {e}"),
                actions: Vec::new(),
                executed_os: false,
                say: None,
                observation: Some(format!("$ {cmd}\nERROR: {e}")),
            },
        },
        PlannerTool::Continue { wait_ms, note } => SkillOutcome {
            branch: "continue",
            summary: match note {
                Some(n) => format!("continue after {wait_ms}ms: {n}"),
                None => format!("continue after {wait_ms}ms"),
            },
            actions: Vec::new(),
            executed_os: false,
            say: None,
            observation: None,
        },
        PlannerTool::Say { text } => SkillOutcome {
            branch: "say",
            summary: format!("overlay: {text}"),
            actions: Vec::new(),
            executed_os: false,
            say: Some(text.clone()),
            observation: None,
        },
        PlannerTool::Noop => SkillOutcome {
            branch: "noop",
            summary: "no-op".into(),
            actions: vec![Action::Noop],
            executed_os: false,
            say: None,
            observation: None,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeShell {
        windows: Vec<WindowInfo>,
        armed: bool,
    }

    impl SystemShell for FakeShell {
        fn name(&self) -> &'static str {
            "fake"
        }
        fn list_windows(&self) -> Vec<WindowInfo> {
            self.windows.clone()
        }
        fn launch_url(&self, _url: &str) -> Result<bool> {
            Ok(self.armed)
        }
        fn launch_app(&self, _app: &str) -> Result<bool> {
            Ok(self.armed)
        }
        fn focus_window(&self, _id: &str) -> Result<bool> {
            Ok(self.armed)
        }
    }

    #[test]
    fn switch_or_launch_branches_correctly() {
        let running = FakeShell {
            windows: vec![WindowInfo {
                id: "{abc}".into(),
                title: "New Tab - Google Chrome".into(),
                app_id: "google-chrome".into(),
                focused: false,
            }],
            armed: true,
        };
        let r = execute_tool(
            &PlannerTool::SwitchOrLaunch {
                app: "chrome".into(),
                window_id: Some("{abc}".into()),
            },
            &running,
        );
        assert_eq!(r.branch, "switched_window");
        assert!(r.executed_os);

        let missing = FakeShell {
            windows: Vec::new(),
            armed: false,
        };
        let r2 = execute_tool(
            &PlannerTool::SwitchOrLaunch {
                app: "obsidian".into(),
                window_id: None,
            },
            &missing,
        );
        assert_eq!(r2.branch, "os_launcher_fallback");
        assert!(!r2.actions.is_empty());
    }

    #[test]
    fn open_url_handles_empty_busy_and_background_browser() {
        let busy = FakeShell {
            windows: vec![WindowInfo {
                id: "1".into(),
                title: "GitHub - Google Chrome".into(),
                app_id: "google-chrome".into(),
                focused: true,
            }],
            armed: true,
        };
        assert_eq!(
            execute_tool(
                &PlannerTool::OpenUrl {
                    url: "https://www.youtube.com".into(),
                    browser: None,
                },
                &busy,
            )
            .branch,
            "opened_new_tab"
        );

        let bg_empty = FakeShell {
            windows: vec![WindowInfo {
                id: "2".into(),
                title: "New Tab - Google Chrome".into(),
                app_id: "google-chrome".into(),
                focused: false,
            }],
            armed: true,
        };
        // FakeShell doesn't mutate focus state on focus_window, so OpenUrl refuses
        // to send Ctrl+L/Type keystrokes into an unfocused browser and falls back
        // safely to OS URL launch (`launched_url_safe`) with zero leaked keystrokes.
        let bg_out = execute_tool(
            &PlannerTool::OpenUrl {
                url: "https://www.youtube.com".into(),
                browser: None,
            },
            &bg_empty,
        );
        assert_eq!(bg_out.branch, "launched_url_safe");
        assert!(bg_out.actions.is_empty());
    }

    #[test]
    fn gnome_client_hello_never_uses_alt_space_window_menu() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let dc_slot = Arc::new(Mutex::new(None));
        let remote = RemoteSystemShell::new(dc_slot, rt.handle().clone());
        remote.handle_client_hello(
            "linux".into(),
            "linux-shell".into(),
            true,
            "linux / GNOME (wayland)".into(),
            "Env: Linux (GNOME/wayland)".into(),
            vec![Action::Key {
                chord: "Alt+space".into(),
            }],
        );
        assert_eq!(
            remote.launcher_shortcut(),
            vec![Action::Key {
                chord: "Super".into()
            }]
        );
    }
}
