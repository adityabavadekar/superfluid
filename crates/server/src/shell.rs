//! Platform-abstracted OS shell and window state boundary (`SystemShell`).
//!
//! Powers live semantic window switching, launching, empty-tab detection, and
//! OS launcher fallback (`KRunner` / Spotlight / Start Menu) without brittle
//! hardcoded keystrokes.
//!
//! On Linux Wayland/KDE Plasma 6, window listing and cross-desktop activation
//! run natively via `qdbus6 org.kde.KWin /Scripting` (zero extra crates, zero
//! runtime dependency on `refs/`). Also supports Hyprland (`hyprctl`) and X11
//! (`wmctrl`/`xdotool`).
//!
//! Defaults to **safe dry-run** (`armed = false`): non-mutating window reads
//! always work; launches and focus changes only execute with `--arm-shell`.

use crate::tools::{PlannerTool, scroll_action};
use anyhow::Result;
use serde_json::Value;
use std::{
    fs,
    path::PathBuf,
    process::{Command, Stdio},
    thread,
    time::Duration,
};
use superfluid_protocol::dsl::Action;

/// Minimal compositor-agnostic snapshot of one desktop window.
#[derive(Debug, Clone, Default)]
pub struct WindowInfo {
    pub id: String,
    pub title: String,
    pub app_id: String,
    pub focused: bool,
}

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

/// Pluggable OS window/app/URL/launcher provider (Linux, macOS, Windows).
pub trait SystemShell: Send + Sync {
    /// Short backend identifier for logs (`linux-dry-run`, `linux-shell`).
    fn name(&self) -> &'static str;
    /// OS label exposed to the planner LLM (`linux`, `macos`, `windows`).
    fn os_name(&self) -> &'static str {
        std::env::consts::OS
    }
    /// Snapshot open windows across desktops/workspaces.
    fn list_windows(&self) -> Vec<WindowInfo>;
    /// Launch a URL via the OS handler (`xdg-open`, `open`, `start`).
    fn launch_url(&self, url: &str) -> Result<bool>;
    /// Launch a desktop application by logical key or binary name.
    fn launch_app(&self, app: &str) -> Result<bool>;
    /// Focus an open window by ID (switching virtual desktop if needed).
    fn focus_window(&self, id: &str) -> Result<bool>;
    /// Current 1-indexed virtual desktop/workspace number if supported by the compositor.
    fn current_desktop(&self) -> Option<u32> {
        None
    }
    /// Switch virtual desktop/workspace directly via compositor IPC (immune to key rebinds).
    fn switch_desktop(&self, _target: &str) -> Result<bool> {
        Ok(false)
    }
    /// Shortcut actions to open the OS app launcher (KRunner/Spotlight/Start).
    fn launcher_shortcut(&self) -> Vec<Action> {
        vec![Action::Key {
            chord: "Alt+space".into(),
        }]
    }
    /// Run a strictly read-only inspection command (allowlisted binaries only, bounded output)
    /// so the agent can inspect git repos, files, or network status in milliseconds.
    fn run_readonly_cmd(&self, cmd: &str) -> Result<String> {
        run_safe_readonly_command(cmd)
    }
    /// Compact snapshot string injected into the fast text LLM prompt.
    fn snapshot_for_llm(&self) -> String {
        let windows = self.list_windows();
        let focused = windows.iter().find(|w| w.focused);
        let mut out = format!("os: {}\n", self.os_name());
        if let Ok(t) = Command::new("date").arg("+%Y-%m-%d %H:%M:%S %Z").output()
            && t.status.success()
        {
            let ts = String::from_utf8_lossy(&t.stdout).trim().to_string();
            if !ts.is_empty() {
                out.push_str(&format!("local_time: {ts}\n"));
            }
        }
        if let Some(d) = self.current_desktop() {
            out.push_str(&format!("desktop: {d}\n"));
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
        out
    }
}

/// Linux implementation supporting KDE Plasma 6 KWin Wayland (`qdbus6`),
/// Hyprland (`hyprctl`), X11 (`wmctrl`/`xdotool`), and `xdg-open`.
pub struct LinuxSystemShell {
    armed: bool,
}

impl LinuxSystemShell {
    pub fn new(armed: bool) -> Self {
        Self { armed }
    }

    fn run_kwin_script(js: &str, name: &str) -> Option<()> {
        fs::create_dir_all("scratch").ok()?;
        let unique = format!("{name}_{}", rand::random::<u64>());
        let path = PathBuf::from(format!("scratch/.{unique}.js"));
        struct ScriptCleanup(PathBuf);
        impl Drop for ScriptCleanup {
            fn drop(&mut self) {
                let _ = fs::remove_file(&self.0);
            }
        }
        fs::write(&path, js).ok()?;
        let _cleanup = ScriptCleanup(path.clone());
        let abs = fs::canonicalize(&path).ok()?;
        let loaded = Command::new("qdbus6")
            .args([
                "org.kde.KWin",
                "/Scripting",
                "org.kde.kwin.Scripting.loadScript",
                &abs.to_string_lossy(),
                &unique,
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .ok()?;
        if !loaded.success() {
            return None;
        }
        let _ = Command::new("qdbus6")
            .args(["org.kde.KWin", "/Scripting", "org.kde.kwin.Scripting.start"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        thread::sleep(Duration::from_millis(30));
        let _ = Command::new("qdbus6")
            .args([
                "org.kde.KWin",
                "/Scripting",
                "org.kde.kwin.Scripting.unloadScript",
                &unique,
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        Some(())
    }

    fn try_kwin_windows() -> Option<Vec<WindowInfo>> {
        if !std::env::var("XDG_CURRENT_DESKTOP")
            .unwrap_or_default()
            .to_ascii_uppercase()
            .contains("KDE")
        {
            return None;
        }
        let tag = format!("SFWIN_{}", rand::random::<u32>());
        let name = format!("sf_list_{}", rand::random::<u32>());
        let js = format!(
            "var o=[];var ws=workspace.windowList();\
             for(var i=0;i<ws.length;i++){{var w=ws[i];\
             if(w.normalWindow)o.push({{id:w.internalId.toString(),title:w.caption,\
             app_id:w.resourceClass,focused:(w===workspace.activeWindow)}});}}\
             console.info('{tag}:'+JSON.stringify(o));"
        );
        Self::run_kwin_script(&js, &name)?;
        let out = Command::new("journalctl")
            .args([
                "--user",
                "-u",
                "plasma-kwin_wayland",
                "--since",
                "3 seconds ago",
                "--no-pager",
                "-o",
                "cat",
            ])
            .output()
            .ok()?;
        let text = String::from_utf8_lossy(&out.stdout);
        let needle = format!("{tag}:");
        let line = text.lines().rev().find(|l| l.contains(&needle))?;
        let json_part = line.split_once(&needle)?.1.trim();
        let arr: Vec<Value> = serde_json::from_str(json_part).ok()?;
        Some(
            arr.into_iter()
                .map(|v| WindowInfo {
                    id: v["id"].as_str().unwrap_or_default().to_string(),
                    title: v["title"].as_str().unwrap_or_default().to_string(),
                    app_id: v["app_id"].as_str().unwrap_or_default().to_string(),
                    focused: v["focused"].as_bool().unwrap_or(false),
                })
                .collect(),
        )
    }

    fn try_kwin_focus(id: &str) -> Option<bool> {
        if !std::env::var("XDG_CURRENT_DESKTOP")
            .unwrap_or_default()
            .to_ascii_uppercase()
            .contains("KDE")
        {
            return None;
        }
        // Escape ID strictly for JS string literal.
        let safe_id = id.replace('\\', "\\\\").replace('"', "\\\"");
        let name = format!("sf_focus_{}", rand::random::<u32>());
        let js = format!(
            "var ws=workspace.windowList();\
             for(var i=0;i<ws.length;i++){{var w=ws[i];\
             if(w.internalId.toString()===\"{safe_id}\"){{\
             w.minimized=false;\
             if(w.desktops&&w.desktops.length>0)workspace.currentDesktop=w.desktops[0];\
             workspace.activeWindow=w;break;}}}}"
        );
        Self::run_kwin_script(&js, &name)?;
        Some(true)
    }

    fn try_hyprctl_windows() -> Option<Vec<WindowInfo>> {
        std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE")?;
        let out = Command::new("hyprctl")
            .args(["clients", "-j"])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let arr: Vec<Value> = serde_json::from_slice(&out.stdout).ok()?;
        let active_addr = Command::new("hyprctl")
            .args(["activewindow", "-j"])
            .output()
            .ok()
            .and_then(|o| serde_json::from_slice::<Value>(&o.stdout).ok())
            .and_then(|v| v["address"].as_str().map(str::to_string));
        Some(
            arr.iter()
                .map(|c| {
                    let addr = c["address"].as_str().unwrap_or_default().to_string();
                    WindowInfo {
                        focused: active_addr.as_deref() == Some(addr.as_str()),
                        id: addr,
                        title: c["title"].as_str().unwrap_or_default().to_string(),
                        app_id: c["class"].as_str().unwrap_or_default().to_string(),
                    }
                })
                .collect(),
        )
    }

    fn try_wmctrl_windows() -> Option<Vec<WindowInfo>> {
        let out = Command::new("wmctrl").args(["-lx"]).output().ok()?;
        if !out.status.success() {
            return None;
        }
        let active_id = Command::new("xdotool")
            .arg("getactivewindow")
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|n| format!("0x{n:08x}"));
        let text = String::from_utf8_lossy(&out.stdout);
        let mut windows = Vec::new();
        for line in text.lines() {
            let mut parts = line.split_whitespace();
            let Some(id) = parts.next() else { continue };
            let _desk = parts.next();
            let app_id = parts.next().unwrap_or_default().to_string();
            let _host = parts.next();
            let title = parts.collect::<Vec<_>>().join(" ");
            let focused = active_id
                .as_deref()
                .is_some_and(|a| id.eq_ignore_ascii_case(a));
            windows.push(WindowInfo {
                id: id.to_string(),
                title,
                app_id,
                focused,
            });
        }
        Some(windows)
    }

    fn app_candidates(app: &str) -> &'static [&'static str] {
        match app.to_ascii_lowercase().as_str() {
            "chrome" | "google chrome" | "google-chrome" | "browser" => &[
                "google-chrome-stable",
                "google-chrome",
                "chromium",
                "brave",
                "firefox",
            ],
            "chromium" => &["chromium"],
            "firefox" => &["firefox"],
            "settings" | "system settings" | "systemsettings" => &[
                "systemsettings",
                "gnome-control-center",
                "xfce4-settings-manager",
            ],
            "notepad" | "editor" | "text editor" | "kwrite" => {
                &["kwrite", "kate", "gnome-text-editor", "gedit", "mousepad"]
            }
            "terminal" | "console" | "alacritty" | "konsole" => {
                &["alacritty", "konsole", "kitty", "gnome-terminal", "foot"]
            }
            "files" | "file manager" | "dolphin" => &["dolphin", "nautilus", "thunar"],
            "vscode" | "vscodium" | "codium" | "code" => &["codium", "code"],
            _ => &[],
        }
    }

    fn spawn_detached(bin: &str, args: &[&str]) -> bool {
        Command::new(bin)
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .is_ok()
    }
}

impl SystemShell for LinuxSystemShell {
    fn name(&self) -> &'static str {
        if self.armed {
            "linux-shell"
        } else {
            "linux-dry-run"
        }
    }

    fn list_windows(&self) -> Vec<WindowInfo> {
        Self::try_kwin_windows()
            .or_else(Self::try_hyprctl_windows)
            .or_else(Self::try_wmctrl_windows)
            .unwrap_or_default()
    }

    fn launch_url(&self, url: &str) -> Result<bool> {
        if !self.armed {
            return Ok(false);
        }
        Ok(Self::spawn_detached("xdg-open", &[url]))
    }

    fn launch_app(&self, app: &str) -> Result<bool> {
        if !self.armed {
            return Ok(false);
        }
        for bin in Self::app_candidates(app) {
            if Self::spawn_detached(bin, &[]) {
                return Ok(true);
            }
        }
        let clean = app.trim();
        if !clean.is_empty()
            && clean
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return Ok(Self::spawn_detached(clean, &[]));
        }
        Ok(false)
    }

    fn focus_window(&self, id: &str) -> Result<bool> {
        if !self.armed {
            return Ok(false);
        }
        if let Some(ok) = Self::try_kwin_focus(id) {
            return Ok(ok);
        }
        if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some() {
            let status = Command::new("hyprctl")
                .args(["dispatch", "focuswindow", &format!("address:{id}")])
                .status()?;
            return Ok(status.success());
        }
        let status = Command::new("wmctrl").args(["-ia", id]).status()?;
        Ok(status.success())
    }

    fn current_desktop(&self) -> Option<u32> {
        let out = Command::new("qdbus6")
            .args(["org.kde.KWin", "/KWin", "org.kde.KWin.currentDesktop"])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        String::from_utf8_lossy(&out.stdout).trim().parse().ok()
    }

    fn switch_desktop(&self, target: &str) -> Result<bool> {
        if !self.armed {
            return Ok(false);
        }
        let t = target.trim().to_ascii_lowercase();
        // 1. Native KDE Plasma 6 KWin DBus (~8 ms, 100% immune to /etc/keyd & dotfiles).
        let kwin_args: Option<Vec<String>> = match t.as_str() {
            "next" | "right" | "down" => Some(vec![
                "org.kde.KWin".into(),
                "/KWin".into(),
                "org.kde.KWin.nextDesktop".into(),
            ]),
            "prev" | "previous" | "left" | "up" => Some(vec![
                "org.kde.KWin".into(),
                "/KWin".into(),
                "org.kde.KWin.previousDesktop".into(),
            ]),
            "show" | "show_desktop" | "peek" => Some(vec![
                "org.kde.KWin".into(),
                "/KWin".into(),
                "org.kde.KWin.showDesktop".into(),
                "true".into(),
            ]),
            num if num.parse::<u32>().is_ok() => Some(vec![
                "org.kde.KWin".into(),
                "/KWin".into(),
                "org.kde.KWin.setCurrentDesktop".into(),
                num.to_string(),
            ]),
            _ => Some(vec![
                "org.kde.KWin".into(),
                "/KWin".into(),
                "org.kde.KWin.nextDesktop".into(),
            ]),
        };
        if let Some(args) = kwin_args
            && let Ok(st) = Command::new("qdbus6").args(&args).status()
            && st.success()
        {
            return Ok(true);
        }
        // 2. Hyprland native IPC.
        if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some() {
            let ws = match t.as_str() {
                "next" | "right" | "down" => "r+1".to_string(),
                "prev" | "previous" | "left" | "up" => "r-1".to_string(),
                num if num.parse::<u32>().is_ok() => num.to_string(),
                _ => "r+1".to_string(),
            };
            let st = Command::new("hyprctl")
                .args(["dispatch", "workspace", &ws])
                .status()?;
            return Ok(st.success());
        }
        // 3. X11 wmctrl fallback.
        if let Ok(n) = t.parse::<u32>()
            && n >= 1
        {
            let st = Command::new("wmctrl")
                .args(["-s", &(n - 1).to_string()])
                .status()?;
            return Ok(st.success());
        }
        Ok(false)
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

fn encode_query(q: &str) -> String {
    let mut out = String::with_capacity(q.len());
    for b in q.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// Allowlisted read-only inspection commands (never mutates filesystem, never runs sudo/rm/curl).
fn run_safe_readonly_command(cmd: &str) -> Result<String> {
    let trimmed = cmd.trim();
    if trimmed.is_empty() {
        return Ok(String::new());
    }
    // Reject shell chaining/redirection/substitution metacharacters that could hide mutations.
    for bad in [";", "&&", "||", "|", "`", "$(", ">", "<", "\n"] {
        if trimmed.contains(bad) {
            anyhow::bail!("blocked shell metacharacter '{bad}' in read-only run_cmd");
        }
    }
    let parts: Vec<String> = trimmed
        .split_whitespace()
        .map(|tok| {
            let unquoted = tok.trim_matches('"').trim_matches('\'');
            if let Some(rest) = unquoted.strip_prefix("~/")
                && let Ok(home) = std::env::var("HOME")
            {
                format!("{home}/{rest}")
            } else if unquoted == "~"
                && let Ok(home) = std::env::var("HOME")
            {
                home
            } else {
                unquoted.to_string()
            }
        })
        .collect();
    let Some(bin) = parts.first().map(String::as_str) else {
        return Ok(String::new());
    };
    const ALLOWED_BINS: &[&str] = &[
        "git", "ls", "pwd", "find", "rg", "grep", "cat", "head", "tail", "uname", "which", "nmcli",
        "ip", "whoami", "date", "df",
    ];
    if !ALLOWED_BINS.contains(&bin) {
        anyhow::bail!("binary '{bin}' not in read-only allowlist");
    }
    // For git, strictly allow read-only subcommands (skipping -C <dir> flags).
    if bin == "git" {
        let mut i = 1;
        while i < parts.len() {
            if parts[i] == "-C" {
                i += 2;
                continue;
            }
            if parts[i].starts_with('-') {
                i += 1;
                continue;
            }
            break;
        }
        let sub = parts.get(i).map(String::as_str).unwrap_or("");
        const GIT_READONLY: &[&str] = &[
            "status",
            "remote",
            "branch",
            "log",
            "rev-parse",
            "show",
            "diff",
            "tag",
            "config",
        ];
        if !GIT_READONLY.contains(&sub) {
            anyhow::bail!("git subcommand '{sub}' not allowed in read-only run_cmd");
        }
        // Block `git config` writes (only allow `--get` / `-l` / `--list`).
        if sub == "config"
            && !parts
                .iter()
                .any(|p| matches!(p.as_str(), "--get" | "-l" | "--list"))
        {
            anyhow::bail!("git config requires --get or --list in read-only run_cmd");
        }
    }
    let out = Command::new(bin)
        .args(&parts[1..])
        .stdin(Stdio::null())
        .output()?;
    let mut text = String::from_utf8_lossy(&out.stdout).to_string();
    if text.trim().is_empty() && !out.stderr.is_empty() {
        text = String::from_utf8_lossy(&out.stderr).to_string();
    }
    if text.len() > 1200 {
        text.truncate(1200);
        text.push_str("\n...(truncated)");
    }
    Ok(text.trim().to_string())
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
            // App is not running: try direct launch, then verify window appears & focus it.
            if shell.launch_app(app).unwrap_or(false) {
                let mut appeared = false;
                for _ in 0..6 {
                    thread::sleep(Duration::from_millis(150));
                    let after = shell.list_windows();
                    if let Some(spawned) = find_matching_window(&after, app, None) {
                        if !spawned.focused {
                            let _ = shell.focus_window(&spawned.id);
                        }
                        appeared = true;
                        break;
                    }
                }
                return SkillOutcome {
                    branch: if appeared {
                        "launched_verified"
                    } else {
                        "launched_direct"
                    },
                    summary: format!(
                        "app '{app}' not running — launched directly [visible={appeared}]"
                    ),
                    actions: Vec::new(),
                    executed_os: true,
                    say: None,
                    observation: None,
                };
            }
            let mut actions = shell.launcher_shortcut();
            actions.push(Action::Wait { duration_ms: 250 });
            actions.push(Action::Type { text: app.clone() });
            actions.push(Action::Key {
                chord: "Enter".into(),
            });
            SkillOutcome {
                branch: "os_launcher_fallback",
                summary: format!("app '{app}' not running — opening OS launcher to launch it"),
                actions,
                executed_os: false,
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
                let mut actions = Vec::new();
                let branch = if !browser.focused {
                    let focused_ok = shell.focus_window(&browser.id).unwrap_or(false);
                    if focused_ok {
                        actions.push(Action::Wait { duration_ms: 150 });
                    }
                    if is_empty_tab_title(&browser.title) {
                        actions.push(Action::Key {
                            chord: "PrimaryMod+l".into(),
                        });
                        "focused_browser_reuse_tab"
                    } else {
                        actions.push(Action::Key {
                            chord: "PrimaryMod+t".into(),
                        });
                        "focused_browser_new_tab"
                    }
                } else if is_empty_tab_title(&browser.title) {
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
                    executed_os: !browser.focused,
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
                    format!("no browser open — launched {url} via OS URL handler")
                } else {
                    format!("dry-run: would open {url} via OS URL handler [--arm-input]")
                },
                actions: Vec::new(),
                executed_os: ok,
                say: None,
                observation: None,
            }
        }
        PlannerTool::Search { query, engine } => {
            let url = if engine.contains("youtube") || engine == "yt" {
                format!(
                    "https://www.youtube.com/results?search_query={}",
                    encode_query(query)
                )
            } else {
                format!("https://www.google.com/search?q={}", encode_query(query))
            };
            execute_tool(&PlannerTool::OpenUrl { url, browser: None }, shell)
        }
        PlannerTool::OpenLauncher => SkillOutcome {
            branch: "open_launcher",
            summary: "opening OS launcher".into(),
            actions: shell.launcher_shortcut(),
            executed_os: false,
            say: None,
            observation: None,
        },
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
        PlannerTool::Aside => SkillOutcome {
            branch: "aside",
            summary: "no-op aside".into(),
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
        assert_eq!(
            execute_tool(
                &PlannerTool::OpenUrl {
                    url: "https://www.youtube.com".into(),
                    browser: None,
                },
                &bg_empty,
            )
            .branch,
            "focused_browser_reuse_tab"
        );
    }
}
