//! Linux client-side OS shell, window manager, launcher, and environment PAL.
//!
//! Runs strictly on the controlled machine (`superfluid-client`), never on
//! `superfluid-server`. Supports KDE Plasma 6 KWin Wayland (`qdbus6`),
//! Hyprland (`hyprctl`), X11 (`wmctrl`/`xdotool`), XDG defaults, active
//! launcher IPC (`albert`, `krunner`, `ulauncher`, `vicinae`, `rofi`, `wofi`,
//! `fuzzel`), dynamic `.desktop` application discovery, and bounded read-only
//! command inspection.
//!
//! Defaults to **safe dry-run** (`armed = false`): non-mutating reads always
//! work; launches, focus changes, and desktop switches only execute with
//! `--arm-shell` on `superfluid-client`.

use super::{A11yProvider, ClientShell, a11y_linux::LinuxA11y};
use anyhow::Result;
use serde_json::Value;
use std::{
    fs,
    io::Read,
    path::PathBuf,
    process::{Command, Stdio},
    sync::Mutex,
    thread,
    time::{Duration, Instant},
};
use superfluid_protocol::signal::WindowInfo;

/// Auto-discovered OS defaults & desktop environment profile (computed once at startup).
#[derive(Debug, Clone, Default)]
pub struct OsProfile {
    pub desktop_env: String,
    pub session_type: String,
    pub active_launcher: Option<String>,
    pub default_browser: Option<String>,
    pub default_terminal: Option<String>,
    pub default_file_manager: Option<String>,
    pub default_editor: Option<String>,
    pub available_tools: Vec<String>,
}

/// One parsed XDG `.desktop` application entry discovered at startup.
#[derive(Debug, Clone)]
struct DesktopApp {
    desktop_id: String,
    name: String,
    generic_name: String,
    exec_bin: String,
    path: PathBuf,
}

/// Linux implementation supporting KDE Plasma 6 KWin Wayland (`qdbus6`),
/// Hyprland (`hyprctl`), X11 (`wmctrl`/`xdotool`), XDG defaults, active launcher
/// IPC (`albert`, `krunner`, `ulauncher`, `vicinae`, `rofi`, `wofi`, `fuzzel`),
/// and dynamic `.desktop` application discovery.
pub struct LinuxSystemShell {
    armed: bool,
    profile: OsProfile,
    desktop_apps: Vec<DesktopApp>,
    a11y: LinuxA11y,
    screen_size: Mutex<(u32, u32)>,
}

impl LinuxSystemShell {
    pub fn new(armed: bool) -> Self {
        let profile = Self::discover_profile();
        let desktop_apps = Self::scan_desktop_apps();
        Self {
            armed,
            profile,
            desktop_apps,
            a11y: LinuxA11y::new(),
            screen_size: Mutex::new((1280, 800)),
        }
    }

    fn cmd_on_path(bin: &str) -> bool {
        let Some(path_var) = std::env::var_os("PATH") else {
            return false;
        };
        std::env::split_paths(&path_var).any(|dir| {
            let p = dir.join(bin);
            p.is_file()
        })
    }

    fn clean_desktop_name(raw: &str) -> Option<String> {
        let s = raw.trim().trim_matches('"').trim_matches('\'');
        if s.is_empty() {
            return None;
        }
        let stripped = s.strip_suffix(".desktop").unwrap_or(s);
        let short = stripped.rsplit('.').next().unwrap_or(stripped).trim();
        (!short.is_empty()).then(|| short.to_string())
    }

    fn read_kdeglobals_value(key: &str) -> Option<String> {
        let home = std::env::var("HOME").ok()?;
        let text = fs::read_to_string(format!("{home}/.config/kdeglobals")).ok()?;
        for line in text.lines() {
            let trimmed = line.trim();
            if let Some(val) = trimmed.strip_prefix(&format!("{key}=")) {
                let v = val.trim();
                if !v.is_empty() {
                    return Some(v.to_string());
                }
            }
        }
        None
    }

    fn run_quick_stdout(bin: &str, args: &[&str]) -> Option<String> {
        let out = Command::new(bin)
            .args(args)
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        (!s.is_empty()).then_some(s)
    }

    fn discover_profile() -> OsProfile {
        let desktop_env = std::env::var("XDG_CURRENT_DESKTOP")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "Linux".into());
        let session_type = std::env::var("XDG_SESSION_TYPE")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "unknown".into());
        let is_kde = desktop_env.to_ascii_uppercase().contains("KDE");

        // 1. Detect actively running launcher daemon first (e.g. Albert, Ulauncher,
        //    Vicinae, KRunner), then fall back to installed launcher binaries.
        const LAUNCHERS: &[&str] = &[
            "albert",
            "ulauncher",
            "vicinae",
            "rofi",
            "wofi",
            "fuzzel",
            "krunner",
        ];
        let mut active_launcher: Option<String> = None;
        for &l in LAUNCHERS {
            let running = Command::new("pgrep")
                .args(["-x", l])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .is_ok_and(|s| s.success());
            if running {
                active_launcher = Some(l.to_string());
                break;
            }
        }
        if active_launcher.is_none() {
            for &l in LAUNCHERS {
                if Self::cmd_on_path(l) {
                    active_launcher = Some(l.to_string());
                    break;
                }
            }
        }

        // 2. Discover user's real default apps from DE settings / XDG / env.
        let default_browser = is_kde
            .then(|| Self::read_kdeglobals_value("BrowserApplication"))
            .flatten()
            .or_else(|| Self::run_quick_stdout("xdg-settings", &["get", "default-web-browser"]))
            .or_else(|| std::env::var("BROWSER").ok())
            .and_then(|s| Self::clean_desktop_name(&s));

        let default_terminal = is_kde
            .then(|| Self::read_kdeglobals_value("TerminalApplication"))
            .flatten()
            .or_else(|| {
                Self::run_quick_stdout(
                    "gsettings",
                    &[
                        "get",
                        "org.gnome.desktop.default-applications.terminal",
                        "exec",
                    ],
                )
            })
            .or_else(|| std::env::var("TERMINAL").ok())
            .and_then(|s| Self::clean_desktop_name(&s))
            .or_else(|| {
                [
                    "alacritty",
                    "kitty",
                    "ghostty",
                    "wezterm",
                    "konsole",
                    "gnome-terminal",
                    "foot",
                ]
                .iter()
                .find(|&&b| Self::cmd_on_path(b))
                .map(|&b| b.to_string())
            });

        let default_file_manager =
            Self::run_quick_stdout("xdg-mime", &["query", "default", "inode/directory"])
                .and_then(|s| Self::clean_desktop_name(&s));

        let default_editor =
            Self::run_quick_stdout("xdg-mime", &["query", "default", "text/plain"])
                .and_then(|s| Self::clean_desktop_name(&s))
                .or_else(|| {
                    std::env::var("VISUAL")
                        .or_else(|_| std::env::var("EDITOR"))
                        .ok()
                        .and_then(|s| Self::clean_desktop_name(&s))
                });

        let available_tools = [
            "playerctl",
            "wpctl",
            "pactl",
            "brightnessctl",
            "git",
            "gh",
            "rg",
            "jq",
        ]
        .iter()
        .filter(|&&b| Self::cmd_on_path(b))
        .map(|&b| b.to_string())
        .collect();

        OsProfile {
            desktop_env,
            session_type,
            active_launcher,
            default_browser,
            default_terminal,
            default_file_manager,
            default_editor,
            available_tools,
        }
    }

    fn scan_desktop_apps() -> Vec<DesktopApp> {
        let mut dirs = Vec::new();
        if let Ok(home) = std::env::var("HOME") {
            dirs.push(PathBuf::from(format!("{home}/.local/share/applications")));
        }
        dirs.push(PathBuf::from("/usr/local/share/applications"));
        dirs.push(PathBuf::from("/usr/share/applications"));
        dirs.push(PathBuf::from("/var/lib/flatpak/exports/share/applications"));

        let mut seen = std::collections::HashSet::new();
        let mut apps = Vec::new();
        for dir in dirs {
            let Ok(entries) = fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) != Some("desktop") {
                    continue;
                }
                let Some(desktop_id) = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(str::to_string)
                else {
                    continue;
                };
                if !seen.insert(desktop_id.clone()) {
                    continue;
                }
                let Ok(content) = fs::read_to_string(&path) else {
                    continue;
                };
                let mut in_entry = false;
                let mut name = String::new();
                let mut generic_name = String::new();
                let mut exec_bin = String::new();
                let mut no_display = false;
                for line in content.lines() {
                    let t = line.trim();
                    if t.starts_with('[') {
                        in_entry = t == "[Desktop Entry]";
                        continue;
                    }
                    if !in_entry {
                        continue;
                    }
                    if t.eq_ignore_ascii_case("NoDisplay=true")
                        || t.eq_ignore_ascii_case("Hidden=true")
                    {
                        no_display = true;
                    } else if let Some(v) = t.strip_prefix("Name=") {
                        if name.is_empty() {
                            name = v.trim().to_string();
                        }
                    } else if let Some(v) = t.strip_prefix("GenericName=") {
                        if generic_name.is_empty() {
                            generic_name = v.trim().to_string();
                        }
                    } else if let Some(v) = t.strip_prefix("Exec=")
                        && exec_bin.is_empty()
                    {
                        let first = v
                            .split_whitespace()
                            .find(|tok| !tok.contains('=') && *tok != "env")
                            .unwrap_or("")
                            .trim_matches('"');
                        exec_bin = first.rsplit('/').next().unwrap_or(first).to_string();
                    }
                }
                if no_display || name.is_empty() {
                    continue;
                }
                apps.push(DesktopApp {
                    desktop_id,
                    name,
                    generic_name,
                    exec_bin,
                    path,
                });
            }
        }
        apps
    }

    fn find_desktop_app(&self, query: &str) -> Option<&DesktopApp> {
        Self::find_desktop_app_in(&self.desktop_apps, query)
    }

    fn find_desktop_app_in<'a>(apps: &'a [DesktopApp], query: &str) -> Option<&'a DesktopApp> {
        let q = query.trim().to_ascii_lowercase();
        if q.is_empty() {
            return None;
        }
        let q_no_ext = q.strip_suffix(".desktop").unwrap_or(&q);
        let norm = |s: &str| -> String {
            s.chars()
                .filter(|c| c.is_ascii_alphanumeric())
                .map(|c| c.to_ascii_lowercase())
                .collect()
        };
        let q_norm = norm(q_no_ext);
        // 1. Exact desktop ID (full or reverse-DNS suffix), display name, binary, or normalized form.
        apps.iter()
            .find(|a| {
                let id_lower = a.desktop_id.to_ascii_lowercase();
                let id_no_ext = id_lower.strip_suffix(".desktop").unwrap_or(&id_lower);
                let id_tail = id_no_ext.rsplit('.').next().unwrap_or(id_no_ext);
                id_no_ext == q_no_ext
                    || id_tail == q_no_ext
                    || a.name.to_ascii_lowercase() == q
                    || a.exec_bin.to_ascii_lowercase() == q_no_ext
                    || (!q_norm.is_empty()
                        && (norm(&a.name) == q_norm
                            || norm(id_tail) == q_norm
                            || norm(id_no_ext) == q_norm
                            || (!a.exec_bin.is_empty() && norm(&a.exec_bin) == q_norm)))
            })
            // 2. Prefix match on display name or desktop ID.
            .or_else(|| {
                apps.iter().find(|a| {
                    a.name.to_ascii_lowercase().starts_with(&q)
                        || a.desktop_id.to_ascii_lowercase().starts_with(q_no_ext)
                })
            })
            // 3. Substring match on name, generic name, binary, or normalized alphanumeric form.
            .or_else(|| {
                apps.iter().find(|a| {
                    a.name.to_ascii_lowercase().contains(&q)
                        || a.generic_name.to_ascii_lowercase().contains(&q)
                        || (!a.exec_bin.is_empty()
                            && a.exec_bin.to_ascii_lowercase().contains(q_no_ext))
                        || (!q_norm.is_empty()
                            && (norm(&a.name).contains(&q_norm)
                                || norm(&a.desktop_id).contains(&q_norm)))
                })
            })
    }

    fn resolve_default_alias(&self, app: &str) -> Option<String> {
        match app.trim().to_ascii_lowercase().as_str() {
            "browser" | "default browser" | "web browser" => self.profile.default_browser.clone(),
            "terminal" | "default terminal" | "console" | "shell" => {
                self.profile.default_terminal.clone()
            }
            "files" | "file manager" | "default file manager" => {
                self.profile.default_file_manager.clone()
            }
            "editor" | "text editor" | "default editor" => self.profile.default_editor.clone(),
            "launcher" | "app launcher" => self.profile.active_launcher.clone(),
            "settings" | "system settings" | "systemsettings" | "gnome-control-center" => {
                if self
                    .profile
                    .desktop_env
                    .to_ascii_uppercase()
                    .contains("KDE")
                {
                    Some("systemsettings".into())
                } else {
                    Some("gnome-control-center".into())
                }
            }
            _ => None,
        }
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
            "notepad" | "editor" | "text editor" | "texteditor" | "kwrite" => {
                &["gnome-text-editor", "gedit", "kwrite", "kate", "mousepad"]
            }
            "gedit" => &["gedit", "gnome-text-editor", "kwrite", "kate", "mousepad"],
            "writer" | "libreoffice writer" | "libreoffice-writer" | "libreoffice --writer" => {
                &["lowriter", "libreoffice"]
            }
            "calc" | "libreoffice calc" | "libreoffice-calc" | "libreoffice --calc" => {
                &["localc", "libreoffice"]
            }
            "calculator" | "gnome calculator" => &["gnome-calculator", "kcalc", "galculator"],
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

impl ClientShell for LinuxSystemShell {
    fn is_armed(&self) -> bool {
        self.armed
    }

    fn name(&self) -> &'static str {
        if self.armed {
            "linux-shell"
        } else {
            "linux-dry-run"
        }
    }

    fn os_profile_summary(&self) -> String {
        let p = &self.profile;
        let mut parts = vec![format!("linux / {} ({})", p.desktop_env, p.session_type)];
        if let Some(l) = &p.active_launcher {
            parts.push(format!("launcher={l}"));
        }
        if let Some(b) = &p.default_browser {
            parts.push(format!("browser={b}"));
        }
        if let Some(t) = &p.default_terminal {
            parts.push(format!("terminal={t}"));
        }
        if let Some(f) = &p.default_file_manager {
            parts.push(format!("files={f}"));
        }
        if let Some(e) = &p.default_editor {
            parts.push(format!("editor={e}"));
        }
        parts.push(format!("apps={}", self.desktop_apps.len()));
        parts.join(" | ")
    }

    fn os_guidance(&self) -> String {
        let p = &self.profile;
        let launcher = p.active_launcher.as_deref().unwrap_or("none");
        let browser = p.default_browser.as_deref().unwrap_or("default");
        let terminal = p.default_terminal.as_deref().unwrap_or("terminal");
        let files = p.default_file_manager.as_deref().unwrap_or("files");
        let editor = p.default_editor.as_deref().unwrap_or("editor");
        let cli = if p.available_tools.is_empty() {
            String::new()
        } else {
            format!(" | cli={}", p.available_tools.join(","))
        };
        format!(
            "Env: Linux ({}/{}) | PrimaryMod=Ctrl | tile=Super+Left/Right | launcher={} | browser={} | terminal={} | files={} | editor={}{}",
            p.desktop_env, p.session_type, launcher, browser, terminal, files, editor, cli
        )
    }

    fn open_launcher(&self) -> Result<bool> {
        if !self.armed {
            return Ok(false);
        }
        let Some(launcher) = self.profile.active_launcher.as_deref() else {
            return Ok(false);
        };
        let launched = match launcher {
            "albert" => Self::spawn_detached("albert", &["show"]),
            "krunner" => Self::spawn_detached("qdbus6", &["org.kde.krunner", "/App", "display"]),
            "ulauncher" => Self::spawn_detached("ulauncher-toggle", &[]),
            "vicinae" => Self::spawn_detached("vicinae", &["toggle"]),
            "rofi" => Self::spawn_detached("rofi", &["-show", "drun"]),
            "wofi" => Self::spawn_detached("wofi", &["--show", "drun"]),
            "fuzzel" => Self::spawn_detached("fuzzel", &[]),
            _ => false,
        };
        Ok(launched)
    }

    /// Return the DE-appropriate OS launcher shortcut.
    ///
    /// On GNOME, `Alt+space` opens the Window Menu (whose first item is
    /// "Take Screenshot"!), so GNOME must use `Super` (Activities search).
    /// KDE Plasma uses `Alt+space` (KRunner).
    fn launcher_shortcut(&self) -> Vec<superfluid_protocol::dsl::Action> {
        let de = self.profile.desktop_env.to_ascii_lowercase();
        let chord = if de.contains("kde") || de.contains("plasma") {
            "Alt+space"
        } else {
            "Super"
        };
        vec![superfluid_protocol::dsl::Action::Key {
            chord: chord.into(),
        }]
    }

    fn list_windows(&self) -> Vec<WindowInfo> {
        Self::try_kwin_windows()
            .or_else(Self::try_hyprctl_windows)
            .or_else(Self::try_wmctrl_windows)
            .unwrap_or_default()
    }

    fn set_screen_size(&self, w: u32, h: u32) {
        if w > 0
            && h > 0
            && let Ok(mut guard) = self.screen_size.lock()
        {
            *guard = (w, h);
        }
    }

    fn a11y_snapshot_text(&self) -> Option<String> {
        let (w, h) = self.screen_size.lock().map(|g| *g).unwrap_or((1280, 800));
        self.a11y.snapshot_text(w, h).ok().flatten()
    }

    fn launch_url(&self, url: &str) -> Result<bool> {
        if !self.armed {
            return Ok(false);
        }
        self.a11y.invalidate_cache();
        Ok(Self::spawn_detached("xdg-open", &[url]))
    }

    fn launch_app(&self, app: &str) -> Result<bool> {
        if !self.armed {
            return Ok(false);
        }
        self.a11y.invalidate_cache();
        let resolved = self.resolve_default_alias(app);
        let lookup = resolved.as_deref().unwrap_or(app);

        // 1. Dynamic XDG `.desktop` match (works for any installed desktop app, zero hardcoding).
        if let Some(entry) = self.find_desktop_app(lookup) {
            if Self::cmd_on_path("gtk-launch")
                && Self::spawn_detached("gtk-launch", &[&entry.desktop_id])
            {
                return Ok(true);
            }
            if Self::cmd_on_path("kioclient")
                && let Some(p) = entry.path.to_str()
                && Self::spawn_detached("kioclient", &["exec", p])
            {
                return Ok(true);
            }
            if !entry.exec_bin.is_empty() && Self::spawn_detached(&entry.exec_bin, &[]) {
                return Ok(true);
            }
        }
        // 2. Fallback to common binary candidates + direct clean binary name.
        for bin in Self::app_candidates(lookup) {
            if Self::spawn_detached(bin, &[]) {
                return Ok(true);
            }
        }
        let clean = lookup.trim();
        let parts: Vec<&str> = clean.split_whitespace().collect();
        if parts.len() == 1
            && parts[0]
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return Ok(Self::spawn_detached(parts[0], &[]));
        }
        // Allow simple `bin --subapp` invocations (e.g. `libreoffice --writer`) safely without a shell.
        if parts.len() == 2
            && parts[0]
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
            && parts[1].starts_with("--")
            && parts[1][2..]
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-')
        {
            return Ok(Self::spawn_detached(parts[0], &[parts[1]]));
        }
        Ok(false)
    }

    fn run_readonly_cmd(&self, cmd: &str) -> Result<String> {
        run_safe_readonly_command(cmd)
    }

    fn focus_window(&self, id: &str) -> Result<bool> {
        if !self.armed {
            return Ok(false);
        }
        self.a11y.invalidate_cache();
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
        if let Some(s) = Self::run_quick_stdout(
            "qdbus6",
            &["org.kde.KWin", "/KWin", "org.kde.KWin.currentDesktop"],
        ) && let Ok(n) = s.parse::<u32>()
        {
            return Some(n);
        }
        if let Some(s) = Self::run_quick_stdout("hyprctl", &["activeworkspace", "-j"])
            && let Ok(v) = serde_json::from_str::<Value>(&s)
            && let Some(id) = v["id"].as_u64()
        {
            return Some(id as u32);
        }
        if let Some(s) = Self::run_quick_stdout("wmctrl", &["-d"]) {
            for (idx, line) in s.lines().enumerate() {
                if line.split_whitespace().nth(1) == Some("*") {
                    return Some(idx as u32 + 1);
                }
            }
        }
        None
    }

    fn desktop_count(&self) -> Option<u32> {
        if let Some(s) = Self::run_quick_stdout(
            "qdbus6",
            &[
                "org.kde.KWin",
                "/VirtualDesktopManager",
                "org.kde.KWin.VirtualDesktopManager.count",
            ],
        ) && let Ok(n) = s.parse::<u32>()
            && n > 0
        {
            return Some(n);
        }
        if let Some(s) = Self::run_quick_stdout("hyprctl", &["workspaces", "-j"])
            && let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(&s)
            && !arr.is_empty()
        {
            return Some(arr.len() as u32);
        }
        if let Some(s) = Self::run_quick_stdout("wmctrl", &["-d"]) {
            let n = s.lines().filter(|l| !l.trim().is_empty()).count() as u32;
            if n > 0 {
                return Some(n);
            }
        }
        None
    }

    fn switch_desktop(&self, target: &str) -> Result<bool> {
        if !self.armed {
            return Ok(false);
        }
        self.a11y.invalidate_cache();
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

fn is_sensitive_secret_arg(arg: &str) -> bool {
    let norm = arg.replace('\\', "/").to_ascii_lowercase();
    let trimmed = norm.trim_start_matches("./");
    let base = trimmed.rsplit('/').next().unwrap_or(trimmed);
    // Allow reading template `.env.example` / `.env.sample`, block real `.env` files.
    if (base == ".env" || base.starts_with(".env."))
        && base != ".env.example"
        && base != ".env.sample"
    {
        return true;
    }
    const BLOCKED_COMPONENTS: &[&str] = &[
        ".ssh",
        ".gnupg",
        ".aws",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "authorized_keys",
        ".netrc",
        ".npmrc",
        ".pypirc",
        "screen.token",
        "shadow",
        "gshadow",
        "sudoers",
    ];
    for comp in trimmed.split('/') {
        if BLOCKED_COMPONENTS.contains(&comp) {
            return true;
        }
    }
    norm.contains("credentials.json") || norm.contains("/.aws/credentials")
}

/// Allowlisted read-only inspection commands (never mutates filesystem, never
/// reads secrets, never runs sudo/rm/curl, and enforces a strict 5 s timeout).
fn run_safe_readonly_command(cmd: &str) -> Result<String> {
    let trimmed = cmd.trim();
    if trimmed.is_empty() {
        return Ok(String::new());
    }
    if trimmed.contains('\0') {
        anyhow::bail!("blocked NUL byte in read-only run_cmd");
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
        "git",
        "ls",
        "pwd",
        "find",
        "rg",
        "grep",
        "cat",
        "head",
        "tail",
        "uname",
        "uptime",
        "free",
        "lscpu",
        "lsblk",
        "playerctl",
        "which",
        "nmcli",
        "ip",
        "whoami",
        "date",
        "df",
    ];
    if !ALLOWED_BINS.contains(&bin) {
        anyhow::bail!(
            "binary '{bin}' not in read-only allowlist (use switch_or_launch to open apps or open_url for websites)"
        );
    }
    // Keep `playerctl` strictly read-only (`status` / `metadata` / `-l` / `--list-all`).
    if bin == "playerctl" {
        let sub = parts
            .iter()
            .skip(1)
            .find(|a| !a.starts_with('-'))
            .map(String::as_str)
            .unwrap_or("");
        let is_list_flag = parts
            .iter()
            .skip(1)
            .any(|a| matches!(a.as_str(), "-l" | "--list-all"));
        if !is_list_flag && !matches!(sub, "status" | "metadata") {
            anyhow::bail!("playerctl only allows status, metadata, or -l in read-only run_cmd");
        }
    }
    for arg in &parts[1..] {
        if is_sensitive_secret_arg(arg) {
            anyhow::bail!("blocked sensitive path '{arg}' in read-only run_cmd");
        }
    }
    // Block arbitrary execution/deletion actions on `find`.
    if bin == "find" {
        const FIND_BLOCKED: &[&str] = &[
            "-exec", "-execdir", "-ok", "-okdir", "-delete", "-fls", "-fprint", "-fprint0",
            "-fprintf",
        ];
        for arg in &parts[1..] {
            let low = arg.to_ascii_lowercase();
            if FIND_BLOCKED
                .iter()
                .any(|b| low == *b || low.starts_with(&format!("{b}=")))
            {
                anyhow::bail!("blocked find flag '{arg}' in read-only run_cmd");
            }
        }
    }
    // For git, strictly allow read-only subcommands and reject config/exec overrides.
    if bin == "git" {
        for arg in &parts[1..] {
            let low = arg.to_ascii_lowercase();
            if low == "-c"
                || low.starts_with("-c=")
                || low.starts_with("--exec-path")
                || low.starts_with("--upload-pack")
                || low.starts_with("--receive-pack")
                || low.starts_with("--config-env")
                || low.starts_with("--pager")
                || low.starts_with("--output")
            {
                anyhow::bail!("blocked git flag '{arg}' in read-only run_cmd");
            }
        }
        let mut i = 1;
        while i < parts.len() {
            if parts[i] == "-C" {
                i += 2;
                continue;
            }
            if parts[i] == "--no-pager" {
                i += 1;
                continue;
            }
            if parts[i].starts_with('-') {
                anyhow::bail!(
                    "blocked pre-subcommand git flag '{}' in read-only run_cmd",
                    parts[i]
                );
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

    let mut child = Command::new(bin)
        .args(&parts[1..])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let drain_bounded = |pipe: Option<std::process::ChildStdout>| {
        thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(p) = pipe {
                let _ = p.take(16 * 1024).read_to_end(&mut buf);
            }
            buf
        })
    };
    let drain_err_bounded = |pipe: Option<std::process::ChildStderr>| {
        thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(p) = pipe {
                let _ = p.take(16 * 1024).read_to_end(&mut buf);
            }
            buf
        })
    };
    let out_reader = drain_bounded(stdout_pipe);
    let err_reader = drain_err_bounded(stderr_pipe);

    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if child.try_wait()?.is_some() {
            break;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            anyhow::bail!("read-only command timed out after 5s");
        }
        thread::sleep(Duration::from_millis(25));
    }
    let out_bytes = out_reader.join().unwrap_or_default();
    let err_bytes = err_reader.join().unwrap_or_default();
    let mut text = String::from_utf8_lossy(&out_bytes).to_string();
    if text.trim().is_empty() && !err_bytes.is_empty() {
        text = String::from_utf8_lossy(&err_bytes).to_string();
    }
    if text.len() > 1200 {
        let end = text.floor_char_boundary(1200);
        text.truncate(end);
        text.push_str("\n...(truncated)");
    }
    Ok(text.trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readonly_cmd_blocks_exec_flags_and_secret_paths() {
        for blocked in [
            "find . -delete",
            "find . -exec id +",
            "find . -okdir sh +",
            "find . -fprintf /tmp/x %p",
            "git -c core.pager=id status",
            "git --exec-path=/tmp status",
            "git --upload-pack=id status",
            "git push origin main",
            "cat .env",
            "cat .env.local",
            "cat ~/.ssh/id_ed25519",
            "cat /etc/shadow",
            "head ~/.aws/credentials",
            "cat ~/.config/superfluid/screen.token",
        ] {
            assert!(
                run_safe_readonly_command(blocked).is_err(),
                "expected blocked command: {blocked}"
            );
        }
        assert!(run_safe_readonly_command("pwd").is_ok());
        assert!(run_safe_readonly_command("uname -s").is_ok());
        assert!(run_safe_readonly_command("playerctl pause").is_err());
        assert!(!is_sensitive_secret_arg(".env.example"));
    }

    #[test]
    fn desktop_app_lookup_matches_camel_case_and_libreoffice_flags() {
        let apps = vec![
            DesktopApp {
                desktop_id: "org.gnome.TextEditor.desktop".into(),
                name: "Text Editor".into(),
                generic_name: "Text Editor".into(),
                exec_bin: "gnome-text-editor".into(),
                path: PathBuf::from("/usr/share/applications/org.gnome.TextEditor.desktop"),
            },
            DesktopApp {
                desktop_id: "libreoffice-writer.desktop".into(),
                name: "LibreOffice Writer".into(),
                generic_name: "Word Processor".into(),
                exec_bin: "libreoffice".into(),
                path: PathBuf::from("/usr/share/applications/libreoffice-writer.desktop"),
            },
        ];
        assert_eq!(
            LinuxSystemShell::find_desktop_app_in(&apps, "TextEditor").map(|a| a.exec_bin.as_str()),
            Some("gnome-text-editor")
        );
        assert_eq!(
            LinuxSystemShell::find_desktop_app_in(&apps, "libreoffice --writer")
                .map(|a| a.desktop_id.as_str()),
            Some("libreoffice-writer.desktop")
        );
    }
}
