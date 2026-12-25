//! Linux physical human-takeover & double-Escape killswitch monitor (`/dev/input/event*`).
//!
//! Reads real physical mouse, touchpad, and keyboard evdev nodes directly (using
//! `libc::poll` on one lightweight background thread, ~0% idle CPU) while explicitly
//! excluding Superfluid's own virtual pointer/keyboard devices so agent actuation
//! never triggers a false self-pause.
//!
//! - **Mouse / touchpad takeover:** moving a physical pointer past a small anti-bump
//!   deadzone or clicking a physical mouse button immediately grants the user a
//!   sliding priority lease on [`KillSwitch`] and notifies the client/server to
//!   flush queued actions and preempt the active turn.
//! - **Double-Escape hard stop:** pressing physical `KEY_ESC` twice within `700 ms`
//!   trips [`KillSwitch::stop`].

use crate::safety::KillSwitch;
use std::{
    fs::{self, File, OpenOptions},
    io::Read,
    os::{fd::AsRawFd, unix::fs::OpenOptionsExt},
    path::PathBuf,
    sync::Arc,
    thread,
    time::Duration,
};
use superfluid_protocol::now_ns;
use tokio::sync::mpsc;

const EV_KEY: u16 = 0x01;
const EV_REL: u16 = 0x02;
const EV_ABS: u16 = 0x03;
const KEY_ESC: u16 = 1;
const BTN_LEFT: u16 = 0x110;
const BTN_RIGHT: u16 = 0x111;
const BTN_MIDDLE: u16 = 0x112;
const REL_X: u16 = 0x00;
const REL_Y: u16 = 0x01;
const ABS_X: u16 = 0x00;
const ABS_Y: u16 = 0x01;
const ABS_MT_POSITION_X: u16 = 0x35;
const ABS_MT_POSITION_Y: u16 = 0x36;

/// Human takeover lease duration refreshed on every physical mouse movement.
const TAKEOVER_LEASE_NS: u64 = Duration::from_millis(2500).as_nanos() as u64;
/// Accumulated raw relative mouse delta needed inside 250 ms to ignore desk bumps.
const REL_DEADZONE: i32 = 14;
/// Accumulated raw absolute touchpad delta needed inside 250 ms.
const ABS_DEADZONE: i32 = 80;
const DEADZONE_WINDOW_NS: u64 = Duration::from_millis(250).as_nanos() as u64;

#[repr(C)]
#[derive(Clone, Copy)]
struct InputEvent {
    sec: libc::time_t,
    usec: libc::suseconds_t,
    type_: u16,
    code: u16,
    value: i32,
}

/// High-level hardware takeover event surfaced to the client runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TakeoverEvent {
    UserPointerMove { device_count: usize },
    HardStopDoubleEscape,
}

struct WatchedDevice {
    file: File,
    is_pointer: bool,
    is_keyboard: bool,
    rel_accum: i32,
    abs_accum: i32,
    last_abs_x: Option<i32>,
    last_abs_y: Option<i32>,
    window_start_ns: u64,
}

fn parse_cap_low_bits(path: &str) -> u64 {
    let Ok(text) = fs::read_to_string(path) else {
        return 0;
    };
    let last_word = text.split_whitespace().last().unwrap_or("0");
    u64::from_str_radix(last_word, 16).unwrap_or(0)
}

fn should_skip_device_name(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    low.contains("superfluid virtual")
        || low.contains("ydotoold")
        || low.contains("keyd virtual pointer")
}

fn discover_physical_devices() -> Vec<WatchedDevice> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir("/sys/class/input") else {
        return out;
    };
    for entry in entries.flatten() {
        let fname = entry.file_name();
        let Some(ev_name) = fname.to_str() else {
            continue;
        };
        if !ev_name.starts_with("event") {
            continue;
        }
        let sys_dev = format!("/sys/class/input/{ev_name}/device");
        let name = fs::read_to_string(format!("{sys_dev}/name"))
            .unwrap_or_default()
            .trim()
            .to_string();
        if name.is_empty() || should_skip_device_name(&name) {
            continue;
        }
        let rel_bits = parse_cap_low_bits(&format!("{sys_dev}/capabilities/rel"));
        let abs_bits = parse_cap_low_bits(&format!("{sys_dev}/capabilities/abs"));
        let key_bits = parse_cap_low_bits(&format!("{sys_dev}/capabilities/key"));
        let low = name.to_ascii_lowercase();

        let has_rel_xy = (rel_bits & 0x3) == 0x3;
        let has_abs_xy = (abs_bits & 0x3) == 0x3
            && (low.contains("touchpad")
                || low.contains("trackpad")
                || low.contains("mouse")
                || low.contains("pointer"));
        let is_pointer = has_rel_xy || has_abs_xy;
        // Bit 1 of lowest key word is KEY_ESC (code 1); skip mice/hotkeys that lack standard keyboard keys.
        let is_keyboard = (key_bits & (1u64 << KEY_ESC)) != 0
            && (low.contains("keyboard") || low.contains("kbd"));

        if !is_pointer && !is_keyboard {
            continue;
        }
        let dev_path = PathBuf::from(format!("/dev/input/{ev_name}"));
        let Ok(file) = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(&dev_path)
        else {
            continue;
        };
        out.push(WatchedDevice {
            file,
            is_pointer,
            is_keyboard,
            rel_accum: 0,
            abs_accum: 0,
            last_abs_x: None,
            last_abs_y: None,
            window_start_ns: 0,
        });
    }
    out
}

/// Start the physical mouse/touchpad takeover + double-Escape monitor.
/// Returns `None` cleanly if `/dev/input/event*` is unreadable (e.g. non-input group).
pub fn start(kill: Arc<KillSwitch>) -> Option<(mpsc::Receiver<TakeoverEvent>, usize)> {
    let mut devices = discover_physical_devices();
    let count = devices.len();
    if count == 0 {
        return None;
    }
    let (tx, rx) = mpsc::channel::<TakeoverEvent>(16);
    thread::Builder::new()
        .name("sf-takeover".into())
        .spawn(move || {
            let ev_size = std::mem::size_of::<InputEvent>();
            let mut raw = vec![0u8; ev_size * 32];
            let mut fds: Vec<libc::pollfd> = devices
                .iter()
                .map(|d| libc::pollfd {
                    fd: d.file.as_raw_fd(),
                    events: libc::POLLIN,
                    revents: 0,
                })
                .collect();

            loop {
                for pfd in &mut fds {
                    pfd.revents = 0;
                }
                let rc = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, 500) };
                if rc <= 0 {
                    continue;
                }
                let t_now = now_ns();
                for idx in 0..devices.len() {
                    if (fds[idx].revents & libc::POLLIN) == 0 {
                        continue;
                    }
                    let dev = &mut devices[idx];
                    loop {
                        match dev.file.read(&mut raw) {
                            Ok(n) if n >= ev_size => {
                                let items = n / ev_size;
                                for k in 0..items {
                                    let ev = unsafe {
                                        std::ptr::read_unaligned(
                                            raw.as_ptr().add(k * ev_size) as *const InputEvent
                                        )
                                    };
                                    if dev.is_keyboard
                                        && ev.type_ == EV_KEY
                                        && ev.code == KEY_ESC
                                        && ev.value == 1
                                        && kill.record_escape(t_now)
                                    {
                                        let _ = tx.try_send(TakeoverEvent::HardStopDoubleEscape);
                                    }
                                    if !dev.is_pointer {
                                        continue;
                                    }
                                    if t_now.saturating_sub(dev.window_start_ns)
                                        > DEADZONE_WINDOW_NS
                                    {
                                        dev.rel_accum = 0;
                                        dev.abs_accum = 0;
                                        dev.window_start_ns = t_now;
                                    }
                                    let mut triggered = false;
                                    match ev.type_ {
                                        EV_KEY
                                            if matches!(
                                                ev.code,
                                                BTN_LEFT | BTN_RIGHT | BTN_MIDDLE
                                            ) && ev.value == 1 =>
                                        {
                                            triggered = true;
                                        }
                                        EV_REL if matches!(ev.code, REL_X | REL_Y) => {
                                            dev.rel_accum += ev.value.abs();
                                            if dev.rel_accum >= REL_DEADZONE {
                                                dev.rel_accum = 0;
                                                triggered = true;
                                            }
                                        }
                                        EV_ABS
                                            if matches!(
                                                ev.code,
                                                ABS_X
                                                    | ABS_Y
                                                    | ABS_MT_POSITION_X
                                                    | ABS_MT_POSITION_Y
                                            ) =>
                                        {
                                            let prev =
                                                if matches!(ev.code, ABS_X | ABS_MT_POSITION_X) {
                                                    dev.last_abs_x.replace(ev.value)
                                                } else {
                                                    dev.last_abs_y.replace(ev.value)
                                                };
                                            if let Some(p) = prev {
                                                let delta = (ev.value - p).abs();
                                                // Ignore huge single-frame finger-lift jumps.
                                                if delta < 1200 {
                                                    dev.abs_accum += delta;
                                                    if dev.abs_accum >= ABS_DEADZONE {
                                                        dev.abs_accum = 0;
                                                        triggered = true;
                                                    }
                                                }
                                            }
                                        }
                                        _ => {}
                                    }
                                    if triggered
                                        && kill.record_user_pointer(t_now, TAKEOVER_LEASE_NS)
                                    {
                                        let _ = tx.try_send(TakeoverEvent::UserPointerMove {
                                            device_count: count,
                                        });
                                    }
                                }
                            }
                            _ => break,
                        }
                    }
                }
            }
        })
        .ok()?;
    Some((rx, count))
}
