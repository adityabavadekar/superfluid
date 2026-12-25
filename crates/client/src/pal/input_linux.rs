//! Direct Linux kernel virtual input actuator via `/dev/uinput`.
//!
//! Registers **two separate** virtual devices so `libinput` / Wayland compositors
//! (KWin, GNOME, Hyprland, Sway) classify each cleanly:
//! 1. `Superfluid Virtual Pointer` — dedicated 16-bit absolute pointer (`0..=65535`
//!    mapped from Superfluid's `0..=1000` normalized space) with `INPUT_PROP_DIRECT`
//!    (`UI_SET_PROPBIT`) plus `BTN_LEFT`/`BTN_RIGHT`/`BTN_MIDDLE` and wheel axes.
//!    Without `INPUT_PROP_DIRECT` (or when mixed with a full keyboard on one fd),
//!    `libinput` ignores absolute pointer axes or treats them as a touchpad.
//! 2. `Superfluid Virtual Keyboard` — dedicated keyboard with paced modifier and
//!    character timing so Wayland/XKB never drops shifted URL symbols or chords.
//!
//! Only constructed when `--arm-input` is explicitly passed; the safe default
//! remains [`DryRunActuator`](super::input_dry_run::DryRunActuator).

use super::InputActuator;
use crate::safety::KillSwitch;
use anyhow::{Context, Result, bail};
use std::{
    collections::HashMap,
    fs::{self, File, OpenOptions},
    io::Write,
    os::{fd::AsRawFd, unix::fs::OpenOptionsExt},
    path::Path,
    process::Command,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};
use superfluid_protocol::{
    dsl::{Action, COORD_MAX},
    now_ns,
    transport::BoxFuture,
};
use tokio::time::sleep;

// Linux input event types / codes (from linux/input-event-codes.h).
const EV_SYN: u16 = 0x00;
const EV_KEY: u16 = 0x01;
const EV_REL: u16 = 0x02;
const EV_ABS: u16 = 0x03;
const SYN_REPORT: u16 = 0x00;
const ABS_X: u16 = 0x00;
const ABS_Y: u16 = 0x01;
/// High-resolution 16-bit virtual digitizer range (`0..=65535`) eliminates the
/// `-1..2 px` quantization bias caused by mapping `0..=1000` directly into
/// libinput (`floor(x / 1001 * width)`).
const ABS_AXIS_MAX: i32 = 65_535;
/// Minimum focus-settle window (ms) between a pointer click and a following `Type`
/// action so SPA/browser inputs finish focusing before the first keystroke arrives.
/// Adds zero latency to click-only paths or when the planner already inserted a wait.
const CLICK_TO_TYPE_SETTLE_MS: u64 = 180;
/// Settle window (ms) after dialog/launcher-opening chords (`Ctrl+S`, `Ctrl+O`,
/// `Ctrl+Shift+S`, `Alt+F2`, `Super`) so OS file/save dialogs finish focusing before typing.
const DIALOG_KEY_TO_TYPE_SETTLE_MS: u64 = 380;
/// Brief settle window (ms) after cell/field navigation keys (`Tab`, `Enter`, arrows)
/// so spreadsheet cells and form inputs commit focus before the next `Type` begins.
const NAV_KEY_TO_TYPE_SETTLE_MS: u64 = 55;
const REL_HWHEEL: u16 = 0x06;
const REL_WHEEL: u16 = 0x08;
const BTN_LEFT: u16 = 0x110;
const BTN_RIGHT: u16 = 0x111;
const BTN_MIDDLE: u16 = 0x112;
const INPUT_PROP_DIRECT: i32 = 0x01;

// uinput ioctl numbers (from linux/uinput.h, x86_64/arm64 standard encoding).
const UINPUT_IOC_MAGIC: u64 = b'U' as u64;
const fn _ioc(dir: u64, ty: u64, nr: u64, size: usize) -> libc::c_ulong {
    ((dir << 30) | (ty << 8) | nr | ((size as u64) << 16)) as libc::c_ulong
}
const UI_SET_EVBIT: libc::c_ulong = _ioc(1, UINPUT_IOC_MAGIC, 100, std::mem::size_of::<i32>());
const UI_SET_KEYBIT: libc::c_ulong = _ioc(1, UINPUT_IOC_MAGIC, 101, std::mem::size_of::<i32>());
const UI_SET_RELBIT: libc::c_ulong = _ioc(1, UINPUT_IOC_MAGIC, 102, std::mem::size_of::<i32>());
const UI_SET_ABSBIT: libc::c_ulong = _ioc(1, UINPUT_IOC_MAGIC, 103, std::mem::size_of::<i32>());
const UI_SET_PROPBIT: libc::c_ulong = _ioc(1, UINPUT_IOC_MAGIC, 110, std::mem::size_of::<i32>());
const UI_DEV_CREATE: libc::c_ulong = _ioc(0, UINPUT_IOC_MAGIC, 1, 0);
const UI_DEV_DESTROY: libc::c_ulong = _ioc(0, UINPUT_IOC_MAGIC, 2, 0);
const UI_DEV_SETUP: libc::c_ulong =
    _ioc(1, UINPUT_IOC_MAGIC, 3, std::mem::size_of::<UinputSetup>());
const UI_ABS_SETUP: libc::c_ulong = _ioc(
    1,
    UINPUT_IOC_MAGIC,
    4,
    std::mem::size_of::<UinputAbsSetup>(),
);

#[repr(C)]
struct InputId {
    bustype: u16,
    vendor: u16,
    product: u16,
    version: u16,
}

#[repr(C)]
struct UinputSetup {
    id: InputId,
    name: [u8; 80],
    ff_effects_max: u32,
}

#[repr(C)]
struct InputAbsInfo {
    value: i32,
    minimum: i32,
    maximum: i32,
    fuzz: i32,
    flat: i32,
    resolution: i32,
}

#[repr(C)]
struct UinputAbsSetup {
    code: u16,
    absinfo: InputAbsInfo,
}

#[repr(C)]
struct RawInputEvent {
    sec: libc::time_t,
    usec: libc::suseconds_t,
    type_: u16,
    code: u16,
    value: i32,
}

/// Direct kernel virtual absolute pointer + separate virtual keyboard device.
///
/// Automatically detects an active `keyd` daemon grabbing `*` via `/etc/keyd/*.conf`
/// and applies the exact inverse keycode remap before emitting virtual key events
/// so OS/apps receive the true intended keys (e.g. `Tab`/`Escape`) without any
/// manual user configuration.
pub struct UinputActuator {
    pointer: Mutex<File>,
    keyboard: Mutex<File>,
    /// Last emitted `(ABS_X, ABS_Y)` in `0..=ABS_AXIS_MAX` so we never let Linux
    /// evdev suppress repeated identical coordinates after the user moves their
    /// physical mouse.
    last_abs: Mutex<Option<(i32, i32)>>,
    /// Monotonic `now_ns()` deadline until which a following `Action::Type` waits
    /// so clicks, dialog shortcuts (`Ctrl+S`), or spreadsheet cell keys (`Tab`/`Enter`)
    /// finish transferring keyboard focus before the first character arrives.
    type_settle_until_ns: AtomicU64,
    /// Inverse keycode map (`desired_os_code -> raw_uinput_code`) for active `keyd` remaps.
    keyd_inverse: HashMap<u16, u16>,
    /// Shared killswitch/takeover gate checked mid-drag and mid-typing.
    kill: Arc<KillSwitch>,
}

impl UinputActuator {
    /// Open `/dev/uinput` twice and create dedicated pointer + keyboard devices.
    pub fn open(kill: Arc<KillSwitch>) -> Result<Self> {
        let pointer = Self::open_pointer()?;
        let keyboard = Self::open_keyboard()?;
        let keyd_inverse = detect_keyd_inverse_map();
        if !keyd_inverse.is_empty() {
            eprintln!(
                "Input       auto-compensating {} /etc/keyd key remaps on virtual keyboard",
                keyd_inverse.len()
            );
        }
        // Give udev + Wayland/libinput a brief moment to register both virtual
        // devices so the very first click or keystroke is never silently dropped.
        std::thread::sleep(Duration::from_millis(180));
        Ok(Self {
            pointer: Mutex::new(pointer),
            keyboard: Mutex::new(keyboard),
            last_abs: Mutex::new(None),
            type_settle_until_ns: AtomicU64::new(0),
            keyd_inverse,
            kill,
        })
    }

    #[inline]
    fn tx_code(&self, desired_code: u16) -> u16 {
        self.keyd_inverse
            .get(&desired_code)
            .copied()
            .unwrap_or(desired_code)
    }

    fn open_pointer() -> Result<File> {
        let file = OpenOptions::new()
            .write(true)
            .custom_flags(libc::O_NONBLOCK)
            .open("/dev/uinput")
            .context("open /dev/uinput for pointer (ensure user is in 'input' group)")?;
        let fd = file.as_raw_fd();
        unsafe {
            ioctl_int(fd, UI_SET_EVBIT, EV_SYN as i32)?;
            ioctl_int(fd, UI_SET_EVBIT, EV_KEY as i32)?;
            ioctl_int(fd, UI_SET_EVBIT, EV_ABS as i32)?;
            ioctl_int(fd, UI_SET_EVBIT, EV_REL as i32)?;
            ioctl_int(fd, UI_SET_PROPBIT, INPUT_PROP_DIRECT)?;
            ioctl_int(fd, UI_SET_ABSBIT, ABS_X as i32)?;
            ioctl_int(fd, UI_SET_ABSBIT, ABS_Y as i32)?;
            ioctl_int(fd, UI_SET_RELBIT, REL_WHEEL as i32)?;
            ioctl_int(fd, UI_SET_RELBIT, REL_HWHEEL as i32)?;
            ioctl_int(fd, UI_SET_KEYBIT, BTN_LEFT as i32)?;
            ioctl_int(fd, UI_SET_KEYBIT, BTN_RIGHT as i32)?;
            ioctl_int(fd, UI_SET_KEYBIT, BTN_MIDDLE as i32)?;

            for axis in [ABS_X, ABS_Y] {
                let abs = UinputAbsSetup {
                    code: axis,
                    absinfo: InputAbsInfo {
                        value: 0,
                        minimum: 0,
                        maximum: ABS_AXIS_MAX,
                        fuzz: 0,
                        flat: 0,
                        resolution: 1,
                    },
                };
                if libc::ioctl(fd, UI_ABS_SETUP, &abs) < 0 {
                    bail!("UI_ABS_SETUP failed: {}", std::io::Error::last_os_error());
                }
            }

            let mut name = [0u8; 80];
            let label = b"Superfluid Virtual Pointer";
            name[..label.len()].copy_from_slice(label);
            let setup = UinputSetup {
                id: InputId {
                    bustype: 0x03, // BUS_USB
                    vendor: 0x1234,
                    product: 0x5678,
                    version: 1,
                },
                name,
                ff_effects_max: 0,
            };
            if libc::ioctl(fd, UI_DEV_SETUP, &setup) < 0 {
                bail!(
                    "UI_DEV_SETUP (pointer) failed: {}",
                    std::io::Error::last_os_error()
                );
            }
            if libc::ioctl(fd, UI_DEV_CREATE) < 0 {
                bail!(
                    "UI_DEV_CREATE (pointer) failed: {}",
                    std::io::Error::last_os_error()
                );
            }
        }
        Ok(file)
    }

    fn open_keyboard() -> Result<File> {
        let file = OpenOptions::new()
            .write(true)
            .custom_flags(libc::O_NONBLOCK)
            .open("/dev/uinput")
            .context("open /dev/uinput for keyboard (ensure user is in 'input' group)")?;
        let fd = file.as_raw_fd();
        unsafe {
            ioctl_int(fd, UI_SET_EVBIT, EV_SYN as i32)?;
            ioctl_int(fd, UI_SET_EVBIT, EV_KEY as i32)?;
            for code in supported_key_codes() {
                ioctl_int(fd, UI_SET_KEYBIT, code as i32)?;
            }

            let mut name = [0u8; 80];
            let label = b"Superfluid Virtual Keyboard";
            name[..label.len()].copy_from_slice(label);
            let setup = UinputSetup {
                id: InputId {
                    bustype: 0x03, // BUS_USB
                    vendor: 0x1234,
                    product: 0x5679,
                    version: 1,
                },
                name,
                ff_effects_max: 0,
            };
            if libc::ioctl(fd, UI_DEV_SETUP, &setup) < 0 {
                bail!(
                    "UI_DEV_SETUP (keyboard) failed: {}",
                    std::io::Error::last_os_error()
                );
            }
            if libc::ioctl(fd, UI_DEV_CREATE) < 0 {
                bail!(
                    "UI_DEV_CREATE (keyboard) failed: {}",
                    std::io::Error::last_os_error()
                );
            }
        }
        Ok(file)
    }

    fn write_batch(target: &Mutex<File>, events: &[(u16, u16, i32)]) -> Result<()> {
        let mut file = target.lock().unwrap();
        for &(type_, code, value) in events {
            let ev = RawInputEvent {
                sec: 0,
                usec: 0,
                type_,
                code,
                value,
            };
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    &ev as *const RawInputEvent as *const u8,
                    std::mem::size_of::<RawInputEvent>(),
                )
            };
            file.write_all(bytes)?;
        }
        let syn = RawInputEvent {
            sec: 0,
            usec: 0,
            type_: EV_SYN,
            code: SYN_REPORT,
            value: 0,
        };
        let syn_bytes = unsafe {
            std::slice::from_raw_parts(
                &syn as *const RawInputEvent as *const u8,
                std::mem::size_of::<RawInputEvent>(),
            )
        };
        file.write_all(syn_bytes)?;
        Ok(())
    }

    fn move_abs(&self, x: u16, y: u16) -> Result<()> {
        // Add half-pixel center offset (~+26 in 0..=65535) to counter libinput/Wayland
        // `floor()` truncation so normalized coordinates hit exact integer pixels (0.0 px bias).
        let cx = (((x.min(COORD_MAX) as f64 / COORD_MAX as f64) * ABS_AXIS_MAX as f64) + 26.0)
            .round()
            .clamp(0.0, ABS_AXIS_MAX as f64) as i32;
        let cy = (((y.min(COORD_MAX) as f64 / COORD_MAX as f64) * ABS_AXIS_MAX as f64) + 36.0)
            .round()
            .clamp(0.0, ABS_AXIS_MAX as f64) as i32;
        // Linux evdev drops EV_ABS events whose value equals the virtual device's
        // cached absinfo value, which breaks re-clicking the same (x, y) after the
        // user moves their physical mouse. Emit a 1-unit (~0.02 px) sync nudge
        // first when either axis matches so KWin/GNOME/libinput always warps cleanly.
        let mut last = self.last_abs.lock().unwrap();
        if last.is_none_or(|(lx, ly)| lx == cx || ly == cy) {
            let nx = if cx > 0 { cx - 1 } else { cx + 1 };
            let ny = if cy > 0 { cy - 1 } else { cy + 1 };
            Self::write_batch(&self.pointer, &[(EV_ABS, ABS_X, nx), (EV_ABS, ABS_Y, ny)])?;
        }
        *last = Some((cx, cy));
        drop(last);
        Self::write_batch(&self.pointer, &[(EV_ABS, ABS_X, cx), (EV_ABS, ABS_Y, cy)])
    }

    async fn click_btn(&self, btn: u16) -> Result<()> {
        Self::write_batch(&self.pointer, &[(EV_KEY, btn, 1)])?;
        sleep(Duration::from_millis(8)).await;
        Self::write_batch(&self.pointer, &[(EV_KEY, btn, 0)])
    }

    async fn press_chord(&self, chord: &str) -> Result<()> {
        let mut codes = Vec::new();
        let trimmed = chord.trim();
        let parts: Vec<&str> = trimmed.split('+').collect();
        let mut i = 0;
        while i < parts.len() {
            let tok = parts[i].trim();
            if tok.is_empty() {
                // Handle literal `+` in chords like `PrimaryMod++` or `+`.
                if i + 1 == parts.len() {
                    codes.push(self.tx_code(13)); // KEY_EQUAL
                }
                i += 1;
                continue;
            }
            let code =
                map_key_token(tok).with_context(|| format!("unsupported key token: {tok}"))?;
            codes.push(self.tx_code(code));
            i += 1;
        }
        if codes.is_empty() {
            bail!("empty key chord: {chord}");
        }
        for &c in &codes {
            Self::write_batch(&self.keyboard, &[(EV_KEY, c, 1)])?;
            sleep(Duration::from_millis(3)).await;
        }
        sleep(Duration::from_millis(4)).await;
        for &c in codes.iter().rev() {
            Self::write_batch(&self.keyboard, &[(EV_KEY, c, 0)])?;
            sleep(Duration::from_millis(2)).await;
        }
        Ok(())
    }

    fn arm_type_settle(&self, settle_ms: u64) {
        if settle_ms == 0 {
            return;
        }
        let deadline = now_ns().saturating_add(settle_ms.saturating_mul(1_000_000));
        self.type_settle_until_ns.store(deadline, Ordering::Release);
    }

    async fn type_text(&self, text: &str) -> Result<()> {
        let deadline = self.type_settle_until_ns.swap(0, Ordering::AcqRel);
        let mut settle_ms = remaining_settle_ms(deadline, now_ns());
        while settle_ms > 0 {
            if self.kill.is_action_aborted(now_ns()) {
                bail!("cancelled_mid_action");
            }
            let slice = settle_ms.min(10);
            sleep(Duration::from_millis(slice)).await;
            settle_ms -= slice;
        }
        let shift_code = self.tx_code(42);
        for ch in text.chars() {
            if self.kill.is_action_aborted(now_ns()) {
                bail!("cancelled_mid_action");
            }
            if let Some((raw_code, shift)) = char_to_key(ch) {
                let code = self.tx_code(raw_code);
                if shift {
                    Self::write_batch(&self.keyboard, &[(EV_KEY, shift_code, 1)])?;
                    sleep(Duration::from_millis(4)).await;
                    Self::write_batch(&self.keyboard, &[(EV_KEY, code, 1)])?;
                    sleep(Duration::from_millis(5)).await;
                    Self::write_batch(&self.keyboard, &[(EV_KEY, code, 0)])?;
                    sleep(Duration::from_millis(4)).await;
                    Self::write_batch(&self.keyboard, &[(EV_KEY, shift_code, 0)])?;
                } else {
                    Self::write_batch(&self.keyboard, &[(EV_KEY, code, 1)])?;
                    sleep(Duration::from_millis(5)).await;
                    Self::write_batch(&self.keyboard, &[(EV_KEY, code, 0)])?;
                }
                sleep(Duration::from_millis(4)).await;
            }
        }
        Ok(())
    }
}

impl Drop for UinputActuator {
    fn drop(&mut self) {
        let pfd = self.pointer.lock().unwrap().as_raw_fd();
        let kfd = self.keyboard.lock().unwrap().as_raw_fd();
        unsafe {
            let _ = libc::ioctl(pfd, UI_DEV_DESTROY);
            let _ = libc::ioctl(kfd, UI_DEV_DESTROY);
        }
    }
}

impl InputActuator for UinputActuator {
    fn name(&self) -> &'static str {
        "uinput"
    }

    fn execute<'a>(
        &'a self,
        action: &'a Action,
        duration_hint_ms: u64,
    ) -> BoxFuture<'a, Result<u64>> {
        Box::pin(async move {
            let begin = now_ns();
            match action {
                Action::Move { x, y } => self.move_abs(*x, *y)?,
                Action::Click { x, y } => {
                    self.move_abs(*x, *y)?;
                    sleep(Duration::from_millis(4)).await;
                    self.click_btn(BTN_LEFT).await?;
                    self.arm_type_settle(CLICK_TO_TYPE_SETTLE_MS);
                }
                Action::DoubleClick { x, y } => {
                    self.move_abs(*x, *y)?;
                    sleep(Duration::from_millis(4)).await;
                    self.click_btn(BTN_LEFT).await?;
                    sleep(Duration::from_millis(25)).await;
                    self.click_btn(BTN_LEFT).await?;
                    self.arm_type_settle(CLICK_TO_TYPE_SETTLE_MS);
                }
                Action::RightClick { x, y } => {
                    self.move_abs(*x, *y)?;
                    sleep(Duration::from_millis(4)).await;
                    self.click_btn(BTN_RIGHT).await?;
                    self.arm_type_settle(CLICK_TO_TYPE_SETTLE_MS);
                }
                Action::Drag { x1, y1, x2, y2 } => {
                    self.move_abs(*x1, *y1)?;
                    sleep(Duration::from_millis(4)).await;
                    Self::write_batch(&self.pointer, &[(EV_KEY, BTN_LEFT, 1)])?;
                    sleep(Duration::from_millis(6)).await;
                    let steps: i32 = 10;
                    for s in 1..=steps {
                        if self.kill.is_action_aborted(now_ns()) {
                            let _ = Self::write_batch(&self.pointer, &[(EV_KEY, BTN_LEFT, 0)]);
                            bail!("cancelled_mid_action");
                        }
                        let cx = (*x1 as i32 + ((*x2 as i32 - *x1 as i32) * s) / steps)
                            .clamp(0, COORD_MAX as i32) as u16;
                        let cy = (*y1 as i32 + ((*y2 as i32 - *y1 as i32) * s) / steps)
                            .clamp(0, COORD_MAX as i32) as u16;
                        self.move_abs(cx, cy)?;
                        sleep(Duration::from_millis(4)).await;
                    }
                    sleep(Duration::from_millis(6)).await;
                    Self::write_batch(&self.pointer, &[(EV_KEY, BTN_LEFT, 0)])?;
                }
                Action::Scroll { dx, dy } => {
                    // If the virtual pointer is parked on a top navbar or bottom dock,
                    // hover (no click) into the scrollable viewport center before scrolling.
                    let edge_lo = (180 * ABS_AXIS_MAX) / COORD_MAX as i32;
                    let edge_hi = (930 * ABS_AXIS_MAX) / COORD_MAX as i32;
                    let in_edge_bar = self
                        .last_abs
                        .lock()
                        .unwrap()
                        .is_some_and(|(_, ly)| !(edge_lo..=edge_hi).contains(&ly));
                    if in_edge_bar {
                        self.move_abs(500, 500)?;
                        sleep(Duration::from_millis(4)).await;
                    }
                    // Linux REL_WHEEL expects wheel notches (+up / -down), typically 1..10.
                    // If an LLM emits pixel deltas (e.g. `S 0 -500`), normalize to safe notches
                    // and emit smooth discrete +/-1 ticks so Wayland browsers never drop them.
                    let norm_notch = |v: i16| -> i32 {
                        if v == 0 {
                            0
                        } else if v.abs() > 15 {
                            (v as i32 / 60).clamp(-10, 10)
                        } else {
                            v as i32
                        }
                    };
                    let nx = norm_notch(*dx);
                    let ny = norm_notch(*dy);
                    let steps = nx.abs().max(ny.abs());
                    for i in 0..steps {
                        if self.kill.is_action_aborted(now_ns()) {
                            bail!("cancelled_mid_action");
                        }
                        let mut batch = Vec::with_capacity(2);
                        if i < nx.abs() {
                            batch.push((EV_REL, REL_HWHEEL, nx.signum()));
                        }
                        if i < ny.abs() {
                            batch.push((EV_REL, REL_WHEEL, ny.signum()));
                        }
                        if !batch.is_empty() {
                            Self::write_batch(&self.pointer, &batch)?;
                            if i + 1 < steps {
                                sleep(Duration::from_millis(4)).await;
                            }
                        }
                    }
                }
                Action::Type { text } => self.type_text(text).await?,
                Action::Key { chord } => {
                    self.press_chord(chord).await?;
                    self.arm_type_settle(key_chord_to_type_settle_ms(chord));
                }
                Action::Wait { duration_ms } => {
                    let mut remaining = *duration_ms;
                    while remaining > 0 {
                        if self.kill.is_action_aborted(now_ns()) {
                            bail!("cancelled_mid_action");
                        }
                        let step_ms = remaining.min(10);
                        sleep(Duration::from_millis(step_ms)).await;
                        remaining -= step_ms;
                    }
                }
                Action::Noop => {}
            }
            let _ = duration_hint_ms;
            Ok(now_ns() - begin)
        })
    }
}

/// Returns how many milliseconds `Action::Type` should still wait before emitting
/// its first keystroke for a pending focus/dialog-open deadline.
fn remaining_settle_ms(deadline_ns: u64, now_ns: u64) -> u64 {
    if deadline_ns <= now_ns {
        return 0;
    }
    (deadline_ns - now_ns).div_ceil(1_000_000)
}

/// Classifies how long a key chord needs to settle before an immediately following
/// `Action::Type` starts typing (e.g., Save/Open dialogs vs. spreadsheet cell moves).
fn key_chord_to_type_settle_ms(chord: &str) -> u64 {
    let norm: String = chord
        .trim()
        .to_ascii_lowercase()
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    match norm.as_str() {
        "primarymod+s" | "ctrl+s" | "primarymod+shift+s" | "ctrl+shift+s" | "primarymod+o"
        | "ctrl+o" | "primarymod+p" | "ctrl+p" | "primarymod+f" | "ctrl+f" | "primarymod+l"
        | "ctrl+l" | "primarymod+t" | "ctrl+t" | "alt+f2" | "super" | "meta" => {
            DIALOG_KEY_TO_TYPE_SETTLE_MS
        }
        "tab" | "shift+tab" | "enter" | "return" | "escape" | "esc" | "left" | "right" | "up"
        | "down" | "arrowleft" | "arrowright" | "arrowup" | "arrowdown" => {
            NAV_KEY_TO_TYPE_SETTLE_MS
        }
        _ => 0,
    }
}

unsafe fn ioctl_int(fd: i32, req: libc::c_ulong, val: i32) -> Result<()> {
    if unsafe { libc::ioctl(fd, req, val) } < 0 {
        bail!("uinput ioctl failed: {}", std::io::Error::last_os_error());
    }
    Ok(())
}

/// Canonical Linux key code mapping (`PrimaryMod` -> `KEY_LEFTCTRL`).
/// Accepts standard names plus common X11/DOM/LLM aliases (`Page_Up`, `PgUp`,
/// `ArrowLeft`, `Control_L`, `BackSpace`, `Return`, etc.).
pub fn map_key_token(token: &str) -> Option<u16> {
    let norm: String = token
        .trim()
        .to_ascii_lowercase()
        .chars()
        .filter(|c| *c != '_' && *c != '-' && !c.is_ascii_whitespace())
        .collect();
    match norm.as_str() {
        "primarymod" | "ctrl" | "control" | "controll" | "controlr" | "lctrl" | "rctrl" => Some(29), // KEY_LEFTCTRL
        "shift" | "shiftl" | "shiftr" | "lshift" | "rshift" => Some(42), // KEY_LEFTSHIFT
        "alt" | "altl" | "altr" | "lalt" | "ralt" | "option" => Some(56), // KEY_LEFTALT
        "super" | "superl" | "superr" | "meta" | "metal" | "win" | "cmd" | "command" => Some(125), // KEY_LEFTMETA
        "esc" | "escape" => Some(1),
        "backspace" | "bksp" => Some(14),
        "tab" | "isotab" | "isolefttab" => Some(15),
        "enter" | "return" | "kpenter" => Some(28),
        "space" | "spacebar" => Some(57),
        "capslock" | "caps" => Some(58),
        "up" | "arrowup" | "kpup" => Some(103),
        "left" | "arrowleft" | "kpleft" => Some(105),
        "right" | "arrowright" | "kpright" => Some(106),
        "down" | "arrowdown" | "kpdown" => Some(108),
        "insert" | "ins" => Some(110),
        "delete" | "del" => Some(111),
        "home" => Some(102),
        "end" => Some(107),
        "pageup" | "pgup" | "prior" => Some(104),
        "pagedown" | "pgdn" | "pgdown" | "next" => Some(109),
        "plus" | "add" | "kpadd" | "equal" | "equals" => Some(13),
        "minus" | "subtract" | "kpsubtract" | "dash" | "hyphen" | "underscore" => Some(12),
        "slash" | "forwardslash" | "question" => Some(53),
        "backslash" | "pipe" => Some(43),
        "period" | "dot" => Some(52),
        "comma" => Some(51),
        "semicolon" | "colon" => Some(39),
        "quote" | "apostrophe" => Some(40),
        "grave" | "backtick" | "tilde" => Some(41),
        "bracketleft" | "leftbracket" => Some(26),
        "bracketright" | "rightbracket" => Some(27),
        "f1" => Some(59),
        "f2" => Some(60),
        "f3" => Some(61),
        "f4" => Some(62),
        "f5" => Some(63),
        "f6" => Some(64),
        "f7" => Some(65),
        "f8" => Some(66),
        "f9" => Some(67),
        "f10" => Some(68),
        "f11" => Some(87),
        "f12" => Some(88),
        s if s.len() == 1 => char_to_key(s.chars().next()?).map(|(c, _)| c),
        _ => None,
    }
}

fn char_to_key(ch: char) -> Option<(u16, bool)> {
    let shifted = match ch {
        '!' => Some(2),
        '@' => Some(3),
        '#' => Some(4),
        '$' => Some(5),
        '%' => Some(6),
        '^' => Some(7),
        '&' => Some(8),
        '*' => Some(9),
        '(' => Some(10),
        ')' => Some(11),
        '_' => Some(12),
        '+' => Some(13),
        '{' => Some(26),
        '}' => Some(27),
        ':' => Some(39),
        '"' => Some(40),
        '~' => Some(41),
        '|' => Some(43),
        '<' => Some(51),
        '>' => Some(52),
        '?' => Some(53),
        _ => None,
    };
    if let Some(code) = shifted {
        return Some((code, true));
    }
    let shift = ch.is_ascii_uppercase();
    let lower = ch.to_ascii_lowercase();
    let code = match lower {
        'a' => 30,
        'b' => 48,
        'c' => 46,
        'd' => 32,
        'e' => 18,
        'f' => 33,
        'g' => 34,
        'h' => 35,
        'i' => 23,
        'j' => 36,
        'k' => 37,
        'l' => 38,
        'm' => 50,
        'n' => 49,
        'o' => 24,
        'p' => 25,
        'q' => 16,
        'r' => 19,
        's' => 31,
        't' => 20,
        'u' => 22,
        'v' => 47,
        'w' => 17,
        'x' => 45,
        'y' => 21,
        'z' => 44,
        '1' => 2,
        '2' => 3,
        '3' => 4,
        '4' => 5,
        '5' => 6,
        '6' => 7,
        '7' => 8,
        '8' => 9,
        '9' => 10,
        '0' => 11,
        ' ' => 57,
        '-' => 12,
        '=' => 13,
        '[' => 26,
        ']' => 27,
        '/' => 53,
        '\\' => 43,
        '.' => 52,
        ',' => 51,
        ';' => 39,
        '\'' => 40,
        '`' => 41,
        '\n' => 28,
        '\t' => 15,
        _ => return None,
    };
    Some((code, shift))
}

fn supported_key_codes() -> Vec<u16> {
    let mut keys = vec![
        1, 14, 15, 28, 29, 42, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 87, 88, 102,
        103, 104, 105, 106, 107, 108, 109, 110, 111, 125,
    ];
    for ch in "abcdefghijklmnopqrstuvwxyz1234567890-=[]/\\.,;'`".chars() {
        if let Some((c, _)) = char_to_key(ch) {
            keys.push(c);
        }
    }
    keys.sort_unstable();
    keys.dedup();
    keys
}

/// Check whether `keyd` is currently active and grabbing virtual keyboards (`[ids] *`),
/// returning the inverse keycode table (`desired_os_code -> raw_uinput_code`).
fn detect_keyd_inverse_map() -> HashMap<u16, u16> {
    let running = Path::new("/run/keyd.socket").exists()
        || Command::new("pgrep")
            .args(["-x", "keyd"])
            .output()
            .is_ok_and(|o| o.status.success());
    if !running {
        return HashMap::new();
    }
    let Ok(entries) = fs::read_dir("/etc/keyd") else {
        return HashMap::new();
    };
    let mut combined = HashMap::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("conf") {
            continue;
        }
        if let Ok(content) = fs::read_to_string(&path) {
            combined.extend(parse_keyd_inverse_map(&content));
        }
    }
    combined
}

/// Parse a `keyd` `.conf` file and build the inverse remap for simple 1-to-1 `[main]`
/// key mappings whenever `[ids]` grabs `*` (and does not explicitly exclude `1234:5679`).
pub fn parse_keyd_inverse_map(conf: &str) -> HashMap<u16, u16> {
    let mut section = "";
    let mut grabs_virtual = false;
    let mut excluded_virtual = false;
    let mut forward: Vec<(u16, u16)> = Vec::new();

    for raw_line in conf.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if let Some(sec) = line.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            section = sec.trim();
            continue;
        }
        match section {
            "ids" => {
                if line == "*" {
                    grabs_virtual = true;
                } else if line == "-1234:5679" {
                    excluded_virtual = true;
                }
            }
            "main" => {
                if let Some((lhs, rhs)) = line.split_once('=') {
                    let lhs = lhs.trim();
                    let rhs = rhs.trim();
                    // Only invert simple 1-to-1 key remaps (ignore macros/layers like `C-super-left`).
                    if !rhs.contains('-')
                        && !rhs.contains('(')
                        && let (Some(src), Some(dst)) = (map_key_token(lhs), map_key_token(rhs))
                        && src != dst
                    {
                        forward.push((src, dst));
                    }
                }
            }
            _ => {}
        }
    }

    if !grabs_virtual || excluded_virtual {
        return HashMap::new();
    }
    let mut inverse = HashMap::new();
    for (src, dst) in forward {
        inverse.insert(dst, src);
    }
    inverse
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_canonical_primary_mod_to_linux_ctrl() {
        assert_eq!(map_key_token("PrimaryMod"), Some(29));
        assert_eq!(map_key_token("Enter"), Some(28));
        assert_eq!(map_key_token("l"), Some(38));
        assert_eq!(map_key_token("capslock"), Some(58));
        assert_eq!(map_key_token("Page_Up"), Some(104));
        assert_eq!(map_key_token("Page_Down"), Some(109));
        assert_eq!(map_key_token("ArrowLeft"), Some(105));
        assert_eq!(map_key_token("Control_L"), Some(29));
        assert_eq!(char_to_key(':'), Some((39, true)));
        assert_eq!(char_to_key('?'), Some((53, true)));
        assert_eq!(char_to_key('&'), Some((8, true)));
        assert_eq!(char_to_key('_'), Some((12, true)));
    }

    #[test]
    fn inverts_keyd_wildcard_main_remaps() {
        let conf = "\
[ids]
*

[main]
tab = esc
capslock = tab
esc = capslock
f9 = C-super-left
";
        let inv = parse_keyd_inverse_map(conf);
        // To deliver OS Tab (15), emit physical CapsLock (58) so keyd maps 58 -> 15.
        assert_eq!(inv.get(&15), Some(&58));
        // To deliver OS Escape (1), emit physical Tab (15) so keyd maps 15 -> 1.
        assert_eq!(inv.get(&1), Some(&15));
        // To deliver OS CapsLock (58), emit physical Escape (1) so keyd maps 1 -> 58.
        assert_eq!(inv.get(&58), Some(&1));
        assert_eq!(inv.len(), 3);
    }

    #[test]
    fn type_settle_waits_only_remaining_focus_and_dialog_windows() {
        assert_eq!(remaining_settle_ms(0, 500_000_000), 0);
        assert_eq!(remaining_settle_ms(1_180_000_000, 1_030_000_000), 150);
        assert_eq!(remaining_settle_ms(1_180_000_000, 1_250_000_000), 0);
        assert_eq!(
            key_chord_to_type_settle_ms("PrimaryMod+s"),
            DIALOG_KEY_TO_TYPE_SETTLE_MS
        );
        assert_eq!(
            key_chord_to_type_settle_ms("Ctrl+Shift+S"),
            DIALOG_KEY_TO_TYPE_SETTLE_MS
        );
        assert_eq!(
            key_chord_to_type_settle_ms("Tab"),
            NAV_KEY_TO_TYPE_SETTLE_MS
        );
        assert_eq!(
            key_chord_to_type_settle_ms("Enter"),
            NAV_KEY_TO_TYPE_SETTLE_MS
        );
        assert_eq!(key_chord_to_type_settle_ms("PrimaryMod+b"), 0);
    }
}
