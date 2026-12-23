//! Platform Abstraction Layer (PAL) traits separating Superfluid's core
//! loops from OS-specific capture, audio, input injection and accessibility
//! backends.

pub mod capture_pinray;
pub mod input_dry_run;
#[cfg(target_os = "linux")]
pub mod input_linux;

use anyhow::Result;
use pinray::VideoFrame;
use superfluid_protocol::dsl::Action;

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

/// Optional accessibility tree boost (Phase 2/3: AT-SPI2 / AXUIElement / UIA).
#[allow(dead_code)]
pub trait A11yProvider: Send + Sync {
    fn snapshot_text(&self) -> Result<Option<String>>;
}

/// Default no-op accessibility provider for pure-vision environments.
#[allow(dead_code)]
pub struct NoopA11y;
impl A11yProvider for NoopA11y {
    fn snapshot_text(&self) -> Result<Option<String>> {
        Ok(None)
    }
}
