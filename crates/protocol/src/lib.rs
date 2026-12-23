//! Shared wire framing, compact action DSL, signaling contracts, transport
//! abstractions and bounded JSONL telemetry for `superfluid-client` and
//! `superfluid-server`.

pub mod dsl;
pub mod signal;
pub mod telemetry;
pub mod transport;
pub mod wire;

use std::{
    sync::LazyLock,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

static CLOCK: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Monotonic nanoseconds elapsed since this process started.
pub fn now_ns() -> u64 {
    CLOCK.elapsed().as_nanos() as u64
}

/// Wall-clock Unix timestamp in milliseconds for cross-process records.
pub fn unix_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis())
}
