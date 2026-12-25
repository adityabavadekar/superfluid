//! Zero-warmup dense `320x180` interior luma change gate with cursor sensitivity.
//!
//! Samples every 2nd pixel in X and Y (`2 px` spacing in `640x360` space, so
//! even a tiny `8x8` arrow cursor can never fall between sample points), while
//! excluding thin top/bottom/side panel margins so status-bar clocks and dock
//! icons never leak frames and need zero warm-up.
//!
//! When `track_cursor` is true (default):
//! - Distributed UI changes (`>= 120` changed samples across `>= 6` coarse
//!   columns and `>= 6` coarse rows) pass immediately.
//! - Small interior changes whose centroid moves or spans two disjoint spots
//!   (slow cursor slide OR fast distant flick) also pass immediately on frame 1.
//! - Stationary blinking text cursors and panel clocks stay suppressed.
//!
//! Pass `--ignore-cursor` to require distributed UI changes only.

pub const FRAME_W: usize = 640;
pub const FRAME_H: usize = 360;
const STEP: usize = 2; // 320x180 grid -> 2 px spacing in 640x360.
const GRID_W: usize = FRAME_W / STEP;
const GRID_H: usize = FRAME_H / STEP;
const GRID_LEN: usize = GRID_W * GRID_H;

/// Ignore thin top/bottom/side status & dock bars (in `640x360` pixels).
const MARGIN_TOP_PX: usize = 20;
const MARGIN_BOTTOM_PX: usize = 18;
const MARGIN_SIDE_PX: usize = 12;
const Y_START: usize = MARGIN_TOP_PX / STEP;
const Y_END: usize = (FRAME_H - MARGIN_BOTTOM_PX) / STEP;
const X_START: usize = MARGIN_SIDE_PX / STEP;
const X_END: usize = (FRAME_W - MARGIN_SIDE_PX) / STEP;

/// Coarse 16x9 tile constants kept for ring buffer & telemetry compatibility.
pub const TILE_COLS: usize = 16;
pub const TILE_ROWS: usize = 9;
pub const TILE_COUNT: usize = TILE_COLS * TILE_ROWS;

/// Minimum luma delta (`0..=255`) for a sample point to count as changed.
const LUMA_DIFF_THRESHOLD: u8 = 20;
/// Distributed UI threshold on the `320x180` interior grid.
const MIN_DISTRIBUTED_SAMPLES: u32 = 120;
const MIN_DISTRIBUTED_COLS: u32 = 6; // out of 40 coarse cols (~16 px each)
const MIN_DISTRIBUTED_ROWS: u32 = 6; // out of 40 coarse rows (~9 px each)
/// Disjoint span threshold (in `320x180` cells) for fast cursor flicks.
const JUMP_SPAN_CELLS: i32 = 8; // >= 16 px jump in 640x360

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateDecision {
    Initial,
    Changed,
    SkipIdentical,
    SkipAmbient,
}

impl GateDecision {
    pub fn should_send(self) -> bool {
        matches!(self, Self::Initial | Self::Changed)
    }

    pub fn skip_reason(self) -> Option<&'static str> {
        match self {
            Self::SkipIdentical => Some("dedup_identical"),
            Self::SkipAmbient => Some("dedup_ambient"),
            Self::Initial | Self::Changed => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GateReport {
    pub decision: GateDecision,
    pub changed_tiles: u16,
    pub changed_cols: u8,
    pub changed_rows: u8,
    pub changed_samples: u16,
}

impl GateReport {
    pub fn masked_coords(&self) -> Vec<[usize; 2]> {
        Vec::new()
    }

    pub fn trigger_coords(&self) -> Vec<[usize; 2]> {
        Vec::new()
    }

    pub fn active_mask_tiles(&self) -> u16 {
        0
    }

    pub fn masked_changed_tiles(&self) -> u16 {
        0
    }
}

/// Zero-allocation, zero-warmup dense `320x180` luma frame gate.
///
/// Important invariant: [`Self::evaluate`] NEVER updates the transmitted
/// baseline (`sent`). Callers MUST call [`Self::commit_sent`] only after the
/// encoded frame is actually transmitted over WebRTC so dropped frames
/// (`transport_busy`, `oversize`) never leave the server permanently stale.
pub struct FrameGate {
    initialized: bool,
    track_cursor: bool,
    curr: Vec<u8>,
    sent: Vec<u8>,
    last_small_centroid: Option<(i32, i32)>,
    pending_clear_centroid: bool,
}

impl Default for FrameGate {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameGate {
    #[allow(dead_code)]
    pub fn new() -> Self {
        Self::with_options(true)
    }

    pub fn with_options(track_cursor: bool) -> Self {
        Self {
            initialized: false,
            track_cursor,
            curr: vec![0; GRID_LEN],
            sent: vec![0; GRID_LEN],
            last_small_centroid: None,
            pending_clear_centroid: false,
        }
    }

    /// Commit the most recently evaluated frame as successfully transmitted to the server.
    /// Must only be invoked AFTER the frame is actually sent over the transport.
    pub fn commit_sent(&mut self) {
        self.sent.copy_from_slice(&self.curr);
        self.initialized = true;
        if self.pending_clear_centroid {
            self.last_small_centroid = None;
            self.pending_clear_centroid = false;
        }
    }

    /// Sample `640x360` BGRX at `2x2` density and decide whether to encode/send.
    /// Does NOT advance the baseline; call [`Self::commit_sent`] after transmission.
    pub fn evaluate(&mut self, bgrx: &[u8], _now_ns: u64) -> GateReport {
        debug_assert_eq!(bgrx.len(), FRAME_W * FRAME_H * 4);
        for gy in Y_START..Y_END {
            let src_row = (gy * STEP) * FRAME_W * 4;
            let dst_row = gy * GRID_W;
            for gx in X_START..X_END {
                let o = src_row + (gx * STEP) * 4;
                // Fast integer Rec.601 luma: (29*B + 150*G + 77*R) >> 8.
                self.curr[dst_row + gx] = ((29u16 * bgrx[o] as u16
                    + 150u16 * bgrx[o + 1] as u16
                    + 77u16 * bgrx[o + 2] as u16)
                    >> 8) as u8;
            }
        }

        if !self.initialized {
            self.pending_clear_centroid = true;
            return GateReport {
                decision: GateDecision::Initial,
                changed_tiles: TILE_COUNT as u16,
                changed_cols: 40,
                changed_rows: 40,
                changed_samples: GRID_LEN as u16,
            };
        }

        let mut changed_samples = 0u32;
        let mut col_bits = 0u64;
        let mut row_bits = 0u64;
        let mut tile_bits = [0u64; 3];
        let mut sum_x = 0i64;
        let mut sum_y = 0i64;
        let mut min_x = GRID_W as i32;
        let mut max_x = 0i32;
        let mut min_y = GRID_H as i32;
        let mut max_y = 0i32;

        for gy in Y_START..Y_END {
            let base = gy * GRID_W;
            let c_row = &self.curr[base + X_START..base + X_END];
            let s_row = &self.sent[base + X_START..base + X_END];
            for (offset, (&a, &b)) in c_row.iter().zip(s_row.iter()).enumerate() {
                if a != b && a.abs_diff(b) > LUMA_DIFF_THRESHOLD {
                    let gx = X_START + offset;
                    let gxi = gx as i32;
                    let gyi = gy as i32;
                    changed_samples += 1;
                    sum_x += gxi as i64;
                    sum_y += gyi as i64;
                    min_x = min_x.min(gxi);
                    max_x = max_x.max(gxi);
                    min_y = min_y.min(gyi);
                    max_y = max_y.max(gyi);
                    col_bits |= 1u64 << (gx * 40 / GRID_W);
                    row_bits |= 1u64 << (gy * 40 / GRID_H);
                    let tc = gx * TILE_COLS / GRID_W;
                    let tr = gy * TILE_ROWS / GRID_H;
                    let tidx = tr * TILE_COLS + tc;
                    tile_bits[tidx / 64] |= 1u64 << (tidx % 64);
                }
            }
        }

        let changed_cols = col_bits.count_ones();
        let changed_rows = row_bits.count_ones();
        let changed_tiles = tile_bits.iter().map(|w| w.count_ones() as u16).sum();

        let distributed = changed_samples >= MIN_DISTRIBUTED_SAMPLES
            && changed_cols >= MIN_DISTRIBUTED_COLS
            && changed_rows >= MIN_DISTRIBUTED_ROWS;

        let mut cursor_moved = false;
        if self.track_cursor && changed_samples >= 1 && !distributed {
            let centroid = (
                (sum_x / changed_samples as i64) as i32,
                (sum_y / changed_samples as i64) as i32,
            );
            let span_x = max_x - min_x;
            let span_y = max_y - min_y;
            let jumped = span_x >= JUMP_SPAN_CELLS || span_y >= JUMP_SPAN_CELLS;
            let shifted = self.last_small_centroid.is_some_and(|(px, py)| {
                (centroid.0 - px).abs() >= 1 || (centroid.1 - py).abs() >= 1
            });
            self.last_small_centroid = Some(centroid);
            cursor_moved = jumped || shifted;
        }

        let decision = if changed_samples == 0 {
            self.last_small_centroid = None;
            self.pending_clear_centroid = false;
            GateDecision::SkipIdentical
        } else if distributed || cursor_moved {
            self.pending_clear_centroid = distributed;
            GateDecision::Changed
        } else {
            self.pending_clear_centroid = false;
            GateDecision::SkipAmbient
        };

        GateReport {
            decision,
            changed_tiles,
            changed_cols: changed_cols as u8,
            changed_rows: changed_rows as u8,
            changed_samples: changed_samples.min(u16::MAX as u32) as u16,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn paint_rect(buf: &mut [u8], x0: usize, y0: usize, w: usize, h: usize, val: u8) {
        for y in y0..(y0 + h).min(FRAME_H) {
            for x in x0..(x0 + w).min(FRAME_W) {
                let o = (y * FRAME_W + x) * 4;
                buf[o] = val;
                buf[o + 1] = val;
                buf[o + 2] = val;
            }
        }
    }

    #[test]
    fn ignores_top_bar_clock_and_passes_real_ui_change() {
        let mut gate = FrameGate::with_options(false);
        let mut buf = vec![24u8; FRAME_W * FRAME_H * 4];
        assert_eq!(gate.evaluate(&buf, 0).decision, GateDecision::Initial);
        gate.commit_sent();
        assert_eq!(gate.evaluate(&buf, 1).decision, GateDecision::SkipIdentical);

        // Top-bar clock/status update -> ZERO warm-up skip!
        paint_rect(&mut buf, 0, 0, FRAME_W, 18, 230);
        assert_eq!(gate.evaluate(&buf, 2).decision, GateDecision::SkipIdentical);

        // Small cursor when track_cursor=false -> SkipAmbient!
        paint_rect(&mut buf, 200, 150, 8, 8, 240);
        assert_eq!(gate.evaluate(&buf, 3).decision, GateDecision::SkipAmbient);

        // Window switch / dialog / scroll region -> immediately passes!
        paint_rect(&mut buf, 120, 80, 160, 100, 220);
        let r = gate.evaluate(&buf, 4);
        assert_eq!(r.decision, GateDecision::Changed);
        assert!(r.changed_cols >= MIN_DISTRIBUTED_COLS as u8);
        assert!(r.changed_rows >= MIN_DISTRIBUTED_ROWS as u8);
    }

    #[test]
    fn dropped_frame_does_not_advance_baseline() {
        let mut gate = FrameGate::with_options(false);
        let mut buf = vec![24u8; FRAME_W * FRAME_H * 4];
        assert_eq!(gate.evaluate(&buf, 0).decision, GateDecision::Initial);
        // Simulate transport_busy drop on initial frame -> still Initial on retry!
        assert_eq!(gate.evaluate(&buf, 1).decision, GateDecision::Initial);
        gate.commit_sent();
        assert_eq!(gate.evaluate(&buf, 2).decision, GateDecision::SkipIdentical);

        // Real UI change arrives, but transport drops it (no commit_sent).
        paint_rect(&mut buf, 120, 80, 160, 100, 220);
        assert_eq!(gate.evaluate(&buf, 3).decision, GateDecision::Changed);
        // Next identical frame MUST still report Changed so server catches up!
        assert_eq!(gate.evaluate(&buf, 4).decision, GateDecision::Changed);
        gate.commit_sent();
        // Only after confirmed send does identical frame skip cleanly.
        assert_eq!(gate.evaluate(&buf, 5).decision, GateDecision::SkipIdentical);
    }

    #[test]
    fn tracks_tiny_8px_cursor_slow_and_fast_but_ignores_stationary_blink() {
        let mut gate = FrameGate::with_options(true);
        let mut buf = vec![24u8; FRAME_W * FRAME_H * 4];
        assert_eq!(gate.evaluate(&buf, 0).decision, GateDecision::Initial);
        gate.commit_sent();

        // Stationary blink of a tiny 8x8 cursor at (200, 150).
        paint_rect(&mut buf, 200, 150, 8, 8, 240);
        assert_eq!(gate.evaluate(&buf, 1).decision, GateDecision::SkipAmbient);
        paint_rect(&mut buf, 200, 150, 8, 8, 24);
        assert_eq!(gate.evaluate(&buf, 2).decision, GateDecision::SkipIdentical);
        paint_rect(&mut buf, 200, 150, 8, 8, 240);
        assert_eq!(gate.evaluate(&buf, 3).decision, GateDecision::SkipAmbient);

        // Slow 4 px move of tiny 8x8 cursor -> guaranteed hit & immediate Changed!
        paint_rect(&mut buf, 200, 150, 8, 8, 24);
        paint_rect(&mut buf, 204, 150, 8, 8, 240);
        assert_eq!(gate.evaluate(&buf, 4).decision, GateDecision::Changed);
        gate.commit_sent();

        // Fast distant flick -> disjoint pair -> immediate Changed!
        paint_rect(&mut buf, 204, 150, 8, 8, 24);
        paint_rect(&mut buf, 520, 280, 8, 8, 240);
        assert_eq!(gate.evaluate(&buf, 5).decision, GateDecision::Changed);
    }

    #[test]
    fn skips_bottom_dock_activity() {
        let mut gate = FrameGate::with_options(true);
        let mut buf = vec![20u8; FRAME_W * FRAME_H * 4];
        gate.evaluate(&buf, 0);
        gate.commit_sent();
        paint_rect(&mut buf, 100, FRAME_H - 16, 300, 16, 200);
        assert_eq!(gate.evaluate(&buf, 1).decision, GateDecision::SkipIdentical);
    }
}
