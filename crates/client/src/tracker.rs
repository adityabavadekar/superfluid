//! Client-side Just-In-Time (JIT) target tracking & velocity lead compensation.
//!
//! When an action arrives tagged with historical `frame_id` (`t0`) while the
//! display is already at `t_now`, the tracker pulls a `48x48` luma template
//! centered at `(x, y)` in `t0` and tracks it forward across buffered frames
//! in [`FrameRing`] using mean-centered Normalized Cross-Correlation (NCC).
//! Velocity across the tracked path offsets the final coordinate to compensate
//! for actuator latency. If correlation collapses below [`MIN_CONFIDENCE`],
//! execution aborts cleanly instead of blindly misclicking.

use crate::{
    diff::{FRAME_H, FRAME_W},
    ring::FrameSnapshot,
};
use superfluid_protocol::dsl::COORD_MAX;

/// Template patch edge length (pixels in `640x360` tracking space).
pub const PATCH_SIZE: usize = 48;
const PATCH_HALF: isize = (PATCH_SIZE / 2) as isize;
/// Local search radius around the previous position per frame step.
const SEARCH_RADIUS: isize = 24;
/// Minimum NCC score required to trust a tracked coordinate.
pub const MIN_CONFIDENCE: f32 = 0.65;

/// Outcome of re-binding a predicted normalized `(x, y)` coordinate to `t_now`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TrackResult {
    Tracked {
        x: u16,
        y: u16,
        /// Euclidean displacement applied in `640x360` tracking pixels.
        correction_px: f32,
        /// Estimated target velocity (px/ms) in tracking space.
        velocity_px_per_ms: (f32, f32),
        /// Final NCC correlation score (`-1.0..=1.0`; `1.0` for passthrough/static).
        confidence: f32,
    },
    /// Element vanished or scene cut abruptly; caller should abort actuation.
    Aborted { confidence: f32 },
}

/// Pluggable coordinate re-binding strategy (allows ablation against passthrough).
/// Operates on cloned [`FrameSnapshot`] handles so callers release the ring mutex
/// before running NCC computation.
pub trait TargetTracker: Send + Sync {
    #[allow(dead_code)]
    fn name(&self) -> &'static str;
    fn rebind(
        &self,
        frames: &[FrameSnapshot],
        ring_has_frames: bool,
        frame_id: u64,
        norm_x: u16,
        norm_y: u16,
        actuator_latency_ms: f32,
    ) -> TrackResult;
}

/// Ablation baseline that leaves predicted coordinates untouched.
#[allow(dead_code)]
pub struct PassthroughTracker;

impl TargetTracker for PassthroughTracker {
    fn name(&self) -> &'static str {
        "passthrough"
    }

    fn rebind(
        &self,
        _frames: &[FrameSnapshot],
        _ring_has_frames: bool,
        _frame_id: u64,
        norm_x: u16,
        norm_y: u16,
        _actuator_latency_ms: f32,
    ) -> TrackResult {
        TrackResult::Tracked {
            x: norm_x,
            y: norm_y,
            correction_px: 0.0,
            velocity_px_per_ms: (0.0, 0.0),
            confidence: 1.0,
        }
    }
}

/// Fast mean-centered 48x48 NCC patch tracker with velocity lead compensation.
pub struct NccPatchTracker;

impl TargetTracker for NccPatchTracker {
    fn name(&self) -> &'static str {
        "ncc_patch_48"
    }

    fn rebind(
        &self,
        frames: &[FrameSnapshot],
        ring_has_frames: bool,
        frame_id: u64,
        norm_x: u16,
        norm_y: u16,
        actuator_latency_ms: f32,
    ) -> TrackResult {
        let init_cx = (norm_x as usize * (FRAME_W - 1) / COORD_MAX as usize) as isize;
        let init_cy = (norm_y as usize * (FRAME_H - 1) / COORD_MAX as usize) as isize;
        if frames.is_empty() {
            // If newer frames exist in the ring and the action referenced a historical
            // frame that has already been evicted, never click blindly on stale coords.
            if frame_id > 0 && ring_has_frames {
                return TrackResult::Aborted { confidence: 0.0 };
            }
            return TrackResult::Tracked {
                x: norm_x,
                y: norm_y,
                correction_px: 0.0,
                velocity_px_per_ms: (0.0, 0.0),
                confidence: 1.0,
            };
        }
        if frames.len() == 1 {
            // Action references the exact current live frame (zero frames elapsed).
            return TrackResult::Tracked {
                x: norm_x,
                y: norm_y,
                correction_px: 0.0,
                velocity_px_per_ms: (0.0, 0.0),
                confidence: 1.0,
            };
        }

        // Clamp patch center so the 48x48 template fits completely inside the frame,
        // while preserving the exact displacement relative to `clamped_init` so
        // stationary targets near screen edges are never shifted inward.
        let clamp_c = |v: isize, max: usize| v.clamp(PATCH_HALF, max as isize - PATCH_HALF - 1);
        let clamped_init_cx = clamp_c(init_cx, FRAME_W);
        let clamped_init_cy = clamp_c(init_cy, FRAME_H);
        let mut cx = clamped_init_cx;
        let mut cy = clamped_init_cy;
        let mut template = extract_zero_mean_patch(&frames[0].luma, cx, cy);
        let mut tmpl_norm = patch_norm(&template);
        if tmpl_norm < 1e-3 {
            // Completely flat patch (e.g., solid background): cannot correlate reliably.
            return TrackResult::Tracked {
                x: norm_x,
                y: norm_y,
                correction_px: 0.0,
                velocity_px_per_ms: (0.0, 0.0),
                confidence: 1.0,
            };
        }

        let mut last_conf = 1.0f32;
        let mut vel = (0.0f32, 0.0f32);
        let mut prev_t = frames[0].capture_ns;
        let mut prev_cx = cx;
        let mut prev_cy = cy;

        // Track forward step-by-step so moving targets stay inside SEARCH_RADIUS.
        // Skip redundant intermediate steps if there are very many buffered frames.
        let stride = (frames.len() / 8).max(1);
        let mut idx = stride;
        while idx < frames.len() {
            let step_idx = if idx + stride >= frames.len() {
                frames.len() - 1
            } else {
                idx
            };
            let img = &frames[step_idx].luma;
            let (best_x, best_y, best_ncc) =
                match_patch(img, &template, tmpl_norm, cx, cy, SEARCH_RADIUS);
            last_conf = best_ncc;
            if best_ncc < MIN_CONFIDENCE {
                // Distinguish a real scene cut / layout shift from a stationary UI
                // button whose 48x48 patch changed locally due to a hover highlight,
                // focus ring, blinking caret, or cursor arrow. If >96% of the screen
                // is unchanged, keep the original stationary coordinate instead of
                // falsely aborting the click.
                if global_changed_frac(&frames[0].luma, img) < 0.04 {
                    return TrackResult::Tracked {
                        x: norm_x,
                        y: norm_y,
                        correction_px: 0.0,
                        velocity_px_per_ms: (0.0, 0.0),
                        confidence: best_ncc.max(0.0),
                    };
                }
                return TrackResult::Aborted {
                    confidence: best_ncc,
                };
            }
            let dt_ms = (frames[step_idx].capture_ns.saturating_sub(prev_t)) as f32 / 1_000_000.0;
            if dt_ms > 0.5 {
                vel = (
                    (best_x - prev_cx) as f32 / dt_ms,
                    (best_y - prev_cy) as f32 / dt_ms,
                );
            }
            prev_t = frames[step_idx].capture_ns;
            prev_cx = best_x;
            prev_cy = best_y;
            cx = best_x;
            cy = best_y;
            template = extract_zero_mean_patch(img, cx, cy);
            tmpl_norm = patch_norm(&template);
            if tmpl_norm < 1e-3 || step_idx == frames.len() - 1 {
                break;
            }
            idx += stride;
        }

        // Apply tracked displacement + velocity lead relative to the original
        // un-clamped target coordinate so edge targets stay pixel-accurate.
        let delta_x = (cx - clamped_init_cx) as f32 + vel.0 * actuator_latency_ms;
        let delta_y = (cy - clamped_init_cy) as f32 + vel.1 * actuator_latency_ms;
        let lead_x = (init_cx as f32 + delta_x).clamp(0.0, (FRAME_W - 1) as f32);
        let lead_y = (init_cy as f32 + delta_y).clamp(0.0, (FRAME_H - 1) as f32);
        let dx = lead_x - init_cx as f32;
        let dy = lead_y - init_cy as f32;
        let out_x = if dx.abs() < 1e-3 {
            norm_x
        } else {
            ((lead_x / (FRAME_W - 1) as f32) * COORD_MAX as f32).round() as u16
        };
        let out_y = if dy.abs() < 1e-3 {
            norm_y
        } else {
            ((lead_y / (FRAME_H - 1) as f32) * COORD_MAX as f32).round() as u16
        };
        TrackResult::Tracked {
            x: out_x.min(COORD_MAX),
            y: out_y.min(COORD_MAX),
            correction_px: (dx * dx + dy * dy).sqrt(),
            velocity_px_per_ms: vel,
            confidence: last_conf,
        }
    }
}

/// Extract a zero-mean 48x48 patch sampled on a 2x2 grid (24x24 = 576 values)
/// for fast, cache-friendly NCC under the 5 ms budget.
fn extract_zero_mean_patch(img: &[u8], cx: isize, cy: isize) -> [f32; 24 * 24] {
    let mut patch = [0.0f32; 24 * 24];
    let x0 = (cx - PATCH_HALF) as usize;
    let y0 = (cy - PATCH_HALF) as usize;
    let mut sum = 0.0f32;
    let mut k = 0;
    for dy in (0..PATCH_SIZE).step_by(2) {
        let row = (y0 + dy) * FRAME_W + x0;
        for dx in (0..PATCH_SIZE).step_by(2) {
            let v = img[row + dx] as f32;
            patch[k] = v;
            sum += v;
            k += 1;
        }
    }
    let mean = sum / patch.len() as f32;
    for v in &mut patch {
        *v -= mean;
    }
    patch
}

fn patch_norm(patch: &[f32; 24 * 24]) -> f32 {
    patch.iter().map(|v| v * v).sum::<f32>().sqrt()
}

/// Fast coarse fraction of pixels across the full `640x360` luma frame that
/// changed by more than 16 luma levels (stride-8 grid: 3,600 samples, ~10 us).
fn global_changed_frac(a: &[u8], b: &[u8]) -> f32 {
    let mut changed = 0usize;
    let mut total = 0usize;
    for y in (0..FRAME_H).step_by(8) {
        let row = y * FRAME_W;
        for x in (0..FRAME_W).step_by(8) {
            total += 1;
            if a[row + x].abs_diff(b[row + x]) > 16 {
                changed += 1;
            }
        }
    }
    if total == 0 {
        0.0
    } else {
        changed as f32 / total as f32
    }
}

/// Coarse-to-fine NCC search around `(cx, cy)` within `±radius`.
fn match_patch(
    img: &[u8],
    tmpl: &[f32; 24 * 24],
    tmpl_norm: f32,
    cx: isize,
    cy: isize,
    radius: isize,
) -> (isize, isize, f32) {
    let min_x = (cx - radius).max(PATCH_HALF);
    let max_x = (cx + radius).min(FRAME_W as isize - PATCH_HALF - 1);
    let min_y = (cy - radius).max(PATCH_HALF);
    let max_y = (cy + radius).min(FRAME_H as isize - PATCH_HALF - 1);

    let eval = |px: isize, py: isize| -> f32 {
        let x0 = (px - PATCH_HALF) as usize;
        let y0 = (py - PATCH_HALF) as usize;
        let mut sum = 0.0f32;
        let mut sum_sq = 0.0f32;
        let mut dot = 0.0f32;
        let mut k = 0;
        for dy in (0..PATCH_SIZE).step_by(2) {
            let row = (y0 + dy) * FRAME_W + x0;
            for dx in (0..PATCH_SIZE).step_by(2) {
                let v = img[row + dx] as f32;
                sum += v;
                sum_sq += v * v;
                dot += v * tmpl[k];
                k += 1;
            }
        }
        let n = tmpl.len() as f32;
        let var = (sum_sq - (sum * sum) / n).max(0.0);
        let denom = var.sqrt() * tmpl_norm;
        if denom < 1e-3 { 0.0 } else { dot / denom }
    };

    // Stationary-first fast path: if the target still correlates strongly at its
    // exact previous coordinate, skip the full search so repetitive grids/tables
    // never false-match a neighboring identical cell and static screens stay <0.02 ms.
    let zero_ncc = eval(cx, cy);
    if zero_ncc >= 0.88 {
        return (cx, cy, zero_ncc);
    }

    // Coarse pass at stride 2.
    let (mut best_x, mut best_y, mut best_ncc) = (cx, cy, -1.0f32);
    let mut py = min_y;
    while py <= max_y {
        let mut px = min_x;
        while px <= max_x {
            let score = eval(px, py);
            if score > best_ncc {
                best_ncc = score;
                best_x = px;
                best_y = py;
            }
            px += 2;
        }
        py += 2;
    }

    // Refine pass at 1-px precision around coarse winner.
    let rx0 = (best_x - 2).max(min_x);
    let rx1 = (best_x + 2).min(max_x);
    let ry0 = (best_y - 2).max(min_y);
    let ry1 = (best_y + 2).min(max_y);
    for ry in ry0..=ry1 {
        for rx in rx0..=rx1 {
            let score = eval(rx, ry);
            if score > best_ncc {
                best_ncc = score;
                best_x = rx;
                best_y = ry;
            }
        }
    }
    (best_x, best_y, best_ncc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ring::{FrameRing, LUMA_LEN};

    fn draw_target(cx: usize, cy: usize) -> Vec<u8> {
        let mut img = vec![30u8; LUMA_LEN];
        for dy in 0..24 {
            for dx in 0..24 {
                let x = (cx.saturating_sub(12) + dx).min(FRAME_W - 1);
                let y = (cy.saturating_sub(12) + dy).min(FRAME_H - 1);
                // High-contrast asymmetric quadrant target for unique NCC peak.
                img[y * FRAME_W + x] = if (dx < 12) ^ (dy < 12) { 230 } else { 60 };
            }
        }
        img
    }

    #[test]
    fn tracks_moving_target_with_velocity_lead() {
        let mut ring = FrameRing::new(10);
        // Target moves right by +10 px every 50 ms (0.2 px/ms).
        for step in 0..3u64 {
            let img = draw_target(200 + (step as usize) * 10, 180);
            ring.push_luma(step, step * 50_000_000, &img);
        }
        let tracker = NccPatchTracker;
        let norm_x = (200 * COORD_MAX as usize / (FRAME_W - 1)) as u16;
        let norm_y = (180 * COORD_MAX as usize / (FRAME_H - 1)) as u16;
        let (frames, has) = ring.snapshot_from(0);
        let res = tracker.rebind(&frames, has, 0, norm_x, norm_y, 20.0);
        let TrackResult::Tracked {
            x,
            y,
            correction_px,
            velocity_px_per_ms,
            confidence,
        } = res
        else {
            panic!("expected Tracked, got {res:?}");
        };
        assert!(confidence > 0.9, "low confidence: {confidence}");
        assert!(
            (velocity_px_per_ms.0 - 0.2).abs() < 0.05,
            "unexpected vx: {:?}",
            velocity_px_per_ms
        );
        // 20 px moved + 4 px lead = 24 px -> ~224 px in 640-wide frame.
        let est_px = x as f32 * (FRAME_W - 1) as f32 / COORD_MAX as f32;
        assert!(
            (est_px - 224.0).abs() <= 4.0,
            "expected ~224 px, got {est_px}"
        );
        assert!(correction_px > 20.0);
        assert!((y as i32 - norm_y as i32).abs() <= 8);
    }

    #[test]
    fn aborts_on_scene_cut() {
        let mut ring = FrameRing::new(4);
        ring.push_luma(0, 0, &draw_target(200, 180));
        // Abrupt scene change: unrelated checkerboard noise.
        let cut: Vec<u8> = (0..LUMA_LEN)
            .map(|i| {
                if (i * 17 + i / FRAME_W * 31).is_multiple_of(3) {
                    250
                } else {
                    10
                }
            })
            .collect();
        ring.push_luma(1, 50_000_000, &cut);
        let norm_x = (200 * COORD_MAX as usize / (FRAME_W - 1)) as u16;
        let norm_y = (180 * COORD_MAX as usize / (FRAME_H - 1)) as u16;
        let (frames, has) = ring.snapshot_from(0);
        assert!(matches!(
            NccPatchTracker.rebind(&frames, has, 0, norm_x, norm_y, 0.0),
            TrackResult::Aborted { .. }
        ));
    }

    #[test]
    fn stationary_button_with_cursor_or_hover_does_not_abort() {
        let mut ring = FrameRing::new(4);
        let base = draw_target(200, 180);
        let mut hovered = base.clone();
        // Invert only the 24x24 target patch (simulating button hover highlight or cursor
        // arrow covering the button) while keeping >99% of the screen identical.
        for dy in 0..24 {
            for dx in 0..24 {
                let x = 200 - 12 + dx;
                let y = 180 - 12 + dy;
                hovered[y * FRAME_W + x] = 255 - hovered[y * FRAME_W + x];
            }
        }
        ring.push_luma(0, 0, &base);
        ring.push_luma(1, 50_000_000, &hovered);
        let norm_x = (200 * COORD_MAX as usize / (FRAME_W - 1)) as u16;
        let norm_y = (180 * COORD_MAX as usize / (FRAME_H - 1)) as u16;
        let (frames, has) = ring.snapshot_from(0);
        let res = NccPatchTracker.rebind(&frames, has, 0, norm_x, norm_y, 8.0);
        assert!(
            matches!(res, TrackResult::Tracked { x, y, .. } if x == norm_x && y == norm_y),
            "expected stationary hover/cursor click to proceed, got {res:?}"
        );
    }

    #[test]
    fn aborts_when_historical_frame_was_evicted() {
        let mut ring = FrameRing::new(3);
        for id in 10..15u64 {
            ring.push_luma(id, id * 33_000_000, &draw_target(200, 180));
        }
        // Frame 10 was evicted (ring holds 12, 13, 14). Must abort, not trust confidence=1.0!
        let (frames, has) = ring.snapshot_from(10);
        assert!(frames.is_empty());
        assert_eq!(
            NccPatchTracker.rebind(&frames, has, 10, 500, 500, 0.0),
            TrackResult::Aborted { confidence: 0.0 }
        );
    }

    #[test]
    fn stationary_edge_target_never_shifts_inward() {
        let mut ring = FrameRing::new(4);
        let img = draw_target(16, 16);
        ring.push_luma(1, 0, &img);
        ring.push_luma(2, 50_000_000, &img);
        // Target near top-left edge (x=14, y=20 in normalized 0..1000 -> ~9px, 7px in 640x360).
        let (frames, has) = ring.snapshot_from(1);
        let res = NccPatchTracker.rebind(&frames, has, 1, 14, 20, 8.0);
        let TrackResult::Tracked {
            x,
            y,
            correction_px,
            ..
        } = res
        else {
            panic!("expected Tracked, got {res:?}");
        };
        assert_eq!((x, y), (14, 20), "edge target shifted to ({x}, {y})");
        assert!(
            correction_px < 1e-3,
            "expected 0 shift, got {correction_px}"
        );
    }
}
