//! Fast, zero-ML deterministic cross-OS UI component detector and dirty-region
//! extractor running natively in Rust on decoded BGRX frames (`~8–15 ms`).
//!
//! Produces ultra-compact minified positional-tuple JSON (`[id, role, [x1,y1,x2,y2]]`)
//! for the Adaptive 3-Level Perception Ladder (`L0_JSON` -> `L1_PPATCH` -> `L2_IFRAME`)
//! and BFS-clustered dirty bounding boxes for P-Patch delta cropping.

use serde_json::{Value, json};
use std::collections::VecDeque;

const WORK_W: usize = 320;
const WORK_H: usize = 180;
/// UIED-inspired higher-resolution detection grid (`640x400`, exact 16:10).
/// Keeps thin 1px dark-mode pill borders (`Accept`, `Solve now`) intact and
/// preserves horizontal gaps between adjacent buttons (`Ignore` vs `Accept`)
/// and dense browser tabs (`Excalidraw`) while still running in `<15 ms` in Rust.
const DET_W: usize = 640;
const DET_H: usize = 400;

/// Adaptive perception modality chosen deterministically from local screen structure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Modality {
    /// Minified deterministic JSON only (`0` image tokens).
    L0Json,
    /// Localized changed region (`<=384x384`, `258` tokens on Gemini).
    L1PPatch,
    /// Full overview I-Frame (`~1,032` tokens on Gemini).
    L2IFrame,
}

impl Modality {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::L0Json => "L0_JSON",
            Self::L1PPatch => "L1_PPATCH",
            Self::L2IFrame => "L2_IFRAME",
        }
    }
}

/// One deterministically detected UI component in normalized `0..=1000` coordinates.
#[derive(Debug, Clone)]
pub struct UiElement {
    pub id: usize,
    pub role: &'static str,
    pub rect: [u16; 4], // [x1, y1, x2, y2] in 0..=1000
    pub score: f32,
}

/// Dirty bounding box between consecutive frames (tile-grid BFS clustering).
#[derive(Debug, Clone, Copy)]
pub struct DirtyRegion {
    pub rect: [u16; 4], // [x1, y1, x2, y2] in 0..=1000
    pub changed_frac: f32,
    pub is_scene_cut: bool,
}

/// Deterministically detected foreground modal/dialog or drawer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModalOverlay {
    /// Bounding box `[x1, y1, x2, y2]` in normalized `0..=1000` coordinates.
    pub rect: [u16; 4],
    /// True when the modal's bottom edge reaches or clips the viewport bottom (`y2 >= 930`),
    /// indicating its confirm/dismiss button may lie below the fold inside a scrollable body.
    pub clipped_bottom: bool,
    /// True only when flanked by an actual darkened/dimmed backdrop (Passes 1-2),
    /// distinguishing blocking overlays from normal framed cards on regular websites.
    pub dimmed_backdrop: bool,
}

/// Detect a foreground modal, off-center floating dialog, slide-over drawer, bottom
/// sheet, or Windows-style framed window directly from the `320x180` grayscale luma
/// frame (`<0.8 ms`, zero ML, zero site-specific logic).
///
/// Uses four complementary passes:
/// 1. Bright foreground dialog over a dimmed backdrop (centered or off-center).
/// 2. Dark-mode elevated dialog over a dark dimmed backdrop (centered or off-center).
/// 3. Right-side slide-over drawer anchored to viewport right edge (bright or dark page).
/// 4. Framed floating dialog / Windows wizard / bottom sheet over a bright cluttered
///    background (no dimmed backdrop required), localized via vertical + top edge runs.
pub fn detect_modal_overlay(luma: &[u8]) -> Option<ModalOverlay> {
    if luma.len() != WORK_W * WORK_H {
        return None;
    }
    let y_start = (WORK_H * 13) / 100;
    let y_end = (WORK_H * 98) / 100;
    let left_band_end = (WORK_W * 4) / 100;
    let right_band_start = (WORK_W * 96) / 100;
    let margin_y0 = (WORK_H * 22) / 100;
    let margin_y1 = (WORK_H * 78) / 100;

    let mut sum_l = 0u64;
    let mut sum_r = 0u64;
    let mut cnt_l = 0u64;
    let mut cnt_r = 0u64;
    for y in margin_y0..margin_y1 {
        let row = y * WORK_W;
        for x in 2..left_band_end.max(4) {
            sum_l += luma[row + x] as u64;
            cnt_l += 1;
        }
        for x in right_band_start.min(WORK_W - 4)..(WORK_W - 2) {
            sum_r += luma[row + x] as u64;
            cnt_r += 1;
        }
    }
    let mut dimmed_hit: Option<ModalOverlay> = None;
    if cnt_l > 0 && cnt_r > 0 {
        let mean_l = (sum_l / cnt_l) as i32;
        let mean_r = (sum_r / cnt_r) as i32;
        if mean_l <= 155 && mean_r <= 155 && (mean_l - mean_r).abs() <= 55 {
            let bg_luma = (mean_l + mean_r) / 2;

            // Pass 1: Bright foreground card over dimmed backdrop (centered or off-center).
            let bright_thresh = (bg_luma + 42).clamp(145, 235) as u8;
            if let Some(m) = scan_modal_pass(
                luma,
                y_start,
                y_end,
                left_band_end,
                right_band_start,
                bright_thresh,
                bright_thresh.saturating_sub(15),
                55,
            ) {
                dimmed_hit = Some(m);
            }

            // Pass 2: Dark-mode elevated dialog over a dark dimmed backdrop.
            if dimmed_hit.is_none() && bg_luma <= 48 {
                let dark_card_thresh = (bg_luma + 14).clamp(22, 90) as u8;
                let dark_margin_cap =
                    ((bg_luma + 10).clamp(0, 255) as u8).min(dark_card_thresh.saturating_sub(3));
                dimmed_hit = scan_modal_pass(
                    luma,
                    y_start,
                    y_end,
                    left_band_end,
                    right_band_start,
                    dark_card_thresh,
                    dark_margin_cap,
                    68,
                );
            }
        }
    }

    if let Some(m) = dimmed_hit {
        // If a dimmed-backdrop pass was partially occluded at top by a bright background
        // promo/ad on the margin, check whether the framed-dialog pass recovers the full card.
        if m.rect[1] > 320
            && let Some(mut f) = scan_framed_dialog_pass(luma, y_start, y_end)
            && f.rect[1] + 60 < m.rect[1]
            && (f.rect[0] as i32 - m.rect[0] as i32).abs() <= 80
        {
            f.dimmed_backdrop = true;
            return Some(f);
        }
        return Some(m);
    }

    // Pass 3 & 4: Framed floating window / Windows wizard / bottom sheet vs full-height
    // right-hand slide-over drawer. Prefer a bottom-clipped framed dialog first; if the
    // framed match is an unclipped background panel while a full-height viewport-docked
    // right drawer is clipped, pick the drawer.
    let framed = scan_framed_dialog_pass(luma, y_start, y_end);
    if framed.is_some_and(|f| f.clipped_bottom) {
        return framed;
    }
    let drawer = scan_side_drawer_pass(luma, y_start, y_end);
    if let Some(d) = drawer
        && d.clipped_bottom
        && d.rect[1] <= 175
    {
        return Some(d);
    }
    framed.or(drawer)
}

fn scan_side_drawer_pass(luma: &[u8], y_start: usize, y_end: usize) -> Option<ModalOverlay> {
    let span_h = y_end.saturating_sub(y_start);
    if span_h < 60 {
        return None;
    }
    let x_min = (WORK_W * 52) / 100;
    let x_max = (WORK_W * 82) / 100;
    let mut best: Option<(f32, usize, usize, usize)> = None;
    for x in x_min..x_max {
        let mut edge_rows = 0usize;
        let mut first_y = None;
        let mut last_y = 0usize;
        let mut contrast_sum = 0u32;
        for y in y_start..y_end {
            let row = y * WORK_W;
            let left_avg = (luma[row + x.saturating_sub(3)] as i32
                + luma[row + x.saturating_sub(2)] as i32
                + luma[row + x.saturating_sub(1)] as i32)
                / 3;
            let right_avg =
                (luma[row + x + 1] as i32 + luma[row + x + 2] as i32 + luma[row + x + 3] as i32)
                    / 3;
            let grad = (right_avg - left_avg).abs();
            let dip = (luma[row + x + 2] as i32 - luma[row + x] as i32).abs();
            if grad >= 14 || dip >= 18 {
                edge_rows += 1;
                if first_y.is_none() {
                    first_y = Some(y);
                }
                last_y = y;
                contrast_sum += grad.max(dip) as u32;
            }
        }
        if edge_rows * 100 >= span_h * 68 {
            let mut right_vals = Vec::with_capacity(span_h);
            let mut left_vals = Vec::with_capacity(span_h);
            for y in (y_start + 12)..(y_end - 8) {
                let row = y * WORK_W;
                right_vals.push(luma[row + ((x + WORK_W) / 2)]);
                left_vals.push(luma[row + x.saturating_sub(14)]);
            }
            if right_vals.len() > 20 {
                right_vals.sort_unstable();
                left_vals.sort_unstable();
                let r_med = right_vals[right_vals.len() / 2] as i32;
                let r_iqr = right_vals[(right_vals.len() * 3) / 4] as i32
                    - right_vals[right_vals.len() / 4] as i32;
                let l_med = left_vals[left_vals.len() / 2] as i32;
                let surface_sep = (r_med - l_med).abs();
                if r_iqr <= 45
                    && (surface_sep >= 15 || contrast_sum as f32 / edge_rows as f32 >= 26.0)
                {
                    let score = (edge_rows as f32 / span_h as f32) * 100.0
                        + (contrast_sum as f32 / edge_rows as f32)
                        + surface_sep as f32 * 0.5;
                    if best.is_none_or(|b| score > b.0) {
                        best = Some((score, x, first_y.unwrap_or(y_start), last_y));
                    }
                }
            }
        }
    }
    let (_, lx, y1, y2) = best?;
    let rect = [
        ((lx as f32 / WORK_W as f32) * 1000.0).round() as u16,
        ((y1 as f32 / WORK_H as f32) * 1000.0).round() as u16,
        998,
        ((y2 as f32 / WORK_H as f32) * 1000.0).round() as u16,
    ];
    Some(ModalOverlay {
        rect,
        clipped_bottom: rect[3] >= 920,
        dimmed_backdrop: false,
    })
}

fn scan_framed_dialog_pass(luma: &[u8], y_start: usize, y_end: usize) -> Option<ModalOverlay> {
    let span_h = y_end.saturating_sub(y_start);
    if span_h < 60 {
        return None;
    }
    let mut v_runs: Vec<(usize, usize, usize, usize)> = Vec::new();
    for x in 4..(WORK_W - 4) {
        let mut cur_s = 0usize;
        let mut cur_len = 0usize;
        let mut gap = 0usize;
        let mut best_col: Option<(usize, usize, usize)> = None;
        for y in y_start..y_end {
            let row = y * WORK_W;
            let g1 = (luma[row + x + 1] as i32 - luma[row + x - 1] as i32).abs();
            let g2 = (luma[row + x + 2] as i32 - luma[row + x - 2] as i32).abs();
            if g1 >= 14 || g2 >= 18 {
                if cur_len == 0 {
                    cur_s = y;
                }
                cur_len = y - cur_s + 1;
                gap = 0;
                if best_col.is_none_or(|b| cur_len > b.2) {
                    best_col = Some((cur_s, y, cur_len));
                }
            } else if cur_len > 0 {
                gap += 1;
                if gap > 4 {
                    cur_len = 0;
                    gap = 0;
                }
            }
        }
        if let Some((y1, y2, len)) = best_col
            && len >= (span_h * 30) / 100
        {
            if let Some(last) = v_runs.last_mut()
                && x.saturating_sub(last.0) <= 3
            {
                if len > last.3 {
                    *last = (x, y1, y2, len);
                }
            } else {
                v_runs.push((x, y1, y2, len));
            }
        }
    }
    if v_runs.len() < 2 {
        return None;
    }
    let min_w = (WORK_W * 24) / 100;
    let max_w = (WORK_W * 96) / 100;
    let mut best_box: Option<(f32, usize, usize, usize, usize)> = None;
    for i in 0..v_runs.len() {
        let (lx, ly1, ly2, _) = v_runs[i];
        for &(rx, ry1, ry2, _) in &v_runs[(i + 1)..] {
            let w = rx.saturating_sub(lx);
            if w < min_w || w > max_w {
                continue;
            }
            let oy1 = ly1.max(ry1);
            let oy2 = ly2.min(ry2);
            let oh = oy2.saturating_sub(oy1);
            if oh < (span_h * 28) / 100 || (ly1 as i32 - ry1 as i32).abs() > 14 {
                continue;
            }
            let mut best_top_frac = 0.0f32;
            let mut best_top_y = oy1;
            let ty_lo = oy1.saturating_sub(4).max(y_start);
            let ty_hi = (oy1 + 5).min(y_end - 2);
            for ty in ty_lo..=ty_hi {
                let mut h_edges = 0usize;
                for x in (lx + 2)..(rx - 1) {
                    let g = (luma[(ty + 1) * WORK_W + x] as i32
                        - luma[(ty.saturating_sub(1)) * WORK_W + x] as i32)
                        .abs();
                    if g >= 12 {
                        h_edges += 1;
                    }
                }
                let frac = h_edges as f32 / (w.saturating_sub(3)).max(1) as f32;
                if frac > best_top_frac {
                    best_top_frac = frac;
                    best_top_y = ty;
                }
            }
            if best_top_frac < 0.52 {
                continue;
            }
            let y2_norm = ((oy2 as f32 / WORK_H as f32) * 1000.0).round() as u16;
            let clip_bonus = if y2_norm >= 920 { 35.0 } else { 0.0 };
            let area_score = (w as f32 / WORK_W as f32) * 20.0 + (oh as f32 / span_h as f32) * 25.0;
            let score = best_top_frac * 50.0 + clip_bonus + area_score;
            if best_box.is_none_or(|b| score > b.0) {
                best_box = Some((score, lx, best_top_y, rx, oy2));
            }
        }
    }
    let (_, lx, y1, rx, y2) = best_box?;
    let rect = [
        ((lx as f32 / WORK_W as f32) * 1000.0).round() as u16,
        ((y1 as f32 / WORK_H as f32) * 1000.0).round() as u16,
        ((rx as f32 / WORK_W as f32) * 1000.0).round() as u16,
        ((y2 as f32 / WORK_H as f32) * 1000.0).round() as u16,
    ];
    Some(ModalOverlay {
        rect,
        clipped_bottom: rect[3] >= 920,
        dimmed_backdrop: false,
    })
}

#[allow(clippy::too_many_arguments)]
fn scan_modal_pass(
    luma: &[u8],
    y_start: usize,
    y_end: usize,
    left_band_end: usize,
    right_band_start: usize,
    card_thresh: u8,
    margin_max: u8,
    min_fill_pct: usize,
) -> Option<ModalOverlay> {
    let mut row_spans: Vec<Option<(usize, usize)>> = vec![None; WORK_H];
    let min_w = (WORK_W * 22) / 100;
    let max_w = (WORK_W * 82) / 100;
    for (y, slot) in row_spans.iter_mut().enumerate().take(y_end).skip(y_start) {
        let row = y * WORK_W;
        let mut l_dark = 0usize;
        let l_start = 2usize;
        let l_end = left_band_end.max(4);
        for x in l_start..l_end {
            if luma[row + x] <= margin_max {
                l_dark += 1;
            }
        }
        let mut r_dark = 0usize;
        let r_start = right_band_start.min(WORK_W - 4);
        let r_end = WORK_W - 2;
        for x in r_start..r_end {
            if luma[row + x] <= margin_max {
                r_dark += 1;
            }
        }
        let l_len = l_end.saturating_sub(l_start).max(1);
        let r_len = r_end.saturating_sub(r_start).max(1);
        if l_dark * 4 < l_len * 3 || r_dark * 4 < r_len * 3 {
            continue;
        }
        let mut lx = None;
        let mut rx = None;
        for x in l_end..r_start {
            if luma[row + x] >= card_thresh {
                if lx.is_none() {
                    lx = Some(x);
                }
                rx = Some(x);
            }
        }
        if let (Some(a), Some(b)) = (lx, rx) {
            let w = b.saturating_sub(a);
            if w >= min_w && w <= max_w {
                let cx = (a + b) / 2;
                if (cx as i32 - (WORK_W as i32 / 2)).abs() <= (WORK_W as i32 * 38) / 100 {
                    let mut bright_cnt = 0usize;
                    for x in a..=b {
                        if luma[row + x] >= card_thresh {
                            bright_cnt += 1;
                        }
                    }
                    if bright_cnt * 100 >= (w + 1) * min_fill_pct {
                        *slot = Some((a, b));
                    }
                }
            }
        }
    }

    let mut best_run: Option<(usize, usize, usize, usize, usize)> = None;
    let mut cur_start = None;
    let mut cur_end = 0usize;
    let mut cur_rows = 0usize;
    let mut cur_lx_sum = 0usize;
    let mut cur_rx_sum = 0usize;
    let mut gap = 0usize;
    let finish_run = |best: &mut Option<(usize, usize, usize, usize, usize)>,
                      rows: usize,
                      y1: usize,
                      y2: usize,
                      lx_s: usize,
                      rx_s: usize| {
        if rows >= (WORK_H * 14) / 100 && best.is_none_or(|b| rows > b.0) {
            *best = Some((rows, y1, y2, lx_s, rx_s));
        }
    };
    for (y, span) in row_spans.iter().enumerate().take(y_end).skip(y_start) {
        if let Some((a, b)) = *span {
            if cur_start.is_none() {
                cur_start = Some(y);
                cur_rows = 0;
                cur_lx_sum = 0;
                cur_rx_sum = 0;
            }
            cur_end = y;
            cur_rows += 1;
            cur_lx_sum += a;
            cur_rx_sum += b;
            gap = 0;
        } else if let Some(s) = cur_start {
            gap += 1;
            if gap > 8 {
                finish_run(&mut best_run, cur_rows, s, cur_end, cur_lx_sum, cur_rx_sum);
                cur_start = None;
                gap = 0;
            }
        }
    }
    if let Some(s) = cur_start {
        finish_run(&mut best_run, cur_rows, s, cur_end, cur_lx_sum, cur_rx_sum);
    }

    let (rows, y1, y2, lx_sum, rx_sum) = best_run?;
    let avg_lx = lx_sum / rows;
    let avg_rx = rx_sum / rows;
    let rect = [
        ((avg_lx as f32 / WORK_W as f32) * 1000.0).round() as u16,
        ((y1 as f32 / WORK_H as f32) * 1000.0).round() as u16,
        ((avg_rx as f32 / WORK_W as f32) * 1000.0).round() as u16,
        ((y2 as f32 / WORK_H as f32) * 1000.0).round() as u16,
    ];
    let clipped_bottom = rect[3] >= 930;
    Some(ModalOverlay {
        rect,
        clipped_bottom,
        dimmed_backdrop: true,
    })
}

/// Where a detected scrollbar thumb sits relative to a foreground dialog.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScrollbarLocation {
    InnerModal,
    OuterViewport,
}

impl ScrollbarLocation {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::InnerModal => "inner_modal",
            Self::OuterViewport => "outer_viewport",
        }
    }
}

/// Measured geometry of a detected vertical scrollbar thumb (ephemeral overlay or permanent).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScrollbarThumb {
    pub location: ScrollbarLocation,
    pub x_px: usize,
    pub track_top: usize,
    pub track_len: usize,
    pub thumb_top: usize,
    pub thumb_len: usize,
    /// Estimated total scrollable height divided by visible viewport height (`track_len / thumb_len`).
    pub height_ratio: f32,
    /// Remaining hidden content below the current thumb bottom in visible-height units.
    pub remaining_viewports: f32,
    /// True when caught via temporal pre/post probe diff (e.g. fading 3-4px overlay scrollbar).
    pub detected_via_diff: bool,
}

/// Deterministic zero-LLM classification of a clipped dialog after a 1-notch scroll probe.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ModalScrollKind {
    ScrollableInner,
    ScrollableOuter,
    FixedUnscrollable,
}

impl ModalScrollKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ScrollableInner => "scrollable_inner",
            Self::ScrollableOuter => "scrollable_outer",
            Self::FixedUnscrollable => "fixed_unscrollable",
        }
    }
}

/// Complete deterministic outcome of probing a clipped dialog with a 1-notch scroll.
#[derive(Debug, Clone, Copy)]
pub struct ModalProbeOutcome {
    pub kind: ModalScrollKind,
    pub scrollbar: Option<ScrollbarThumb>,
    pub inner_dy_px: i32,
    pub outer_dy_px: i32,
    pub inner_changed_frac: f32,
    pub outer_changed_frac: f32,
    pub recommended_notches: i8,
}

#[inline]
fn bgrx_luma(bgrx: &[u8], idx: usize) -> u8 {
    let b = bgrx[idx] as u32;
    let g = bgrx[idx + 1] as u32;
    let r = bgrx[idx + 2] as u32;
    ((r * 299 + g * 587 + b * 114) / 1000) as u8
}

/// Scan a vertical edge strip `[x_start..x_end]` for a thin (2-12 px) ephemeral overlay
/// scrollbar that appeared/moved between `before_bgrx` and `after_bgrx`, or a static
/// contrasting thumb bar as fallback.
#[allow(clippy::too_many_arguments)]
fn scan_scrollbar_strip(
    before_bgrx: &[u8],
    after_bgrx: &[u8],
    width: usize,
    height: usize,
    x_start: usize,
    x_end: usize,
    y_start: usize,
    y_end: usize,
    location: ScrollbarLocation,
) -> Option<ScrollbarThumb> {
    let track_len = y_end.saturating_sub(y_start);
    if track_len < 60 || x_end <= x_start + 1 || x_end > width || y_end > height {
        return None;
    }
    let min_thumb = ((track_len * 8) / 100).max(24);
    let max_thumb = (track_len * 84) / 100;

    // 1. Temporal signed-polarity diff pass: catches 2-4 px low-contrast fast-fading scrollbars.
    let mut best_diff: Option<(f32, usize, usize, usize)> = None;
    for x in x_start..x_end {
        let mut sdiffs = Vec::with_capacity(track_len);
        let mut quiet = 0usize;
        for y in y_start..y_end {
            let row = y * width;
            let b0 = bgrx_luma(before_bgrx, (row + x) * 4) as i32;
            let a0 = bgrx_luma(after_bgrx, (row + x) * 4) as i32;
            let sd = a0 - b0;
            if sd.abs() <= 4 {
                quiet += 1;
            }
            sdiffs.push(sd);
        }
        if quiet * 100 < track_len * 20 {
            continue;
        }
        for polarity in [-1i32, 1i32] {
            let mut cur_start = 0usize;
            let mut cur_len = 0usize;
            let mut gap = 0usize;
            let mut run_sum = 0u32;
            let mut col_best: Option<(usize, usize, u32)> = None;
            for (i, &sd) in sdiffs.iter().enumerate() {
                let mag = sd * polarity;
                if mag >= 6 {
                    if cur_len == 0 {
                        cur_start = i;
                        run_sum = 0;
                    }
                    cur_len = i - cur_start + 1;
                    run_sum += mag as u32;
                    gap = 0;
                    if col_best.is_none_or(|b| cur_len > b.1) {
                        col_best = Some((cur_start, cur_len, run_sum));
                    }
                } else if cur_len > 0 {
                    gap += 1;
                    if gap > 3 {
                        cur_len = 0;
                        gap = 0;
                    }
                }
            }
            if let Some((ts, tl, rsum)) = col_best
                && tl >= min_thumb
                && tl <= max_thumb
            {
                let mean_contrast = rsum as f32 / tl as f32;
                if mean_contrast < 7.0 {
                    continue;
                }
                let mut out_noisy = 0usize;
                let mut out_cnt = 0usize;
                for (i, &sd) in sdiffs.iter().enumerate() {
                    if i < ts.saturating_sub(4) || i > ts + tl + 4 {
                        out_cnt += 1;
                        if sd.abs() >= 6 {
                            out_noisy += 1;
                        }
                    }
                }
                if out_cnt > 10 && out_noisy * 100 <= out_cnt * 16 {
                    let cleanliness = 1.0 - (out_noisy as f32 / out_cnt as f32);
                    let edge_bias =
                        1.0 + 0.15 * ((x - x_start) as f32 / (x_end - x_start).max(1) as f32);
                    let score = mean_contrast * cleanliness * edge_bias * (tl as f32).sqrt();
                    if best_diff.is_none_or(|b| score > b.0) {
                        best_diff = Some((score, x, ts, tl));
                    }
                }
            }
        }
    }
    if let Some((_, x_px, ts, tl)) = best_diff {
        let thumb_bottom = (ts + tl).min(track_len);
        let height_ratio = (track_len as f32 / tl as f32).clamp(1.05, 20.0);
        let remaining_viewports =
            (track_len.saturating_sub(thumb_bottom) as f32 / tl as f32).max(0.0);
        return Some(ScrollbarThumb {
            location,
            x_px,
            track_top: y_start,
            track_len,
            thumb_top: y_start + ts,
            thumb_len: tl,
            height_ratio,
            remaining_viewports,
            detected_via_diff: true,
        });
    }

    // 2. Static per-column fallback on `after_bgrx` (catches permanently visible scrollbars).
    let mut best_static: Option<(f32, usize, usize, usize)> = None;
    for x in x_start..(x_end - 1) {
        let mut col = Vec::with_capacity(track_len);
        for y in y_start..y_end {
            let row = y * width;
            let l0 = bgrx_luma(after_bgrx, (row + x) * 4) as u16;
            let l1 = bgrx_luma(after_bgrx, (row + x + 1) * 4) as u16;
            col.push(((l0 + l1) / 2) as u8);
        }
        let mut sorted = col.clone();
        sorted.sort_unstable();
        let bg = sorted[sorted.len() / 2] as i32;
        let near_bg = col.iter().filter(|&&v| (v as i32 - bg).abs() <= 10).count();
        if near_bg * 100 < track_len * 52 {
            continue;
        }
        let mut cur_start = 0usize;
        let mut cur_len = 0usize;
        let mut run_sum = 0u32;
        let mut col_best: Option<(usize, usize, u32)> = None;
        for (i, &v) in col.iter().enumerate() {
            let d = (v as i32 - bg).unsigned_abs();
            if d >= 20 {
                if cur_len == 0 {
                    cur_start = i;
                    run_sum = 0;
                }
                cur_len += 1;
                run_sum += d;
                if col_best.is_none_or(|b| cur_len > b.1) {
                    col_best = Some((cur_start, cur_len, run_sum));
                }
            } else {
                cur_len = 0;
            }
        }
        if let Some((ts, tl, rsum)) = col_best
            && tl >= min_thumb.max(20)
            && tl <= max_thumb
        {
            if ts == 0 && tl * 4 < track_len {
                continue;
            }
            let mut out_noisy = 0usize;
            let mut out_cnt = 0usize;
            for (i, &v) in col.iter().enumerate() {
                if i < ts.saturating_sub(3) || i > ts + tl + 3 {
                    out_cnt += 1;
                    if (v as i32 - bg).unsigned_abs() > 12 {
                        out_noisy += 1;
                    }
                }
            }
            if out_cnt > 12 && out_noisy * 100 <= out_cnt * 10 {
                let score = rsum as f32 / tl as f32;
                if best_static.is_none_or(|b| score > b.0) {
                    best_static = Some((score, x, ts, tl));
                }
            }
        }
    }
    best_static.map(|(_, x_px, ts, tl)| {
        let thumb_bottom = (ts + tl).min(track_len);
        let height_ratio = (track_len as f32 / tl as f32).clamp(1.05, 20.0);
        let remaining_viewports =
            (track_len.saturating_sub(thumb_bottom) as f32 / tl as f32).max(0.0);
        ScrollbarThumb {
            location,
            x_px,
            track_top: y_start,
            track_len,
            thumb_top: y_start + ts,
            thumb_len: tl,
            height_ratio,
            remaining_viewports,
            detected_via_diff: false,
        }
    })
}

/// Compute the pixel bounding box `(dx1, dy1, dx2, dy2)` of the active scrolled region
/// between `before_bgrx` and `after_bgrx` (`y >= 13%`, `<0.25 ms`).
pub fn compute_scroll_diff_bbox(
    before_bgrx: &[u8],
    after_bgrx: &[u8],
    width: usize,
    height: usize,
) -> Option<(usize, usize, usize, usize)> {
    if before_bgrx.len() < width * height * 4 || after_bgrx.len() < width * height * 4 {
        return None;
    }
    let y0 = (height * 13) / 100;
    let y1 = (height * 99) / 100;
    let step_x = 4usize;
    let step_y = 2usize;
    let mut row_hits = vec![0u16; height];
    let mut col_hits = vec![0u16; width];
    let mut total_hits = 0usize;
    let mut y = y0;
    while y < y1 {
        let row = y * width;
        let mut x = 2usize;
        while x < width.saturating_sub(2) {
            let lb = bgrx_luma(before_bgrx, (row + x) * 4) as i32;
            let la = bgrx_luma(after_bgrx, (row + x) * 4) as i32;
            if (lb - la).abs() >= 10 {
                row_hits[y] = row_hits[y].saturating_add(1);
                col_hits[x] = col_hits[x].saturating_add(1);
                total_hits += 1;
            }
            x += step_x;
        }
        y += step_y;
    }
    if total_hits < 30 {
        return None;
    }
    let dy1 = (y0..y1).find(|&yy| row_hits[yy] >= 3)?;
    let dy2 = (y0..y1).rev().find(|&yy| row_hits[yy] >= 3)?;
    let dx1 = (2..width.saturating_sub(2)).find(|&xx| col_hits[xx] >= 3)?;
    let dx2 = (2..width.saturating_sub(2))
        .rev()
        .find(|&xx| col_hits[xx] >= 3)?;
    if dx2.saturating_sub(dx1) < 48 || dy2.saturating_sub(dy1) < 48 {
        return None;
    }
    Some((dx1, dy1, dx2, dy2))
}

fn find_modal_body_y_bounds(
    bgrx: &[u8],
    width: usize,
    my1: usize,
    my2: usize,
    gutter_x: usize,
) -> (usize, usize) {
    let mh = my2.saturating_sub(my1);
    if mh < 90 || gutter_x >= width {
        return (my1, my2);
    }
    let mid_y1 = my1 + mh / 5;
    let mid_y2 = my2 - mh / 5;
    let mut mid_luma = Vec::with_capacity(mid_y2.saturating_sub(mid_y1));
    for y in mid_y1..mid_y2 {
        mid_luma.push(bgrx_luma(bgrx, (y * width + gutter_x) * 4));
    }
    mid_luma.sort_unstable();
    let body_bg = mid_luma[mid_luma.len() / 2] as i32;

    let max_skip = (mh / 3).min(95);
    let mut body_y1 = my1;
    let mut match_run = 0usize;
    for y in my1..(my1 + max_skip).min(my2) {
        let l = bgrx_luma(bgrx, (y * width + gutter_x) * 4) as i32;
        if (l - body_bg).abs() <= 16 {
            match_run += 1;
            if match_run >= 4 {
                body_y1 = y + 1 - match_run;
                break;
            }
        } else {
            match_run = 0;
            body_y1 = y + 1;
        }
    }

    let mut body_y2 = my2;
    let mut bot_run = 0usize;
    let bot_limit = my2.saturating_sub(max_skip).max(body_y1 + 60);
    for y in (bot_limit..my2).rev() {
        let l = bgrx_luma(bgrx, (y * width + gutter_x) * 4) as i32;
        if (l - body_bg).abs() <= 16 {
            bot_run += 1;
            if bot_run >= 4 {
                body_y2 = y + bot_run;
                break;
            }
        } else {
            bot_run = 0;
            body_y2 = y;
        }
    }

    if body_y2.saturating_sub(body_y1) >= 60 {
        (body_y1, body_y2)
    } else {
        (my1, my2)
    }
}

/// Detect an ephemeral overlay scrollbar or permanent scrollbar using diff-driven
/// container edge localization (`<1 ms`, zero LLM).
pub fn detect_ephemeral_scrollbar(
    before_bgrx: &[u8],
    after_bgrx: &[u8],
    width: usize,
    height: usize,
    modal_rect: [u16; 4],
) -> Option<ScrollbarThumb> {
    if before_bgrx.len() < width * height * 4 || after_bgrx.len() < width * height * 4 {
        return None;
    }

    // Pass A: Detected foreground container right edge with dynamic header/footer skip.
    let mx2 = ((modal_rect[2] as usize) * width) / 1000;
    let my1 = ((modal_rect[1] as usize) * height) / 1000;
    let my2 = (((modal_rect[3] as usize) * height) / 1000).min(height.saturating_sub(2));
    let gutter_x = mx2.saturating_sub(8).min(width.saturating_sub(2));
    let (inner_y1, inner_y2) = find_modal_body_y_bounds(before_bgrx, width, my1, my2, gutter_x);
    let inner_x1 = mx2.saturating_sub(14);
    let inner_x2 = (mx2 + 4).min(width);

    if let Some(inner) = scan_scrollbar_strip(
        before_bgrx,
        after_bgrx,
        width,
        height,
        inner_x1,
        inner_x2,
        inner_y1,
        inner_y2,
        ScrollbarLocation::InnerModal,
    ) {
        return Some(inner);
    }

    // Pass B: Diff-driven exact scrollbox right edge (snaps onto recessed nested
    // Windows EULA boxes whose scrollbar sits inset inside the outer dialog frame).
    if let Some((dx1, dy1, dx2, dy2)) =
        compute_scroll_diff_bbox(before_bgrx, after_bgrx, width, height)
    {
        let diff_w = dx2.saturating_sub(dx1);
        let diff_h = dy2.saturating_sub(dy1);
        if diff_h >= 60 && diff_w < (width * 92) / 100 {
            let sx1 = dx2.saturating_sub(6);
            let sx2 = (dx2 + 18).min(width);
            if let Some(sb) = scan_scrollbar_strip(
                before_bgrx,
                after_bgrx,
                width,
                height,
                sx1,
                sx2,
                dy1.saturating_sub(4),
                (dy2 + 4).min(height.saturating_sub(2)),
                ScrollbarLocation::InnerModal,
            ) {
                return Some(sb);
            }
        }
    }

    // Pass C: Outer browser viewport right edge (`width-14 .. width-1`).
    let outer_y1 = (height * 14) / 100;
    let outer_y2 = (height * 98) / 100;
    let outer_x1 = width.saturating_sub(14);
    scan_scrollbar_strip(
        before_bgrx,
        after_bgrx,
        width,
        height,
        outer_x1,
        width.saturating_sub(1),
        outer_y1,
        outer_y2,
        ScrollbarLocation::OuterViewport,
    )
}

/// Estimate coherent vertical scroll shift (`dy > 0` means content scrolled down / moved up)
/// and pixel changed fraction inside `[x1..x2, y1..y2]` using fast 1D horizontal-mean profile
/// correlation (`<0.3 ms` in release Rust).
#[allow(clippy::too_many_arguments)]
pub fn estimate_region_scroll_dy(
    before_bgrx: &[u8],
    after_bgrx: &[u8],
    width: usize,
    height: usize,
    x1: usize,
    y1: usize,
    x2: usize,
    y2: usize,
) -> (i32, f32) {
    let x1 = x1.min(width);
    let x2 = x2.min(width);
    let y1 = y1.min(height);
    let y2 = y2.min(height);
    let h = y2.saturating_sub(y1);
    let w = x2.saturating_sub(x1);
    if h < 48 || w < 24 {
        return (0, 0.0);
    }
    let step_x = (w / 40).max(1);
    let mut prof_b = Vec::with_capacity(h);
    let mut prof_a = Vec::with_capacity(h);
    let mut changed_px = 0usize;
    let mut total_px = 0usize;
    for y in y1..y2 {
        let row = y * width;
        let mut sb = 0u32;
        let mut sa = 0u32;
        let mut cnt = 0u32;
        let mut x = x1;
        while x < x2 {
            let lb = bgrx_luma(before_bgrx, (row + x) * 4);
            let la = bgrx_luma(after_bgrx, (row + x) * 4);
            sb += lb as u32;
            sa += la as u32;
            if (lb as i32 - la as i32).abs() >= 12 {
                changed_px += 1;
            }
            total_px += 1;
            cnt += 1;
            x += step_x;
        }
        prof_b.push(sb as f32 / cnt.max(1) as f32);
        prof_a.push(sa as f32 / cnt.max(1) as f32);
    }
    let changed_frac = changed_px as f32 / total_px.max(1) as f32;
    if changed_frac < 0.008 {
        return (0, changed_frac);
    }
    let max_shift = (h / 3).min(180);
    let mut sad0 = 0.0f32;
    for i in 0..h {
        sad0 += (prof_b[i] - prof_a[i]).abs();
    }
    sad0 /= h as f32;

    let mut best_dy = 0i32;
    let mut best_sad = sad0;
    let min_dy = if changed_frac >= 0.06 { 12 } else { 4 };
    for dy in min_dy..=max_shift {
        let n = h - dy;
        let mut s = 0.0f32;
        for i in 0..n {
            s += (prof_b[i + dy] - prof_a[i]).abs();
        }
        s /= n as f32;
        if s < best_sad {
            best_sad = s;
            best_dy = dy as i32;
        }
    }
    let improvement_cap = if changed_frac >= 0.08 { 0.85 } else { 0.72 };
    if best_dy > 0 && best_sad < sad0 * improvement_cap {
        (best_dy, changed_frac)
    } else {
        (0, changed_frac)
    }
}

/// Classify a clipped foreground modal/drawer/dialog after a single 1-notch scroll probe
/// (`S 0 -1`) purely from pre/post BGRX frames (zero LLM calls, zero site hardcoding).
pub fn classify_modal_probe(
    before_bgrx: &[u8],
    after_bgrx: &[u8],
    width: usize,
    height: usize,
    modal: &ModalOverlay,
) -> ModalProbeOutcome {
    let mut scrollbar =
        detect_ephemeral_scrollbar(before_bgrx, after_bgrx, width, height, modal.rect);

    let mx1 = ((modal.rect[0] as usize) * width) / 1000;
    let my1 = ((modal.rect[1] as usize) * height) / 1000;
    let mx2 = ((modal.rect[2] as usize) * width) / 1000;
    let my2 = ((modal.rect[3] as usize) * height) / 1000;
    let mw = mx2.saturating_sub(mx1);
    let mh = my2.saturating_sub(my1);

    let (inner_dy, inner_cf) = estimate_region_scroll_dy(
        before_bgrx,
        after_bgrx,
        width,
        height,
        mx1 + mw / 12,
        my1 + (mh / 8).max(24),
        mx2.saturating_sub(mw / 12),
        my2.saturating_sub(8),
    );
    let (ox1, ox2) = if mx1 >= width.saturating_sub(mx2) {
        ((width * 2) / 100, mx1.saturating_sub(10))
    } else {
        ((mx2 + 10).min(width), (width * 98) / 100)
    };
    let (outer_dy, outer_cf) = estimate_region_scroll_dy(
        before_bgrx,
        after_bgrx,
        width,
        height,
        ox1,
        (height * 16) / 100,
        ox2,
        (height * 94) / 100,
    );

    if let Some(sb) = scrollbar
        && sb.location == ScrollbarLocation::OuterViewport
        && !sb.detected_via_diff
        && outer_dy == 0
        && outer_cf < 0.008
    {
        let (_, top_cf) = estimate_region_scroll_dy(
            before_bgrx,
            after_bgrx,
            width,
            height,
            mx1 + mw / 8,
            my1.saturating_sub(32),
            mx2.saturating_sub(mw / 8),
            (my1 + 24).min(my2),
        );
        if top_cf < 0.02 {
            scrollbar = None;
        }
    }

    let est_notches = |sb: Option<ScrollbarThumb>, dy: i32, vis_h: usize| -> i8 {
        if let Some(t) = sb {
            let rem_px = t.remaining_viewports * (t.track_len as f32);
            // Clamp per-notch estimate to realistic browser wheel range (38..68 px) so
            // periodic card aliasing never underestimates the calibrated jump.
            let step_px = dy.clamp(38, 68) as f32;
            ((rem_px / step_px).ceil() as i32 + 1).clamp(3, 28) as i8
        } else {
            let step_px = dy.clamp(40, 68) as f32;
            (((vis_h as f32 * 1.1) / step_px).ceil() as i32).clamp(4, 14) as i8
        }
    };

    // Priority 1: Outer page scrolled (e.g. overflow:visible tall modal).
    if outer_dy >= 8
        || (scrollbar.is_some_and(|s| s.location == ScrollbarLocation::OuterViewport)
            && (outer_cf >= 0.01 || inner_cf >= 0.02))
    {
        let notches = est_notches(scrollbar, outer_dy.max(inner_dy), (height * 80) / 100);
        return ModalProbeOutcome {
            kind: ModalScrollKind::ScrollableOuter,
            scrollbar,
            inner_dy_px: inner_dy,
            outer_dy_px: outer_dy,
            inner_changed_frac: inner_cf,
            outer_changed_frac: outer_cf,
            recommended_notches: notches,
        };
    }

    // Priority 2: Inner modal/drawer/EULA body scrolled (with or without visible scrollbar).
    if inner_dy >= 6
        || inner_cf >= 0.02
        || scrollbar.is_some_and(|s| s.location == ScrollbarLocation::InnerModal)
    {
        let notches = est_notches(scrollbar, inner_dy, mh.saturating_sub(48).max(200));
        return ModalProbeOutcome {
            kind: ModalScrollKind::ScrollableInner,
            scrollbar,
            inner_dy_px: inner_dy,
            outer_dy_px: outer_dy,
            inner_changed_frac: inner_cf,
            outer_changed_frac: outer_cf,
            recommended_notches: notches,
        };
    }

    // Priority 3: Neither inner nor outer pixels moved -> fixed unscrollable clipped dialog.
    ModalProbeOutcome {
        kind: ModalScrollKind::FixedUnscrollable,
        scrollbar,
        inner_dy_px: inner_dy,
        outer_dy_px: outer_dy,
        inner_changed_frac: inner_cf,
        outer_changed_frac: outer_cf,
        recommended_notches: 0,
    }
}

/// Estimate vertical scrollbar thumb position (`0..=100%`) along the right edge of a
/// BGRX viewport (`<0.15 ms`, zero ML, zero OS/DOM dependency).
///
/// Returns `Some(percent)` only when a crisp narrow scrollbar thumb (`height 6%..78%`
/// of content viewport) contrasts clearly against a relatively uniform track strip,
/// so OSes/browsers with hidden overlay scrollbars cleanly return `None`.
pub fn detect_scrollbar_thumb_pct(bgrx: &[u8], width: usize, height: usize) -> Option<u8> {
    if width < 64 || height < 120 || bgrx.len() < width * height * 4 {
        return None;
    }
    let y_start = (height * 14) / 100;
    let y_end = (height * 98) / 100;
    let track_h = y_end.saturating_sub(y_start);
    if track_h < 60 {
        return None;
    }
    let x_start = width.saturating_sub(14);
    let mut col_luma = Vec::with_capacity(track_h);
    for y in y_start..y_end {
        let mut sum = 0u32;
        let mut cnt = 0u32;
        for x in x_start..(width - 1) {
            let idx = (y * width + x) * 4;
            let b = bgrx[idx] as u32;
            let g = bgrx[idx + 1] as u32;
            let r = bgrx[idx + 2] as u32;
            sum += (r * 299 + g * 587 + b * 114) / 1000;
            cnt += 1;
        }
        col_luma.push((sum / cnt.max(1)) as u8);
    }
    let mut sorted = col_luma.clone();
    sorted.sort_unstable();
    let track_bg = sorted[sorted.len() / 2] as i32;
    // Track background must be mostly uniform (not a busy page photo reaching the edge).
    let near_bg = col_luma
        .iter()
        .filter(|&&v| (v as i32 - track_bg).abs() <= 14)
        .count();
    if near_bg * 100 < track_h * 45 {
        return None;
    }
    // Find the longest contiguous run of pixels contrasting clearly with the track.
    let mut best_len = 0usize;
    let mut best_start = 0usize;
    let mut cur_len = 0usize;
    let mut cur_start = 0usize;
    for (i, &v) in col_luma.iter().enumerate() {
        if (v as i32 - track_bg).abs() >= 24 {
            if cur_len == 0 {
                cur_start = i;
            }
            cur_len += 1;
            if cur_len > best_len {
                best_len = cur_len;
                best_start = cur_start;
            }
        } else {
            cur_len = 0;
        }
    }
    let min_thumb = (track_h * 6) / 100;
    let max_thumb = (track_h * 78) / 100;
    if best_len < min_thumb || best_len > max_thumb {
        return None;
    }
    let free = track_h.saturating_sub(best_len).max(1);
    let pct = ((best_start as f32 / free as f32) * 100.0).clamp(0.0, 100.0);
    Some(pct.round() as u8)
}

/// Format a concise, general prompt hint when a dimmed-backdrop modal overlay is visible.
pub fn format_modal_hint(modal: &ModalOverlay) -> String {
    if modal.clipped_bottom {
        format!(
            "ALERT — Foreground modal detected at {:?} (dimmed backdrop blocks outside clicks; bottom edge is CLIPPED at viewport bottom). Dismiss this modal FIRST; if its action button is off-screen, scroll inside the modal or zoom out to reveal it.",
            modal.rect
        )
    } else {
        format!(
            "ALERT — Foreground modal detected at {:?} (dimmed backdrop blocks clicks on the dimmed page behind it). Dismiss this modal FIRST using its real close icon (×) or neutral dismiss/accept button inside {:?} — ignore ad/promo bait buttons.",
            modal.rect, modal.rect
        )
    }
}

/// Magnetic micro-snapping for near-miss GUI clicks against deterministically detected
/// interactive UI elements (`btn`, `icon`, `input`, `omnibox`, `tab`, `win_ctrl`, `text`).
///
/// - Returns `None` if `(x, y)` already falls comfortably inside any interactive element,
///   so deliberate exact clicks are never disturbed.
/// - Otherwise, if an unambiguous small/medium interactive element sits within `<= 22`
///   normalized units (`~18–26 px`) of `(x, y)` and the snapped target stays within `<= 26`
///   units of `(x, y)`, returns `Some((snap_x, snap_y, role))` nudged cleanly onto the
///   element's interior center (or closest interior point for wide inputs/tabs).
pub fn snap_click_to_element(
    x: u16,
    y: u16,
    elements: &[UiElement],
) -> Option<(u16, u16, &'static str)> {
    const MAX_EDGE_DIST: f32 = 22.0;
    const MAX_TOTAL_SHIFT: f32 = 42.0;
    const MIN_AMBIGUITY_MARGIN: f32 = 4.0;

    let is_snappable = |el: &UiElement| -> bool {
        if !matches!(
            el.role,
            "btn" | "icon" | "input" | "omnibox" | "tab" | "win_ctrl" | "text"
        ) {
            return false;
        }
        let w = el.rect[2].saturating_sub(el.rect[0]);
        let h = el.rect[3].saturating_sub(el.rect[1]);
        w >= 8 && h >= 8 && w <= 320 && h <= 95
    };

    // Never perturb a click that is already comfortably inside a detected interactive target.
    for el in elements.iter().filter(|e| is_snappable(e)) {
        let pad_x = (el.rect[2].saturating_sub(el.rect[0]) / 6).min(3);
        let pad_y = (el.rect[3].saturating_sub(el.rect[1]) / 6).min(3);
        if x >= el.rect[0].saturating_add(pad_x)
            && x <= el.rect[2].saturating_sub(pad_x)
            && y >= el.rect[1].saturating_add(pad_y)
            && y <= el.rect[3].saturating_sub(pad_y)
        {
            return None;
        }
    }

    let xf = x as f32;
    let yf = y as f32;
    let mut best: Option<(f32, &UiElement)> = None;
    let mut second_dist = f32::INFINITY;

    for el in elements.iter().filter(|e| is_snappable(e)) {
        let dx = if xf < el.rect[0] as f32 {
            el.rect[0] as f32 - xf
        } else if xf > el.rect[2] as f32 {
            xf - el.rect[2] as f32
        } else {
            0.0
        };
        let dy = if yf < el.rect[1] as f32 {
            el.rect[1] as f32 - yf
        } else if yf > el.rect[3] as f32 {
            yf - el.rect[3] as f32
        } else {
            0.0
        };
        let dist = dx.hypot(dy);
        if dist > MAX_EDGE_DIST {
            continue;
        }
        if let Some((best_d, _)) = best {
            if dist < best_d {
                second_dist = best_d;
                best = Some((dist, el));
            } else if dist < second_dist {
                second_dist = dist;
            }
        } else {
            best = Some((dist, el));
        }
    }

    let (best_dist, target) = best?;
    if second_dist - best_dist < MIN_AMBIGUITY_MARGIN && second_dist.is_finite() {
        return None;
    }

    let w = target.rect[2].saturating_sub(target.rect[0]);
    let cx = ((target.rect[0] as u32 + target.rect[2] as u32) / 2) as u16;
    let cy = ((target.rect[1] as u32 + target.rect[3] as u32) / 2) as u16;
    // For compact buttons/toggles/icons/links, aim dead-center; for wide inputs, clamp x inside.
    let sx = if w <= 110 {
        cx
    } else {
        x.clamp(
            target.rect[0].saturating_add(6),
            target.rect[2].saturating_sub(6),
        )
    };
    let sy = cy;

    let shift = ((sx as f32 - xf).hypot(sy as f32 - yf)).abs();
    if !(2.0..=MAX_TOTAL_SHIFT).contains(&shift) {
        return None;
    }
    Some((sx, sy, target.role))
}

/// Deterministic snapshot extracted from a single decoded desktop frame.
#[derive(Debug, Clone)]
pub struct UiSnapshot {
    pub resolution: [usize; 2],
    pub luma_320x180: Vec<u8>,
    pub elements: Vec<UiElement>,
    pub coverage: f32,
    pub media_ratio: f32,
    pub modality: Modality,
    pub elapsed_ms: f32,
}

impl UiSnapshot {
    /// Serialize as compact minified JSON (`~150–400` text tokens) for LLM context.
    pub fn to_minified_json(&self, os: &str) -> String {
        let els: Vec<Value> = self
            .elements
            .iter()
            .take(55)
            .map(|e| json!([e.id, e.role, e.rect]))
            .collect();
        let val = json!({
            "os": os,
            "res": self.resolution,
            "cov": (self.coverage * 100.0).round() / 100.0,
            "media": (self.media_ratio * 100.0).round() / 100.0,
            "mode": self.modality.as_str(),
            "el": els
        });
        serde_json::to_string(&val).unwrap_or_default()
    }
}

/// Downscale a BGRX frame to `320x180` grayscale luma in `<0.5 ms`.
pub fn downscale_bgrx_to_luma(bgrx: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut out = vec![0u8; WORK_W * WORK_H];
    if width == 0 || height == 0 || bgrx.len() < width * height * 4 {
        return out;
    }
    for y in 0..WORK_H {
        let sy = (y * height) / WORK_H;
        let src_row = sy * width * 4;
        let dst_row = y * WORK_W;
        for x in 0..WORK_W {
            let sx = (x * width) / WORK_W;
            let p = src_row + sx * 4;
            let b = bgrx[p] as u32;
            let g = bgrx[p + 1] as u32;
            let r = bgrx[p + 2] as u32;
            out[dst_row + x] = ((77 * r + 150 * g + 29 * b) >> 8) as u8;
        }
    }
    out
}

/// Extract deterministic UI components and coverage score directly from a BGRX frame.
///
/// Pure-Rust UIED-inspired dual-pass detector (`640x400`, zero ML):
/// 1. Box-averaged RGB downscale -> max-channel color gradient (`max(|dR|,|dG|,|dB|)`)
///    so subtle dark-mode outlines (`Accept`, `Solve now`, `Bluetooth` toggle) survive.
/// 2. UIED `rm_line` horizontal/vertical container-border stripping so buttons inside
///    cards never weld onto card borders.
/// 3. **Pass A (zero-dilation closed-border detector):** isolates bordered pills,
///    omniboxes, search inputs, switches, and primary CTAs with zero neighbor merging.
/// 4. **Pass B (UIED `merge_text` horizontal word/icon/tab grouper):** merges adjacent
///    glyph/icon fragments on the same baseline (`Pages`, `Ignore`, `Excalidraw` tab,
///    `Pull requests`, `Subscriptions`, `Wi-Fi & Internet`) while rejecting wide prose
///    lines and high-texture photo/avatar regions.
pub fn analyze_bgrx(bgrx: &[u8], width: usize, height: usize) -> UiSnapshot {
    let t0 = std::time::Instant::now();
    let luma = downscale_bgrx_to_luma(bgrx, width, height);
    if width < 8 || height < 8 || bgrx.len() < width * height * 4 {
        return analyze_with_edges(luma, None, [width, height], t0);
    }

    // 1. Build crisp 640x400 RGB grid via 2x2 area average so thin 1px pill outlines survive.
    let mut rgb = vec![0u8; DET_W * DET_H * 3];
    let max_x = width - 1;
    let max_y = height - 1;
    for y in 0..DET_H {
        let sy0 = (y * height) / DET_H;
        let sy1 = (sy0 + 1).min(max_y);
        let r0 = sy0 * width * 4;
        let r1 = sy1 * width * 4;
        let dst_row = y * DET_W * 3;
        for x in 0..DET_W {
            let sx0 = (x * width) / DET_W;
            let sx1 = (sx0 + 1).min(max_x);
            let p00 = r0 + sx0 * 4;
            let p01 = r0 + sx1 * 4;
            let p10 = r1 + sx0 * 4;
            let p11 = r1 + sx1 * 4;
            let d = dst_row + x * 3;
            for c in 0..3 {
                rgb[d + c] = ((bgrx[p00 + c] as u16
                    + bgrx[p01 + c] as u16
                    + bgrx[p10 + c] as u16
                    + bgrx[p11 + c] as u16
                    + 2)
                    >> 2) as u8;
            }
        }
    }

    // 2. Color-aware 1-pixel forward gradient (UIED `gray_to_gradient` generalized to RGB):
    // 1px forward diff keeps thin dark-mode button/input borders razor-sharp (1px wide)
    // instead of thickening them into 3px halos that weld adjacent controls together.
    let mut edges = vec![0u8; DET_W * DET_H];
    for y in 0..(DET_H - 1) {
        let row = y * DET_W;
        for x in 0..(DET_W - 1) {
            let c0 = (row + x) * 3;
            let c_r = (row + x + 1) * 3;
            let c_d = (row + DET_W + x) * 3;
            let mut gmax = 0i32;
            for c in 0..3 {
                let gx = (rgb[c_r + c] as i32 - rgb[c0 + c] as i32).abs();
                let gy = (rgb[c_d + c] as i32 - rgb[c0 + c] as i32).abs();
                gmax = gmax.max(gx + gy);
            }
            if gmax >= 14 {
                edges[row + x] = 1;
            }
        }
    }

    // 3. UIED `rm_line`: remove long horizontal & vertical container dividers/borders.
    let mut cleaned = edges.clone();
    let h_min = DET_W / 5; // 128 px
    for y in 0..DET_H {
        let row = y * DET_W;
        let mut run = 0usize;
        for x in 0..=DET_W {
            if x < DET_W && cleaned[row + x] != 0 {
                run += 1;
            } else {
                if run >= h_min {
                    for k in (x - run)..x {
                        cleaned[row + k] = 0;
                    }
                }
                run = 0;
            }
        }
    }
    let v_min = DET_H / 6; // 66 px
    for x in 0..DET_W {
        let mut run = 0usize;
        for y in 0..=DET_H {
            if y < DET_H && cleaned[y * DET_W + x] != 0 {
                run += 1;
            } else {
                if run >= v_min {
                    for k in (y - run)..y {
                        cleaned[k * DET_W + x] = 0;
                    }
                }
                run = 0;
            }
        }
    }

    // 4. Connected-component flood-fill on un-dilated `cleaned` edge map.
    #[derive(Clone, Copy)]
    struct RawCc {
        x1: usize,
        y1: usize,
        x2: usize,
        y2: usize,
    }
    let mut visited = vec![0u8; DET_W * DET_H];
    let mut queue = VecDeque::with_capacity(512);
    let mut ccs: Vec<RawCc> = Vec::with_capacity(512);

    for sy in 1..(DET_H - 1) {
        for sx in 1..(DET_W - 1) {
            let start = sy * DET_W + sx;
            if cleaned[start] == 0 || visited[start] != 0 {
                continue;
            }
            visited[start] = 1;
            queue.push_back((sx, sy));
            let (mut x1, mut y1, mut x2, mut y2) = (sx, sy, sx + 1, sy + 1);
            let mut pixels = 0usize;
            while let Some((cx, cy)) = queue.pop_front() {
                pixels += 1;
                x1 = x1.min(cx);
                y1 = y1.min(cy);
                x2 = x2.max(cx + 1);
                y2 = y2.max(cy + 1);
                for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                    let nx = cx as isize + dx;
                    let ny = cy as isize + dy;
                    if nx < 0 || ny < 0 || nx >= DET_W as isize || ny >= DET_H as isize {
                        continue;
                    }
                    let idx = ny as usize * DET_W + nx as usize;
                    if cleaned[idx] != 0 && visited[idx] == 0 {
                        visited[idx] = 1;
                        queue.push_back((nx as usize, ny as usize));
                    }
                }
            }
            if pixels >= 3 {
                ccs.push(RawCc { x1, y1, x2, y2 });
            }
        }
    }

    let box_std_luma = |x1: usize, y1: usize, x2: usize, y2: usize| -> f32 {
        let (mut sum, mut sum_sq, mut n) = (0f64, 0f64, 0f64);
        let step_y = ((y2 - y1) / 10).max(1);
        let step_x = ((x2 - x1) / 10).max(1);
        let mut py = y1;
        while py < y2 {
            let mut px = x1;
            while px < x2 {
                let p = (py * DET_W + px) * 3;
                let v = (29 * rgb[p] as u32 + 150 * rgb[p + 1] as u32 + 77 * rgb[p + 2] as u32)
                    as f64
                    / 256.0;
                sum += v;
                sum_sq += v * v;
                n += 1.0;
                px += step_x;
            }
            py += step_y;
        }
        if n > 1.0 {
            ((sum_sq / n) - (sum / n).powi(2)).max(0.0).sqrt() as f32
        } else {
            0.0
        }
    };

    let interior_edge_density = |x1: usize, y1: usize, x2: usize, y2: usize| -> f32 {
        let ix1 = (x1 + 3).min(x2);
        let iy1 = (y1 + 3).min(y2);
        let ix2 = x2.saturating_sub(3).max(ix1);
        let iy2 = y2.saturating_sub(3).max(iy1);
        let area = (ix2 - ix1) * (iy2 - iy1);
        if area == 0 {
            return 0.0;
        }
        let mut cnt = 0usize;
        for py in iy1..iy2 {
            let r = py * DET_W;
            for px in ix1..ix2 {
                if edges[r + px] != 0 {
                    cnt += 1;
                }
            }
        }
        cnt as f32 / area as f32
    };

    let border_coverage = |x1: usize, y1: usize, x2: usize, y2: usize| -> (f32, f32, f32, f32) {
        let cw = (x2 - x1).max(1);
        let ch = (y2 - y1).max(1);
        let mut top = 0usize;
        let mut bot = 0usize;
        for x in x1..x2 {
            if (y1..(y1 + 2).min(y2)).any(|y| edges[y * DET_W + x] != 0) {
                top += 1;
            }
            if (y2.saturating_sub(2).max(y1)..y2).any(|y| edges[y * DET_W + x] != 0) {
                bot += 1;
            }
        }
        let mut left = 0usize;
        let mut right = 0usize;
        for y in y1..y2 {
            if (x1..(x1 + 2).min(x2)).any(|x| edges[y * DET_W + x] != 0) {
                left += 1;
            }
            if (x2.saturating_sub(2).max(x1)..x2).any(|x| edges[y * DET_W + x] != 0) {
                right += 1;
            }
        }
        (
            top as f32 / cw as f32,
            bot as f32 / cw as f32,
            left as f32 / ch as f32,
            right as f32 / ch as f32,
        )
    };

    let to_norm_rect = |x1: usize, y1: usize, x2: usize, y2: usize| -> [u16; 4] {
        [
            ((x1 as f32 / DET_W as f32) * 1000.0)
                .round()
                .clamp(0.0, 1000.0) as u16,
            ((y1 as f32 / DET_H as f32) * 1000.0)
                .round()
                .clamp(0.0, 1000.0) as u16,
            ((x2 as f32 / DET_W as f32) * 1000.0)
                .round()
                .clamp(0.0, 1000.0) as u16,
            ((y2 as f32 / DET_H as f32) * 1000.0)
                .round()
                .clamp(0.0, 1000.0) as u16,
        ]
    };

    let mut raw: Vec<UiElement> = Vec::with_capacity(180);
    let mut media_rects: Vec<[usize; 4]> = Vec::new();
    let mut pill_rects: Vec<[usize; 4]> = Vec::new();
    let frame_area = (DET_W * DET_H) as f32;

    // 5a. Tile-grid photo/thumbnail detector (`20x16` tiles) so busy video thumbnails
    // & cover banners are masked even if `rm_line` cuts their outer rectangle.
    const MTW: usize = 32;
    const MTH: usize = 25;
    const MCOLS: usize = DET_W / MTW; // 20
    const MROWS: usize = DET_H / MTH; // 16
    let mut rich_tile = [0u8; MCOLS * MROWS];
    for ty in 2..MROWS {
        for tx in 0..MCOLS {
            let x1 = tx * MTW;
            let y1 = ty * MTH;
            let x2 = x1 + MTW;
            let y2 = y1 + MTH;
            let std = box_std_luma(x1, y1, x2, y2);
            // Also check color saturation spread (thumbnails/photos have strong chromaticity).
            let mut chroma_sum = 0u32;
            let mut samples = 0u32;
            for py in (y1..y2).step_by(4) {
                for px in (x1..x2).step_by(4) {
                    let p = (py * DET_W + px) * 3;
                    let b = rgb[p] as i32;
                    let g = rgb[p + 1] as i32;
                    let r = rgb[p + 2] as i32;
                    let mx = b.max(g).max(r);
                    let mn = b.min(g).min(r);
                    chroma_sum += (mx - mn) as u32;
                    samples += 1;
                }
            }
            let avg_chroma = chroma_sum as f32 / samples.max(1) as f32;
            if std > 38.0 && avg_chroma > 22.0 {
                rich_tile[ty * MCOLS + tx] = 1;
            }
        }
    }
    let mut tq = VecDeque::with_capacity(32);
    for seed in 0..(MCOLS * MROWS) {
        if rich_tile[seed] == 0 {
            continue;
        }
        rich_tile[seed] = 0;
        tq.push_back(seed);
        let (mut lx, mut ly, mut rx, mut ry) = (MCOLS, MROWS, 0usize, 0usize);
        let mut cnt = 0usize;
        while let Some(idx) = tq.pop_front() {
            cnt += 1;
            let tx = idx % MCOLS;
            let ty = idx / MCOLS;
            lx = lx.min(tx);
            ly = ly.min(ty);
            rx = rx.max(tx + 1);
            ry = ry.max(ty + 1);
            for (nx, ny) in [
                (tx.wrapping_sub(1), ty),
                (tx + 1, ty),
                (tx, ty.wrapping_sub(1)),
                (tx, ty + 1),
            ] {
                if nx < MCOLS && ny < MROWS && rich_tile[ny * MCOLS + nx] != 0 {
                    rich_tile[ny * MCOLS + nx] = 0;
                    tq.push_back(ny * MCOLS + nx);
                }
            }
        }
        if cnt >= 6 && (rx - lx) >= 3 && (ry - ly) >= 2 {
            let r = [lx * MTW, ly * MTH, rx * MTW, ry * MTH];
            media_rects.push(r);
            raw.push(UiElement {
                id: 0,
                role: "media",
                rect: to_norm_rect(r[0], r[1], r[2], r[3]),
                score: 0.78,
            });
        }
    }

    // 5b. Pass A: Closed-border pills, search bars, inputs, toggles, primary CTAs (zero dilation).
    for cc in &ccs {
        let cw = cc.x2 - cc.x1;
        let ch = cc.y2 - cc.y1;
        let area_frac = (cw * ch) as f32 / frame_area;
        if area_frac > 0.72 {
            continue;
        }
        let nw = cw as f32 / DET_W as f32;
        let nh = ch as f32 / DET_H as f32;
        let ny1 = cc.y1 as f32 / DET_H as f32;

        if (0.09..=0.72).contains(&nw) && (0.09..=0.72).contains(&nh) && ny1 >= 0.08 {
            let std = box_std_luma(cc.x1, cc.y1, cc.x2, cc.y2);
            let ied = interior_edge_density(cc.x1, cc.y1, cc.x2, cc.y2);
            if std > 34.0 && ied > 0.14 {
                media_rects.push([cc.x1, cc.y1, cc.x2, cc.y2]);
                raw.push(UiElement {
                    id: 0,
                    role: "media",
                    rect: to_norm_rect(cc.x1, cc.y1, cc.x2, cc.y2),
                    score: 0.78,
                });
                continue;
            }
        }

        if (10..=360).contains(&cw) && (7..=34).contains(&ch) && ny1 >= 0.02 {
            let aspect = cw as f32 / ch as f32;
            let (top, bot, left, right) = border_coverage(cc.x1, cc.y1, cc.x2, cc.y2);
            let is_closed_box =
                top >= 0.42 && bot >= 0.42 && (left >= 0.28 || right >= 0.28) && aspect >= 1.1;
            if is_closed_box {
                let ied = interior_edge_density(cc.x1, cc.y1, cc.x2, cc.y2);
                // Real bordered pills/inputs have clean padding inside their frame (`ied < 0.34`),
                // whereas dense text lines & busy thumbnail crops have high interior edge density.
                if (cw >= 56 && ied > 0.34) || (ch >= 22 && cw >= 48 && ied > 0.38) {
                    continue;
                }
                let cx = (cc.x1 + cc.x2) / 2;
                let cy = (cc.y1 + cc.y2) / 2;
                if media_rects
                    .iter()
                    .any(|m| cx >= m[0] && cx <= m[2] && cy >= m[1] && cy <= m[3])
                {
                    continue;
                }
                let (role, score) = if ny1 < 0.16 && aspect >= 4.0 && nw >= 0.14 {
                    ("omnibox", 0.98)
                } else if aspect >= 3.4 && nw >= 0.09 && ch <= 24 {
                    ("input", 0.96)
                } else if ny1 < 0.068 && nw <= 0.22 {
                    ("tab", 0.94)
                } else {
                    ("btn", 0.96)
                };
                pill_rects.push([cc.x1, cc.y1, cc.x2, cc.y2]);
                raw.push(UiElement {
                    id: 0,
                    role,
                    rect: to_norm_rect(cc.x1, cc.y1, cc.x2, cc.y2),
                    score,
                });
            }
        }
    }

    // 6. Pass B: UIED `merge_text` horizontal word / icon+label / browser-tab grouper.
    let inside_any = |rects: &[[usize; 4]], cx: usize, cy: usize, pad: usize| -> bool {
        rects
            .iter()
            .any(|r| cx + pad >= r[0] && cx <= r[2] + pad && cy + pad >= r[1] && cy <= r[3] + pad)
    };

    let mut frags: Vec<[usize; 4]> = ccs
        .iter()
        .filter_map(|cc| {
            let cw = cc.x2 - cc.x1;
            let ch = cc.y2 - cc.y1;
            let cy = (cc.y1 + cc.y2) / 2;
            let cx = (cc.x1 + cc.x2) / 2;
            let ny1 = cc.y1 as f32 / DET_H as f32;
            if ny1 < 0.022 || cw < 2 || ch < 4 || cw > 110 || ch > 22 {
                return None;
            }
            if inside_any(&pill_rects, cx, cy, 1) || inside_any(&media_rects, cx, cy, 0) {
                return None;
            }
            Some([cc.x1, cc.y1, cc.x2, cc.y2])
        })
        .collect();

    frags.sort_by_key(|f| (f[1] / 6, f[0]));
    let mut merged: Vec<[usize; 4]> = Vec::with_capacity(frags.len());
    for f in frags {
        let fh = f[3] - f[1];
        let fcy = (f[1] + f[3]) / 2;
        let in_tab_bar = f[1] < (DET_H * 68) / 1000;
        let max_gap = if in_tab_bar { 3usize } else { 5usize };
        let mut did_merge = false;
        for m in merged.iter_mut().rev().take(24) {
            let mh = m[3] - m[1];
            let mcy = (m[1] + m[3]) / 2;
            let v_ov = m[3].min(f[3]).saturating_sub(m[1].max(f[1]));
            let same_row =
                v_ov * 3 >= fh.min(mh) || (fcy as isize - mcy as isize).unsigned_abs() <= 4;
            if !same_row {
                continue;
            }
            let gap = if f[0] >= m[2] {
                f[0] - m[2]
            } else {
                m[0].saturating_sub(f[2])
            };
            let new_x1 = m[0].min(f[0]);
            let new_y1 = m[1].min(f[1]);
            let new_x2 = m[2].max(f[2]);
            let new_y2 = m[3].max(f[3]);
            let max_w = if in_tab_bar { 44usize } else { 145usize };
            if gap <= max_gap && (new_y2 - new_y1) <= 24 && (new_x2 - new_x1) <= max_w {
                *m = [new_x1, new_y1, new_x2, new_y2];
                did_merge = true;
                break;
            }
        }
        if !did_merge {
            merged.push(f);
        }
    }

    for g in merged {
        let cw = g[2] - g[0];
        let ch = g[3] - g[1];
        if cw < 10 || ch < 6 || cw * ch < 72 {
            continue;
        }
        let cx = (g[0] + g[2]) / 2;
        let cy = (g[1] + g[3]) / 2;
        if inside_any(&pill_rects, cx, cy, 1) || inside_any(&media_rects, cx, cy, 0) {
            continue;
        }
        let nx1 = g[0] as f32 / DET_W as f32;
        let ny1 = g[1] as f32 / DET_H as f32;
        let nw = cw as f32 / DET_W as f32;
        let nh = ch as f32 / DET_H as f32;
        let aspect = cw as f32 / ch as f32;

        // Skip wide unbordered prose sentences in the main content area.
        if ny1 >= 0.16 && nw > 0.20 {
            continue;
        }
        if ny1 >= 0.08 && nw < 0.020 && nh < 0.020 {
            continue;
        }

        let (role, score) = if (0.022..0.068).contains(&ny1) && (0.022..=0.18).contains(&nw) {
            ("tab", 0.90)
        } else if (0.068..0.15).contains(&ny1) && aspect >= 1.2 && nw <= 0.20 {
            ("btn", 0.89)
        } else if ny1 >= 0.15 && !(0.30..=0.64).contains(&nx1) && nw <= 0.19 && nh <= 0.055 {
            // Left navigation/file-list items (`Pages`, `Subscriptions`, `Wi-Fi & Internet`, `src`)
            // and right action columns (`Ignore`, `Show all`, `Filters`, `Star 0`).
            ("btn", 0.88)
        } else if (0.7..=1.5).contains(&aspect) && (0.016..=0.055).contains(&nw) {
            ("icon", 0.78)
        } else if aspect >= 1.4 && nh <= 0.055 && nw <= 0.18 {
            ("text", 0.76)
        } else {
            continue;
        };

        raw.push(UiElement {
            id: 0,
            role,
            rect: to_norm_rect(g[0], g[1], g[2], g[3]),
            score,
        });
    }

    finalize_snapshot(raw, luma, resolution_or_default(width, height), t0)
}

fn resolution_or_default(width: usize, height: usize) -> [usize; 2] {
    [width, height]
}

fn finalize_snapshot(
    mut raw: Vec<UiElement>,
    luma: Vec<u8>,
    resolution: [usize; 2],
    started: std::time::Instant,
) -> UiSnapshot {
    // Priority NMS and deterministic top-to-bottom, left-to-right ordering.
    raw.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut kept: Vec<UiElement> = Vec::with_capacity(128);
    for c in raw {
        if kept.iter().any(|k| rect_iou(c.rect, k.rect) > 0.45) {
            continue;
        }
        kept.push(c);
        if kept.len() >= 128 {
            break;
        }
    }
    kept.sort_by_key(|e| (e.rect[1] / 25, e.rect[0]));
    for (idx, el) in kept.iter_mut().enumerate() {
        el.id = idx + 1;
    }

    let interactive_count = kept
        .iter()
        .filter(|e| {
            matches!(
                e.role,
                "win_ctrl" | "omnibox" | "tab" | "input" | "btn" | "icon" | "text"
            )
        })
        .count();
    let media_area: f32 = kept
        .iter()
        .filter(|e| e.role == "media")
        .map(|e| {
            let w = e.rect[2].saturating_sub(e.rect[0]) as f32 / 1000.0;
            let h = e.rect[3].saturating_sub(e.rect[1]) as f32 / 1000.0;
            w * h
        })
        .sum::<f32>()
        .min(1.0);
    let has_chrome = kept.iter().any(|e| {
        matches!(
            e.role,
            "win_ctrl" | "panel" | "taskbar" | "dock" | "omnibox" | "tab"
        )
    });
    let ctrl_score = (interactive_count as f32 / 24.0).min(1.0);
    let coverage = (ctrl_score * 0.85 + if has_chrome { 0.15 } else { 0.0 } - media_area * 0.65)
        .clamp(0.0, 1.0);

    let modality = if media_area > 0.35 || coverage < 0.45 {
        Modality::L2IFrame
    } else if media_area > 0.15 || coverage < 0.70 {
        Modality::L1PPatch
    } else {
        Modality::L0Json
    };

    UiSnapshot {
        resolution,
        luma_320x180: luma,
        elements: kept,
        coverage,
        media_ratio: media_area,
        modality,
        elapsed_ms: started.elapsed().as_secs_f32() * 1000.0,
    }
}

/// Extract deterministic UI components from a `320x180` luma buffer.
#[allow(dead_code)]
pub fn analyze_luma(
    luma: Vec<u8>,
    resolution: [usize; 2],
    started: std::time::Instant,
) -> UiSnapshot {
    analyze_with_edges(luma, None, resolution, started)
}

fn analyze_with_edges(
    luma: Vec<u8>,
    precomputed_edges: Option<Vec<u8>>,
    resolution: [usize; 2],
    started: std::time::Instant,
) -> UiSnapshot {
    // 1. Fast color-aware or luma Sobel-like gradient map.
    let edges = precomputed_edges.unwrap_or_else(|| {
        let mut e = vec![0u8; WORK_W * WORK_H];
        for y in 1..(WORK_H - 1) {
            let row = y * WORK_W;
            for x in 1..(WORK_W - 1) {
                let gx = (luma[row + x + 1] as i32 - luma[row + x - 1] as i32).abs();
                let gy = (luma[row + WORK_W + x] as i32 - luma[row - WORK_W + x] as i32).abs();
                if gx + gy >= 24 {
                    e[row + x] = 1;
                }
            }
        }
        e
    });

    // 2. Remove long horizontal/vertical container borders & dividers (UIED-inspired)
    // so buttons sitting 2-4px inside a card border never weld onto the outer card.
    let mut cleaned = edges.clone();
    let h_min = WORK_W / 5;
    for y in 0..WORK_H {
        let row = y * WORK_W;
        let mut run = 0usize;
        for x in 0..=WORK_W {
            if x < WORK_W && cleaned[row + x] != 0 {
                run += 1;
            } else {
                if run >= h_min {
                    for k in (x - run)..x {
                        cleaned[row + k] = 0;
                    }
                }
                run = 0;
            }
        }
    }
    let v_min = WORK_H / 6;
    for x in 0..WORK_W {
        let mut run = 0usize;
        for y in 0..=WORK_H {
            if y < WORK_H && cleaned[y * WORK_W + x] != 0 {
                run += 1;
            } else {
                if run >= v_min {
                    for k in (y - run)..y {
                        cleaned[k * WORK_W + x] = 0;
                    }
                }
                run = 0;
            }
        }
    }

    // 3. Use the line-cleaned edge map directly (zero dilation so nearby borders
    // never weld into adjacent pill buttons).
    let mask = cleaned;

    // 4. Connected-component flood-fill & deterministic role typing.
    let mut visited = vec![0u8; WORK_W * WORK_H];
    let mut queue = VecDeque::with_capacity(256);
    let mut raw: Vec<UiElement> = Vec::new();
    let frame_area = (WORK_W * WORK_H) as f32;

    for sy in 1..(WORK_H - 1) {
        for sx in 1..(WORK_W - 1) {
            let start = sy * WORK_W + sx;
            if mask[start] == 0 || visited[start] != 0 {
                continue;
            }
            visited[start] = 1;
            queue.push_back((sx, sy));
            let (mut x1, mut y1, mut x2, mut y2) = (sx, sy, sx + 1, sy + 1);
            let mut cc_pixels = 0usize;
            while let Some((cx, cy)) = queue.pop_front() {
                cc_pixels += 1;
                x1 = x1.min(cx);
                y1 = y1.min(cy);
                x2 = x2.max(cx + 1);
                y2 = y2.max(cy + 1);
                for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                    let nx = cx as isize + dx;
                    let ny = cy as isize + dy;
                    if nx < 0 || ny < 0 || nx >= WORK_W as isize || ny >= WORK_H as isize {
                        continue;
                    }
                    let idx = ny as usize * WORK_W + nx as usize;
                    if mask[idx] != 0 && visited[idx] == 0 {
                        visited[idx] = 1;
                        queue.push_back((nx as usize, ny as usize));
                    }
                }
            }
            let cw = x2 - x1;
            let ch = y2 - y1;
            let box_area = cw * ch;
            if cw < 4 || ch < 4 || box_area < 20 {
                continue;
            }
            let area_frac = box_area as f32 / frame_area;
            if area_frac > 0.72 {
                continue;
            }
            let aspect = cw as f32 / ch as f32;
            let fill = cc_pixels as f32 / box_area as f32;
            if fill < 0.08 && area_frac > 0.08 {
                continue;
            }

            // Compute interior luma variance to separate flat controls from photos/media.
            let (mut sum, mut sum_sq, mut n) = (0f64, 0f64, 0f64);
            for py in (y1..y2).step_by(2) {
                let r = py * WORK_W;
                for px in (x1..x2).step_by(2) {
                    let v = luma[r + px] as f64;
                    sum += v;
                    sum_sq += v * v;
                    n += 1.0;
                }
            }
            let std_luma = if n > 1.0 {
                ((sum_sq / n) - (sum / n).powi(2)).max(0.0).sqrt() as f32
            } else {
                0.0
            };

            let nx1 = x1 as f32 / WORK_W as f32;
            let ny1 = y1 as f32 / WORK_H as f32;
            let nx2 = x2 as f32 / WORK_W as f32;
            let ny2 = y2 as f32 / WORK_H as f32;
            let nw = nx2 - nx1;
            let nh = ny2 - ny1;

            // Boost real bordered/pill buttons & primary CTAs (perimeter or colored border
            // contrasts sharply with surrounding background — e.g. Accept, Follow, Solve now,
            // Sign in, Submit) so they always win priority over plain sidebar text links.
            let has_pill_geometry = (1.5..=5.8).contains(&aspect)
                && (0.028..=0.14).contains(&nw)
                && (0.020..=0.055).contains(&nh)
                && ny1 >= 0.08;
            let (role, score) = if ny1 < 0.06
                && (nx1 > 0.86 || nx2 < 0.14)
                && nw <= 0.09
                && nh <= 0.06
            {
                ("win_ctrl", 0.90)
            } else if (ny1 < 0.065 || ny2 > 0.935) && nw > 0.45 && nh < 0.09 {
                (if ny1 < 0.065 { "panel" } else { "taskbar" }, 0.88)
            } else if ny2 > 0.84
                && (0.16..=0.78).contains(&nw)
                && (0.035..=0.12).contains(&nh)
                && ((nx1 + nx2) * 0.5 - 0.5).abs() < 0.15
            {
                ("dock", 0.86)
            } else if ny1 < 0.16 && aspect >= 4.2 && (0.018..=0.068).contains(&nh) && nw >= 0.18 {
                ("omnibox", 0.92)
            } else if ny1 < 0.09
                && (1.5..=8.5).contains(&aspect)
                && (0.018..=0.06).contains(&nh)
                && nw <= 0.25
            {
                ("tab", 0.85)
            } else if (0.16..=0.72).contains(&nw) && (0.16..=0.72).contains(&nh) && std_luma > 34.0
            {
                ("media", 0.78)
            } else if has_pill_geometry && fill <= 0.65 {
                ("btn", 0.93)
            } else if (0.65..=1.55).contains(&aspect)
                && (0.012..=0.06).contains(&nw)
                && (0.016..=0.08).contains(&nh)
            {
                ("icon", 0.76)
            } else if (1.3..=9.5).contains(&aspect) && (0.016..=0.075).contains(&nh) && nw <= 0.32 {
                if aspect >= 4.2 && nw >= 0.14 && std_luma < 45.0 {
                    ("input", 0.88)
                } else {
                    ("btn", 0.78)
                }
            } else if aspect >= 2.2 && (0.012..=0.048).contains(&nh) {
                ("text", 0.72)
            } else if area_frac > 0.03 && nw <= 0.75 && nh <= 0.75 {
                ("card", 0.65)
            } else {
                continue;
            };

            let rect = [
                (nx1 * 1000.0).round().clamp(0.0, 1000.0) as u16,
                (ny1 * 1000.0).round().clamp(0.0, 1000.0) as u16,
                (nx2 * 1000.0).round().clamp(0.0, 1000.0) as u16,
                (ny2 * 1000.0).round().clamp(0.0, 1000.0) as u16,
            ];
            raw.push(UiElement {
                id: 0,
                role,
                rect,
                score,
            });
        }
    }

    // 5. Priority NMS and deterministic top-to-bottom, left-to-right ordering.
    raw.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut kept: Vec<UiElement> = Vec::with_capacity(96);
    for c in raw {
        if kept.iter().any(|k| rect_iou(c.rect, k.rect) > 0.52) {
            continue;
        }
        kept.push(c);
        if kept.len() >= 96 {
            break;
        }
    }
    kept.sort_by_key(|e| (e.rect[1] / 25, e.rect[0]));
    for (idx, el) in kept.iter_mut().enumerate() {
        el.id = idx + 1;
    }

    let interactive_count = kept
        .iter()
        .filter(|e| {
            matches!(
                e.role,
                "win_ctrl" | "omnibox" | "tab" | "input" | "btn" | "icon" | "text"
            )
        })
        .count();
    let media_area: f32 = kept
        .iter()
        .filter(|e| e.role == "media")
        .map(|e| {
            let w = e.rect[2].saturating_sub(e.rect[0]) as f32 / 1000.0;
            let h = e.rect[3].saturating_sub(e.rect[1]) as f32 / 1000.0;
            w * h
        })
        .sum::<f32>()
        .min(1.0);
    let has_chrome = kept.iter().any(|e| {
        matches!(
            e.role,
            "win_ctrl" | "panel" | "taskbar" | "dock" | "omnibox"
        )
    });
    let ctrl_score = (interactive_count as f32 / 24.0).min(1.0);
    let coverage = (ctrl_score * 0.85 + if has_chrome { 0.15 } else { 0.0 } - media_area * 0.65)
        .clamp(0.0, 1.0);

    let modality = if media_area > 0.35 || coverage < 0.45 {
        Modality::L2IFrame
    } else if media_area > 0.15 || coverage < 0.70 {
        Modality::L1PPatch
    } else {
        Modality::L0Json
    };

    UiSnapshot {
        resolution,
        luma_320x180: luma,
        elements: kept,
        coverage,
        media_ratio: media_area,
        modality,
        elapsed_ms: started.elapsed().as_secs_f32() * 1000.0,
    }
}

/// One sleek HUD-annotated target with exact normalized center coordinates.
#[derive(Debug, Clone)]
pub struct HudTarget {
    pub id: usize,
    pub role: &'static str,
    #[allow(dead_code)]
    pub rect: [u16; 4],
    pub cx: u16,
    pub cy: u16,
}

/// Format compact 1-line HUD target index for prompt injection (`#id -> (cx, cy)`).
pub fn format_hud_targets(targets: &[HudTarget]) -> String {
    if targets.is_empty() {
        return String::new();
    }
    let mut out = String::from("HUD targets (click by #id or x y): ");
    for (idx, t) in targets.iter().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        out.push_str(&format!("#{}[{} {},{}]", t.id, t.role, t.cx, t.cy));
    }
    out
}

/// Decompress a JPEG frame, render the Iron Man / JARVIS HUD overlay onto it,
/// and re-encode as a crisp JPEG (`q=78`) for Gemini + the dashboard Model view.
pub fn annotate_jpeg(jpeg: &[u8], snap: &UiSnapshot) -> Option<(bytes::Bytes, Vec<HudTarget>)> {
    if jpeg.is_empty() {
        return None;
    }
    let mut dec = turbojpeg::Decompressor::new().ok()?;
    let hdr = dec.read_header(jpeg).ok()?;
    let mut buf = vec![0u8; hdr.width * hdr.height * 4];
    dec.decompress(
        jpeg,
        turbojpeg::Image {
            pixels: &mut buf,
            width: hdr.width,
            height: hdr.height,
            pitch: hdr.width * 4,
            format: turbojpeg::PixelFormat::BGRX,
        },
    )
    .ok()?;
    let targets = render_hud_overlay(&mut buf, hdr.width, hdr.height, &snap.elements);
    let mut enc = turbojpeg::Compressor::new().ok()?;
    enc.set_subsamp(turbojpeg::Subsamp::Sub2x2).ok()?;
    enc.set_quality(78).ok()?;
    let out = enc
        .compress_to_vec(turbojpeg::Image {
            pixels: &buf,
            width: hdr.width,
            height: hdr.height,
            pitch: hdr.width * 4,
            format: turbojpeg::PixelFormat::BGRX,
        })
        .ok()?;
    Some((bytes::Bytes::from(out), targets))
}

/// Render a clean, sleek Iron Man / JARVIS-style Set-of-Mark HUD directly onto
/// a decoded BGRX frame (`<1 ms`, zero external font dependencies):
/// - Balanced high-value actionable targets (`<=64` bordered pills, inputs, tabs,
///   sidebar nav rows, and action buttons; skips media photos & dense body prose)
/// - Crisp cyan/amber corner brackets (`⌜ ⌝ ⌞ ⌟`) leaving button labels 100% readable
/// - OmniParser-inspired 4-slot non-overlapping `#id` pill placement (`top-left`,
///   `outer-left`, `outer-right`, `top-right`, `bottom-left` fallback)
/// - Subtle `0..1000` edge coordinate ruler ticks along the top & left margins so
///   even unbracketed targets can be clicked cleanly via raw `(x, y)` coordinates
pub fn render_hud_overlay(
    bgrx: &mut [u8],
    w: usize,
    h: usize,
    elements: &[UiElement],
) -> Vec<HudTarget> {
    if w < 64 || h < 64 || bgrx.len() < w * h * 4 {
        return Vec::new();
    }

    let mut candidates: Vec<&UiElement> = elements
        .iter()
        .filter(|e| {
            matches!(
                e.role,
                "omnibox" | "input" | "btn" | "tab" | "icon" | "win_ctrl"
            )
        })
        .filter(|e| {
            let rw = e.rect[2].saturating_sub(e.rect[0]);
            let rh = e.rect[3].saturating_sub(e.rect[1]);
            let area = rw as u32 * rh as u32;
            // Skip OS top status bar (y<22), specks, and huge containers (>16%).
            e.rect[1] >= 22 && rw >= 14 && rh >= 12 && area <= 160_000
        })
        .collect();

    candidates.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                let rank = |r: &str| match r {
                    "omnibox" => 5,
                    "input" => 4,
                    "btn" => 4,
                    "tab" => 3,
                    "icon" => 2,
                    "win_ctrl" => 1,
                    _ => 0,
                };
                rank(b.role).cmp(&rank(a.role))
            })
    });

    const MAX_HUD_TARGETS: usize = 64;
    const MAX_TABS: usize = 22;
    let mut tab_count = 0usize;
    let mut chosen: Vec<&UiElement> = Vec::with_capacity(MAX_HUD_TARGETS);
    for c in candidates {
        if c.role == "tab" && tab_count >= MAX_TABS {
            continue;
        }
        let ccx = (c.rect[0] as i32 + c.rect[2] as i32) / 2;
        let ccy = (c.rect[1] as i32 + c.rect[3] as i32) / 2;
        let min_dx = if c.role == "tab" { 18 } else { 22 };
        let min_dy = if c.role == "tab" { 12 } else { 15 };
        let too_close = chosen.iter().any(|k| {
            let kcx = (k.rect[0] as i32 + k.rect[2] as i32) / 2;
            let kcy = (k.rect[1] as i32 + k.rect[3] as i32) / 2;
            rect_iou(c.rect, k.rect) > 0.25
                || ((ccx - kcx).abs() < min_dx && (ccy - kcy).abs() < min_dy)
        });
        if too_close {
            continue;
        }
        if c.role == "tab" {
            tab_count += 1;
        }
        chosen.push(c);
        if chosen.len() >= MAX_HUD_TARGETS {
            break;
        }
    }
    chosen.sort_by_key(|e| (e.rect[1] / 35, e.rect[0]));

    // Subtle Iron Man HUD 0..1000 coordinate ruler ticks along top & left margins.
    let tick_bgr = (245u8, 220u8, 56u8);
    for step in (100..=900).step_by(100) {
        let tx = (step * w) / 1000;
        let ty = (step * h) / 1000;
        for y in 0..5.min(h) {
            blend_px(bgrx, w, h, tx, y, tick_bgr, 130);
        }
        draw_small_num(
            bgrx,
            w,
            h,
            tx.saturating_sub(2),
            6,
            step / 100,
            tick_bgr,
            155,
        );
        for x in 0..5.min(w) {
            blend_px(bgrx, w, h, x, ty, tick_bgr, 130);
        }
        draw_small_num(
            bgrx,
            w,
            h,
            6,
            ty.saturating_sub(2),
            step / 100,
            tick_bgr,
            155,
        );
    }

    // Precompute pixel boxes so OmniParser 4-slot label placement avoids covering other targets.
    let px_boxes: Vec<[usize; 4]> = chosen
        .iter()
        .map(|el| {
            let x1 = ((el.rect[0] as usize) * w / 1000).min(w - 2);
            let y1 = ((el.rect[1] as usize) * h / 1000).min(h - 2);
            let x2 = ((el.rect[2] as usize) * w / 1000).clamp(x1 + 2, w - 1);
            let y2 = ((el.rect[3] as usize) * h / 1000).clamp(y1 + 2, h - 1);
            [
                x1.saturating_sub(2),
                y1.saturating_sub(2),
                (x2 + 2).min(w - 1),
                (y2 + 2).min(h - 1),
            ]
        })
        .collect();

    let overlaps_px = |a: [usize; 4], b: [usize; 4]| -> bool {
        a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1]
    };

    let mut placed_labels: Vec<[usize; 4]> = Vec::with_capacity(chosen.len());
    let mut targets = Vec::with_capacity(chosen.len());
    for (idx, el) in chosen.into_iter().enumerate() {
        let id = idx + 1;
        let [bx1, by1, bx2, by2] = px_boxes[idx];
        let cx = ((el.rect[0] as u32 + el.rect[2] as u32) / 2) as u16;
        let cy = ((el.rect[1] as u32 + el.rect[3] as u32) / 2) as u16;

        let accent_bgr = if matches!(el.role, "omnibox" | "input") {
            (46u8, 194u8, 251u8) // JARVIS amber in BGR
        } else {
            (255u8, 232u8, 56u8) // JARVIS cyan in BGR
        };

        let arm_x = ((bx2 - bx1) / 3).clamp(4, 11);
        let arm_y = ((by2 - by1) / 3).clamp(4, 9);
        draw_hud_brackets(bgrx, w, h, bx1, by1, bx2, by2, arm_x, arm_y, accent_bgr);

        // OmniParser-inspired 4-slot (+ bottom fallback) non-overlapping label placement.
        let digits = if id >= 10 { 2 } else { 1 };
        let pill_w = digits * 4 + 4;
        let pill_h = 9;
        let candidates_pos: [(usize, usize); 5] = [
            // 1. top-left above box
            (
                bx1.min(w.saturating_sub(pill_w + 1)),
                by1.saturating_sub(pill_h),
            ),
            // 2. outer-left
            (
                bx1.saturating_sub(pill_w + 1),
                by1.min(h.saturating_sub(pill_h + 1)),
            ),
            // 3. outer-right
            (
                (bx2 + 1).min(w.saturating_sub(pill_w + 1)),
                by1.min(h.saturating_sub(pill_h + 1)),
            ),
            // 4. top-right above box
            (
                bx2.saturating_sub(pill_w).min(w.saturating_sub(pill_w + 1)),
                by1.saturating_sub(pill_h),
            ),
            // 5. bottom-left below box
            (
                bx1.min(w.saturating_sub(pill_w + 1)),
                (by2 + 1).min(h.saturating_sub(pill_h + 1)),
            ),
        ];

        let mut best_pos = candidates_pos[0];
        for &(cx_p, cy_p) in &candidates_pos {
            let rect = [cx_p, cy_p, cx_p + pill_w, cy_p + pill_h];
            let hits_label = placed_labels.iter().any(|&r| overlaps_px(rect, r));
            let hits_other_box = px_boxes
                .iter()
                .enumerate()
                .any(|(j, &b)| j != idx && overlaps_px(rect, b));
            if !hits_label && !hits_other_box {
                best_pos = (cx_p, cy_p);
                break;
            }
        }
        let (px, py) = best_pos;
        placed_labels.push([px, py, px + pill_w, py + pill_h]);
        fill_rect_alpha(bgrx, w, h, px, py, pill_w, pill_h, (24, 16, 10), 225);
        stroke_rect_alpha(bgrx, w, h, px, py, pill_w, pill_h, accent_bgr, 210);
        draw_small_num(bgrx, w, h, px + 2, py + 2, id, (255, 255, 255), 255);

        targets.push(HudTarget {
            id,
            role: el.role,
            rect: el.rect,
            cx,
            cy,
        });
    }
    targets
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn blend_px(bgrx: &mut [u8], w: usize, h: usize, x: usize, y: usize, bgr: (u8, u8, u8), alpha: u8) {
    if x >= w || y >= h {
        return;
    }
    let idx = (y * w + x) * 4;
    let a = alpha as u16;
    let inv = 255 - a;
    bgrx[idx] = ((bgrx[idx] as u16 * inv + bgr.0 as u16 * a) / 255) as u8;
    bgrx[idx + 1] = ((bgrx[idx + 1] as u16 * inv + bgr.1 as u16 * a) / 255) as u8;
    bgrx[idx + 2] = ((bgrx[idx + 2] as u16 * inv + bgr.2 as u16 * a) / 255) as u8;
}

#[allow(clippy::too_many_arguments)]
fn draw_hud_brackets(
    bgrx: &mut [u8],
    w: usize,
    h: usize,
    x1: usize,
    y1: usize,
    x2: usize,
    y2: usize,
    arm_x: usize,
    arm_y: usize,
    bgr: (u8, u8, u8),
) {
    for t in 0..2 {
        for dx in 0..arm_x {
            blend_px(bgrx, w, h, x1 + dx, y1 + t, bgr, 230);
            blend_px(bgrx, w, h, x2.saturating_sub(dx), y1 + t, bgr, 230);
            blend_px(bgrx, w, h, x1 + dx, y2.saturating_sub(t), bgr, 230);
            blend_px(
                bgrx,
                w,
                h,
                x2.saturating_sub(dx),
                y2.saturating_sub(t),
                bgr,
                230,
            );
        }
        for dy in 0..arm_y {
            blend_px(bgrx, w, h, x1 + t, y1 + dy, bgr, 230);
            blend_px(bgrx, w, h, x2.saturating_sub(t), y1 + dy, bgr, 230);
            blend_px(bgrx, w, h, x1 + t, y2.saturating_sub(dy), bgr, 230);
            blend_px(
                bgrx,
                w,
                h,
                x2.saturating_sub(t),
                y2.saturating_sub(dy),
                bgr,
                230,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_rect_alpha(
    bgrx: &mut [u8],
    w: usize,
    h: usize,
    rx: usize,
    ry: usize,
    rw: usize,
    rh: usize,
    bgr: (u8, u8, u8),
    alpha: u8,
) {
    for y in ry..(ry + rh).min(h) {
        for x in rx..(rx + rw).min(w) {
            blend_px(bgrx, w, h, x, y, bgr, alpha);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn stroke_rect_alpha(
    bgrx: &mut [u8],
    w: usize,
    h: usize,
    rx: usize,
    ry: usize,
    rw: usize,
    rh: usize,
    bgr: (u8, u8, u8),
    alpha: u8,
) {
    if rw == 0 || rh == 0 {
        return;
    }
    let x2 = rx + rw - 1;
    let y2 = ry + rh - 1;
    for x in rx..=x2 {
        blend_px(bgrx, w, h, x, ry, bgr, alpha);
        blend_px(bgrx, w, h, x, y2, bgr, alpha);
    }
    for y in ry..=y2 {
        blend_px(bgrx, w, h, rx, y, bgr, alpha);
        blend_px(bgrx, w, h, x2, y, bgr, alpha);
    }
}

const DIGITS_3X5: [[u8; 5]; 10] = [
    [0b111, 0b101, 0b101, 0b101, 0b111],
    [0b010, 0b110, 0b010, 0b010, 0b111],
    [0b111, 0b001, 0b111, 0b100, 0b111],
    [0b111, 0b001, 0b111, 0b001, 0b111],
    [0b101, 0b101, 0b111, 0b001, 0b001],
    [0b111, 0b100, 0b111, 0b001, 0b111],
    [0b111, 0b100, 0b111, 0b101, 0b111],
    [0b111, 0b001, 0b010, 0b010, 0b010],
    [0b111, 0b101, 0b111, 0b101, 0b111],
    [0b111, 0b101, 0b111, 0b001, 0b111],
];

/// Stamp subtle `100..900` outer-border coordinate ticks and/or a high-contrast red
/// post-action crosshair marking where the previous click actually landed (`<2 ms`).
///
/// Combining edge ticks + red crosshair in one decode/encode pass gives the VLM
/// immediate visual feedback on near-misses (MiniSkydive pattern) without adding
/// interior grid clutter.
pub fn stamp_frame_markers_jpeg(
    jpeg: &[u8],
    draw_ruler: bool,
    last_click: Option<(u16, u16)>,
) -> Option<bytes::Bytes> {
    if jpeg.is_empty() || (!draw_ruler && last_click.is_none()) {
        return None;
    }
    let mut dec = turbojpeg::Decompressor::new().ok()?;
    let hdr = dec.read_header(jpeg).ok()?;
    let w = hdr.width;
    let h = hdr.height;
    if w < 160 || h < 120 {
        return None;
    }
    let mut buf = vec![0u8; w * h * 4];
    dec.decompress(
        jpeg,
        turbojpeg::Image {
            pixels: &mut buf,
            width: w,
            height: h,
            pitch: w * 4,
            format: turbojpeg::PixelFormat::BGRX,
        },
    )
    .ok()?;

    if draw_ruler {
        let chip_bg = (18u8, 22u8, 28u8); // dark charcoal BGR
        let fg_cyan = (255u8, 235u8, 80u8); // crisp cyan-yellow BGR
        for step in (100..=900).step_by(100) {
            let cx = ((step as f32 / 1000.0) * w as f32).round() as usize;
            for dy in 0..6 {
                blend_px(&mut buf, w, h, cx, dy, fg_cyan, 235);
                if cx + 1 < w {
                    blend_px(&mut buf, w, h, cx + 1, dy, chip_bg, 200);
                }
            }
            let chip_w = 24usize;
            let chip_h = 12usize;
            let lx = cx.saturating_sub(chip_w / 2).min(w.saturating_sub(chip_w));
            let ly = 6usize;
            for yy in ly..(ly + chip_h).min(h) {
                for xx in lx..(lx + chip_w).min(w) {
                    blend_px(&mut buf, w, h, xx, yy, chip_bg, 205);
                }
            }
            draw_scaled_num(&mut buf, w, h, lx + 2, ly + 1, step, fg_cyan, 250, 2);

            let cy = ((step as f32 / 1000.0) * h as f32).round() as usize;
            for dx in 0..6 {
                blend_px(&mut buf, w, h, dx, cy, fg_cyan, 235);
                if cy + 1 < h {
                    blend_px(&mut buf, w, h, dx, cy + 1, chip_bg, 200);
                }
            }
            let rx = 6usize;
            let ry = cy.saturating_sub(chip_h / 2).min(h.saturating_sub(chip_h));
            for yy in ry..(ry + chip_h).min(h) {
                for xx in rx..(rx + chip_w).min(w) {
                    blend_px(&mut buf, w, h, xx, yy, chip_bg, 205);
                }
            }
            draw_scaled_num(&mut buf, w, h, rx + 2, ry + 1, step, fg_cyan, 250, 2);
        }
    }

    if let Some((nx, ny)) = last_click {
        draw_click_crosshair(&mut buf, w, h, nx, ny);
    }

    let mut comp = turbojpeg::Compressor::new().ok()?;
    comp.set_quality(82).ok()?;
    let out = comp
        .compress_to_vec(turbojpeg::Image {
            pixels: &buf,
            width: w,
            height: h,
            pitch: w * 4,
            format: turbojpeg::PixelFormat::BGRX,
        })
        .ok()?;
    Some(bytes::Bytes::from(out))
}

/// Draw a high-contrast red crosshair + ring with white halo at normalized `(nx, ny)`.
fn draw_click_crosshair(bgrx: &mut [u8], w: usize, h: usize, nx: u16, ny: u16) {
    let cx = ((nx.min(1000) as f32 / 1000.0) * (w.saturating_sub(1)) as f32).round() as i32;
    let cy = ((ny.min(1000) as f32 / 1000.0) * (h.saturating_sub(1)) as f32).round() as i32;
    let white = (255u8, 255u8, 255u8);
    let red = (36u8, 36u8, 245u8); // vivid red in BGR
    let plot = |buf: &mut [u8], px: i32, py: i32, col: (u8, u8, u8), alpha: u8| {
        if px >= 0 && py >= 0 && (px as usize) < w && (py as usize) < h {
            blend_px(buf, w, h, px as usize, py as usize, col, alpha);
        }
    };
    // White outer halo on crosshair arms (so red pops on both dark and light UIs).
    for d in -14i32..=14 {
        if d.abs() < 3 {
            continue;
        }
        for off in -2..=2 {
            plot(bgrx, cx + d, cy + off, white, 180);
            plot(bgrx, cx + off, cy + d, white, 180);
        }
    }
    // Red crosshair arms (`-13..13`, 2 px thick) + central pinpoint.
    for d in -13..=13 {
        for off in 0..=1 {
            plot(bgrx, cx + d, cy + off, red, 245);
            plot(bgrx, cx + off, cy + d, red, 245);
        }
    }
    // Crisp circular ring (`r = 8`) around the exact click pixel.
    for dy in -9..=9 {
        for dx in -9..=9 {
            let r2 = dx * dx + dy * dy;
            if (56..=74).contains(&r2) {
                plot(bgrx, cx + dx, cy + dy, red, 235);
            } else if (75..=90).contains(&r2) {
                plot(bgrx, cx + dx, cy + dy, white, 175);
            }
        }
    }
}

/// Convenience wrapper stamping only the `100..900` outer-border coordinate ruler.
pub fn stamp_edge_ruler_jpeg(jpeg: &[u8]) -> Option<bytes::Bytes> {
    stamp_frame_markers_jpeg(jpeg, true, None)
}

#[allow(clippy::too_many_arguments)]
fn draw_scaled_num(
    bgrx: &mut [u8],
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    num: usize,
    bgr: (u8, u8, u8),
    alpha: u8,
    scale: usize,
) {
    let s = num.to_string();
    for (ci, ch) in s.bytes().enumerate() {
        if !ch.is_ascii_digit() {
            continue;
        }
        let glyph = DIGITS_3X5[(ch - b'0') as usize];
        let ox = x + ci * (4 * scale - 1);
        for (ry, row_bits) in glyph.iter().enumerate() {
            for rx in 0..3 {
                if (row_bits >> (2 - rx)) & 1 != 0 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            blend_px(
                                bgrx,
                                w,
                                h,
                                ox + rx * scale + sx,
                                y + ry * scale + sy,
                                bgr,
                                alpha,
                            );
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_small_num(
    bgrx: &mut [u8],
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    num: usize,
    bgr: (u8, u8, u8),
    alpha: u8,
) {
    let s = num.to_string();
    for (ci, ch) in s.bytes().enumerate() {
        if !ch.is_ascii_digit() {
            continue;
        }
        let glyph = DIGITS_3X5[(ch - b'0') as usize];
        let ox = x + ci * 4;
        for (ry, row_bits) in glyph.iter().enumerate() {
            for rx in 0..3 {
                if (row_bits >> (2 - rx)) & 1 != 0 {
                    blend_px(bgrx, w, h, ox + rx, y + ry, bgr, alpha);
                }
            }
        }
    }
}

/// Compute the largest dirty bounding box between two `320x180` luma frames
/// using `8x6` tiles and BFS connected components.
pub fn compute_dirty_region(prev: &[u8], curr: &[u8]) -> Option<DirtyRegion> {
    compute_dirty_region_from_row(prev, curr, 0)
}

/// Same as [`compute_dirty_region`] but ignores the top `10%` of the frame
/// (`y < 100`, where OS clocks, tab spinners, and the Superfluid status pill live)
/// so visual progress / stagnation checks reflect real application content changes.
pub fn compute_content_dirty_region(prev: &[u8], curr: &[u8]) -> Option<DirtyRegion> {
    compute_dirty_region_from_row(prev, curr, 3)
}

fn compute_dirty_region_from_row(
    prev: &[u8],
    curr: &[u8],
    start_row: usize,
) -> Option<DirtyRegion> {
    if prev.len() != WORK_W * WORK_H || curr.len() != WORK_W * WORK_H {
        return None;
    }
    const TW: usize = 8;
    const TH: usize = 6;
    const COLS: usize = WORK_W / TW; // 40
    const ROWS: usize = WORK_H / TH; // 30
    let mut dirty = [0u8; COLS * ROWS];
    let mut total_dirty = 0usize;
    let active_rows = ROWS.saturating_sub(start_row).max(1);

    for ty in start_row..ROWS {
        for tx in 0..COLS {
            let mut diff_px = 0usize;
            for dy in 0..TH {
                let row = (ty * TH + dy) * WORK_W + tx * TW;
                for dx in 0..TW {
                    if (curr[row + dx] as i32 - prev[row + dx] as i32).abs() > 24 {
                        diff_px += 1;
                    }
                }
            }
            if diff_px >= 6 {
                dirty[ty * COLS + tx] = 1;
                total_dirty += 1;
            }
        }
    }
    if total_dirty == 0 {
        return None;
    }
    let changed_frac = total_dirty as f32 / (COLS * active_rows) as f32;
    if changed_frac > 0.60 {
        return Some(DirtyRegion {
            rect: [0, 0, 1000, 1000],
            changed_frac,
            is_scene_cut: true,
        });
    }
    let mut best_rect = [0u16; 4];
    let mut best_tiles = 0usize;
    let mut q = VecDeque::with_capacity(64);
    for seed in 0..(COLS * ROWS) {
        if dirty[seed] == 0 {
            continue;
        }
        dirty[seed] = 0;
        q.push_back(seed);
        let (mut lx, mut ly, mut rx, mut ry) = (COLS, ROWS, 0usize, 0usize);
        let mut count = 0usize;
        while let Some(idx) = q.pop_front() {
            count += 1;
            let x = idx % COLS;
            let y = idx / COLS;
            lx = lx.min(x);
            ly = ly.min(y);
            rx = rx.max(x + 1);
            ry = ry.max(y + 1);
            for (nx, ny) in [
                (x.wrapping_sub(1), y),
                (x + 1, y),
                (x, y.wrapping_sub(1)),
                (x, y + 1),
            ] {
                if nx < COLS && ny < ROWS {
                    let ni = ny * COLS + nx;
                    if dirty[ni] != 0 {
                        dirty[ni] = 0;
                        q.push_back(ni);
                    }
                }
            }
        }
        if count > best_tiles {
            best_tiles = count;
            best_rect = [
                ((lx as f32 / COLS as f32) * 1000.0).round() as u16,
                ((ly as f32 / ROWS as f32) * 1000.0).round() as u16,
                ((rx as f32 / COLS as f32) * 1000.0).round() as u16,
                ((ry as f32 / ROWS as f32) * 1000.0).round() as u16,
            ];
        }
    }
    Some(DirtyRegion {
        rect: best_rect,
        changed_frac,
        is_scene_cut: false,
    })
}

fn rect_iou(a: [u16; 4], b: [u16; 4]) -> f32 {
    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = a[2].min(b[2]);
    let iy2 = a[3].min(b[3]);
    let iw = ix2.saturating_sub(ix1) as f32;
    let ih = iy2.saturating_sub(iy1) as f32;
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let aa = (a[2].saturating_sub(a[0]) as f32) * (a[3].saturating_sub(a[1]) as f32);
    let ba = (b[2].saturating_sub(b[0]) as f32) * (b[3].saturating_sub(b[1]) as f32);
    inter / (aa + ba - inter).max(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_synthetic_chrome_buttons_and_dirty_region() {
        let mut luma = vec![24u8; WORK_W * WORK_H];
        // Top panel bar
        for y in 0..8 {
            for x in 0..WORK_W {
                luma[y * WORK_W + x] = 60;
            }
        }
        // Omnibox
        for y in 14..22 {
            for x in 60..240 {
                luma[y * WORK_W + x] = 210;
            }
        }
        // Three buttons
        for bx in [30usize, 100, 170] {
            for y in 60..70 {
                for x in bx..(bx + 42) {
                    luma[y * WORK_W + x] = 200;
                }
            }
        }
        let snap = analyze_luma(luma.clone(), [1920, 1080], std::time::Instant::now());
        assert!(!snap.elements.is_empty());
        assert!(snap.to_minified_json("linux").contains("\"el\""));

        // Mutate a localized modal area and confirm dirty region detects it (not scene cut).
        let mut luma2 = luma.clone();
        for y in 90..130 {
            for x in 180..260 {
                luma2[y * WORK_W + x] = 230;
            }
        }
        let dirty = compute_dirty_region(&luma, &luma2).unwrap();
        assert!(!dirty.is_scene_cut);
        assert!(dirty.rect[0] >= 500 && dirty.rect[1] >= 450);

        // Changes limited to the top 10% HUD/clock strip must be ignored by content dirty check.
        let mut luma_hud = luma.clone();
        for y in 4..14 {
            for x in 260..315 {
                luma_hud[y * WORK_W + x] = 240;
            }
        }
        assert!(compute_content_dirty_region(&luma, &luma_hud).is_none());
        assert!(compute_content_dirty_region(&luma, &luma2).is_some());

        // Normal full-width bright webpage must NOT trigger modal detection.
        let full_bright = vec![240u8; WORK_W * WORK_H];
        assert!(detect_modal_overlay(&full_bright).is_none());

        // Centered bright modal on dimmed backdrop -> detected, not clipped.
        let mut modal_center = vec![85u8; WORK_W * WORK_H];
        for y in 72..135 {
            for x in 102..218 {
                modal_center[y * WORK_W + x] = 248;
            }
        }
        let m1 = detect_modal_overlay(&modal_center).expect("centered modal detected");
        assert!(!m1.clipped_bottom);
        assert!(m1.rect[0] >= 280 && m1.rect[2] <= 720);

        // Tall clipped modal touching bottom edge -> detected with clipped_bottom=true.
        let mut modal_tall = vec![88u8; WORK_W * WORK_H];
        for y in 36..176 {
            for x in 72..248 {
                modal_tall[y * WORK_W + x] = 245;
            }
        }
        let m2 = detect_modal_overlay(&modal_tall).expect("tall clipped modal detected");
        assert!(m2.clipped_bottom);
        assert!(format_modal_hint(&m2).contains("CLIPPED at viewport bottom"));

        // Dark-mode elevated modal (#1e293b -> luma ~38) over dark backdrop (~10) -> detected!
        let mut modal_dark = vec![10u8; WORK_W * WORK_H];
        for y in 36..176 {
            for x in 80..240 {
                modal_dark[y * WORK_W + x] = 38;
            }
        }
        let m_dark = detect_modal_overlay(&modal_dark).expect("dark-mode clipped modal detected");
        assert!(m_dark.clipped_bottom);

        // Ephemeral 3px low-contrast overlay scrollbar caught via pre/post diff + vertical shift!
        let (sw, sh) = (640usize, 400usize);
        let mut before = vec![12u8; sw * sh * 4];
        // Draw modal [250..750, 150..980] => x=[160..480], y=[60..392] with striped rows
        for y in 60..392 {
            let stripe = if ((y - 60) / 20) % 2 == 0 {
                242u8
            } else {
                225u8
            };
            for x in 160..480 {
                let idx = (y * sw + x) * 4;
                before[idx] = stripe;
                before[idx + 1] = stripe;
                before[idx + 2] = stripe;
            }
        }
        let mut after = before.clone();
        // Shift inner modal content up by 24px (simulating 1-notch scroll down)
        for y in 116..360 {
            let src_y = (y + 24).min(388);
            let stripe = if ((src_y - 60) / 20) % 2 == 0 {
                242u8
            } else {
                225u8
            };
            for x in 175..465 {
                let idx = (y * sw + x) * 4;
                after[idx] = stripe;
                after[idx + 1] = stripe;
                after[idx + 2] = stripe;
            }
        }
        // Flash a 3px-wide low-contrast (delta ~24) overlay scrollbar thumb of length 90px in track ~280px (~3.1x height)
        for y in 118..208 {
            for x in 474..477 {
                let idx = (y * sw + x) * 4;
                after[idx] = 205;
                after[idx + 1] = 205;
                after[idx + 2] = 205;
            }
        }
        let m_box = ModalOverlay {
            rect: [250, 150, 750, 980],
            clipped_bottom: true,
            dimmed_backdrop: true,
        };
        let probe = classify_modal_probe(&before, &after, sw, sh, &m_box);
        assert_eq!(probe.kind, ModalScrollKind::ScrollableInner);
        let sb = probe
            .scrollbar
            .expect("3px ephemeral overlay scrollbar caught");
        assert!(sb.detected_via_diff);
        assert_eq!(sb.location, ScrollbarLocation::InnerModal);
        assert!(
            (2.5..=3.8).contains(&sb.height_ratio),
            "expected ~3.1x height ratio, got {}",
            sb.height_ratio
        );
        assert!(
            probe.inner_dy_px >= 18,
            "expected ~24px inner shift, got {}",
            probe.inner_dy_px
        );

        // Fixed unscrollable modal (identical before/after frames) -> FixedUnscrollable!
        let probe_fixed = classify_modal_probe(&before, &before, sw, sh, &m_box);
        assert_eq!(probe_fixed.kind, ModalScrollKind::FixedUnscrollable);

        // Magnetic click micro-snapping: near-miss snaps to button center; interior & far clicks stay untouched.
        let els = vec![
            UiElement {
                id: 1,
                role: "btn",
                rect: [860, 448, 920, 476],
                score: 0.9,
            },
            UiElement {
                id: 2,
                role: "card",
                rect: [100, 100, 900, 900],
                score: 0.6,
            },
        ];
        // Click 10 units above the toggle button snaps cleanly to its center (890, 462).
        assert_eq!(
            snap_click_to_element(890, 438, &els),
            Some((890, 462, "btn"))
        );
        // Click already inside the button is never altered.
        assert_eq!(snap_click_to_element(890, 462, &els), None);
        // Click far from any small interactive element is never altered.
        assert_eq!(snap_click_to_element(500, 500, &els), None);

        // Scrollbar thumb detection: flat track -> None; crisp thumb at mid-bottom -> ~60-75%.
        let mut flat = vec![240u8; 320 * 240 * 4];
        assert_eq!(detect_scrollbar_thumb_pct(&flat, 320, 240), None);
        for y in 140..190 {
            for x in 310..318 {
                let idx = (y * 320 + x) * 4;
                flat[idx] = 120;
                flat[idx + 1] = 120;
                flat[idx + 2] = 120;
            }
        }
        let pct = detect_scrollbar_thumb_pct(&flat, 320, 240).expect("scrollbar thumb detected");
        assert!((60..=80).contains(&pct), "unexpected scroll pct: {pct}");

        // Red post-action crosshair + edge ruler stamping verifies roundtrip JPEG & red pixel at click.
        let mut comp = turbojpeg::Compressor::new().unwrap();
        let gray_bgrx = vec![200u8; 320 * 240 * 4];
        let src_jpg = comp
            .compress_to_vec(turbojpeg::Image {
                pixels: &gray_bgrx,
                width: 320,
                height: 240,
                pitch: 320 * 4,
                format: turbojpeg::PixelFormat::BGRX,
            })
            .unwrap();
        let marked =
            stamp_frame_markers_jpeg(&src_jpg, true, Some((500, 500))).expect("markers stamped");
        let mut dec = turbojpeg::Decompressor::new().unwrap();
        let mut out_bgrx = vec![0u8; 320 * 240 * 4];
        dec.decompress(
            &marked,
            turbojpeg::Image {
                pixels: &mut out_bgrx,
                width: 320,
                height: 240,
                pitch: 320 * 4,
                format: turbojpeg::PixelFormat::BGRX,
            },
        )
        .unwrap();
        let mid = (120 * 320 + 160) * 4;
        assert!(
            out_bgrx[mid + 2] > out_bgrx[mid] + 80,
            "expected vivid red crosshair at center pixel, got BGR=({},{},{})",
            out_bgrx[mid],
            out_bgrx[mid + 1],
            out_bgrx[mid + 2]
        );

        if let Ok(in_path) = std::env::var("SUPERFLUID_HUD_PREVIEW_IN") {
            let out_path = std::env::var("SUPERFLUID_HUD_PREVIEW_OUT")
                .unwrap_or_else(|_| "scratch/what_gemini_sees_hud.jpg".into());
            let jpeg = std::fs::read(&in_path).unwrap();
            let mut dec = turbojpeg::Decompressor::new().unwrap();
            let hdr = dec.read_header(&jpeg).unwrap();
            let mut buf = vec![0u8; hdr.width * hdr.height * 4];
            dec.decompress(
                &jpeg,
                turbojpeg::Image {
                    pixels: &mut buf,
                    width: hdr.width,
                    height: hdr.height,
                    pitch: hdr.width * 4,
                    format: turbojpeg::PixelFormat::BGRX,
                },
            )
            .unwrap();
            let t0 = std::time::Instant::now();
            let snap = analyze_bgrx(&buf, hdr.width, hdr.height);
            let (ann, targets) = annotate_jpeg(&jpeg, &snap).unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            std::fs::write(&out_path, &ann).unwrap();
            eprintln!(
                "HUD_PREVIEW: {}x{} -> {} bytes in {:.1}ms | {} targets: {}",
                hdr.width,
                hdr.height,
                ann.len(),
                ms,
                targets.len(),
                format_hud_targets(&targets)
            );
        }
    }
}
