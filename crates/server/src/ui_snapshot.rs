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
    if prev.len() != WORK_W * WORK_H || curr.len() != WORK_W * WORK_H {
        return None;
    }
    const TW: usize = 8;
    const TH: usize = 6;
    const COLS: usize = WORK_W / TW; // 40
    const ROWS: usize = WORK_H / TH; // 30
    let mut dirty = [0u8; COLS * ROWS];
    let mut total_dirty = 0usize;

    for ty in 0..ROWS {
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
    let changed_frac = total_dirty as f32 / (COLS * ROWS) as f32;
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
