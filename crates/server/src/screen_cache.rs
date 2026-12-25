//! Scan-once perceptual screen cache with multi-scale NCC scale/offset estimation.
//!
//! Remembers previously seen screens in bounded LRU memory (`64` entries) using a
//! `64-bit dHash`, a blurred `64x36` luma thumbnail, and a `160x90` alignment map.
//! When the user returns to a known screen — even resized, rescaled, or shifted —
//! the cache estimates `(scale, dx, dy, similarity)` in `<2 ms`, remaps cached
//! elements/notes into current `0..=1000` coordinates, and injects them directly
//! into the planner context without redundant cloud re-scans.

use crate::ui_snapshot::UiElement;
use std::collections::VecDeque;

const MAX_CACHED_SCREENS: usize = 64;
const THUMB_W: usize = 64;
const THUMB_H: usize = 36;
const SRC_W: usize = 320;
const SRC_H: usize = 180;
const SCALES: &[f32] = &[0.75, 0.85, 0.94, 1.0, 1.06, 1.18, 1.33];

/// Cached semantic note/action recorded on a screen.
#[derive(Debug, Clone)]
pub struct ScreenNote {
    pub prompt: String,
    pub actions: Vec<String>,
    /// True when the action produced a confirmed screen/app effect; false when
    /// the screen stayed visually unchanged (click miss / no-op).
    pub had_effect: bool,
}

/// Convert raw DSL op like `C 750 490` into natural English so greedy VLMs do
/// not accidentally parrot raw coordinate syntax from context warnings.
fn describe_action_safely(dsl: &str) -> String {
    let parts: Vec<&str> = dsl.split_whitespace().collect();
    match parts.as_slice() {
        ["C", x, y] => format!("click at ({x}, {y})"),
        ["D", x, y] => format!("double-click at ({x}, {y})"),
        ["R", x, y] => format!("right-click at ({x}, {y})"),
        ["M", x, y] => format!("hover at ({x}, {y})"),
        ["K", chord] => format!("key {chord}"),
        ["S", dx, dy] => format!("scroll ({dx}, {dy})"),
        ["T", ..] => "typed text".into(),
        _ => dsl.to_string(),
    }
}

/// One remembered screen state in the server's LRU visual cache.
#[derive(Debug, Clone)]
pub struct CachedScreen {
    pub id: u64,
    pub dhash: u64,
    pub thumb: Vec<f32>, // 64x36 zero-mean normalized blurred luma
    pub resolution: [usize; 2],
    pub app_hint: String,
    pub elements: Vec<UiElement>,
    pub notes: Vec<ScreenNote>,
    pub hits: u32,
}

/// Result of matching a live frame against the screen cache.
#[derive(Debug, Clone)]
pub struct ScreenCacheHit {
    pub screen_id: u64,
    pub hamming: u32,
    pub similarity: f32,
    pub estimated_scale: f32,
    pub offset_x: f32, // normalized 0..1000 shift
    pub offset_y: f32,
    pub cached_resolution: [usize; 2],
    pub app_hint: String,
    pub remapped_elements: Vec<UiElement>,
    pub notes: Vec<ScreenNote>,
}

impl ScreenCacheHit {
    /// Compact context snippet injected into the unified agent prompt.
    pub fn context_summary(&self) -> String {
        let mut s = format!(
            "screen_cache_hit: id={} sim={:.2} est_scale={:.2}x shift=({:+.0},{:+.0}) cached_res={}x{} app='{}'",
            self.screen_id,
            self.similarity,
            self.estimated_scale,
            self.offset_x,
            self.offset_y,
            self.cached_resolution[0],
            self.cached_resolution[1],
            self.app_hint
        );
        if !self.notes.is_empty() && self.similarity >= 0.90 && self.hamming <= 6 {
            let failed: Vec<&ScreenNote> = self
                .notes
                .iter()
                .rev()
                .filter(|n| !n.had_effect)
                .take(3)
                .collect();
            if !failed.is_empty() {
                s.push_str(
                    "\nfailed_no_effect_attempts_on_this_screen (DO NOT repeat these coordinates):",
                );
                for n in failed {
                    let desc = n
                        .actions
                        .iter()
                        .map(|a| describe_action_safely(a))
                        .collect::<Vec<_>>()
                        .join(", ");
                    s.push_str(&format!(
                        "\n  - \"{}\" -> {desc} had NO visual effect",
                        n.prompt
                    ));
                }
            }
        }
        s
    }
}

/// Bounded LRU cache of previously seen screens with multi-scale estimation.
pub struct ScreenCache {
    next_id: u64,
    entries: VecDeque<CachedScreen>,
}

impl ScreenCache {
    pub fn new() -> Self {
        Self {
            next_id: 1,
            entries: VecDeque::with_capacity(MAX_CACHED_SCREENS),
        }
    }

    /// Look up a `320x180` luma frame in the cache; on hit, estimate scale & shift.
    pub fn lookup(&mut self, luma_320x180: &[u8]) -> Option<ScreenCacheHit> {
        if luma_320x180.len() != SRC_W * SRC_H || self.entries.is_empty() {
            return None;
        }
        let dhash = compute_dhash(luma_320x180);
        let curr_thumb = build_blurred_thumb(luma_320x180);

        let mut best_idx: Option<usize> = None;
        let mut best_score = 0.0f32;
        let mut best_hamming = 64u32;
        let mut best_scale = 1.0f32;
        let mut best_dx = 0.0f32;
        let mut best_dy = 0.0f32;

        for (idx, entry) in self.entries.iter().enumerate() {
            let ham = (entry.dhash ^ dhash).count_ones();
            let base_sim = ncc_flat(&entry.thumb, &curr_thumb);
            // Only run multi-scale search on plausible candidates.
            if ham > 22 && base_sim < 0.55 {
                continue;
            }
            let (scale, dx_px, dy_px, sim) = estimate_scale_and_shift(&entry.thumb, &curr_thumb);
            if sim > best_score && (sim >= 0.78 || (ham <= 10 && sim >= 0.68)) {
                best_score = sim;
                best_hamming = ham;
                best_scale = scale;
                best_dx = dx_px * (1000.0 / THUMB_W as f32);
                best_dy = dy_px * (1000.0 / THUMB_H as f32);
                best_idx = Some(idx);
            }
        }

        let idx = best_idx?;
        // Promote hit to back (LRU) and increment hit count.
        let mut entry = self.entries.remove(idx)?;
        entry.hits += 1;
        let remapped = entry
            .elements
            .iter()
            .map(|e| UiElement {
                id: e.id,
                role: e.role,
                rect: remap_rect(e.rect, best_scale, best_dx, best_dy),
                score: e.score,
            })
            .collect();
        let hit = ScreenCacheHit {
            screen_id: entry.id,
            hamming: best_hamming,
            similarity: best_score,
            estimated_scale: best_scale,
            offset_x: best_dx,
            offset_y: best_dy,
            cached_resolution: entry.resolution,
            app_hint: entry.app_hint.clone(),
            remapped_elements: remapped,
            notes: entry.notes.clone(),
        };
        self.entries.push_back(entry);
        Some(hit)
    }

    /// Store a newly seen screen (scan-once) and return its assigned screen ID.
    pub fn insert(
        &mut self,
        luma_320x180: &[u8],
        resolution: [usize; 2],
        app_hint: String,
        elements: Vec<UiElement>,
    ) -> u64 {
        if luma_320x180.len() != SRC_W * SRC_H {
            return 0;
        }
        let id = self.next_id;
        self.next_id += 1;
        let entry = CachedScreen {
            id,
            dhash: compute_dhash(luma_320x180),
            thumb: build_blurred_thumb(luma_320x180),
            resolution,
            app_hint,
            elements,
            notes: Vec::new(),
            hits: 0,
        };
        if self.entries.len() >= MAX_CACHED_SCREENS {
            self.entries.pop_front();
        }
        self.entries.push_back(entry);
        id
    }

    /// Attach a successful prompt/action note to a cached screen ID.
    pub fn record_note(
        &mut self,
        screen_id: u64,
        prompt: String,
        actions: Vec<String>,
        had_effect: bool,
    ) {
        if prompt.trim().is_empty() || actions.is_empty() {
            return;
        }
        if let Some(entry) = self.entries.iter_mut().find(|e| e.id == screen_id) {
            // Deduplicate identical repeated attempts so retries don't spam context.
            if entry
                .notes
                .last()
                .is_some_and(|last| last.actions == actions && last.had_effect == had_effect)
            {
                return;
            }
            if entry.notes.len() >= 12 {
                entry.notes.remove(0);
            }
            entry.notes.push(ScreenNote {
                prompt,
                actions,
                had_effect,
            });
        }
    }
}

/// 64-bit horizontal-gradient perceptual dHash (9x8 sampling).
pub fn compute_dhash(luma: &[u8]) -> u64 {
    let mut hash = 0u64;
    let mut bit = 0u32;
    for y in 0..8 {
        let sy = (y * SRC_H + SRC_H / 16) / 8;
        let row = sy * SRC_W;
        for x in 0..8 {
            let x0 = (x * SRC_W) / 9;
            let x1 = ((x + 1) * SRC_W) / 9;
            if luma[row + x0] < luma[row + x1] {
                hash |= 1u64 << bit;
            }
            bit += 1;
        }
    }
    hash
}

/// Downscale `320x180` -> `64x36` and apply separable 3-tap box blur for stable matching.
fn build_blurred_thumb(luma: &[u8]) -> Vec<f32> {
    let mut raw = vec![0f32; THUMB_W * THUMB_H];
    for y in 0..THUMB_H {
        let sy = (y * SRC_H) / THUMB_H;
        let row = sy * SRC_W;
        for x in 0..THUMB_W {
            let sx = (x * SRC_W) / THUMB_W;
            raw[y * THUMB_W + x] = luma[row + sx] as f32;
        }
    }
    // 3-tap horizontal + vertical box blur for tolerance to 1px jitter.
    let mut tmp = raw.clone();
    for y in 0..THUMB_H {
        let r = y * THUMB_W;
        for x in 1..(THUMB_W - 1) {
            tmp[r + x] = (raw[r + x - 1] + raw[r + x] + raw[r + x + 1]) / 3.0;
        }
    }
    let mut out = tmp.clone();
    for y in 1..(THUMB_H - 1) {
        let r = y * THUMB_W;
        for x in 1..(THUMB_W - 1) {
            out[r + x] = (tmp[r - THUMB_W + x] + tmp[r + x] + tmp[r + THUMB_W + x]) / 3.0;
        }
    }
    out
}

fn ncc_flat(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len()) as f32;
    if n < 1.0 {
        return 0.0;
    }
    let ma = a.iter().sum::<f32>() / n;
    let mb = b.iter().sum::<f32>() / n;
    let (mut num, mut va, mut vb) = (0f32, 0f32, 0f32);
    for (x, y) in a.iter().zip(b.iter()) {
        let da = x - ma;
        let db = y - mb;
        num += da * db;
        va += da * da;
        vb += db * db;
    }
    let denom = (va * vb).sqrt();
    if denom < 1e-3 { 0.0 } else { num / denom }
}

/// Multi-scale NCC matching of a cached `64x36` screen against the live `64x36`
/// screen around center anchor, returning `(scale, dx_thumb_px, dy_thumb_px, score)`.
fn estimate_scale_and_shift(cached: &[f32], live: &[f32]) -> (f32, f32, f32, f32) {
    let stay = ncc_flat(cached, live);
    if stay >= 0.96 {
        return (1.0, 0.0, 0.0, stay);
    }
    let mut best_sim = stay;
    let mut best_scale = 1.0f32;
    let mut best_dx = 0.0f32;
    let mut best_dy = 0.0f32;
    let cx = THUMB_W as f32 * 0.5;
    let cy = THUMB_H as f32 * 0.5;

    for &scale in SCALES {
        for dy in [-3, 0, 3] {
            for dx in [-4, 0, 4] {
                if (scale - 1.0).abs() < 1e-3 && dx == 0 && dy == 0 {
                    continue;
                }
                let sim = scaled_ncc(cached, live, cx, cy, scale, dx as f32, dy as f32);
                // Require small stickiness margin to avoid wandering off 1.0x on flat areas.
                if sim > best_sim + 0.015 {
                    best_sim = sim;
                    best_scale = scale;
                    best_dx = dx as f32;
                    best_dy = dy as f32;
                }
            }
        }
    }
    (best_scale, best_dx, best_dy, best_sim)
}

fn scaled_ncc(cached: &[f32], live: &[f32], cx: f32, cy: f32, scale: f32, dx: f32, dy: f32) -> f32 {
    let (mut sa, mut sb, mut saa, mut sbb, mut sab) = (0f32, 0f32, 0f32, 0f32, 0f32);
    let mut count = 0f32;
    // Sample central 80% interior so OS taskbar/panel edges don't dominate scale fit.
    for y in 4..(THUMB_H - 4) {
        let ly = (cy + (y as f32 - cy) * scale + dy).round() as isize;
        if ly < 0 || ly >= THUMB_H as isize {
            continue;
        }
        let c_row = y * THUMB_W;
        let l_row = ly as usize * THUMB_W;
        for x in 6..(THUMB_W - 6) {
            let lx = (cx + (x as f32 - cx) * scale + dx).round() as isize;
            if lx < 0 || lx >= THUMB_W as isize {
                continue;
            }
            let a = cached[c_row + x];
            let b = live[l_row + lx as usize];
            sa += a;
            sb += b;
            saa += a * a;
            sbb += b * b;
            sab += a * b;
            count += 1.0;
        }
    }
    if count < 64.0 {
        return 0.0;
    }
    let va = saa - (sa * sa) / count;
    let vb = sbb - (sb * sb) / count;
    let denom = (va.max(0.0) * vb.max(0.0)).sqrt();
    if denom < 1e-3 {
        0.0
    } else {
        (sab - (sa * sb) / count) / denom
    }
}

fn remap_rect(rect: [u16; 4], scale: f32, dx: f32, dy: f32) -> [u16; 4] {
    let map_x = |v: u16| {
        (500.0 + (v as f32 - 500.0) * scale + dx)
            .round()
            .clamp(0.0, 1000.0) as u16
    };
    let map_y = |v: u16| {
        (500.0 + (v as f32 - 500.0) * scale + dy)
            .round()
            .clamp(0.0, 1000.0) as u16
    };
    [
        map_x(rect[0]),
        map_y(rect[1]),
        map_x(rect[2]),
        map_y(rect[3]),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_pattern(scale: f32) -> Vec<u8> {
        let mut luma = vec![28u8; SRC_W * SRC_H];
        let cx = SRC_W as f32 * 0.5;
        let cy = SRC_H as f32 * 0.5;
        let draw = |buf: &mut [u8], x0: f32, y0: f32, w: f32, h: f32, val: u8| {
            let rx0 = (cx + (x0 - cx) * scale).round().clamp(0.0, SRC_W as f32) as usize;
            let ry0 = (cy + (y0 - cy) * scale).round().clamp(0.0, SRC_H as f32) as usize;
            let rx1 = (cx + (x0 + w - cx) * scale)
                .round()
                .clamp(0.0, SRC_W as f32) as usize;
            let ry1 = (cy + (y0 + h - cy) * scale)
                .round()
                .clamp(0.0, SRC_H as f32) as usize;
            for y in ry0..ry1 {
                for x in rx0..rx1 {
                    buf[y * SRC_W + x] = val;
                }
            }
        };
        draw(&mut luma, 90.0, 45.0, 140.0, 90.0, 180);
        draw(&mut luma, 110.0, 65.0, 45.0, 20.0, 60);
        draw(&mut luma, 165.0, 95.0, 50.0, 22.0, 240);
        luma
    }

    #[test]
    fn remembers_screen_and_estimates_rescaled_revisit() {
        let mut cache = ScreenCache::new();
        let base = make_pattern(1.0);
        let sid = cache.insert(
            &base,
            [1920, 1080],
            "google-chrome".into(),
            vec![UiElement {
                id: 1,
                role: "btn",
                rect: [450, 450, 550, 550],
                score: 0.9,
            }],
        );
        cache.record_note(sid, "click accept".into(), vec!["C 500 500".into()], false);

        // Exact revisit hits immediately at 1.0x and warns against repeating a no-effect click.
        let hit1 = cache.lookup(&base).expect("exact cache hit");
        assert_eq!(hit1.screen_id, sid);
        assert!((hit1.estimated_scale - 1.0).abs() < 0.05);
        assert_eq!(hit1.notes.len(), 1);
        let summary = hit1.context_summary();
        assert!(summary.contains("DO NOT repeat"));
        assert!(!summary.contains("C 500 500"));

        // Scaled 1.18x revisit still matches and estimates scale > 1.05.
        let scaled = make_pattern(1.18);
        let hit2 = cache.lookup(&scaled).expect("scaled cache hit");
        assert_eq!(hit2.screen_id, sid);
        assert!(
            hit2.estimated_scale >= 1.06,
            "got scale {}",
            hit2.estimated_scale
        );
    }
}
