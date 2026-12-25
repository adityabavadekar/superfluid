//! Premultiplied ARGB32 software renderer for the Superfluid HUD.

use crate::font::{TtfFont, glyph_5x7};

#[derive(Debug, Clone)]
pub struct HudState {
    pub status_text: String,
    pub status_thinking: bool,
    pub status_visible: bool,
    pub bubble_text: Option<String>,
    pub bubble_expires_s: f64,
    pub cursor_visible: bool,
    pub cursor_active: bool,
    pub draw_cursor_sprite: bool,
    pub cursor_x: f32,
    pub cursor_y: f32,
    pub target_x: f32,
    pub target_y: f32,
    pub cursor_hide_at_s: f64,
    pub ripples: Vec<(f32, f32, f64)>,
    pub drag_trail: Option<(f32, f32, f32, f32, f64)>,
}

impl Default for HudState {
    fn default() -> Self {
        Self {
            status_text: "Ready".into(),
            status_thinking: false,
            status_visible: true,
            bubble_text: None,
            bubble_expires_s: 0.0,
            cursor_visible: false,
            cursor_active: false,
            draw_cursor_sprite: std::env::var("SUPERFLUID_HUD_CURSOR")
                .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
                .unwrap_or(false),
            cursor_x: 0.5,
            cursor_y: 0.5,
            target_x: 0.5,
            target_y: 0.5,
            cursor_hide_at_s: 0.0,
            ripples: Vec::new(),
            drag_trail: None,
        }
    }
}

impl HudState {
    pub fn show_bulb(&self) -> bool {
        if self.status_thinking {
            return true;
        }
        let lower = self.status_text.trim().to_ascii_lowercase();
        !(lower.starts_with("ready") || lower.starts_with("stopped") || lower.is_empty())
    }

    pub fn tick(&mut self, now_s: f64) {
        if self.bubble_text.is_some() && now_s >= self.bubble_expires_s {
            self.bubble_text = None;
        }
        self.ripples.retain(|(_, _, t0)| now_s - *t0 < 0.52);
        if let Some((_, _, _, _, t0)) = self.drag_trail
            && now_s - t0 >= 0.85
        {
            self.drag_trail = None;
        }
        if self.cursor_visible {
            self.cursor_x += (self.target_x - self.cursor_x) * 0.68;
            self.cursor_y += (self.target_y - self.cursor_y) * 0.68;
            if (self.target_x - self.cursor_x).abs() < 0.0015 {
                self.cursor_x = self.target_x;
            }
            if (self.target_y - self.cursor_y).abs() < 0.0015 {
                self.cursor_y = self.target_y;
            }
            if !self.cursor_active && now_s >= self.cursor_hide_at_s && self.ripples.is_empty() {
                self.cursor_visible = false;
            }
        }
    }
}

const VECTOR_CURSOR_POLY: [(f32, f32); 7] = [
    (0.0, 0.0),
    (0.0, 21.0),
    (5.2, 16.0),
    (9.0, 23.2),
    (11.8, 21.8),
    (8.1, 14.6),
    (15.2, 14.6),
];

pub struct Canvas {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
    font: Option<TtfFont>,
}

impl Canvas {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            pixels: vec![0u8; width * height * 4],
            font: TtfFont::load_system(),
        }
    }

    pub fn clear(&mut self) {
        self.pixels.fill(0);
    }

    #[inline]
    pub fn blend_px(&mut self, x: i32, y: i32, r: u8, g: u8, b: u8, a: u8) {
        if x < 0 || y < 0 || (x as usize) >= self.width || (y as usize) >= self.height || a == 0 {
            return;
        }
        let idx = ((y as usize) * self.width + (x as usize)) * 4;
        let sa = a as u32;
        let inv = 255 - sa;
        let sr = (r as u32 * sa) / 255;
        let sg = (g as u32 * sa) / 255;
        let sb = (b as u32 * sa) / 255;
        let db = self.pixels[idx] as u32;
        let dg = self.pixels[idx + 1] as u32;
        let dr = self.pixels[idx + 2] as u32;
        let da = self.pixels[idx + 3] as u32;
        self.pixels[idx] = (sb + (db * inv) / 255).min(255) as u8;
        self.pixels[idx + 1] = (sg + (dg * inv) / 255).min(255) as u8;
        self.pixels[idx + 2] = (sr + (dr * inv) / 255).min(255) as u8;
        self.pixels[idx + 3] = (sa + (da * inv) / 255).min(255) as u8;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fill_rect(&mut self, x: i32, y: i32, w: i32, h: i32, r: u8, g: u8, b: u8, a: u8) {
        if w <= 0 || h <= 0 {
            return;
        }
        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = (x + w).min(self.width as i32);
        let y1 = (y + h).min(self.height as i32);
        for py in y0..y1 {
            for px in x0..x1 {
                self.blend_px(px, py, r, g, b, a);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn stroke_rect(
        &mut self,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        thick: i32,
        r: u8,
        g: u8,
        b: u8,
        a: u8,
    ) {
        self.fill_rect(x, y, w, thick, r, g, b, a);
        self.fill_rect(x, y + h - thick, w, thick, r, g, b, a);
        self.fill_rect(x, y + thick, thick, h - thick * 2, r, g, b, a);
        self.fill_rect(x + w - thick, y + thick, thick, h - thick * 2, r, g, b, a);
    }

    pub fn measure_text(&self, text: &str, px_size: f32) -> i32 {
        if let Some(font) = &self.font {
            font.measure_width(text, px_size)
        } else {
            (text.chars().count() as i32) * 10
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_text_crisp(
        &mut self,
        x: i32,
        y: i32,
        text: &str,
        px_size: f32,
        r: u8,
        g: u8,
        b: u8,
        a: u8,
    ) {
        if self.font.is_some() {
            let mut dots: Vec<(i32, i32, u8)> = Vec::with_capacity(text.len() * 24);
            if let Some(font) = &self.font {
                font.draw_glyphs(x, y, text, px_size, |px, py, cov| {
                    let ca = (cov * a as f32).round() as u8;
                    if ca > 0 {
                        dots.push((px, py, ca));
                    }
                });
            }
            for &(px, py, ca) in &dots {
                let sa = ((ca as u32 * 185) / 255) as u8;
                self.blend_px(px + 1, py + 1, 9, 6, 14, sa);
            }
            for &(px, py, ca) in &dots {
                self.blend_px(px, py, r, g, b, ca);
            }
            return;
        }
        self.draw_text_med(x, y + 1, text, r, g, b, a);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_text_med(&mut self, x: i32, y: i32, text: &str, r: u8, g: u8, b: u8, a: u8) {
        const X_SPAN: [(i32, i32); 5] = [(0, 2), (2, 1), (3, 2), (5, 1), (6, 2)];
        const Y_SPAN: [(i32, i32); 7] = [(0, 2), (2, 1), (3, 2), (5, 1), (6, 2), (8, 1), (9, 2)];
        let adv = 10i32;
        for (ci, ch) in text.chars().enumerate() {
            let glyph = glyph_5x7(ch);
            let gx = x + (ci as i32) * adv;
            for (ry, row_bits) in glyph.iter().enumerate() {
                let (yo, yh) = Y_SPAN[ry];
                for (rx, &(xo, xw)) in X_SPAN.iter().enumerate() {
                    if (row_bits >> (4 - rx)) & 1 != 0 {
                        self.fill_rect(gx + xo + 1, y + yo + 1, xw, yh, 9, 6, 14, a);
                        self.fill_rect(gx + xo, y + yo, xw, yh, r, g, b, a);
                    }
                }
            }
        }
    }

    fn draw_mc_panel(&mut self, x: i32, y: i32, w: i32, h: i32) {
        self.fill_rect(x - 2, y - 2, w + 4, h + 4, 9, 6, 14, 248);
        self.fill_rect(x, y, w, h, 16, 11, 24, 244);
        self.stroke_rect(x, y, w, h, 2, 76, 58, 122, 245);
        self.fill_rect(x + 2, y + 2, w - 4, 2, 126, 94, 214, 150);
    }

    pub fn render(&mut self, st: &HudState, now_s: f64) {
        self.clear();
        let w = self.width as i32;
        let h = self.height as i32;

        if st.status_visible && !st.status_text.is_empty() {
            let font_px = 14.0f32;
            let text_w = self.measure_text(&st.status_text, font_px);
            let show_bulb = st.show_bulb();
            let bulb_extra = if show_bulb { 16 } else { 0 };
            let pw = text_w + 20 + bulb_extra;
            let ph = 26;
            let px = (w - pw - 136).max(12);
            let py = 36;
            self.draw_mc_panel(px, py, pw, ph);
            self.draw_text_crisp(
                px + 10,
                py + 6,
                &st.status_text,
                font_px,
                248,
                250,
                252,
                255,
            );
            if show_bulb {
                let bx = px + 10 + text_w + 7;
                let by = py + 9;
                let (r, g, b) = if st.status_thinking {
                    (62, 224, 216)
                } else {
                    (74, 222, 128)
                };
                self.fill_rect(bx - 2, by - 2, 12, 12, r, g, b, 80);
                self.fill_rect(bx - 1, by - 1, 10, 10, 9, 6, 14, 255);
                self.fill_rect(bx, by, 8, 8, r, g, b, 255);
                self.fill_rect(bx + 1, by + 1, 2, 2, 255, 255, 255, 180);
            }
        }

        if let Some(txt) = st.bubble_text.as_deref()
            && !txt.is_empty()
        {
            self.render_markdown_bubble(txt, w, h);
        }

        if !st.cursor_visible || w <= 1 || h <= 1 {
            return;
        }
        let alpha_f = if !st.cursor_active && st.cursor_hide_at_s > 0.0 {
            let rem = st.cursor_hide_at_s - now_s;
            if rem < 0.35 {
                (rem / 0.35).clamp(0.0, 1.0) as f32
            } else {
                1.0
            }
        } else {
            1.0
        };
        let cx = st.cursor_x * (w - 1) as f32;
        let cy = st.cursor_y * (h - 1) as f32;

        if let Some((x1, y1, x2, y2, t0)) = st.drag_trail {
            let age = (now_s - t0) as f32;
            if age < 0.75 {
                let fade = (1.0 - age / 0.75).powf(1.5) * alpha_f;
                let sx = x1 * (w - 1) as f32;
                let sy = y1 * (h - 1) as f32;
                let ex = x2 * (w - 1) as f32;
                let ey = y2 * (h - 1) as f32;
                self.draw_aa_segment(sx, sy, ex, ey, 2.2, 56, 189, 248, (fade * 210.0) as u8);
                self.draw_aa_disc(sx, sy, 3.6, 56, 189, 248, (fade * 220.0) as u8);
                self.draw_aa_disc(ex, ey, 4.2, 167, 139, 250, (fade * 235.0) as u8);
            }
        }

        for &(rx, ry, t0) in &st.ripples {
            let age = (now_s - t0) as f32;
            if age < 0.45 {
                let prog = age / 0.45;
                let ease = 1.0 - (1.0 - prog).powi(3);
                let radius = 4.5 + ease * 22.0;
                let ring_a = ((1.0 - prog).powf(1.4) * alpha_f * 235.0) as u8;
                let px = rx * (w - 1) as f32;
                let py = ry * (h - 1) as f32;
                self.draw_aa_ring(
                    px,
                    py,
                    radius,
                    3.2,
                    9,
                    6,
                    14,
                    (ring_a as u32 * 130 / 255) as u8,
                );
                self.draw_aa_ring(px, py, radius, 1.8, 56, 189, 248, ring_a);
                if prog < 0.35 {
                    let dot_a = ((1.0 - prog / 0.35) * alpha_f * 240.0) as u8;
                    self.draw_aa_disc(px, py, 3.0, 248, 250, 252, dot_a);
                }
            }
        }

        if !st.draw_cursor_sprite {
            return;
        }

        self.draw_vector_cursor(cx, cy, alpha_f);
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_aa_disc(&mut self, cx: f32, cy: f32, r: f32, cr: u8, cg: u8, cb: u8, ca: u8) {
        if ca == 0 || r <= 0.0 {
            return;
        }
        let x0 = (cx - r - 1.5).floor() as i32;
        let x1 = (cx + r + 1.5).ceil() as i32;
        let y0 = (cy - r - 1.5).floor() as i32;
        let y1 = (cy + r + 1.5).ceil() as i32;
        for py in y0..=y1 {
            for px in x0..=x1 {
                let d = ((px as f32 + 0.5 - cx).hypot(py as f32 + 0.5 - cy)) - r;
                let cov = (0.5 - d).clamp(0.0, 1.0);
                if cov > 0.01 {
                    self.blend_px(px, py, cr, cg, cb, (cov * ca as f32).round() as u8);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_aa_ring(
        &mut self,
        cx: f32,
        cy: f32,
        r: f32,
        thick: f32,
        cr: u8,
        cg: u8,
        cb: u8,
        ca: u8,
    ) {
        if ca == 0 || r <= 0.0 {
            return;
        }
        let half_t = thick * 0.5;
        let pad = r + half_t + 1.5;
        let x0 = (cx - pad).floor() as i32;
        let x1 = (cx + pad).ceil() as i32;
        let y0 = (cy - pad).floor() as i32;
        let y1 = (cy + pad).ceil() as i32;
        for py in y0..=y1 {
            for px in x0..=x1 {
                let d = ((px as f32 + 0.5 - cx).hypot(py as f32 + 0.5 - cy) - r).abs() - half_t;
                let cov = (0.5 - d).clamp(0.0, 1.0);
                if cov > 0.01 {
                    self.blend_px(px, py, cr, cg, cb, (cov * ca as f32).round() as u8);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_aa_segment(
        &mut self,
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
        thick: f32,
        cr: u8,
        cg: u8,
        cb: u8,
        ca: u8,
    ) {
        if ca == 0 {
            return;
        }
        let half_t = thick * 0.5;
        let x0 = x1.min(x2).floor() as i32 - (half_t.ceil() as i32) - 2;
        let xm = x1.max(x2).ceil() as i32 + (half_t.ceil() as i32) + 2;
        let y0 = y1.min(y2).floor() as i32 - (half_t.ceil() as i32) - 2;
        let ym = y1.max(y2).ceil() as i32 + (half_t.ceil() as i32) + 2;
        for py in y0..=ym {
            for px in x0..=xm {
                let d = dist_to_segment(px as f32 + 0.5, py as f32 + 0.5, x1, y1, x2, y2) - half_t;
                let cov = (0.5 - d).clamp(0.0, 1.0);
                if cov > 0.01 {
                    self.blend_px(px, py, cr, cg, cb, (cov * ca as f32).round() as u8);
                }
            }
        }
    }

    /// Render a single inline-styled Markdown line (`**bold**`, `` `code` ``, `[label](url)`,
    /// and bare `https://...` URLs) starting at `(x, y)`.
    #[allow(clippy::too_many_arguments)]
    fn draw_md_inline(
        &mut self,
        x: i32,
        y: i32,
        text: &str,
        font_px: f32,
        default_rgb: (u8, u8, u8),
    ) {
        let mut cx = x;
        for span in parse_inline_spans(text) {
            match span {
                MdSpan::Plain(s) => {
                    self.draw_text_crisp(
                        cx,
                        y,
                        &s,
                        font_px,
                        default_rgb.0,
                        default_rgb.1,
                        default_rgb.2,
                        255,
                    );
                    cx += self.measure_text(&s, font_px);
                }
                MdSpan::Bold(s) => {
                    self.draw_text_crisp(cx, y, &s, font_px, 255, 255, 255, 255);
                    self.draw_text_crisp(cx + 1, y, &s, font_px, 255, 255, 255, 170);
                    cx += self.measure_text(&s, font_px) + 1;
                }
                MdSpan::Code(s) => {
                    let tw = self.measure_text(&s, font_px);
                    self.fill_rect(cx - 2, y - 1, tw + 6, (font_px as i32) + 4, 46, 38, 72, 230);
                    self.stroke_rect(
                        cx - 2,
                        y - 1,
                        tw + 6,
                        (font_px as i32) + 4,
                        1,
                        96,
                        80,
                        148,
                        190,
                    );
                    self.draw_text_crisp(cx + 1, y, &s, font_px, 224, 231, 255, 255);
                    cx += tw + 5;
                }
                MdSpan::Link(s) => {
                    self.draw_text_crisp(cx, y, &s, font_px, 125, 211, 252, 255);
                    cx += self.measure_text(&s, font_px);
                }
            }
        }
    }

    /// Measure display width of inline Markdown after stripping `**` / `` ` `` syntax markers.
    fn measure_md_inline(&self, text: &str, font_px: f32) -> i32 {
        let mut total = 0i32;
        for span in parse_inline_spans(text) {
            match span {
                MdSpan::Plain(s) | MdSpan::Link(s) => total += self.measure_text(&s, font_px),
                MdSpan::Bold(s) => total += self.measure_text(&s, font_px) + 1,
                MdSpan::Code(s) => total += self.measure_text(&s, font_px) + 5,
            }
        }
        total
    }

    /// Render the HUD speech/reply bubble with native Markdown support (pipe tables,
    /// headings, bullet/numbered lists, bold, inline code, and highlighted URLs).
    fn render_markdown_bubble(&mut self, txt: &str, w: i32, h: i32) {
        let blocks = parse_markdown_blocks(txt);
        let is_rich = blocks.len() > 1
            || blocks.iter().any(|b| {
                matches!(
                    b,
                    MdBlock::Table { .. } | MdBlock::Heading { .. } | MdBlock::Bullet { .. }
                )
            })
            || txt.contains('\n')
            || txt.contains("**")
            || txt.contains('`');

        // Compact single-line plain status bubble stays unobtrusively at the top bar.
        if !is_rich {
            let font_px = 14.0f32;
            let max_box_w = (w - 440).clamp(220, 560);
            let lines = wrap_lines_px(txt, max_box_w, 2, |s| self.measure_text(s, font_px));
            let longest_w = lines
                .iter()
                .map(|l| self.measure_text(l, font_px))
                .max()
                .unwrap_or(20);
            let line_h = 18;
            let bw = longest_w + 24;
            let bh = (lines.len() as i32) * line_h + 12;
            let bx = ((w - bw) / 2).max(12);
            let by = 36;
            self.draw_mc_panel(bx, by, bw, bh);
            for (li, line) in lines.iter().enumerate() {
                self.draw_text_crisp(
                    bx + 12,
                    by + 6 + (li as i32) * line_h,
                    line,
                    font_px,
                    248,
                    250,
                    252,
                    255,
                );
            }
            return;
        }

        let pad_x = 16i32;
        let pad_y = 14i32;
        let body_px = 13.5f32;
        let head_px = 15.5f32;
        let line_h = 18i32;
        let max_card_w = (w - 110).clamp(420, 1080);
        let max_inner_w = max_card_w - pad_x * 2;

        enum LaidBlock {
            Heading {
                lines: Vec<String>,
            },
            Bullet {
                marker: String,
                lines: Vec<String>,
            },
            Paragraph {
                lines: Vec<String>,
            },
            Table {
                col_widths: Vec<i32>,
                header_cells: Option<Vec<Vec<String>>>,
                header_h: i32,
                body_rows: Vec<(Vec<Vec<String>>, i32)>,
            },
        }

        let mut laid: Vec<LaidBlock> = Vec::with_capacity(blocks.len());
        let mut content_w = 0i32;
        let mut content_h = 0i32;

        for (bi, blk) in blocks.iter().enumerate() {
            if bi > 0 {
                content_h += 8;
            }
            match blk {
                MdBlock::Heading { text, .. } => {
                    let lines =
                        wrap_md_lines(text, max_inner_w, 3, |s| self.measure_md_inline(s, head_px));
                    for l in &lines {
                        content_w = content_w.max(self.measure_md_inline(l, head_px));
                    }
                    content_h += (lines.len() as i32) * 22 + 2;
                    laid.push(LaidBlock::Heading { lines });
                }
                MdBlock::Bullet { marker, text } => {
                    let indent = 22i32;
                    let lines = wrap_md_lines(text, (max_inner_w - indent).max(160), 4, |s| {
                        self.measure_md_inline(s, body_px)
                    });
                    for l in &lines {
                        content_w = content_w.max(indent + self.measure_md_inline(l, body_px));
                    }
                    content_h += (lines.len() as i32) * line_h + 2;
                    laid.push(LaidBlock::Bullet {
                        marker: marker.clone(),
                        lines,
                    });
                }
                MdBlock::Paragraph { text } => {
                    let lines =
                        wrap_md_lines(text, max_inner_w, 6, |s| self.measure_md_inline(s, body_px));
                    for l in &lines {
                        content_w = content_w.max(self.measure_md_inline(l, body_px));
                    }
                    content_h += (lines.len() as i32) * line_h + 2;
                    laid.push(LaidBlock::Paragraph { lines });
                }
                MdBlock::Table { headers, rows } => {
                    let ncols = headers
                        .as_ref()
                        .map_or(0, Vec::len)
                        .max(rows.iter().map(Vec::len).max().unwrap_or(0))
                        .max(1);
                    let cell_pad_x = 10i32;
                    let cell_pad_y = 6i32;

                    let mut nat_w = vec![64i32; ncols];
                    if let Some(hdrs) = headers {
                        for (ci, c) in hdrs.iter().enumerate().take(ncols) {
                            nat_w[ci] =
                                nat_w[ci].max(self.measure_md_inline(c, body_px) + cell_pad_x * 2);
                        }
                    }
                    for row in rows {
                        for (ci, c) in row.iter().enumerate().take(ncols) {
                            nat_w[ci] =
                                nat_w[ci].max(self.measure_md_inline(c, body_px) + cell_pad_x * 2);
                        }
                    }
                    let nat_sum: i32 = nat_w.iter().sum();
                    let col_widths = if nat_sum <= max_inner_w {
                        nat_w
                    } else {
                        let min_col = (max_inner_w / (ncols as i32 * 2)).clamp(84, 150);
                        let mut cw = vec![min_col; ncols];
                        let budget = (max_inner_w - min_col * (ncols as i32)).max(0);
                        let excess: Vec<i32> = nat_w
                            .iter()
                            .map(|&w0| (w0 - min_col).clamp(0, 460))
                            .collect();
                        let ex_sum: i32 = excess.iter().sum();
                        if ex_sum > 0 {
                            for ci in 0..ncols {
                                cw[ci] += (excess[ci] * budget) / ex_sum;
                            }
                        }
                        let used: i32 = cw.iter().sum();
                        if used < max_inner_w {
                            cw[ncols - 1] += max_inner_w - used;
                        }
                        cw
                    };
                    let tbl_w: i32 = col_widths.iter().sum();
                    content_w = content_w.max(tbl_w);

                    let mut tbl_h = 0i32;
                    let (header_cells, header_h) = if let Some(hdrs) = headers {
                        let mut wrapped = Vec::with_capacity(ncols);
                        let mut max_ln = 1usize;
                        for (ci, col_w) in col_widths.iter().enumerate() {
                            let cell_txt = hdrs.get(ci).map(String::as_str).unwrap_or("");
                            let wl = wrap_md_lines(
                                cell_txt,
                                (*col_w - cell_pad_x * 2).max(40),
                                2,
                                |s| self.measure_md_inline(s, body_px),
                            );
                            max_ln = max_ln.max(wl.len());
                            wrapped.push(wl);
                        }
                        let hh = (max_ln as i32) * line_h + cell_pad_y * 2;
                        tbl_h += hh;
                        (Some(wrapped), hh)
                    } else {
                        (None, 0)
                    };

                    let mut body_rows = Vec::with_capacity(rows.len());
                    for row in rows {
                        let mut wrapped = Vec::with_capacity(ncols);
                        let mut max_ln = 1usize;
                        for (ci, col_w) in col_widths.iter().enumerate() {
                            let cell_txt = row.get(ci).map(String::as_str).unwrap_or("");
                            let wl = wrap_md_lines(
                                cell_txt,
                                (*col_w - cell_pad_x * 2).max(40),
                                3,
                                |s| self.measure_md_inline(s, body_px),
                            );
                            max_ln = max_ln.max(wl.len());
                            wrapped.push(wl);
                        }
                        let rh = (max_ln as i32) * line_h + cell_pad_y * 2;
                        tbl_h += rh;
                        body_rows.push((wrapped, rh));
                    }
                    content_h += tbl_h + 2;
                    laid.push(LaidBlock::Table {
                        col_widths,
                        header_cells,
                        header_h,
                        body_rows,
                    });
                }
            }
        }

        let bw = (content_w + pad_x * 2).clamp(240, max_card_w);
        let bh = (content_h + pad_y * 2).min(h - 92);
        let bx = ((w - bw) / 2).max(12);
        // Sit cleanly below the top-right status pill (`py=36..62`) so large cards never collide.
        let by = 72;
        self.draw_mc_panel(bx, by, bw, bh);

        let mut cy = by + pad_y;
        let max_y = by + bh - pad_y + 2;
        for (bi, lb) in laid.into_iter().enumerate() {
            if bi > 0 {
                cy += 8;
            }
            if cy >= max_y {
                break;
            }
            match lb {
                LaidBlock::Heading { lines } => {
                    for line in lines {
                        if cy + 20 > max_y {
                            break;
                        }
                        self.draw_md_inline(bx + pad_x, cy, &line, head_px, (255, 255, 255));
                        self.draw_md_inline(bx + pad_x + 1, cy, &line, head_px, (255, 255, 255));
                        cy += 22;
                    }
                    self.fill_rect(bx + pad_x, cy - 2, bw - pad_x * 2, 1, 96, 80, 148, 120);
                    cy += 2;
                }
                LaidBlock::Bullet { marker, lines } => {
                    if marker == "•" {
                        self.fill_rect(bx + pad_x + 5, cy + 6, 4, 4, 167, 139, 250, 240);
                    } else {
                        self.draw_text_crisp(bx + pad_x, cy, &marker, body_px, 167, 139, 250, 240);
                    }
                    for line in lines {
                        if cy + line_h > max_y {
                            break;
                        }
                        self.draw_md_inline(bx + pad_x + 22, cy, &line, body_px, (241, 245, 249));
                        cy += line_h;
                    }
                    cy += 2;
                }
                LaidBlock::Paragraph { lines } => {
                    for line in lines {
                        if cy + line_h > max_y {
                            break;
                        }
                        self.draw_md_inline(bx + pad_x, cy, &line, body_px, (241, 245, 249));
                        cy += line_h;
                    }
                    cy += 2;
                }
                LaidBlock::Table {
                    col_widths,
                    header_cells,
                    header_h,
                    body_rows,
                } => {
                    let tx0 = bx + pad_x;
                    let tbl_w: i32 = col_widths.iter().sum();
                    let ty0 = cy;

                    if let Some(hcells) = header_cells
                        && cy + header_h <= max_y
                    {
                        self.fill_rect(tx0, cy, tbl_w, header_h, 34, 27, 56, 245);
                        let mut cx = tx0;
                        for (ci, lines) in hcells.iter().enumerate() {
                            for (li, l) in lines.iter().enumerate() {
                                self.draw_md_inline(
                                    cx + 10,
                                    cy + 6 + (li as i32) * line_h,
                                    l,
                                    body_px,
                                    (255, 255, 255),
                                );
                            }
                            cx += col_widths[ci];
                        }
                        cy += header_h;
                        self.fill_rect(tx0, cy - 1, tbl_w, 1, 118, 96, 178, 190);
                    }

                    for (ri, (rcells, rh)) in body_rows.iter().enumerate() {
                        if cy + *rh > max_y {
                            break;
                        }
                        if ri % 2 == 1 {
                            self.fill_rect(tx0, cy, tbl_w, *rh, 255, 255, 255, 11);
                        }
                        let mut cx = tx0;
                        for (ci, lines) in rcells.iter().enumerate() {
                            let is_url_col = lines.first().is_some_and(|l| {
                                let t = l.trim();
                                t.starts_with("https://") || t.starts_with("http://")
                            });
                            let cell_rgb = if is_url_col {
                                (125, 211, 252)
                            } else {
                                (241, 245, 249)
                            };
                            for (li, l) in lines.iter().enumerate() {
                                self.draw_md_inline(
                                    cx + 10,
                                    cy + 6 + (li as i32) * line_h,
                                    l,
                                    body_px,
                                    cell_rgb,
                                );
                            }
                            cx += col_widths[ci];
                        }
                        cy += *rh;
                        if ri + 1 < body_rows.len() {
                            self.fill_rect(tx0, cy - 1, tbl_w, 1, 88, 74, 134, 115);
                        }
                    }

                    let actual_h = (cy - ty0).max(0);
                    if actual_h > 0 {
                        self.stroke_rect(tx0, ty0, tbl_w, actual_h, 1, 96, 80, 148, 175);
                        let mut vx = tx0;
                        for cw in col_widths.iter().take(col_widths.len().saturating_sub(1)) {
                            vx += *cw;
                            self.fill_rect(vx, ty0 + 1, 1, actual_h - 2, 88, 74, 134, 110);
                        }
                    }
                    cy += 2;
                }
            }
        }
    }

    fn draw_vector_cursor(&mut self, cx: f32, cy: f32, alpha_f: f32) {
        let min_x = (cx - 5.0).floor() as i32;
        let max_x = (cx + 22.0).ceil() as i32;
        let min_y = (cy - 5.0).floor() as i32;
        let max_y = (cy + 30.0).ceil() as i32;

        for py in min_y..=max_y {
            for px in min_x..=max_x {
                let lx = (px as f32 + 0.5) - (cx + 1.2);
                let ly = (py as f32 + 0.5) - (cy + 2.0);
                let sd = polygon_sdf(lx, ly, &VECTOR_CURSOR_POLY) - 1.5;
                let shadow_cov = ((2.2 - sd) / 3.8).clamp(0.0, 1.0);
                if shadow_cov > 0.01 {
                    let a = (shadow_cov * shadow_cov * 95.0 * alpha_f).round() as u8;
                    self.blend_px(px, py, 5, 5, 10, a);
                }
            }
        }

        for py in min_y..=max_y {
            for px in min_x..=max_x {
                let lx = (px as f32 + 0.5) - cx;
                let ly = (py as f32 + 0.5) - cy;
                let sd = polygon_sdf(lx, ly, &VECTOR_CURSOR_POLY);
                let rim_cov = (1.55 - sd).clamp(0.0, 1.0);
                if rim_cov <= 0.01 {
                    continue;
                }
                let fill_cov = (0.35 - sd).clamp(0.0, 1.0);
                let grad = ((lx * 0.4 + ly * 0.6) / 22.0).clamp(0.0, 1.0);
                let fr = (38.0 - grad * 18.0) as u8;
                let fg = (32.0 - grad * 16.0) as u8;
                let fb = (62.0 - grad * 28.0) as u8;
                let r = (248.0 * (1.0 - fill_cov) + fr as f32 * fill_cov).round() as u8;
                let g = (250.0 * (1.0 - fill_cov) + fg as f32 * fill_cov).round() as u8;
                let b = (252.0 * (1.0 - fill_cov) + fb as f32 * fill_cov).round() as u8;
                let a = (rim_cov * 252.0 * alpha_f).round() as u8;
                self.blend_px(px, py, r, g, b, a);
            }
        }
    }
}

#[inline]
fn dist_to_segment(px: f32, py: f32, x1: f32, y1: f32, x2: f32, y2: f32) -> f32 {
    let dx = x2 - x1;
    let dy = y2 - y1;
    let len_sq = dx * dx + dy * dy;
    if len_sq <= 1e-6 {
        return (px - x1).hypot(py - y1);
    }
    let t = (((px - x1) * dx + (py - y1) * dy) / len_sq).clamp(0.0, 1.0);
    let proj_x = x1 + t * dx;
    let proj_y = y1 + t * dy;
    (px - proj_x).hypot(py - proj_y)
}

fn polygon_sdf(px: f32, py: f32, pts: &[(f32, f32)]) -> f32 {
    let n = pts.len();
    let mut min_d = f32::MAX;
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = pts[i];
        let (xj, yj) = pts[j];
        let d = dist_to_segment(px, py, xj, yj, xi, yi);
        if d < min_d {
            min_d = d;
        }
        let intersect =
            ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-9) + xi);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    if inside { -min_d } else { min_d }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum MdBlock {
    Heading {
        level: u8,
        text: String,
    },
    Table {
        headers: Option<Vec<String>>,
        rows: Vec<Vec<String>>,
    },
    Bullet {
        marker: String,
        text: String,
    },
    Paragraph {
        text: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum MdSpan {
    Plain(String),
    Bold(String),
    Code(String),
    Link(String),
}

fn is_pipe_row(line: &str) -> bool {
    let t = line.trim();
    t.starts_with('|') && t.matches('|').count() >= 2
}

fn is_md_separator_row(line: &str) -> bool {
    let t = line.trim();
    if !is_pipe_row(t) {
        return false;
    }
    let cells = split_pipe_cells(t);
    !cells.is_empty()
        && cells
            .iter()
            .all(|c| !c.is_empty() && c.chars().all(|ch| matches!(ch, '-' | ':' | ' ')))
}

fn split_pipe_cells(line: &str) -> Vec<String> {
    let inner = line.trim().trim_start_matches('|').trim_end_matches('|');
    inner.split('|').map(|c| c.trim().to_string()).collect()
}

fn parse_markdown_blocks(text: &str) -> Vec<MdBlock> {
    let raw_lines: Vec<&str> = text.lines().collect();
    let mut blocks = Vec::new();
    let mut i = 0usize;
    while i < raw_lines.len() {
        let trimmed = raw_lines[i].trim();
        if trimmed.is_empty() {
            i += 1;
            continue;
        }
        if is_pipe_row(trimmed) {
            let mut headers: Option<Vec<String>> = None;
            let mut rows: Vec<Vec<String>> = Vec::new();
            while i < raw_lines.len() && is_pipe_row(raw_lines[i]) {
                let row_line = raw_lines[i].trim();
                if is_md_separator_row(row_line) {
                    if headers.is_none() && rows.len() == 1 {
                        headers = Some(rows.remove(0));
                    }
                } else {
                    let cells = split_pipe_cells(row_line);
                    if !cells.is_empty() {
                        rows.push(cells);
                    }
                }
                i += 1;
            }
            if headers.is_some() || !rows.is_empty() {
                blocks.push(MdBlock::Table { headers, rows });
            }
            continue;
        }
        if let Some(rest) = trimmed
            .strip_prefix("### ")
            .or_else(|| trimmed.strip_prefix("## "))
            .or_else(|| trimmed.strip_prefix("# "))
        {
            let level = trimmed.chars().take_while(|&c| c == '#').count() as u8;
            blocks.push(MdBlock::Heading {
                level,
                text: rest.trim().to_string(),
            });
            i += 1;
            continue;
        }
        if let Some(rest) = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
            .or_else(|| trimmed.strip_prefix("• "))
        {
            blocks.push(MdBlock::Bullet {
                marker: "•".to_string(),
                text: rest.trim().to_string(),
            });
            i += 1;
            continue;
        }
        if let Some(dot) = trimmed.find(". ")
            && (1..=3).contains(&dot)
            && trimmed[..dot].chars().all(|c| c.is_ascii_digit())
        {
            blocks.push(MdBlock::Bullet {
                marker: trimmed[..=dot].to_string(),
                text: trimmed[dot + 2..].trim().to_string(),
            });
            i += 1;
            continue;
        }
        blocks.push(MdBlock::Paragraph {
            text: trimmed.to_string(),
        });
        i += 1;
    }
    blocks
}

fn parse_inline_spans(text: &str) -> Vec<MdSpan> {
    let mut out = Vec::new();
    let mut plain = String::new();
    let flush_plain = |buf: &mut String, out: &mut Vec<MdSpan>| {
        if !buf.is_empty() {
            out.push(MdSpan::Plain(std::mem::take(buf)));
        }
    };
    let mut i = 0usize;
    while i < text.len() {
        let rest = &text[i..];
        if let Some(after) = rest.strip_prefix("**")
            && let Some(end) = after.find("**")
            && end > 0
        {
            flush_plain(&mut plain, &mut out);
            out.push(MdSpan::Bold(after[..end].to_string()));
            i += 2 + end + 2;
            continue;
        }
        if let Some(after) = rest.strip_prefix('`')
            && let Some(end) = after.find('`')
            && end > 0
        {
            flush_plain(&mut plain, &mut out);
            out.push(MdSpan::Code(after[..end].to_string()));
            i += 1 + end + 1;
            continue;
        }
        if let Some(after) = rest.strip_prefix('[')
            && let Some(mid) = after.find("](")
            && let Some(end) = after[mid + 2..].find(')')
        {
            let label = &after[..mid];
            let url = &after[mid + 2..mid + 2 + end];
            flush_plain(&mut plain, &mut out);
            let shown = if label.is_empty() { url } else { label };
            out.push(MdSpan::Link(shown.to_string()));
            i += 1 + mid + 2 + end + 1;
            continue;
        }
        if rest.starts_with("https://") || rest.starts_with("http://") {
            let end = rest
                .find(|c: char| c.is_whitespace() || matches!(c, ')' | ']' | ',' | ';'))
                .unwrap_or(rest.len());
            flush_plain(&mut plain, &mut out);
            out.push(MdSpan::Link(rest[..end].to_string()));
            i += end;
            continue;
        }
        let ch = rest.chars().next().unwrap();
        plain.push(ch);
        i += ch.len_utf8();
    }
    flush_plain(&mut plain, &mut out);
    out
}

fn wrap_md_lines<F>(text: &str, max_width_px: i32, max_lines: usize, mut measure: F) -> Vec<String>
where
    F: FnMut(&str) -> i32,
{
    let mut lines = Vec::new();
    let mut cur = String::new();
    for word in text.split_whitespace() {
        let candidate = if cur.is_empty() {
            word.to_string()
        } else {
            format!("{cur} {word}")
        };
        if !cur.is_empty() && measure(&candidate) > max_width_px {
            lines.push(std::mem::take(&mut cur));
            if lines.len() >= max_lines {
                return lines;
            }
            cur.push_str(word);
        } else {
            cur = candidate;
        }
        while measure(&cur) > max_width_px && cur.chars().count() > 8 {
            let mut split_idx = 0usize;
            for (bi, ch) in cur.char_indices() {
                let next_end = bi + ch.len_utf8();
                if measure(&cur[..next_end]) > max_width_px {
                    break;
                }
                split_idx = next_end;
            }
            if split_idx == 0 {
                break;
            }
            let head = cur[..split_idx].to_string();
            let tail = cur[split_idx..].to_string();
            lines.push(head);
            if lines.len() >= max_lines {
                return lines;
            }
            cur = tail;
        }
    }
    if !cur.is_empty() && lines.len() < max_lines {
        lines.push(cur);
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

fn wrap_lines_px<F>(text: &str, max_width_px: i32, max_lines: usize, mut measure: F) -> Vec<String>
where
    F: FnMut(&str) -> i32,
{
    let mut lines = Vec::new();
    'outer: for raw_line in text.lines() {
        let mut cur = String::new();
        for word in raw_line.split_whitespace() {
            let candidate = if cur.is_empty() {
                word.to_string()
            } else {
                format!("{cur} {word}")
            };
            if !cur.is_empty() && measure(&candidate) > max_width_px {
                lines.push(std::mem::take(&mut cur));
                if lines.len() >= max_lines {
                    break 'outer;
                }
                cur.push_str(word);
            } else {
                cur = candidate;
            }
        }
        if !cur.is_empty() {
            lines.push(cur);
            if lines.len() >= max_lines {
                break;
            }
        }
    }
    if lines.is_empty() {
        lines.push(text.chars().take(60).collect());
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bulb_hidden_on_ready_and_lit_when_active() {
        let mut st = HudState::default();
        assert!(!st.show_bulb(), "Ready must hide colored bulb");
        st.status_text = "Stopped (2x Esc)".into();
        assert!(!st.show_bulb());
        st.status_text = "Thinking".into();
        st.status_thinking = true;
        assert!(st.show_bulb());
        st.status_text = "Listening".into();
        st.status_thinking = false;
        assert!(st.show_bulb());
    }

    #[test]
    fn renders_top_strip_status_bubble_and_cursor_pixels() {
        let mut st = HudState {
            status_text: "Thinking".into(),
            status_thinking: true,
            status_visible: true,
            bubble_text: Some("Opening buses...".into()),
            bubble_expires_s: 10.0,
            cursor_visible: true,
            cursor_active: true,
            draw_cursor_sprite: true,
            cursor_x: 0.5,
            cursor_y: 0.5,
            target_x: 0.5,
            target_y: 0.5,
            ..Default::default()
        };
        st.ripples.push((0.5, 0.5, 0.1));
        let mut canvas = Canvas::new(640, 360);
        canvas.render(&st, 0.2);
        let center_a = canvas.pixels[(180 * 640 + 320) * 4 + 3];
        assert!(center_a > 100, "cursor pixel at center must be rendered");
        assert_eq!(canvas.pixels[(340 * 640 + 20) * 4 + 3], 0);
    }

    #[test]
    fn renders_markdown_tables_headings_bullets_and_inline_styles() {
        let md = "\
## Build Verification Matrix
| Package | Metric | Reference |
|---|---|---|
| Alpha Core | **14.2 ms** (`P50`) | https://example.org/docs/alpha-core |
| Beta Worker | **99.4%** uptime | https://example.org/status/beta?region=eu-west&window=7d&format=compact |
| Gamma Bridge | Zero dropped frames across a 12-hour soak test with mixed load | https://example.org/reports/gamma-bridge |
- Verified **table wrapping**, `inline code`, and URLs cleanly.
1. Checked ordered list marker alignment.";

        let blocks = parse_markdown_blocks(md);
        assert_eq!(blocks.len(), 4);
        assert!(matches!(blocks[0], MdBlock::Heading { level: 2, .. }));
        match &blocks[1] {
            MdBlock::Table { headers, rows } => {
                assert_eq!(headers.as_ref().map(Vec::len), Some(3));
                assert_eq!(rows.len(), 3);
            }
            other => panic!("expected Table block, got {other:?}"),
        }
        assert!(matches!(blocks[2], MdBlock::Bullet { .. }));
        assert!(matches!(blocks[3], MdBlock::Bullet { .. }));

        let spans = parse_inline_spans("Check **Alpha** (`v1.0`) at https://example.org");
        assert!(spans.contains(&MdSpan::Bold("Alpha".into())));
        assert!(spans.contains(&MdSpan::Code("v1.0".into())));
        assert!(spans.contains(&MdSpan::Link("https://example.org".into())));

        let mut canvas = Canvas::new(1280, 800);
        let st = HudState {
            status_text: "Ready".into(),
            bubble_text: Some(md.into()),
            bubble_expires_s: 100.0,
            ..Default::default()
        };
        canvas.render(&st, 1.0);
        let lit = canvas.pixels.chunks_exact(4).filter(|p| p[3] > 0).count();
        assert!(
            lit > 40_000,
            "expected rich Markdown table card pixels, got {lit}"
        );

        if let Ok(out_path) = std::env::var("SUPERFLUID_HUD_MD_OUT") {
            std::fs::write(&out_path, &canvas.pixels).unwrap();
        }
    }
}
