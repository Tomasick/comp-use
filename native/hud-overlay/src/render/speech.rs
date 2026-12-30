//! Renders the Option C Dynamic Soft-Glass Capsule with horizontal unfurl and human-paced streaming.

use cosmic_text::{
    Attrs, Buffer, Color as TextColor, Family, FontSystem, Metrics, Shaping, SwashCache, Wrap,
};
use tiny_skia::{
    Color, FillRule, GradientStop, LineCap, LinearGradient, Paint, Path, PathBuilder, Pixmap,
    Point, SpreadMode, Stroke, Transform,
};

use crate::render::{blit_premultiplied_bgra, DamageRect, COLOR_MUTED};
use crate::state::{HudState, SpeechPhase, MAX_SPEECH_WIDTH};

const MAX_SPEECH_HEIGHT: f32 = 280.0;
const BODY_FONT_PX: f32 = 17.5;
const BODY_LINE_PX: f32 = 25.0;
const REASON_FONT_PX: f32 = 12.5;
const REASON_LINE_PX: f32 = 17.5;
const PAD_X: f32 = 24.0;
const PAD_Y: f32 = 15.0;
const SHADOW_BLEED: f32 = 18.0;
const CAPSULE_MIN_W: f32 = 58.0;
const OPTICAL_RED: (u8, u8, u8) = (0xFF, 0x45, 0x00);

fn build_rounded_rect(x: f32, y: f32, w: f32, h: f32, radius: f32) -> Option<Path> {
    let r = radius.clamp(0.0, w.min(h) * 0.5);
    let k = r * 0.552_284_8;
    let mut pb = PathBuilder::new();
    pb.move_to(x + r, y);
    pb.line_to(x + w - r, y);
    pb.cubic_to(x + w - r + k, y, x + w, y + r - k, x + w, y + r);
    pb.line_to(x + w, y + h - r);
    pb.cubic_to(x + w, y + h - r + k, x + w - r + k, y + h, x + w - r, y + h);
    pb.line_to(x + r, y + h);
    pb.cubic_to(x + r - k, y + h, x, y + h - r + k, x, y + h - r);
    pb.line_to(x, y + r);
    pb.cubic_to(x, y + r - k, x + r - k, y, x + r, y);
    pb.close();
    pb.finish()
}

pub struct SpeechRenderer {
    font_system: FontSystem,
    swash_cache: SwashCache,
}

impl SpeechRenderer {
    pub fn new() -> Self {
        Self { font_system: FontSystem::new(), swash_cache: SwashCache::new() }
    }

    fn layout_buffer(
        &mut self,
        text: &str,
        font_px: f32,
        line_px: f32,
        max_w: f32,
    ) -> (Buffer, f32, f32, f32) {
        let mut buf = Buffer::new(&mut self.font_system, Metrics::new(font_px, line_px));
        buf.set_wrap(&mut self.font_system, Wrap::WordOrGlyph);
        buf.set_size(&mut self.font_system, Some(max_w), None);
        let attrs = Attrs::new().family(Family::SansSerif);
        buf.set_text(&mut self.font_system, text, attrs, Shaping::Advanced);
        buf.shape_until_scroll(&mut self.font_system, false);

        let mut max_line_w: f32 = 0.0;
        let mut last_line_w: f32 = 0.0;
        let mut lines = 0usize;
        for run in buf.layout_runs() {
            max_line_w = max_line_w.max(run.line_w);
            last_line_w = run.line_w;
            lines += 1;
        }
        let total_h = (lines.max(1) as f32) * line_px;
        (buf, max_line_w.min(max_w), total_h, last_line_w.min(max_w))
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_buffer_with_shadow(
        &mut self,
        pm: &mut Pixmap,
        buf: &Buffer,
        ox: f32,
        oy: f32,
        clip_left: f32,
        clip_right: f32,
        clip_top: f32,
        clip_bot: f32,
        fade_top_px: f32,
        color_rgb: (u8, u8, u8),
        base_alpha: f32,
        shadow_dy: f32,
    ) {
        let pw = pm.width() as i32;
        let ph = pm.height() as i32;
        let data = pm.data_mut();
        let draw_pass = |fs: &mut FontSystem,
                         sc: &mut SwashCache,
                         data: &mut [u8],
                         dx: i32,
                         dy: i32,
                         rgb: (u8, u8, u8),
                         alpha_mul: f32| {
            let tc = TextColor::rgba(rgb.0, rgb.1, rgb.2, (alpha_mul.clamp(0.0, 1.0) * 255.0) as u8);
            buf.draw(fs, sc, tc, |x, y, _w, _h, col| {
                let px = (ox as i32 + x + dx) as f32;
                let py = (oy as i32 + y + dy) as f32;
                if px < clip_left
                    || px >= clip_right
                    || py < clip_top
                    || py >= clip_bot
                    || px < 0.0
                    || py < 0.0
                    || px >= pw as f32
                    || py >= ph as f32
                {
                    return;
                }
                let fade = if fade_top_px > 0.0 && py < clip_top + fade_top_px {
                    ((py - clip_top) / fade_top_px).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let sa = (col.a() as f32 * fade).round().clamp(0.0, 255.0) as u32;
                if sa == 0 {
                    return;
                }
                let sr = (col.r() as u32 * sa + 127) / 255;
                let sg = (col.g() as u32 * sa + 127) / 255;
                let sb = (col.b() as u32 * sa + 127) / 255;
                let idx = (py as usize * pw as usize + px as usize) * 4;
                let inv = 255 - sa;
                data[idx] = (sr + (data[idx] as u32 * inv + 127) / 255).min(255) as u8;
                data[idx + 1] = (sg + (data[idx + 1] as u32 * inv + 127) / 255).min(255) as u8;
                data[idx + 2] = (sb + (data[idx + 2] as u32 * inv + 127) / 255).min(255) as u8;
                data[idx + 3] = (sa + (data[idx + 3] as u32 * inv + 127) / 255).min(255) as u8;
            });
        };
        draw_pass(
            &mut self.font_system,
            &mut self.swash_cache,
            data,
            0,
            shadow_dy.round() as i32,
            (0, 0, 0),
            base_alpha * 0.88,
        );
        draw_pass(&mut self.font_system, &mut self.swash_cache, data, 0, 0, color_rgb, base_alpha);
    }

    pub fn draw_speech(
        &mut self,
        state: &mut HudState,
        scale: f32,
        dst: &mut [u8],
        dst_w: usize,
        dst_h: usize,
    ) -> Option<DamageRect> {
        let (phase_alpha, expand_t) = match state.speech_phase {
            SpeechPhase::Hidden => return None,
            SpeechPhase::Unfolding(t) => {
                let c = t.clamp(0.0, 1.0);
                (c.powf(0.75), c)
            }
            SpeechPhase::Streaming | SpeechPhase::Holding => (1.0, 1.0),
            SpeechPhase::Collapsing(t) => {
                let c = (1.0 - t).clamp(0.0, 1.0);
                (c, c)
            }
        };
        let visible_body = state.visible_output_text().to_string();
        let has_reason = state.show_reasoning && !state.reasoning_text.is_empty();
        if phase_alpha <= 0.02 || (visible_body.is_empty() && !has_reason && !state.is_revealing_text()) {
            return None;
        }

        let max_inner_w = (MAX_SPEECH_WIDTH - PAD_X * 2.0) * scale;
        let reason_opt = if has_reason {
            let trimmed: String = state
                .reasoning_text
                .lines()
                .rev()
                .take(2)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect::<Vec<_>>()
                .join("\n");
            Some(self.layout_buffer(&trimmed, REASON_FONT_PX * scale, REASON_LINE_PX * scale, max_inner_w))
        } else {
            None
        };
        let body_opt = if !visible_body.is_empty() {
            Some(self.layout_buffer(&visible_body, BODY_FONT_PX * scale, BODY_LINE_PX * scale, max_inner_w))
        } else {
            None
        };

        let rw = reason_opt.as_ref().map(|(_, w, _, _)| *w).unwrap_or(0.0);
        let rh = reason_opt
            .as_ref()
            .map(|(_, _, h, _)| (*h).min(REASON_LINE_PX * scale * 2.0))
            .unwrap_or(0.0);
        let gap = if reason_opt.is_some() && body_opt.is_some() { 6.0 * scale } else { 0.0 };
        let bw = body_opt.as_ref().map(|(_, w, _, _)| *w).unwrap_or(0.0);
        let bh_full = body_opt.as_ref().map(|(_, _, h, _)| *h).unwrap_or(BODY_LINE_PX * scale);
        let max_body_h = (MAX_SPEECH_HEIGHT - PAD_Y * 2.0) * scale - rh - gap;
        let bh_vis = bh_full.min(max_body_h.max(BODY_LINE_PX * scale));

        // Always reserve caret room so Streaming -> Holding never shifts capsule width.
        let caret_room = 10.0 * scale;
        let box_w_log = ((rw.max(bw + caret_room)) / scale + PAD_X * 2.0)
            .clamp(CAPSULE_MIN_W, MAX_SPEECH_WIDTH);
        let box_h_log = ((rh + gap + bh_vis) / scale + PAD_Y * 2.0).clamp(48.0, MAX_SPEECH_HEIGHT);
        let rect = state.speech_box_rect(box_w_log, box_h_log);

        let bleed = SHADOW_BLEED * scale;
        let full_w_px = rect.w * scale;
        let full_h_px = rect.h * scale;
        let min_w_px = (CAPSULE_MIN_W * scale).min(full_w_px);
        let draw_w_px = min_w_px + (full_w_px - min_w_px) * expand_t;
        let draw_h_px = full_h_px * (0.72 + 0.28 * expand_t);
        let on_right = state.speech_is_on_right();
        let cap_x = if on_right { bleed } else { bleed + (full_w_px - draw_w_px) };
        let cap_y = bleed + (full_h_px - draw_h_px) * 0.5;
        let radius = (draw_h_px * 0.5).min(30.0 * scale);

        let pw = (full_w_px + bleed * 2.0).ceil().max(1.0) as u32;
        let ph = (full_h_px + bleed * 2.0).ceil().max(1.0) as u32;
        let mut pm = Pixmap::new(pw, ph)?;

        // 1. Airy soft layered outer drop shadow
        for (expand, oy_off, sh_a) in [(8.0, 3.5, 0.04), (4.0, 2.0, 0.06), (1.5, 1.0, 0.09)] {
            let ex = expand * scale;
            if let Some(p) = build_rounded_rect(
                cap_x - ex,
                cap_y - ex + oy_off * scale,
                draw_w_px + ex * 2.0,
                draw_h_px + ex * 2.0,
                radius + ex,
            ) {
                let mut sp = Paint::default();
                sp.set_color(Color::from_rgba8(5, 7, 11, (sh_a * phase_alpha * 255.0) as u8));
                sp.anti_alias = true;
                pm.fill_path(&p, &sp, FillRule::Winding, Transform::identity(), None);
            }
        }

        // 2. Translucent frosted Soft-Glass capsule body (~42-52% opacity)
        if let Some(cap_path) = build_rounded_rect(cap_x, cap_y, draw_w_px, draw_h_px, radius) {
            if let Some(grad) = LinearGradient::new(
                Point::from_xy(cap_x, cap_y),
                Point::from_xy(cap_x, cap_y + draw_h_px),
                vec![
                    GradientStop::new(0.0, Color::from_rgba8(32, 37, 48, (0.42 * phase_alpha * 255.0) as u8)),
                    GradientStop::new(0.55, Color::from_rgba8(18, 22, 30, (0.48 * phase_alpha * 255.0) as u8)),
                    GradientStop::new(1.0, Color::from_rgba8(12, 14, 20, (0.52 * phase_alpha * 255.0) as u8)),
                ],
                SpreadMode::Pad,
                Transform::identity(),
            ) {
                let fill = Paint { shader: grad, anti_alias: true, ..Paint::default() };
                pm.fill_path(&cap_path, &fill, FillRule::Winding, Transform::identity(), None);
            }

            // 3. Top specular sheen + subtle bottom glass bounce
            if let Some(sheen_grad) = LinearGradient::new(
                Point::from_xy(cap_x, cap_y),
                Point::from_xy(cap_x, cap_y + draw_h_px * 0.42),
                vec![
                    GradientStop::new(0.0, Color::from_rgba8(255, 255, 255, (0.14 * phase_alpha * 255.0) as u8)),
                    GradientStop::new(1.0, Color::from_rgba8(255, 255, 255, 0)),
                ],
                SpreadMode::Pad,
                Transform::identity(),
            ) {
                let sheen = Paint { shader: sheen_grad, anti_alias: true, ..Paint::default() };
                pm.fill_path(&cap_path, &sheen, FillRule::Winding, Transform::identity(), None);
            }
            if let Some(bounce_grad) = LinearGradient::new(
                Point::from_xy(cap_x, cap_y + draw_h_px * 0.75),
                Point::from_xy(cap_x, cap_y + draw_h_px),
                vec![
                    GradientStop::new(0.0, Color::from_rgba8(220, 228, 240, 0)),
                    GradientStop::new(1.0, Color::from_rgba8(220, 228, 240, (0.05 * phase_alpha * 255.0) as u8)),
                ],
                SpreadMode::Pad,
                Transform::identity(),
            ) {
                let bounce = Paint { shader: bounce_grad, anti_alias: true, ..Paint::default() };
                pm.fill_path(&cap_path, &bounce, FillRule::Winding, Transform::identity(), None);
            }

            // 4. Luminous double-bevel glass rim (dark contrast hairline + bright inner highlight)
            let mut outer_p = Paint::default();
            outer_p.set_color(Color::from_rgba8(0, 0, 0, (0.24 * phase_alpha * 255.0) as u8));
            outer_p.anti_alias = true;
            let outer_st = Stroke { width: (1.8 * scale).max(1.4), ..Stroke::default() };
            pm.stroke_path(&cap_path, &outer_p, &outer_st, Transform::identity(), None);

            if let Some(rim_grad) = LinearGradient::new(
                Point::from_xy(cap_x, cap_y),
                Point::from_xy(cap_x, cap_y + draw_h_px),
                vec![
                    GradientStop::new(0.0, Color::from_rgba8(255, 255, 255, (0.34 * phase_alpha * 255.0) as u8)),
                    GradientStop::new(1.0, Color::from_rgba8(255, 255, 255, (0.10 * phase_alpha * 255.0) as u8)),
                ],
                SpreadMode::Pad,
                Transform::identity(),
            ) {
                let rim = Paint { shader: rim_grad, anti_alias: true, ..Paint::default() };
                let st = Stroke { width: (1.05 * scale).max(0.9), ..Stroke::default() };
                pm.stroke_path(&cap_path, &rim, &st, Transform::identity(), None);
            }
        }

        // 5. Clipped text + blinking vermilion caret
        let clip_left = cap_x + 12.0 * scale;
        let clip_right = (cap_x + draw_w_px - 10.0 * scale).max(clip_left);
        let inner_x = bleed + PAD_X * scale;
        let mut cursor_y = bleed + PAD_Y * scale;
        let clip_top = (cap_y + 6.0 * scale).max(cursor_y);
        let clip_bot = (cap_y + draw_h_px - 6.0 * scale).max(clip_top);
        let shadow_dy = (1.0 * scale).max(1.0);

        if let Some((rbuf, _, _, _)) = reason_opt {
            self.draw_buffer_with_shadow(
                &mut pm,
                &rbuf,
                inner_x,
                cursor_y,
                clip_left,
                clip_right,
                clip_top,
                (cursor_y + rh).min(clip_bot),
                0.0,
                COLOR_MUTED,
                phase_alpha * 0.65,
                shadow_dy,
            );
            cursor_y += rh + gap;
        }
        let mut caret_xy: Option<(f32, f32)> = None;
        if let Some((bbuf, _, _, last_w)) = body_opt {
            let overflow = (bh_full - bh_vis).max(0.0);
            let fade_top = if overflow > 1.0 { 26.0 * scale } else { 0.0 };
            self.draw_buffer_with_shadow(
                &mut pm,
                &bbuf,
                inner_x,
                cursor_y - overflow,
                clip_left,
                clip_right,
                cursor_y.max(clip_top),
                clip_bot,
                fade_top,
                (0xF7, 0xF6, 0xF2),
                phase_alpha,
                shadow_dy,
            );
            let vis_lines = (bh_vis / (BODY_LINE_PX * scale)).ceil().max(1.0);
            caret_xy = Some((
                inner_x + last_w + 4.0 * scale,
                cursor_y + (vis_lines - 1.0) * (BODY_LINE_PX * scale) + 4.0 * scale,
            ));
        }

        // Vermilion blinking caret while unfolding/streaming/revealing
        let show_caret = state.is_revealing_text()
            || matches!(state.speech_phase, SpeechPhase::Unfolding(_) | SpeechPhase::Streaming);
        if show_caret {
            let pulse = 0.40 + 0.60 * (0.5 + 0.5 * (state.caret_blink_phase * std::f32::consts::TAU).cos());
            let (cx, cy) = caret_xy.unwrap_or((inner_x, cursor_y + 4.0 * scale));
            if cx >= clip_left && cx <= clip_right {
                let mut pb = PathBuilder::new();
                pb.move_to(cx, cy);
                pb.line_to(cx, cy + 16.5 * scale);
                if let Some(path) = pb.finish() {
                    let mut cp = Paint::default();
                    cp.set_color(Color::from_rgba8(
                        OPTICAL_RED.0,
                        OPTICAL_RED.1,
                        OPTICAL_RED.2,
                        (pulse * phase_alpha * 255.0) as u8,
                    ));
                    cp.anti_alias = true;
                    let st = Stroke {
                        width: (1.7 * scale).max(1.2),
                        line_cap: LineCap::Round,
                        ..Stroke::default()
                    };
                    pm.stroke_path(&path, &cp, &st, Transform::identity(), None);
                }
            }
        }

        let ox = (rect.x * scale - bleed).round() as i32;
        let oy = (rect.y * scale - bleed).round() as i32;
        blit_premultiplied_bgra(dst, dst_w, dst_h, &pm, ox, oy)
    }
}
