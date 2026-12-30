//! Renders the enlarged 38px frosted-glass optical cursor, motion trail, anticipation ring, and states.

use tiny_skia::{
    Color, FillRule, GradientStop, LineCap, LineJoin, LinearGradient, Paint, Path, PathBuilder,
    Pixmap, Point, RadialGradient, Rect as SkRect, SpreadMode, Stroke, Transform,
};

use crate::render::{blit_premultiplied_bgra, union_opt, DamageRect, COLOR_PRIMARY};
use crate::state::{CursorMode, HudState};

const OPTICAL_RED: (u8, u8, u8) = (0xFF, 0x45, 0x00);

fn paint_rgba(rgb: (u8, u8, u8), alpha: f32) -> Paint<'static> {
    let mut p = Paint::default();
    p.set_color(Color::from_rgba8(rgb.0, rgb.1, rgb.2, (alpha.clamp(0.0, 1.0) * 255.0) as u8));
    p.anti_alias = true;
    p
}

fn draw_line(pm: &mut Pixmap, x0: f32, y0: f32, x1: f32, y1: f32, w: f32, paint: &Paint) {
    let mut pb = PathBuilder::new();
    pb.move_to(x0, y0);
    pb.line_to(x1, y1);
    if let Some(path) = pb.finish() {
        let stroke = Stroke { width: w, line_cap: LineCap::Round, ..Stroke::default() };
        pm.stroke_path(&path, paint, &stroke, Transform::identity(), None);
    }
}

const CURSOR_ANGLE_RAD: f32 = -28.0 * std::f32::consts::PI / 180.0;

fn rot_pt(hx: f32, hy: f32, lx: f32, ly: f32, k: f32) -> (f32, f32) {
    let (s, c) = CURSOR_ANGLE_RAD.sin_cos();
    (hx + (lx * c - ly * s) * k, hy + (lx * s + ly * c) * k)
}

fn build_cursor_arrow(hx: f32, hy: f32, k: f32) -> Option<Path> {
    // Mathematically symmetric 38px optical dart + centered rounded stem rotated -28° around tip (hx, hy).
    let p = |x: f32, y: f32| rot_pt(hx, hy, x, y, k);
    let mut pb = PathBuilder::new();
    let (tx, ty) = p(0.0, 0.0);
    pb.move_to(tx, ty);
    let (rx1, ry1) = p(13.0, 21.8);
    let (rcx, rcy) = p(14.4, 24.4);
    let (rx2, ry2) = p(11.4, 23.8);
    pb.line_to(rx1, ry1);
    pb.quad_to(rcx, rcy, rx2, ry2);
    let (rnx, rny) = p(4.4, 21.2);
    pb.line_to(rnx, rny);
    let (rs1x, rs1y) = p(4.4, 34.0);
    pb.line_to(rs1x, rs1y);
    let (sb_cx, sb_cy) = p(4.4, 37.2);
    let (sb_mx, sb_my) = p(0.0, 37.6);
    pb.quad_to(sb_cx, sb_cy, sb_mx, sb_my);
    let (sb_lcx, sb_lcy) = p(-4.4, 37.2);
    let (ls1x, ls1y) = p(-4.4, 34.0);
    pb.quad_to(sb_lcx, sb_lcy, ls1x, ls1y);
    let (lnx, lny) = p(-4.4, 21.2);
    pb.line_to(lnx, lny);
    let (lx2, ly2) = p(-11.4, 23.8);
    let (lcx, lcy) = p(-14.4, 24.4);
    let (lx1, ly1) = p(-13.0, 21.8);
    pb.line_to(lx2, ly2);
    pb.quad_to(lcx, lcy, lx1, ly1);
    pb.close();
    pb.finish()
}

fn draw_radial_glow(pm: &mut Pixmap, cx: f32, cy: f32, r: f32, rgb: (u8, u8, u8), alpha: f32) {
    if let Some(grad) = RadialGradient::new(
        Point::from_xy(cx, cy),
        Point::from_xy(cx, cy),
        r.max(1.0),
        vec![
            GradientStop::new(0.0, Color::from_rgba8(rgb.0, rgb.1, rgb.2, (alpha.clamp(0.0, 1.0) * 255.0) as u8)),
            GradientStop::new(1.0, Color::from_rgba8(rgb.0, rgb.1, rgb.2, 0)),
        ],
        SpreadMode::Pad,
        Transform::identity(),
    ) {
        if let Some(full) = SkRect::from_xywh(cx - r, cy - r, r * 2.0, r * 2.0) {
            let paint = Paint { shader: grad, anti_alias: true, ..Paint::default() };
            pm.fill_rect(full, &paint, Transform::identity(), None);
        }
    }
}

fn draw_brackets(pm: &mut Pixmap, cx: f32, cy: f32, half: f32, arm: f32, sw: f32, paint: &Paint) {
    for (sx, sy) in [(-1.0_f32, -1.0_f32), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
        draw_line(pm, cx + sx * half, cy + sy * half, cx + sx * (half - arm), cy + sy * half, sw, paint);
        draw_line(pm, cx + sx * half, cy + sy * half, cx + sx * half, cy + sy * (half - arm), sw, paint);
    }
}

pub fn draw_cursor(
    state: &HudState,
    scale: f32,
    dst: &mut [u8],
    dst_w: usize,
    dst_h: usize,
) -> Option<DamageRect> {
    let mut dirty: Option<DamageRect> = None;

    // 1. Dynamic frosted-white -> optical-red arc trail
    if state.trail.len() >= 2 {
        let (mut min_x, mut min_y, mut max_x, mut max_y) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        for s in &state.trail {
            min_x = min_x.min(s.x * scale);
            min_y = min_y.min(s.y * scale);
            max_x = max_x.max(s.x * scale);
            max_y = max_y.max(s.y * scale);
        }
        let pad = 8.0 * scale;
        let ox = (min_x - pad).floor() as i32;
        let oy = (min_y - pad).floor() as i32;
        let pw = (max_x - min_x + pad * 2.0).ceil().max(1.0) as u32;
        let ph = (max_y - min_y + pad * 2.0).ceil().max(1.0) as u32;
        if let Some(mut pm) = Pixmap::new(pw, ph) {
            for pair in state.trail.windows(2) {
                let f = ((pair[0].freshness + pair[1].freshness) * 0.5).clamp(0.0, 1.0);
                let x0 = pair[0].x * scale - ox as f32;
                let y0 = pair[0].y * scale - oy as f32;
                let x1 = pair[1].x * scale - ox as f32;
                let y1 = pair[1].y * scale - oy as f32;
                let glow = paint_rgba(COLOR_PRIMARY, f * f * 0.20);
                draw_line(&mut pm, x0, y0, x1, y1, (3.6 * scale * (0.35 + 0.65 * f)).max(1.0), &glow);
                let core = paint_rgba(COLOR_PRIMARY, f * f * 0.62);
                draw_line(&mut pm, x0, y0, x1, y1, (1.6 * scale * (0.4 + 0.6 * f)).max(0.85), &core);
            }
            dirty = union_opt(dirty, blit_premultiplied_bgra(dst, dst_w, dst_h, &pm, ox, oy));
        }
    }

    // 2. Destination anticipation ring during Transit (0 ms added delay)
    if let CursorMode::Transit { target } = state.cursor_mode {
        let size = (44.0 * scale).ceil() as u32;
        if let Some(mut pm) = Pixmap::new(size, size) {
            let c = size as f32 * 0.5;
            let ring_p = paint_rgba(COLOR_PRIMARY, 0.32);
            let sw = (1.1 * scale).max(0.9);
            for rad in [12.0 * scale, 6.0 * scale] {
                let mut pb = PathBuilder::new();
                pb.push_circle(c, c, rad);
                if let Some(path) = pb.finish() {
                    pm.stroke_path(&path, &ring_p, &Stroke { width: sw, ..Stroke::default() }, Transform::identity(), None);
                }
            }
            draw_line(&mut pm, c - 17.0 * scale, c, c - 12.0 * scale, c, sw, &ring_p);
            draw_line(&mut pm, c + 12.0 * scale, c, c + 17.0 * scale, c, sw, &ring_p);
            draw_line(&mut pm, c, c - 17.0 * scale, c, c - 12.0 * scale, sw, &ring_p);
            draw_line(&mut pm, c, c + 12.0 * scale, c, c + 17.0 * scale, sw, &ring_p);
            let ox = (target.0 * scale - c).round() as i32;
            let oy = (target.1 * scale - c).round() as i32;
            dirty = union_opt(dirty, blit_premultiplied_bgra(dst, dst_w, dst_h, &pm, ox, oy));
        }
    }

    // 3. Expanding double-ring click ripples
    for rip in &state.ripples {
        let fade = (1.0 - rip.progress).clamp(0.0, 1.0);
        let r = (10.0 + rip.progress * 28.0) * scale;
        let size = (r * 2.0 + 18.0 * scale).ceil() as u32;
        if let Some(mut pm) = Pixmap::new(size, size) {
            let c = size as f32 * 0.5;
            let rgb = if rip.right_btn { COLOR_PRIMARY } else { OPTICAL_RED };
            let p = paint_rgba(rgb, fade * 0.85);
            let sw = (1.4 * scale).max(1.0);
            let mut pb = PathBuilder::new();
            pb.push_circle(c, c, r);
            pb.push_circle(c, c, (r - 7.0 * scale).max(3.0));
            if rip.double {
                pb.push_circle(c, c, (r - 13.0 * scale).max(2.0));
            }
            if let Some(path) = pb.finish() {
                pm.stroke_path(&path, &p, &Stroke { width: sw, ..Stroke::default() }, Transform::identity(), None);
            }
            draw_radial_glow(&mut pm, c, c, 12.0 * scale, rgb, fade * 0.35);
            let ox = (rip.x * scale - c).round() as i32;
            let oy = (rip.y * scale - c).round() as i32;
            dirty = union_opt(dirty, blit_premultiplied_bgra(dst, dst_w, dst_h, &pm, ox, oy));
        }
    }

    // 4. Scroll directional chevron
    if let Some(sh) = &state.scroll_hint {
        let size = (32.0 * scale).ceil() as u32;
        if let Some(mut pm) = Pixmap::new(size, size) {
            let c = size as f32 * 0.5;
            let dy = if sh.dir > 0 { -5.5 } else { 5.5 } * scale;
            let p = paint_rgba(COLOR_PRIMARY, sh.freshness * 0.88);
            let sw = (1.6 * scale).max(1.1);
            draw_line(&mut pm, c - 5.5 * scale, c - dy * 0.4, c, c + dy, sw, &p);
            draw_line(&mut pm, c + 5.5 * scale, c - dy * 0.4, c, c + dy, sw, &p);
            let ox = (sh.x * scale + 28.0 * scale - c).round() as i32;
            let oy = (sh.y * scale + 8.0 * scale - c).round() as i32;
            dirty = union_opt(dirty, blit_premultiplied_bgra(dst, dst_w, dst_h, &pm, ox, oy));
        }
    }

    // 5. Enlarged 38 px frosted-glass optical cursor + halo + core
    if state.cursor_visible {
        let press_scale = match state.cursor_mode {
            CursorMode::ClickPulse(f) => 1.0 - 0.10 * f,
            _ => 1.0,
        };
        let k = scale * press_scale;
        let pad = 26.0 * scale;
        let sz = (46.0 * scale + pad * 2.0).ceil() as u32;
        if let Some(mut pm) = Pixmap::new(sz, sz) {
            let hx = pad;
            let hy = pad;

            // Operational halos behind cursor
            match state.cursor_mode {
                CursorMode::TargetLock => {
                    let bp = paint_rgba(COLOR_PRIMARY, 0.48);
                    let sw = (1.1 * scale).max(0.9);
                    draw_brackets(&mut pm, hx, hy, 16.0 * scale, 5.0 * scale, sw, &bp);
                }
                CursorMode::Typing(f) => {
                    let tp = paint_rgba(COLOR_PRIMARY, 0.85 * f);
                    let sw = (1.4 * scale).max(1.0);
                    let ix = hx - 12.0 * scale;
                    draw_line(&mut pm, ix, hy - 5.0 * scale, ix, hy + 12.0 * scale, sw, &tp);
                    draw_line(&mut pm, ix - 3.5 * scale, hy - 5.0 * scale, ix + 3.5 * scale, hy - 5.0 * scale, sw, &tp);
                    draw_line(&mut pm, ix - 3.5 * scale, hy + 12.0 * scale, ix + 3.5 * scale, hy + 12.0 * scale, sw, &tp);
                }
                CursorMode::Dragging => {
                    let dp = paint_rgba(COLOR_PRIMARY, 0.65);
                    let sw = (1.3 * scale).max(1.0);
                    let d = 18.0 * scale;
                    let a = 3.5 * scale;
                    draw_line(&mut pm, hx - a, hy - d + a, hx, hy - d, sw, &dp);
                    draw_line(&mut pm, hx + a, hy - d + a, hx, hy - d, sw, &dp);
                    draw_line(&mut pm, hx - a, hy + d - a, hx, hy + d, sw, &dp);
                    draw_line(&mut pm, hx + a, hy + d - a, hx, hy + d, sw, &dp);
                    draw_line(&mut pm, hx - d + a, hy - a, hx - d, hy, sw, &dp);
                    draw_line(&mut pm, hx - d + a, hy + a, hx - d, hy, sw, &dp);
                    draw_line(&mut pm, hx + d - a, hy - a, hx + d, hy, sw, &dp);
                    draw_line(&mut pm, hx + d - a, hy + a, hx + d, hy, sw, &dp);
                }
                _ => {}
            }

            // Brief red optical flash strictly during ClickPulse (no permanent tip dot or halos)
            if let CursorMode::ClickPulse(f) = state.cursor_mode {
                draw_radial_glow(&mut pm, hx, hy, 10.0 * scale, OPTICAL_RED, 0.55 * f);
            }

            // Drop shadow of arrow body
            if let Some(shadow_path) = build_cursor_arrow(hx + 1.5 * scale, hy + 2.5 * scale, k) {
                let sp = paint_rgba((6, 8, 12), 0.36);
                pm.fill_path(&shadow_path, &sp, FillRule::Winding, Transform::identity(), None);
            }

            // Clean frosted-glass 45% body + crisp dark contrast hairline + white outline
            if let Some(arrow) = build_cursor_arrow(hx, hy, k) {
                let (tail_x, tail_y) = rot_pt(hx, hy, 0.0, 36.0, k);
                if let Some(body_grad) = LinearGradient::new(
                    Point::from_xy(hx, hy),
                    Point::from_xy(tail_x, tail_y),
                    vec![
                        GradientStop::new(0.0, Color::from_rgba8(242, 246, 255, 128)),
                        GradientStop::new(0.55, Color::from_rgba8(170, 180, 196, 107)),
                        GradientStop::new(1.0, Color::from_rgba8(110, 120, 136, 92)),
                    ],
                    SpreadMode::Pad,
                    Transform::identity(),
                ) {
                    let body = Paint { shader: body_grad, anti_alias: true, ..Paint::default() };
                    pm.fill_path(&arrow, &body, FillRule::Winding, Transform::identity(), None);
                }
                let dark_out = paint_rgba((10, 12, 16), 0.42);
                pm.stroke_path(
                    &arrow,
                    &dark_out,
                    &Stroke { width: (2.0 * scale).max(1.6), line_join: LineJoin::Round, ..Stroke::default() },
                    Transform::identity(),
                    None,
                );
                let rim = paint_rgba(COLOR_PRIMARY, 0.94);
                pm.stroke_path(
                    &arrow,
                    &rim,
                    &Stroke { width: (1.25 * scale).max(1.0), line_join: LineJoin::Round, ..Stroke::default() },
                    Transform::identity(),
                    None,
                );
            }

            let ox = (state.cursor_pos.0 * scale - hx).round() as i32;
            let oy = (state.cursor_pos.1 * scale - hy).round() as i32;
            dirty = union_opt(dirty, blit_premultiplied_bgra(dst, dst_w, dst_h, &pm, ox, oy));
        }
    }

    dirty
}
