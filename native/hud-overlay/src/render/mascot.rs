//! Renders the alpha-cutout Lain mascot and procedural vermilion optical dial ring.

use std::f32::consts::{PI, TAU};

use tiny_skia::{
    Color, FilterQuality, LineCap, Paint, PathBuilder, Pixmap, PixmapPaint, Stroke, StrokeDash,
    Transform,
};

use crate::assets::MascotAssets;
use crate::render::{blit_premultiplied_bgra, DamageRect, COLOR_ACCENT, COLOR_MUTED, COLOR_PRIMARY};
use crate::state::{HudState, MascotVisualState};

fn make_paint(rgb: (u8, u8, u8), alpha: f32) -> Paint<'static> {
    let mut paint = Paint::default();
    paint.set_color(Color::from_rgba8(rgb.0, rgb.1, rgb.2, (alpha.clamp(0.0, 1.0) * 255.0) as u8));
    paint.anti_alias = true;
    paint
}

fn stroke_circle(pm: &mut Pixmap, cx: f32, cy: f32, r: f32, width: f32, paint: &Paint, dash: Option<StrokeDash>) {
    let mut pb = PathBuilder::new();
    pb.push_circle(cx, cy, r);
    if let Some(path) = pb.finish() {
        let stroke = Stroke { width, line_cap: LineCap::Round, dash, ..Stroke::default() };
        pm.stroke_path(&path, paint, &stroke, Transform::identity(), None);
    }
}

fn draw_radial_tick(pm: &mut Pixmap, cx: f32, cy: f32, angle: f32, r0: f32, r1: f32, width: f32, paint: &Paint) {
    let mut pb = PathBuilder::new();
    pb.move_to(cx + angle.cos() * r0, cy + angle.sin() * r0);
    pb.line_to(cx + angle.cos() * r1, cy + angle.sin() * r1);
    if let Some(path) = pb.finish() {
        let stroke = Stroke { width, line_cap: LineCap::Round, ..Stroke::default() };
        pm.stroke_path(&path, paint, &stroke, Transform::identity(), None);
    }
}

pub fn draw_mascot(
    state: &HudState,
    assets: &MascotAssets,
    scale: f32,
    dst: &mut [u8],
    dst_w: usize,
    dst_h: usize,
) -> Option<DamageRect> {
    let ring_d = state.ring_diameter * scale;
    let pad = 18.0 * scale;
    let size = (ring_d + pad * 2.0).ceil() as u32;
    let mut pm = Pixmap::new(size, size)?;
    let local_c = size as f32 * 0.5;
    let r = ring_d * 0.5;
    let op = state.mascot_opacity.clamp(0.0, 1.0);

    // Draw alpha-cutout Lain centered inside the ring with smooth pose cross-fade.
    let draw_sprite = |pm: &mut Pixmap, pose: crate::assets::MascotPose, alpha: f32| {
        if alpha <= 0.005 {
            return;
        }
        let sprite = assets.for_pose(pose);
        let target_sprite_px = ring_d * 0.78;
        let s = target_sprite_px / sprite.width().max(1) as f32;
        let tx = local_c - (sprite.width() as f32 * s) * 0.5;
        let ty = local_c - (sprite.height() as f32 * s) * 0.46;
        let pix_paint = PixmapPaint {
            opacity: alpha.clamp(0.0, 1.0),
            quality: FilterQuality::Bilinear,
            ..PixmapPaint::default()
        };
        pm.draw_pixmap(
            0,
            0,
            sprite.as_ref(),
            &pix_paint,
            Transform::from_scale(s, s).post_translate(tx, ty),
            None,
        );
    };
    if let Some(prev) = state.prev_mascot_pose() {
        let t = state.pose_blend.clamp(0.0, 1.0);
        draw_sprite(&mut pm, prev, op * (1.0 - t));
        draw_sprite(&mut pm, state.mascot_pose(), op * t);
    } else {
        draw_sprite(&mut pm, state.mascot_pose(), op);
    }

    // Procedural optical ring per state.
    let px1 = (1.15 * scale).max(1.0);
    let accent = make_paint(COLOR_ACCENT, (0.45 + 0.55 * op).min(1.0));
    let muted = make_paint(COLOR_MUTED, 0.55);
    match state.mascot_state {
        MascotVisualState::Disconnected => {
            let dash = StrokeDash::new(vec![5.0 * scale, 5.0 * scale], 0.0);
            stroke_circle(&mut pm, local_c, local_c, r, px1, &muted, dash);
        }
        MascotVisualState::Idle | MascotVisualState::Done => {
            let a = if state.mascot_state == MascotVisualState::Done { 0.9 } else { 0.65 };
            let p = make_paint(COLOR_ACCENT, a);
            stroke_circle(&mut pm, local_c, local_c, r, px1, &p, None);
            for i in 0..8 {
                let ang = (i as f32) * (TAU / 8.0);
                draw_radial_tick(&mut pm, local_c, local_c, ang, r - 3.0 * scale, r + 4.0 * scale, px1, &p);
            }
        }
        MascotVisualState::Listening => {
            stroke_circle(&mut pm, local_c, local_c, r, px1, &accent, None);
            let amp = (2.0 + state.voice_level * 10.0) * scale;
            let ticks = 16;
            for i in 0..ticks {
                let ang = (i as f32) * (TAU / ticks as f32);
                let wave = ((ang * 3.0).sin().abs() * 0.65 + 0.35) * amp;
                draw_radial_tick(&mut pm, local_c, local_c, ang, r + 1.0 * scale, r + 1.0 * scale + wave, (1.4 * scale).max(1.0), &accent);
            }
        }
        MascotVisualState::Thinking => {
            stroke_circle(&mut pm, local_c, local_c, r, px1, &accent, None);
            let inner = make_paint(COLOR_ACCENT, 0.55);
            stroke_circle(&mut pm, local_c, local_c, r - 5.0 * scale, (0.9 * scale).max(0.8), &inner, None);
            for i in 0..12 {
                let ang = state.ring_angle + (i as f32) * (TAU / 12.0);
                let len = if i % 3 == 0 { 5.0 } else { 2.5 };
                draw_radial_tick(&mut pm, local_c, local_c, ang, r - len * scale, r + 2.0 * scale, px1, &accent);
            }
        }
        MascotVisualState::Acting => {
            stroke_circle(&mut pm, local_c, local_c, r, px1, &accent, None);
            let ang = state.ring_angle;
            let tip_r = r + 7.5 * scale;
            let base_r = r + 1.0 * scale;
            let spread = 0.11;
            let mut pb = PathBuilder::new();
            pb.move_to(local_c + ang.cos() * tip_r, local_c + ang.sin() * tip_r);
            pb.line_to(local_c + (ang - spread).cos() * base_r, local_c + (ang - spread).sin() * base_r);
            pb.line_to(local_c + (ang + spread).cos() * base_r, local_c + (ang + spread).sin() * base_r);
            pb.close();
            if let Some(path) = pb.finish() {
                pm.fill_path(&path, &accent, tiny_skia::FillRule::Winding, Transform::identity(), None);
            }
        }
        MascotVisualState::Takeover => {
            stroke_circle(&mut pm, local_c, local_c, r, px1, &accent, None);
            let bar_w = (2.2 * scale).max(1.5);
            let bar_h = 8.0 * scale;
            for side in [-1.0_f32, 1.0] {
                for off in [-2.8_f32, 2.8] {
                    let x = local_c + side * (r + 1.5 * scale) + off * scale;
                    let mut pb = PathBuilder::new();
                    pb.move_to(x, local_c - bar_h * 0.5);
                    pb.line_to(x, local_c + bar_h * 0.5);
                    if let Some(path) = pb.finish() {
                        pm.stroke_path(&path, &accent, &Stroke { width: bar_w, line_cap: LineCap::Round, ..Stroke::default() }, Transform::identity(), None);
                    }
                }
            }
        }
        MascotVisualState::Abort => {
            let mut pb = PathBuilder::new();
            let segs = 28;
            for i in 0..=segs {
                let ang = (i as f32 / segs as f32) * TAU;
                let jitter = if i % 4 == 0 { 5.5 } else if i % 2 == 0 { -3.5 } else { 0.0 };
                let rad = r + jitter * scale;
                let px = local_c + ang.cos() * rad;
                let py = local_c + ang.sin() * rad;
                if i == 0 {
                    pb.move_to(px, py);
                } else {
                    pb.line_to(px, py);
                }
            }
            if let Some(path) = pb.finish() {
                pm.stroke_path(&path, &accent, &Stroke { width: (1.5 * scale).max(1.0), ..Stroke::default() }, Transform::identity(), None);
            }
            for a in [0.0, PI * 0.5, PI, PI * 1.5] {
                draw_radial_tick(&mut pm, local_c, local_c, a, r - 4.0 * scale, r + 6.0 * scale, px1, &accent);
            }
        }
    }

    // Subtle hover affordance ring so user knows Lain can be dragged / scrolled.
    if state.mascot_hovered {
        let hover_paint = make_paint(COLOR_PRIMARY, 0.35);
        stroke_circle(&mut pm, local_c, local_c, r + 3.5 * scale, (1.0 * scale).max(0.8), &hover_paint, None);
    }

    let ox = (state.mascot_cx * scale - local_c).round() as i32;
    let oy = (state.mascot_cy * scale - local_c).round() as i32;
    blit_premultiplied_bgra(dst, dst_w, dst_h, &pm, ox, oy)
}
