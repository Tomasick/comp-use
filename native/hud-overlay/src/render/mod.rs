//! Pure-CPU compositor for mascot, Hi-Fi cursor, and Skydive-style speech surface.

mod cursor;
mod mascot;
mod speech;

use tiny_skia::Pixmap;

use crate::assets::MascotAssets;
use crate::state::HudState;

pub const COLOR_PRIMARY: (u8, u8, u8) = (0xF4, 0xF3, 0xEE); // #F4F3EE warm titanium white
pub const COLOR_MUTED: (u8, u8, u8) = (0x8E, 0x94, 0x9E); // #8E949E muted steel
pub const COLOR_ACCENT: (u8, u8, u8) = (0xD9, 0x2B, 0x2B); // #D92B2B industrial vermilion

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DamageRect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl DamageRect {
    pub fn from_bounds(x0: i32, y0: i32, x1: i32, y1: i32, max_w: i32, max_h: i32) -> Option<Self> {
        let cx0 = x0.clamp(0, max_w);
        let cy0 = y0.clamp(0, max_h);
        let cx1 = x1.clamp(0, max_w);
        let cy1 = y1.clamp(0, max_h);
        if cx1 <= cx0 || cy1 <= cy0 {
            return None;
        }
        Some(Self { x: cx0, y: cy0, w: cx1 - cx0, h: cy1 - cy0 })
    }

    pub fn union(self, other: Self) -> Self {
        let x0 = self.x.min(other.x);
        let y0 = self.y.min(other.y);
        let x1 = (self.x + self.w).max(other.x + other.w);
        let y1 = (self.y + self.h).max(other.y + other.h);
        Self { x: x0, y: y0, w: x1 - x0, h: y1 - y0 }
    }
}

pub fn union_opt(a: Option<DamageRect>, b: Option<DamageRect>) -> Option<DamageRect> {
    match (a, b) {
        (Some(ra), Some(rb)) => Some(ra.union(rb)),
        (Some(ra), None) => Some(ra),
        (None, Some(rb)) => Some(rb),
        (None, None) => None,
    }
}

/// Clear only the previous dirty region back to transparent (`0x00000000`).
pub fn clear_rect(buf: &mut [u8], stride_w: usize, rect: DamageRect) {
    let row_bytes = stride_w.saturating_mul(4);
    if row_bytes == 0 {
        return;
    }
    let max_h = buf.len() / row_bytes;
    let y0 = rect.y.max(0) as usize;
    let y1 = ((rect.y + rect.h).max(0) as usize).min(max_h);
    let x0 = (rect.x.max(0) as usize).min(stride_w);
    let x1 = ((rect.x + rect.w).max(0) as usize).min(stride_w);
    if x1 <= x0 {
        return;
    }
    for y in y0..y1 {
        let start = y * row_bytes + x0 * 4;
        let end = y * row_bytes + x1 * 4;
        buf[start..end].fill(0);
    }
}

/// Alpha-blend premultiplied `src` RGBA pixmap rect into little-endian premultiplied `ARGB8888` (`BGRA`).
pub(crate) fn blit_premultiplied_bgra(
    dst: &mut [u8],
    dst_w: usize,
    dst_h: usize,
    src: &Pixmap,
    ox: i32,
    oy: i32,
) -> Option<DamageRect> {
    let sw = src.width() as i32;
    let sh = src.height() as i32;
    let rect = DamageRect::from_bounds(ox, oy, ox + sw, oy + sh, dst_w as i32, dst_h as i32)?;
    let sdata = src.data();
    for y in rect.y..(rect.y + rect.h) {
        let sy = (y - oy) as usize;
        for x in rect.x..(rect.x + rect.w) {
            let sx = (x - ox) as usize;
            let si = (sy * sw as usize + sx) * 4;
            let sr = sdata[si] as u32;
            let sg = sdata[si + 1] as u32;
            let sb = sdata[si + 2] as u32;
            let sa = sdata[si + 3] as u32;
            if sa == 0 {
                continue;
            }
            let di = (y as usize * dst_w + x as usize) * 4;
            let inv_sa = 255 - sa;
            dst[di] = (sb + (dst[di] as u32 * inv_sa + 127) / 255).min(255) as u8;
            dst[di + 1] = (sg + (dst[di + 1] as u32 * inv_sa + 127) / 255).min(255) as u8;
            dst[di + 2] = (sr + (dst[di + 2] as u32 * inv_sa + 127) / 255).min(255) as u8;
            dst[di + 3] = (sa + (dst[di + 3] as u32 * inv_sa + 127) / 255).min(255) as u8;
        }
    }
    Some(rect)
}

pub struct HudRenderer {
    scale: f32,
    speech: speech::SpeechRenderer,
}

impl HudRenderer {
    pub fn new(scale: f32) -> Self {
        let s = scale.max(1.0);
        Self { scale: s, speech: speech::SpeechRenderer::new() }
    }

    pub fn set_scale(&mut self, scale: f32) {
        self.scale = scale.max(1.0);
    }

    /// Clear previous dirty rect, render active entities, and return `(damage_to_commit, next_prev_dirty)`.
    pub fn render_frame(
        &mut self,
        state: &mut HudState,
        assets: &MascotAssets,
        buf: &mut [u8],
        width: u32,
        height: u32,
        prev_dirty: Option<DamageRect>,
    ) -> (Option<DamageRect>, Option<DamageRect>) {
        let (w, h) = (width as usize, height as usize);
        if let Some(prev) = prev_dirty {
            clear_rect(buf, w, prev);
        }
        let mut curr: Option<DamageRect> = None;
        curr = union_opt(curr, mascot::draw_mascot(state, assets, self.scale, buf, w, h));
        curr = union_opt(curr, self.speech.draw_speech(state, self.scale, buf, w, h));
        curr = union_opt(curr, cursor::draw_cursor(state, self.scale, buf, w, h));
        let commit = union_opt(prev_dirty, curr);
        (commit, curr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{default_layout, Anchor, MAX_RING_DIAMETER, MIN_RING_DIAMETER};
    use crate::protocol::{LlmChannel, ServerMessage};
    use crate::state::MascotVisualState;

    #[test]
    fn renders_all_eight_states_and_clears_cleanly_to_zero() {
        let assets = MascotAssets::load().unwrap();
        let mut renderer = HudRenderer::new(1.0);
        let (w, h) = (640u32, 360u32);
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for st in [
            MascotVisualState::Disconnected,
            MascotVisualState::Idle,
            MascotVisualState::Listening,
            MascotVisualState::Thinking,
            MascotVisualState::Acting,
            MascotVisualState::Takeover,
            MascotVisualState::Abort,
            MascotVisualState::Done,
        ] {
            let layout = default_layout(w as f32, h as f32, Anchor::BottomRight, 92.0);
            let mut state = HudState::new(w as f32, h as f32, layout);
            state.mascot_state = st;
            state.mascot_opacity = 0.85;
            state.voice_level = 0.6;
            let (commit, dirty) = renderer.render_frame(&mut state, &assets, &mut buf, w, h, None);
            assert!(commit.is_some(), "expected commit rect for {st:?}");
            let d = dirty.expect("expected dirty rect");
            assert!(buf.iter().any(|&b| b != 0), "expected drawn pixels for {st:?}");
            clear_rect(&mut buf, w as usize, d);
            assert!(buf.iter().all(|&b| b == 0), "expected clean clear for {st:?}");
        }
    }

    #[test]
    fn render_long_cyrillic_speech_with_fade_and_clean_clear() {
        let assets = MascotAssets::load().unwrap();
        let mut renderer = HudRenderer::new(1.0);
        let (w, h) = (640u32, 360u32);
        let mut buf = vec![0u8; (w * h * 4) as usize];
        let layout = default_layout(w as f32, h as f32, Anchor::BottomRight, 92.0);
        let mut state = HudState::new(w as f32, h as f32, layout);
        state.tick(0);
        let long = "Привет! ".repeat(140) + "Завершено 🚀\nВторой абзац проверки длинного стриминга у края экрана.";
        state.apply_message(
            ServerMessage::LlmDelta { channel: LlmChannel::Answer, delta: long, reset: true },
            0,
        );
        for step in 1..=25 {
            state.tick(step * 40);
        }
        let (_commit, dirty) = renderer.render_frame(&mut state, &assets, &mut buf, w, h, None);
        let d = dirty.expect("expected dirty rect for speech");
        assert!(d.x >= 0 && d.y >= 0 && d.x + d.w <= w as i32 && d.y + d.h <= h as i32);
        assert!(buf.iter().any(|&b| b != 0));
        clear_rect(&mut buf, w as usize, d);
        assert!(buf.iter().all(|&b| b == 0));
    }

    #[test]
    fn handles_min_and_max_mascot_sizes_without_panic() {
        let assets = MascotAssets::load().unwrap();
        let mut renderer = HudRenderer::new(1.0);
        let (w, h) = (640u32, 360u32);
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for size in [MIN_RING_DIAMETER, MAX_RING_DIAMETER] {
            let layout = default_layout(w as f32, h as f32, Anchor::BottomRight, size);
            let mut state = HudState::new(w as f32, h as f32, layout);
            state.mascot_state = MascotVisualState::Idle;
            state.mascot_opacity = 0.9;
            let (_commit, dirty) = renderer.render_frame(&mut state, &assets, &mut buf, w, h, None);
            let d = dirty.expect("dirty rect");
            clear_rect(&mut buf, w as usize, d);
        }
    }
}
