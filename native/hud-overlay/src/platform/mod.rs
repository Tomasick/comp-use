//! Cross-platform transparent overlay surface abstraction.

#[cfg(target_os = "linux")]
mod wayland;
#[cfg(target_os = "windows")]
mod windows;

use crate::render::DamageRect;
use crate::state::{PointerInputEvent, Rect};

/// Compute the logical interactive input region `(x, y, w, h)` for click-through masking.
/// While dragging, expands to the full monitor so fast pointer motion never drops the grab.
pub fn compute_interactive_region(
    mascot_rect: Rect,
    dragging: bool,
    mon_w: f32,
    mon_h: f32,
) -> (i32, i32, i32, i32) {
    let mw = mon_w.max(1.0).ceil() as i32;
    let mh = mon_h.max(1.0).ceil() as i32;
    if dragging {
        return (0, 0, mw, mh);
    }
    let x0 = mascot_rect.x.floor() as i32;
    let y0 = mascot_rect.y.floor() as i32;
    let x1 = (mascot_rect.x + mascot_rect.w).ceil() as i32;
    let y1 = (mascot_rect.y + mascot_rect.h).ceil() as i32;
    let cx0 = x0.clamp(0, mw);
    let cy0 = y0.clamp(0, mh);
    let cx1 = x1.clamp(cx0, mw);
    let cy1 = y1.clamp(cy0, mh);
    (cx0, cy0, cx1 - cx0, cy1 - cy0)
}

pub trait OverlaySurface {
    fn logical_size(&self) -> (f32, f32);
    fn physical_size(&self) -> (u32, u32);
    fn scale_factor(&self) -> f32;
    fn set_interactive_rect(&mut self, rect: Rect, dragging: bool);
    fn set_hidden(&mut self, hidden: bool);
    fn poll_pointer_events(&mut self) -> Vec<PointerInputEvent>;
    fn present(
        &mut self,
        draw: &mut dyn FnMut(&mut [u8], u32, u32) -> Option<DamageRect>,
    ) -> Result<(), String>;
    fn rebind_monitor(&mut self, monitor_name: &str) -> Result<bool, String>;
}

#[cfg(target_os = "linux")]
pub fn create_platform_surface(target_monitor: Option<String>) -> Result<Box<dyn OverlaySurface>, String> {
    wayland::WaylandSurface::new(target_monitor).map(|s| Box::new(s) as Box<dyn OverlaySurface>)
}

#[cfg(target_os = "windows")]
pub fn create_platform_surface(target_monitor: Option<String>) -> Result<Box<dyn OverlaySurface>, String> {
    windows::WindowsSurface::new(target_monitor).map(|s| Box::new(s) as Box<dyn OverlaySurface>)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interactive_rect_matches_mascot_when_idle() {
        let r = compute_interactive_region(
            Rect { x: 100.2, y: 200.4, w: 92.0, h: 92.0 },
            false,
            1920.0,
            1080.0,
        );
        assert_eq!(r, (100, 200, 93, 93));
    }

    #[test]
    fn interactive_rect_expands_to_fullscreen_while_dragging() {
        let r = compute_interactive_region(
            Rect { x: 100.0, y: 200.0, w: 92.0, h: 92.0 },
            true,
            1920.0,
            1080.0,
        );
        assert_eq!(r, (0, 0, 1920, 1080));
    }
}
