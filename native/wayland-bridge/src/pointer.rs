//! Persistent `zwlr_virtual_pointer_v1` controller with user-cursor park & restore.

use std::sync::atomic::{AtomicU8, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use wayland_client::protocol::wl_pointer;
use wayland_client::Connection;
use wayland_protocols_wlr::virtual_pointer::v1::client::zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1;

use crate::failsafe;
use crate::hyprland;

const BTN_LEFT: u32 = 0x110;
const BTN_RIGHT: u32 = 0x111;
const BTN_MIDDLE: u32 = 0x112;
const WARP_SETTLE_MS: u64 = 15;

fn button_code(button: u8) -> u32 {
    match button {
        3 => BTN_RIGHT,
        2 => BTN_MIDDLE,
        _ => BTN_LEFT,
    }
}

pub fn resolve_agent_target(
    pos: Option<(i32, i32)>,
    agent_pos: Option<(i32, i32)>,
) -> Result<(i32, i32), String> {
    pos.or(agent_pos).ok_or_else(|| {
        "agent virtual cursor has no position yet; specify X,Y coordinates".to_string()
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CursorParkMode {
    #[default]
    Direct,
    Task,
    Action,
}

pub fn should_restore_after_action(mode: CursorParkMode, skip_restore: bool) -> bool {
    mode == CursorParkMode::Action && !skip_restore
}

pub struct PointerController {
    conn: Connection,
    vp: ZwlrVirtualPointerV1,
    started: Instant,
    held_button: Option<u8>,
    agent_pos: Option<(i32, i32)>,
    saved_user_pos: Option<hyprland::SavedUserCursor>,
    park_mode: CursorParkMode,
}

impl PointerController {
    pub fn new(conn: Connection, vp: ZwlrVirtualPointerV1, park_mode: CursorParkMode) -> Self {
        Self {
            conn,
            vp,
            started: Instant::now(),
            held_button: None,
            agent_pos: None,
            saved_user_pos: None,
            park_mode,
        }
    }

    pub fn cursor_for_capture(&self) -> Option<(i32, i32)> {
        if self.park_mode == CursorParkMode::Direct {
            hyprland::cursorpos().ok().or(self.agent_pos)
        } else {
            self.agent_pos
        }
    }

    fn resolve_target(&self, pos: Option<(i32, i32)>) -> Result<(i32, i32), String> {
        if let Some(p) = pos {
            return Ok(p);
        }
        if self.park_mode == CursorParkMode::Direct {
            return hyprland::cursorpos()
                .ok()
                .or(self.agent_pos)
                .ok_or_else(|| {
                    "agent virtual cursor has no position yet; specify X,Y coordinates".to_string()
                });
        }
        resolve_agent_target(pos, self.agent_pos)
    }

    fn flush(&self) {
        let _ = self.conn.flush();
    }

    fn sync_wayland(&self) {
        if self.conn.roundtrip().is_err() {
            self.flush();
        }
    }

    fn capture_user_cursor(&self) -> Option<hyprland::SavedUserCursor> {
        hyprland::snapshot_user_cursor().ok()
    }

    fn time_ms(&self) -> u32 {
        self.started.elapsed().as_millis() as u32
    }

    fn warp_instant(&mut self, x: i32, y: i32) -> Result<(), String> {
        hyprland::move_cursor(x, y)?;
        self.agent_pos = Some((x, y));
        Ok(())
    }

    fn ensure_user_cursor_saved(&mut self) {
        if self.saved_user_pos.is_none() {
            self.saved_user_pos = self.capture_user_cursor();
        }
    }

    fn restore_user_cursor(&self, saved: Option<hyprland::SavedUserCursor>, skip_restore: bool) {
        if !skip_restore {
            if let Some(s) = saved {
                let _ = hyprland::move_cursor_no_focus(s.x, s.y, s.follow_mouse);
            }
        }
    }

    fn finish_action(&mut self, saved: Option<hyprland::SavedUserCursor>, abort: &AtomicU8) {
        let skip = abort.load(Ordering::Acquire) == failsafe::ABORT_MOUSE_OVERRIDE;
        if should_restore_after_action(self.park_mode, skip) {
            thread::sleep(Duration::from_millis(2));
            self.restore_user_cursor(saved, false);
        }
    }

    pub fn move_virtual(&mut self, x: i32, y: i32) -> Result<(), String> {
        if self.park_mode != CursorParkMode::Action || self.held_button.is_some() {
            if self.park_mode == CursorParkMode::Task {
                self.ensure_user_cursor_saved();
            }
            return self.warp_instant(x, y);
        }
        self.agent_pos = Some((x, y));
        Ok(())
    }

    pub fn button(
        &mut self,
        pos: Option<(i32, i32)>,
        btn: u8,
        down: bool,
        abort: &AtomicU8,
    ) -> Result<(), String> {
        let (tx, ty) = self.resolve_target(pos)?;
        if down {
            if self.park_mode != CursorParkMode::Direct {
                self.ensure_user_cursor_saved();
            }
            self.warp_instant(tx, ty)?;
            thread::sleep(Duration::from_millis(WARP_SETTLE_MS));
        } else if pos.is_some() || self.held_button.is_none() {
            self.warp_instant(tx, ty)?;
            thread::sleep(Duration::from_millis(4));
        }
        let state = if down {
            wl_pointer::ButtonState::Pressed
        } else {
            wl_pointer::ButtonState::Released
        };
        self.vp.button(self.time_ms(), button_code(btn), state);
        self.vp.frame();
        self.sync_wayland();
        if !down {
            let skip = abort.load(Ordering::Acquire) == failsafe::ABORT_MOUSE_OVERRIDE;
            if should_restore_after_action(self.park_mode, skip) {
                thread::sleep(Duration::from_millis(2));
                let saved = self.saved_user_pos.take();
                self.restore_user_cursor(saved, false);
            }
        }
        self.held_button = if down { Some(btn) } else { None };
        Ok(())
    }

    pub fn click(
        &mut self,
        pos: Option<(i32, i32)>,
        btn: u8,
        count: u8,
        abort: &AtomicU8,
    ) -> Result<(), String> {
        let code = button_code(btn);
        let (tx, ty) = self.resolve_target(pos)?;
        let saved = match self.park_mode {
            CursorParkMode::Direct => None,
            CursorParkMode::Task => {
                self.ensure_user_cursor_saved();
                None
            }
            CursorParkMode::Action if self.held_button.is_none() => self.capture_user_cursor(),
            CursorParkMode::Action => None,
        };
        self.warp_instant(tx, ty)?;
        thread::sleep(Duration::from_millis(WARP_SETTLE_MS));
        for i in 0..count.max(1) {
            if abort.load(Ordering::Acquire) != failsafe::ABORT_NONE {
                break;
            }
            self.vp.button(self.time_ms(), code, wl_pointer::ButtonState::Pressed);
            self.vp.frame();
            self.sync_wayland();
            thread::sleep(Duration::from_millis(24));
            self.vp.button(self.time_ms(), code, wl_pointer::ButtonState::Released);
            self.vp.frame();
            self.sync_wayland();
            if i + 1 < count {
                thread::sleep(Duration::from_millis(25));
            }
        }
        self.held_button = None;
        self.finish_action(saved, abort);
        Ok(())
    }

    pub fn drag(
        &mut self,
        x1: i32,
        y1: i32,
        x2: i32,
        y2: i32,
        abort: &AtomicU8,
    ) -> Result<(), String> {
        let saved = match self.park_mode {
            CursorParkMode::Direct => None,
            CursorParkMode::Task => {
                self.ensure_user_cursor_saved();
                None
            }
            CursorParkMode::Action if self.held_button.is_none() => self.capture_user_cursor(),
            CursorParkMode::Action => None,
        };
        self.warp_instant(x1, y1)?;
        thread::sleep(Duration::from_millis(WARP_SETTLE_MS));
        self.vp.button(self.time_ms(), button_code(1), wl_pointer::ButtonState::Pressed);
        self.vp.frame();
        self.sync_wayland();
        self.held_button = Some(1);
        thread::sleep(Duration::from_millis(10));
        for step in 1..=10 {
            if abort.load(Ordering::Acquire) != failsafe::ABORT_NONE {
                break;
            }
            let nx = x1 + (x2 - x1) * step / 10;
            let ny = y1 + (y2 - y1) * step / 10;
            self.warp_instant(nx, ny)?;
            thread::sleep(Duration::from_millis(4));
        }
        self.vp.button(self.time_ms(), button_code(1), wl_pointer::ButtonState::Released);
        self.vp.frame();
        self.sync_wayland();
        self.held_button = None;
        self.finish_action(saved, abort);
        Ok(())
    }

    pub fn scroll(
        &mut self,
        delta: i32,
        pos: Option<(i32, i32)>,
        abort: &AtomicU8,
    ) -> Result<(), String> {
        let clamped = delta.clamp(-10, 10);
        let (tx, ty) = self.resolve_target(pos)?;
        let saved = match self.park_mode {
            CursorParkMode::Direct => None,
            CursorParkMode::Task => {
                self.ensure_user_cursor_saved();
                None
            }
            CursorParkMode::Action if self.held_button.is_none() => self.capture_user_cursor(),
            CursorParkMode::Action => None,
        };
        self.warp_instant(tx, ty)?;
        thread::sleep(Duration::from_millis(WARP_SETTLE_MS));
        if clamped != 0 {
            // RIL: positive = scroll up, negative = scroll down.
            // Wayland VerticalScroll: negative = scroll up, positive = scroll down.
            let discrete = -clamped;
            self.vp.axis_source(wl_pointer::AxisSource::Wheel);
            self.vp.axis_discrete(
                self.time_ms(),
                wl_pointer::Axis::VerticalScroll,
                discrete as f64 * 15.0,
                discrete,
            );
            self.vp.frame();
            self.sync_wayland();
        }
        self.finish_action(saved, abort);
        Ok(())
    }

    pub fn release_all(&mut self, skip_cursor_restore: bool) {
        if let Some(btn) = self.held_button.take() {
            self.vp
                .button(self.time_ms(), button_code(btn), wl_pointer::ButtonState::Released);
            self.vp.frame();
            self.sync_wayland();
        }
        let saved = self.saved_user_pos.take();
        if self.park_mode != CursorParkMode::Direct {
            self.restore_user_cursor(saved, skip_cursor_restore);
        }
        self.agent_pos = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_agent_target_prefers_explicit_then_agent_else_errors() {
        assert_eq!(resolve_agent_target(Some((10, 20)), Some((30, 40))).unwrap(), (10, 20));
        assert_eq!(resolve_agent_target(None, Some((30, 40))).unwrap(), (30, 40));
        assert!(resolve_agent_target(None, None).is_err());
    }

    #[test]
    fn cursor_park_mode_controls_per_action_restore() {
        assert_eq!(CursorParkMode::default(), CursorParkMode::Direct);
        assert!(!should_restore_after_action(CursorParkMode::Direct, false));
        assert!(!should_restore_after_action(CursorParkMode::Direct, true));
        assert!(!should_restore_after_action(CursorParkMode::Task, false));
        assert!(!should_restore_after_action(CursorParkMode::Task, true));
        assert!(should_restore_after_action(CursorParkMode::Action, false));
        assert!(!should_restore_after_action(CursorParkMode::Action, true));
    }
}
