//! Persistent `zwlr_virtual_pointer_v1` controller with user-cursor park & restore.

use std::sync::atomic::{AtomicU8, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use wayland_client::protocol::wl_pointer;
use wayland_client::Connection;
use wayland_protocols_wlr::virtual_pointer::v1::client::zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1;

use bridge_core::pointer_logic::{is_pointer_locked, split_relative_motion};
use crate::failsafe;
use crate::hyprland;

const BTN_LEFT: u32 = 0x110;
const BTN_RIGHT: u32 = 0x111;
const BTN_MIDDLE: u32 = 0x112;
const WARP_SETTLE_MS: u64 = 5;
const CLICK_HOLD_MS: u64 = 10;
const MULTI_CLICK_GAP_MS: u64 = 20;
const REL_STEP_GAP_MS: u64 = 5;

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

pub fn needs_warp_settle(
    agent_pos: Option<(i32, i32)>,
    target: (i32, i32),
    park_mode: CursorParkMode,
) -> bool {
    park_mode == CursorParkMode::Action || agent_pos != Some(target)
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

    fn warp_and_settle(&mut self, x: i32, y: i32) -> Result<(), String> {
        if needs_warp_settle(self.agent_pos, (x, y), self.park_mode) {
            self.warp_instant(x, y)?;
            thread::sleep(Duration::from_millis(WARP_SETTLE_MS));
        }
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

    fn send_relative_motion(&self, dx: i32, dy: i32, abort: &AtomicU8) {
        let steps = split_relative_motion(dx, dy);
        for (idx, &(sdx, sdy)) in steps.iter().enumerate() {
            if abort.load(Ordering::Acquire) != failsafe::ABORT_NONE {
                break;
            }
            if sdx == 0 && sdy == 0 {
                continue;
            }
            self.vp.motion(self.time_ms(), sdx as f64, sdy as f64);
            self.vp.frame();
            if idx + 1 < steps.len() {
                self.flush();
                thread::sleep(Duration::from_millis(REL_STEP_GAP_MS));
            }
        }
        self.sync_wayland();
    }

    pub fn move_virtual(&mut self, x: i32, y: i32, abort: &AtomicU8) -> Result<(), String> {
        if self.park_mode != CursorParkMode::Action || self.held_button.is_some() {
            if self.park_mode == CursorParkMode::Task {
                self.ensure_user_cursor_saved();
            }
            let before = hyprland::cursorpos().ok();
            self.warp_instant(x, y)?;
            if let (Some(b), Some(a)) = (before, hyprland::cursorpos().ok()) {
                if is_pointer_locked(b, a, (x, y)) {
                    self.agent_pos = Some(a);
                    self.send_relative_motion(x - b.0, y - b.1, abort);
                }
            }
            return Ok(());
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
            self.warp_and_settle(tx, ty)?;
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
        self.warp_and_settle(tx, ty)?;
        for i in 0..count.max(1) {
            if abort.load(Ordering::Acquire) != failsafe::ABORT_NONE {
                break;
            }
            self.vp.button(self.time_ms(), code, wl_pointer::ButtonState::Pressed);
            self.vp.frame();
            self.sync_wayland();
            thread::sleep(Duration::from_millis(CLICK_HOLD_MS));
            self.vp.button(self.time_ms(), code, wl_pointer::ButtonState::Released);
            self.vp.frame();
            self.sync_wayland();
            if i + 1 < count {
                thread::sleep(Duration::from_millis(MULTI_CLICK_GAP_MS));
            }
        }
        self.held_button = None;
        self.finish_action(saved, abort);
        Ok(())
    }

    fn drag_absolute_remaining(&mut self, x1: i32, y1: i32, x2: i32, y2: i32, abort: &AtomicU8) {
        thread::sleep(Duration::from_millis(4));
        for step in 2..=10 {
            if abort.load(Ordering::Acquire) != failsafe::ABORT_NONE {
                break;
            }
            let nx = x1 + (x2 - x1) * step / 10;
            let ny = y1 + (y2 - y1) * step / 10;
            let _ = self.warp_instant(nx, ny);
            thread::sleep(Duration::from_millis(4));
        }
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
        let before_start = hyprland::cursorpos().ok();
        self.warp_and_settle(x1, y1)?;
        let locked_start = before_start
            .zip(hyprland::cursorpos().ok())
            .is_some_and(|(b, a)| is_pointer_locked(b, a, (x1, y1)));
        self.vp.button(self.time_ms(), button_code(1), wl_pointer::ButtonState::Pressed);
        self.vp.frame();
        self.sync_wayland();
        self.held_button = Some(1);
        thread::sleep(Duration::from_millis(10));
        if locked_start {
            self.send_relative_motion(x2 - x1, y2 - y1, abort);
        } else {
            let drag_origin = hyprland::cursorpos().ok();
            let nx1 = x1 + (x2 - x1) / 10;
            let ny1 = y1 + (y2 - y1) / 10;
            self.warp_instant(nx1, ny1)?;
            let after_step1 = hyprland::cursorpos().ok();
            if drag_origin.zip(after_step1).is_some_and(|(b, a)| is_pointer_locked(b, a, (nx1, ny1)))
            {
                self.agent_pos = after_step1;
                self.send_relative_motion(x2 - x1, y2 - y1, abort);
            } else {
                self.drag_absolute_remaining(x1, y1, x2, y2, abort);
            }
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
        self.warp_and_settle(tx, ty)?;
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

    #[test]
    fn needs_warp_settle_skips_same_position_outside_action_mode() {
        assert!(!needs_warp_settle(Some((100, 200)), (100, 200), CursorParkMode::Direct));
        assert!(!needs_warp_settle(Some((100, 200)), (100, 200), CursorParkMode::Task));
        assert!(needs_warp_settle(Some((100, 200)), (101, 200), CursorParkMode::Direct));
        assert!(needs_warp_settle(None, (100, 200), CursorParkMode::Direct));
        assert!(needs_warp_settle(Some((100, 200)), (100, 200), CursorParkMode::Action));
    }
}
