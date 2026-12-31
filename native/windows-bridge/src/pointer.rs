//! Win32 `SendInput` mouse controller with pixel-center `MOUSEEVENTF_VIRTUALDESK` precision.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ClickMode {
    #[default]
    Mouse,
    Pen,
}

/// Return true when a click is eligible for Win32 synthetic pen-tap injection.
pub fn should_use_pen_tap(mode: ClickMode, button: u8, count: u8, held_empty: bool) -> bool {
    mode == ClickMode::Pen && button == 1 && count == 1 && held_empty
}

/// Convert a physical desktop coordinate `(pos)` into Win32 `0..65535` virtual-desktop units.
/// Targets the pixel center (`+ 0.5`) to avoid 1 px rounding drift on small targets.
pub fn to_virtual_desk_coord(pos: i32, origin: i32, span: i32) -> i32 {
    let safe_span = span.max(1) as f64;
    let clamped = (pos - origin).clamp(0, span.max(1) - 1) as f64;
    (((clamped + 0.5) * 65535.0) / safe_span).round().clamp(0.0, 65535.0) as i32
}

#[cfg(target_os = "windows")]
mod imp {
    use super::{ClickMode, should_use_pen_tap, to_virtual_desk_coord};
    use crate::monitors::{cursor_pos, virtual_desktop_rect};
    use bridge_core::failsafe_logic::ABORT_NONE;
    use std::mem;
    use std::sync::atomic::{AtomicU8, Ordering};
    use std::thread;
    use std::time::Duration;
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        INPUT, INPUT_0, INPUT_MOUSE, MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_LEFTDOWN,
        MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP, MOUSEEVENTF_MOVE,
        MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP, MOUSEEVENTF_VIRTUALDESK, MOUSEEVENTF_WHEEL,
        MOUSEINPUT, SendInput,
    };

    const WHEEL_DELTA: i32 = 120;

    fn send_mouse(mi: MOUSEINPUT) {
        let input = INPUT { r#type: INPUT_MOUSE, Anonymous: INPUT_0 { mi } };
        unsafe {
            let _ = SendInput(&[input], mem::size_of::<INPUT>() as i32);
        }
    }

    fn button_flags(button: u8, down: bool) -> windows::Win32::UI::Input::KeyboardAndMouse::MOUSE_EVENT_FLAGS {
        match (button, down) {
            (2, true) => MOUSEEVENTF_MIDDLEDOWN,
            (2, false) => MOUSEEVENTF_MIDDLEUP,
            (3, true) => MOUSEEVENTF_RIGHTDOWN,
            (3, false) => MOUSEEVENTF_RIGHTUP,
            (_, true) => MOUSEEVENTF_LEFTDOWN,
            (_, false) => MOUSEEVENTF_LEFTUP,
        }
    }

    pub struct PointerController {
        last_agent_pos: Option<(i32, i32)>,
        held_buttons: Vec<u8>,
        click_mode: ClickMode,
    }

    impl PointerController {
        pub fn new(click_mode: ClickMode) -> Self {
            Self { last_agent_pos: cursor_pos(), held_buttons: Vec::new(), click_mode }
        }

        pub fn agent_pos(&self) -> Option<(i32, i32)> {
            self.last_agent_pos.or_else(cursor_pos)
        }

        pub fn move_virtual(&mut self, x: i32, y: i32) -> Result<(), String> {
            let (vx, vy, vw, vh) = virtual_desktop_rect();
            let dx = to_virtual_desk_coord(x, vx, vw);
            let dy = to_virtual_desk_coord(y, vy, vh);
            send_mouse(MOUSEINPUT {
                dx,
                dy,
                dwFlags: MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                ..Default::default()
            });
            self.last_agent_pos = Some((x, y));
            Ok(())
        }

        pub fn button(
            &mut self,
            pos: Option<(i32, i32)>,
            button: u8,
            down: bool,
            abort: &AtomicU8,
        ) -> Result<(), String> {
            if abort.load(Ordering::SeqCst) != ABORT_NONE {
                return Ok(());
            }
            if let Some((x, y)) = pos {
                self.move_virtual(x, y)?;
                thread::sleep(Duration::from_millis(4));
            }
            send_mouse(MOUSEINPUT { dwFlags: button_flags(button, down), ..Default::default() });
            if down {
                if !self.held_buttons.contains(&button) {
                    self.held_buttons.push(button);
                }
            } else {
                self.held_buttons.retain(|&b| b != button);
            }
            Ok(())
        }

        pub fn click(
            &mut self,
            pos: Option<(i32, i32)>,
            button: u8,
            count: u8,
            held_empty: bool,
            abort: &AtomicU8,
        ) -> Result<(), String> {
            if abort.load(Ordering::SeqCst) != ABORT_NONE {
                return Ok(());
            }
            // Pen-tap hook point: when `Win32_UI_Input_Pointer` is enabled on Windows,
            // route eligible taps to `InjectSyntheticPointerInput`; fallback cleanly to `SendInput`.
            let _ = should_use_pen_tap(self.click_mode, button, count, held_empty);
            if let Some((x, y)) = pos {
                self.move_virtual(x, y)?;
                thread::sleep(Duration::from_millis(6));
            }
            let clicks = count.max(1);
            for i in 0..clicks {
                if abort.load(Ordering::SeqCst) != ABORT_NONE {
                    break;
                }
                send_mouse(MOUSEINPUT { dwFlags: button_flags(button, true), ..Default::default() });
                thread::sleep(Duration::from_millis(8));
                send_mouse(MOUSEINPUT { dwFlags: button_flags(button, false), ..Default::default() });
                if i + 1 < clicks {
                    thread::sleep(Duration::from_millis(40));
                }
            }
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
            self.button(Some((x1, y1)), 1, true, abort)?;
            let steps = 12i32;
            for step in 1..=steps {
                if abort.load(Ordering::SeqCst) != ABORT_NONE {
                    break;
                }
                let t = step as f64 / steps as f64;
                let cx = (x1 as f64 + (x2 - x1) as f64 * t).round() as i32;
                let cy = (y1 as f64 + (y2 - y1) as f64 * t).round() as i32;
                self.move_virtual(cx, cy)?;
                thread::sleep(Duration::from_millis(8));
            }
            self.button(None, 1, false, abort)?;
            Ok(())
        }

        pub fn scroll(
            &mut self,
            delta: i32,
            pos: Option<(i32, i32)>,
            abort: &AtomicU8,
        ) -> Result<(), String> {
            if abort.load(Ordering::SeqCst) != ABORT_NONE {
                return Ok(());
            }
            if let Some((x, y)) = pos {
                self.move_virtual(x, y)?;
                thread::sleep(Duration::from_millis(4));
            }
            let mouse_data = (delta.clamp(-10, 10) * WHEEL_DELTA) as u32;
            send_mouse(MOUSEINPUT { mouseData: mouse_data, dwFlags: MOUSEEVENTF_WHEEL, ..Default::default() });
            Ok(())
        }

        pub fn release_all(&mut self) {
            let buttons = std::mem::take(&mut self.held_buttons);
            for btn in buttons {
                send_mouse(MOUSEINPUT { dwFlags: button_flags(btn, false), ..Default::default() });
            }
        }
    }
}

#[cfg(target_os = "windows")]
pub use imp::PointerController;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn virtual_desk_coord_handles_primary_negative_and_edges() {
        let mid = to_virtual_desk_coord(960, 0, 1920);
        assert!((mid - 32784).abs() <= 1, "got {mid}");

        let left_edge = to_virtual_desk_coord(-1920, -1920, 3840);
        assert!((0..=20).contains(&left_edge), "got {left_edge}");

        let right_edge = to_virtual_desk_coord(1919, -1920, 3840);
        assert!((65515..=65535).contains(&right_edge), "got {right_edge}");
    }

    #[test]
    fn should_use_pen_tap_matches_eligibility_rules() {
        assert!(should_use_pen_tap(ClickMode::Pen, 1, 1, true));
        assert!(!should_use_pen_tap(ClickMode::Mouse, 1, 1, true));
        assert!(!should_use_pen_tap(ClickMode::Pen, 3, 1, true));
        assert!(!should_use_pen_tap(ClickMode::Pen, 1, 2, true));
        assert!(!should_use_pen_tap(ClickMode::Pen, 1, 1, false));
    }
}
