//! Win32 `SendInput` keyboard controller (`VK_*` + `MAPVK_VK_TO_VSC_EX` + `KEYEVENTF_UNICODE`).

/// Map canonical RIL key names to Windows Virtual-Key (`VK_*`) codes.
pub fn ril_key_to_vk(raw: &str) -> Option<u16> {
    let key = raw.trim().to_ascii_lowercase();
    if let Some(vk) = match key.as_str() {
        "ctrl" | "control" | "control_l" => Some(0xA2),       // VK_LCONTROL
        "shift" | "shift_l" => Some(0xA0),                    // VK_LSHIFT
        "alt" | "alt_l" | "option" => Some(0xA4),             // VK_LMENU
        "super" | "super_l" | "win" | "meta" | "cmd" | "command" => Some(0x5B), // VK_LWIN
        "return" | "enter" | "kp_enter" => Some(0x0D),        // VK_RETURN
        "tab" => Some(0x09),                                  // VK_TAB
        "space" => Some(0x20),                                // VK_SPACE
        "backspace" => Some(0x08),                            // VK_BACK
        "delete" | "forwarddelete" => Some(0x2E),             // VK_DELETE
        "insert" => Some(0x2D),                               // VK_INSERT
        "escape" | "esc" => Some(0x1B),                       // VK_ESCAPE
        "left" | "arrowleft" => Some(0x25),                   // VK_LEFT
        "up" | "arrowup" => Some(0x26),                       // VK_UP
        "right" | "arrowright" => Some(0x27),                 // VK_RIGHT
        "down" | "arrowdown" => Some(0x28),                   // VK_DOWN
        "home" => Some(0x24),                                 // VK_HOME
        "end" => Some(0x23),                                  // VK_END
        "page_up" | "pageup" => Some(0x21),                   // VK_PRIOR
        "page_down" | "pagedown" => Some(0x22),               // VK_NEXT
        "print" | "printscreen" | "sysrq" => Some(0x2C),      // VK_SNAPSHOT
        "capslock" => Some(0x14),                             // VK_CAPITAL
        "apps" | "menu" => Some(0x5D),                        // VK_APPS
        "minus" | "hyphen" | "-" | "_" | "underscore" => Some(0xBD),
        "plus" | "equal" | "equals" | "=" | "+" => Some(0xBB),
        "comma" | "," | "<" | "less" => Some(0xBC),
        "period" | "dot" | "." | ">" | "greater" => Some(0xBE),
        "slash" | "/" | "?" | "question" => Some(0xBF),
        "backslash" | "\\" | "|" | "bar" | "pipe" => Some(0xDC),
        "semicolon" | ";" | ":" | "colon" => Some(0xBA),
        "apostrophe" | "quote" | "'" | "\"" | "quotedbl" => Some(0xDE),
        "grave" | "backtick" | "`" | "~" | "asciitilde" | "tilde" => Some(0xC0),
        "bracketleft" | "[" | "{" | "braceleft" => Some(0xDB),
        "bracketright" | "]" | "}" | "braceright" => Some(0xDD),
        _ => None,
    } {
        return Some(vk);
    }
    if let Some(num) = key.strip_prefix('f').and_then(|s| s.parse::<u16>().ok()) {
        if (1..=12).contains(&num) {
            return Some(0x70 + (num - 1));
        }
    }
    if key.len() == 1 {
        let ch = key.as_bytes()[0];
        if ch.is_ascii_lowercase() {
            return Some(ch.to_ascii_uppercase() as u16);
        }
        if ch.is_ascii_digit() {
            return Some(ch as u16);
        }
    }
    None
}

#[cfg(target_os = "windows")]
mod imp {
    use super::ril_key_to_vk;
    use bridge_core::failsafe_logic::ABORT_NONE;
    use std::mem;
    use std::sync::atomic::{AtomicU8, Ordering};
    use std::thread;
    use std::time::Duration;
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        INPUT, INPUT_0, INPUT_KEYBOARD, KEYBD_EVENT_FLAGS, KEYBDINPUT, KEYEVENTF_EXTENDEDKEY,
        KEYEVENTF_KEYUP, KEYEVENTF_UNICODE, MAPVK_VK_TO_VSC_EX, MapVirtualKeyW, SendInput,
        VIRTUAL_KEY,
    };

    fn send_kb(ki: KEYBDINPUT) {
        let input = INPUT { r#type: INPUT_KEYBOARD, Anonymous: INPUT_0 { ki } };
        unsafe {
            let _ = SendInput(&[input], mem::size_of::<INPUT>() as i32);
        }
    }

    fn send_vk(vk: u16, down: bool) {
        let sc_ex = unsafe { MapVirtualKeyW(vk as u32, MAPVK_VK_TO_VSC_EX) };
        let mut flags = if down { KEYBD_EVENT_FLAGS(0) } else { KEYEVENTF_KEYUP };
        let prefix = (sc_ex >> 8) & 0xFF;
        if prefix == 0xE0 || prefix == 0xE1 {
            flags |= KEYEVENTF_EXTENDEDKEY;
        }
        send_kb(KEYBDINPUT {
            wVk: VIRTUAL_KEY(vk),
            wScan: (sc_ex & 0xFF) as u16,
            dwFlags: flags,
            ..Default::default()
        });
    }

    fn send_unicode_unit(unit: u16, down: bool) {
        let mut flags = KEYEVENTF_UNICODE;
        if !down {
            flags |= KEYEVENTF_KEYUP;
        }
        send_kb(KEYBDINPUT { wVk: VIRTUAL_KEY(0), wScan: unit, dwFlags: flags, ..Default::default() });
    }

    pub struct KeyboardController {
        held_vks: Vec<u16>,
    }

    impl KeyboardController {
        pub fn new() -> Self {
            Self { held_vks: Vec::new() }
        }

        pub fn with_held_mods<T>(&mut self, held: &[String], f: impl FnOnce() -> T) -> T {
            let mut pushed = Vec::new();
            for name in held {
                if let Some(vk) = ril_key_to_vk(name) {
                    if !self.held_vks.contains(&vk) {
                        send_vk(vk, true);
                        self.held_vks.push(vk);
                        pushed.push(vk);
                    }
                }
            }
            let out = f();
            for vk in pushed.into_iter().rev() {
                send_vk(vk, false);
                self.held_vks.retain(|&h| h != vk);
            }
            out
        }

        pub fn keydown(&mut self, keys: &[String]) {
            for name in keys {
                if let Some(vk) = ril_key_to_vk(name) {
                    send_vk(vk, true);
                    if !self.held_vks.contains(&vk) {
                        self.held_vks.push(vk);
                    }
                }
            }
        }

        pub fn keyup(&mut self, keys: &[String]) {
            if keys.is_empty() {
                self.release_all();
                return;
            }
            for name in keys {
                if let Some(vk) = ril_key_to_vk(name) {
                    send_vk(vk, false);
                    self.held_vks.retain(|&h| h != vk);
                }
            }
        }

        pub fn press(&mut self, keys: &[String], held: &[String], abort: &AtomicU8) {
            if abort.load(Ordering::SeqCst) != ABORT_NONE {
                return;
            }
            self.with_held_mods(held, || {
                let vks: Vec<u16> = keys.iter().filter_map(|k| ril_key_to_vk(k)).collect();
                for &vk in &vks {
                    if abort.load(Ordering::SeqCst) != ABORT_NONE {
                        break;
                    }
                    send_vk(vk, true);
                    thread::sleep(Duration::from_millis(6));
                }
                thread::sleep(Duration::from_millis(8));
                for &vk in vks.iter().rev() {
                    send_vk(vk, false);
                    thread::sleep(Duration::from_millis(4));
                }
            });
        }

        pub fn type_text(&mut self, text: &str, delay_ms: u64, abort: &AtomicU8) -> Result<(), String> {
            let mut utf16_buf = [0u16; 2];
            for ch in text.chars() {
                if abort.load(Ordering::SeqCst) != ABORT_NONE {
                    return Ok(());
                }
                match ch {
                    '\n' | '\r' => {
                        send_vk(0x0D, true);
                        send_vk(0x0D, false);
                    }
                    '\t' => {
                        send_vk(0x09, true);
                        send_vk(0x09, false);
                    }
                    other => {
                        for &unit in other.encode_utf16(&mut utf16_buf).iter() {
                            send_unicode_unit(unit, true);
                            send_unicode_unit(unit, false);
                        }
                    }
                }
                if delay_ms > 0 {
                    thread::sleep(Duration::from_millis(delay_ms));
                }
            }
            Ok(())
        }

        pub fn release_all(&mut self) {
            let vks = std::mem::take(&mut self.held_vks);
            for vk in vks.into_iter().rev() {
                send_vk(vk, false);
            }
        }
    }
}

#[cfg(target_os = "windows")]
pub use imp::KeyboardController;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_core_ril_keys_and_aliases() {
        assert_eq!(ril_key_to_vk("ctrl"), Some(0xA2));
        assert_eq!(ril_key_to_vk("super"), Some(0x5B));
        assert_eq!(ril_key_to_vk("win"), Some(0x5B));
        assert_eq!(ril_key_to_vk("return"), Some(0x0D));
        assert_eq!(ril_key_to_vk("t"), Some(0x54));
        assert_eq!(ril_key_to_vk("f12"), Some(0x7B));
        assert_eq!(ril_key_to_vk("printscreen"), Some(0x2C));
        assert_eq!(ril_key_to_vk("page_up"), Some(0x21));
        assert_eq!(ril_key_to_vk("+"), Some(0xBB));
    }
}
