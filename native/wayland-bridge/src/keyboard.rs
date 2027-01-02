//! Persistent `zwp_virtual_keyboard_v1` with standard 2-group XKB keymap (Group1=US, Group2=RU).
//!
//! Uses only standard letter evdev codes (`16..53`, `41`) for Cyrillic via XKB group switching
//! (`vk.modifiers(mods, 0, 0, group)`), avoiding collisions with Linux media/ACPI/browser codes
//! such as `135=KEY_PASTE`, `142=KEY_SLEEP`, and `158=KEY_BACK`.

use std::collections::HashMap;
use std::os::fd::AsFd;
use std::sync::atomic::{AtomicU8, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use wayland_client::protocol::wl_keyboard::KeyState;
use wayland_client::Connection;
use wayland_protocols_misc::zwp_virtual_keyboard_v1::client::zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1;

use crate::failsafe;
use crate::shm::create_memfd_with_bytes;

pub fn is_aborted(abort: &AtomicU8) -> bool {
    abort.load(Ordering::Acquire) != failsafe::ABORT_NONE
}

fn sleep_abortable(dur: Duration, abort: &AtomicU8) -> bool {
    let deadline = Instant::now() + dur;
    while Instant::now() < deadline {
        if is_aborted(abort) {
            return true;
        }
        let left = deadline.saturating_duration_since(Instant::now());
        thread::sleep(left.min(Duration::from_millis(10)));
    }
    is_aborted(abort)
}

const XKB_KEYMAP_FORMAT_TEXT_V1: u32 = 1;
const MOD_SHIFT: u32 = 1 << 0;
const MOD_CTRL: u32 = 1 << 2;
const MOD_ALT: u32 = 1 << 3;
const MOD_SUPER: u32 = 1 << 6;
const MOD_EVDEV: &[(u32, u32)] = &[
    (MOD_SHIFT, 42),
    (MOD_CTRL, 29),
    (MOD_ALT, 56),
    (MOD_SUPER, 125),
];
const GROUP_US: u32 = 0;
const GROUP_RU: u32 = 1;
const DYN_EVDEV_CODE: u32 = 195; // unassigned in Linux input-event-codes.h

// (evdev, us_lo, us_hi, optional (ru_lo_keysym, ru_hi_keysym)). XKB keycode = evdev + 8.
const BASE_KEYS: &[(u32, &str, &str, Option<(&str, &str)>)] = &[
    (1, "Escape", "Escape", None),
    (2, "1", "exclam", None),
    (3, "2", "at", None),
    (4, "3", "numbersign", None),
    (5, "4", "dollar", None),
    (6, "5", "percent", None),
    (7, "6", "asciicircum", None),
    (8, "7", "ampersand", None),
    (9, "8", "asterisk", None),
    (10, "9", "parenleft", None),
    (11, "0", "parenright", None),
    (12, "minus", "underscore", None),
    (13, "equal", "plus", None),
    (14, "BackSpace", "BackSpace", None),
    (15, "Tab", "ISO_Left_Tab", None),
    (16, "q", "Q", Some(("Cyrillic_shorti", "Cyrillic_SHORTI"))),
    (17, "w", "W", Some(("Cyrillic_tse", "Cyrillic_TSE"))),
    (18, "e", "E", Some(("Cyrillic_u", "Cyrillic_U"))),
    (19, "r", "R", Some(("Cyrillic_ka", "Cyrillic_KA"))),
    (20, "t", "T", Some(("Cyrillic_ie", "Cyrillic_IE"))),
    (21, "y", "Y", Some(("Cyrillic_en", "Cyrillic_EN"))),
    (22, "u", "U", Some(("Cyrillic_ghe", "Cyrillic_GHE"))),
    (23, "i", "I", Some(("Cyrillic_sha", "Cyrillic_SHA"))),
    (24, "o", "O", Some(("Cyrillic_shcha", "Cyrillic_SHCHA"))),
    (25, "p", "P", Some(("Cyrillic_ze", "Cyrillic_ZE"))),
    (26, "bracketleft", "braceleft", Some(("Cyrillic_ha", "Cyrillic_HA"))),
    (27, "bracketright", "braceright", Some(("Cyrillic_hardsign", "Cyrillic_HARDSIGN"))),
    (28, "Return", "Return", None),
    (29, "Control_L", "Control_L", None),
    (30, "a", "A", Some(("Cyrillic_ef", "Cyrillic_EF"))),
    (31, "s", "S", Some(("Cyrillic_yeru", "Cyrillic_YERU"))),
    (32, "d", "D", Some(("Cyrillic_ve", "Cyrillic_VE"))),
    (33, "f", "F", Some(("Cyrillic_a", "Cyrillic_A"))),
    (34, "g", "G", Some(("Cyrillic_pe", "Cyrillic_PE"))),
    (35, "h", "H", Some(("Cyrillic_er", "Cyrillic_ER"))),
    (36, "j", "J", Some(("Cyrillic_o", "Cyrillic_O"))),
    (37, "k", "K", Some(("Cyrillic_el", "Cyrillic_EL"))),
    (38, "l", "L", Some(("Cyrillic_de", "Cyrillic_DE"))),
    (39, "semicolon", "colon", Some(("Cyrillic_zhe", "Cyrillic_ZHE"))),
    (40, "apostrophe", "quotedbl", Some(("Cyrillic_e", "Cyrillic_E"))),
    (41, "grave", "asciitilde", Some(("Cyrillic_io", "Cyrillic_IO"))),
    (42, "Shift_L", "Shift_L", None),
    (43, "backslash", "bar", None),
    (44, "z", "Z", Some(("Cyrillic_ya", "Cyrillic_YA"))),
    (45, "x", "X", Some(("Cyrillic_che", "Cyrillic_CHE"))),
    (46, "c", "C", Some(("Cyrillic_es", "Cyrillic_ES"))),
    (47, "v", "V", Some(("Cyrillic_em", "Cyrillic_EM"))),
    (48, "b", "B", Some(("Cyrillic_i", "Cyrillic_I"))),
    (49, "n", "N", Some(("Cyrillic_te", "Cyrillic_TE"))),
    (50, "m", "M", Some(("Cyrillic_softsign", "Cyrillic_SOFTSIGN"))),
    (51, "comma", "less", Some(("Cyrillic_be", "Cyrillic_BE"))),
    (52, "period", "greater", Some(("Cyrillic_yu", "Cyrillic_YU"))),
    (53, "slash", "question", None),
    (56, "Alt_L", "Alt_L", None),
    (57, "space", "space", None),
    (59, "F1", "F1", None),
    (60, "F2", "F2", None),
    (61, "F3", "F3", None),
    (62, "F4", "F4", None),
    (63, "F5", "F5", None),
    (64, "F6", "F6", None),
    (65, "F7", "F7", None),
    (66, "F8", "F8", None),
    (67, "F9", "F9", None),
    (68, "F10", "F10", None),
    (87, "F11", "F11", None),
    (88, "F12", "F12", None),
    (99, "Print", "Sys_Req", None),
    (102, "Home", "Home", None),
    (103, "Up", "Up", None),
    (104, "Prior", "Prior", None),
    (105, "Left", "Left", None),
    (106, "Right", "Right", None),
    (107, "End", "End", None),
    (108, "Down", "Down", None),
    (109, "Next", "Next", None),
    (110, "Insert", "Insert", None),
    (111, "Delete", "Delete", None),
    (125, "Super_L", "Super_L", None),
];

// (ru_lo, ru_hi, evdev) matching the ЙЦУКЕН slots in BASE_KEYS above.
const CYRILLIC_MAP: &[(char, char, u32)] = &[
    ('й', 'Й', 16), ('ц', 'Ц', 17), ('у', 'У', 18), ('к', 'К', 19), ('е', 'Е', 20), ('н', 'Н', 21),
    ('г', 'Г', 22), ('ш', 'Ш', 23), ('щ', 'Щ', 24), ('з', 'З', 25), ('х', 'Х', 26), ('ъ', 'Ъ', 27),
    ('ф', 'Ф', 30), ('ы', 'Ы', 31), ('в', 'В', 32), ('а', 'А', 33), ('п', 'П', 34), ('р', 'Р', 35),
    ('о', 'О', 36), ('л', 'Л', 37), ('д', 'Д', 38), ('ж', 'Ж', 39), ('э', 'Э', 40), ('ё', 'Ё', 41),
    ('я', 'Я', 44), ('ч', 'Ч', 45), ('с', 'С', 46), ('м', 'М', 47), ('и', 'И', 48), ('т', 'Т', 49),
    ('ь', 'Ь', 50), ('б', 'Б', 51), ('ю', 'Ю', 52),
];

const ASCII_SHIFTED: &[(char, u32, bool)] = &[
    ('!', 2, true), ('@', 3, true), ('#', 4, true), ('$', 5, true), ('%', 6, true),
    ('^', 7, true), ('&', 8, true), ('*', 9, true), ('(', 10, true), (')', 11, true),
    ('-', 12, false), ('_', 12, true), ('=', 13, false), ('+', 13, true),
    ('[', 26, false), ('{', 26, true), (']', 27, false), ('}', 27, true),
    (';', 39, false), (':', 39, true), ('\'', 40, false), ('"', 40, true),
    ('`', 41, false), ('~', 41, true), ('\\', 43, false), ('|', 43, true),
    (',', 51, false), ('<', 51, true), ('.', 52, false), ('>', 52, true),
    ('/', 53, false), ('?', 53, true), (' ', 57, false), ('\n', 28, false), ('\t', 15, false),
];

pub fn build_keymap(dynamic_char: Option<char>) -> String {
    let mut keycodes = String::new();
    let mut symbols = String::new();
    for &(ev, s1, s2, ru) in BASE_KEYS {
        let kc = ev + 8;
        keycodes.push_str(&format!("  <K{ev}> = {kc};\n"));
        if let Some((r1, r2)) = ru {
            symbols.push_str(&format!("  key <K{ev}> {{ [ {s1}, {s2} ], [ {r1}, {r2} ] }};\n"));
        } else {
            symbols.push_str(&format!("  key <K{ev}> {{ [ {s1}, {s2} ] }};\n"));
        }
    }
    if let Some(ch) = dynamic_char {
        keycodes.push_str(&format!("  <KDYN> = {};\n", DYN_EVDEV_CODE + 8));
        symbols.push_str(&format!("  key <KDYN> {{ [ U{:04X} ] }};\n", ch as u32));
    }
    format!(
        "xkb_keymap {{\n\
xkb_keycodes \"compuse\" {{\n  minimum = 8;\n  maximum = 255;\n{keycodes}}};\n\
xkb_types \"complete\" {{ include \"complete\" }};\n\
xkb_compatibility \"complete\" {{ include \"complete\" }};\n\
xkb_symbols \"compuse\" {{\n  name[Group1] = \"US\";\n  name[Group2] = \"RU\";\n{symbols}\
  modifier_map Shift {{ <K42> }};\n\
  modifier_map Control {{ <K29> }};\n\
  modifier_map Mod1 {{ <K56> }};\n\
  modifier_map Mod4 {{ <K125> }};\n\
}};\n}};\n"
    )
}

fn modifier_bit(name: &str) -> Option<u32> {
    match name.to_lowercase().as_str() {
        "shift" | "shift_l" | "lshift" | "rshift" | "shift_r" => Some(MOD_SHIFT),
        "ctrl" | "control" | "control_l" | "lctrl" | "rctrl" | "control_r" => Some(MOD_CTRL),
        "alt" | "alt_l" | "lalt" | "option" | "ralt" | "alt_r" => Some(MOD_ALT),
        "super" | "super_l" | "win" | "meta" | "cmd" | "command" | "rsuper" => Some(MOD_SUPER),
        _ => None,
    }
}

fn named_evdev(name: &str) -> Option<(u32, bool, u32)> {
    let lower = name.to_lowercase();
    let code = match lower.as_str() {
        "esc" | "escape" => 1,
        "backspace" => 14,
        "tab" => 15,
        "return" | "enter" | "kp_enter" => 28,
        "space" => 57,
        "f1" => 59, "f2" => 60, "f3" => 61, "f4" => 62, "f5" => 63, "f6" => 64,
        "f7" => 65, "f8" => 66, "f9" => 67, "f10" => 68, "f11" => 87, "f12" => 88,
        "home" => 102, "up" | "arrowup" => 103, "page_up" | "pageup" => 104,
        "left" | "arrowleft" => 105, "right" | "arrowright" => 106, "end" => 107,
        "down" | "arrowdown" => 108, "page_down" | "pagedown" => 109,
        "insert" => 110, "delete" | "forwarddelete" => 111,
        "print" | "printscreen" | "sysrq" => 99,
        "minus" | "hyphen" => return Some((12, false, GROUP_US)),
        "equal" | "equals" => return Some((13, false, GROUP_US)),
        "plus" => return Some((13, true, GROUP_US)),
        "underscore" => return Some((12, true, GROUP_US)),
        "comma" => return Some((51, false, GROUP_US)),
        "period" | "dot" => return Some((52, false, GROUP_US)),
        "slash" => return Some((53, false, GROUP_US)),
        "backslash" => return Some((43, false, GROUP_US)),
        "semicolon" => return Some((39, false, GROUP_US)),
        "colon" => return Some((39, true, GROUP_US)),
        "apostrophe" | "quote" => return Some((40, false, GROUP_US)),
        "quotedbl" => return Some((40, true, GROUP_US)),
        "grave" | "backtick" => return Some((41, false, GROUP_US)),
        _ => return None,
    };
    Some((code, false, GROUP_US))
}

type CharSpec = (u32, bool, u32); // (evdev_code, needs_shift, xkb_group)

fn build_char_map() -> HashMap<char, CharSpec> {
    let mut map = HashMap::new();
    for (i, d) in "1234567890".chars().enumerate() {
        map.insert(d, (2 + i as u32, false, GROUP_US));
    }
    for &(ev, s1, s2, _) in BASE_KEYS {
        if s1.len() == 1 && s2.len() == 1 {
            if let (Some(lo), Some(hi)) = (s1.chars().next(), s2.chars().next()) {
                map.insert(lo, (ev, false, GROUP_US));
                map.insert(hi, (ev, true, GROUP_US));
            }
        }
    }
    for &(ch, ev, shift) in ASCII_SHIFTED {
        map.insert(ch, (ev, shift, GROUP_US));
    }
    for &(lo, hi, ev) in CYRILLIC_MAP {
        map.insert(lo, (ev, false, GROUP_RU));
        map.insert(hi, (ev, true, GROUP_RU));
    }
    map
}

/// Unified keyboard timing profile applied consistently to all key events.
#[derive(Debug, Clone, Copy)]
pub struct KeyTiming {
    pub mod_settle: Duration,
    pub key_hold: Duration,
    pub inter_key: Duration,
}

impl Default for KeyTiming {
    fn default() -> Self {
        Self {
            mod_settle: Duration::from_millis(6),
            key_hold: Duration::from_millis(8),
            inter_key: Duration::from_millis(4),
        }
    }
}

pub struct KeyboardController {
    conn: Connection,
    vk: ZwpVirtualKeyboardV1,
    started: Instant,
    timing: KeyTiming,
    char_map: HashMap<char, CharSpec>,
    held_keys: Vec<u32>,
    held_mods: u32,
    current_dynamic: Option<char>,
    last_mods: Option<(u32, u32)>,
}

fn should_emit_mods(last: Option<(u32, u32)>, mods: u32, group: u32) -> bool {
    last != Some((mods, group))
}

fn modifier_key_transitions(prev_mods: u32, next_mods: u32) -> (Vec<u32>, Vec<u32>) {
    let mut to_press = Vec::new();
    let mut to_release = Vec::new();
    for &(bit, code) in MOD_EVDEV {
        if prev_mods & bit == 0 && next_mods & bit != 0 {
            to_press.push(code);
        }
    }
    for &(bit, code) in MOD_EVDEV.iter().rev() {
        if prev_mods & bit != 0 && next_mods & bit == 0 {
            to_release.push(code);
        }
    }
    (to_press, to_release)
}

fn post_type_mods(held_mods: u32, current_group: u32) -> (u32, u32) {
    // Strip transient Shift while keeping the active XKB group sticky across streamed chunks.
    (held_mods & !MOD_SHIFT, current_group)
}

impl KeyboardController {
    pub fn new(conn: Connection, vk: ZwpVirtualKeyboardV1) -> Result<Self, String> {
        let mut ctrl = Self {
            conn,
            vk,
            started: Instant::now(),
            timing: KeyTiming::default(),
            char_map: build_char_map(),
            held_keys: Vec::new(),
            held_mods: 0,
            current_dynamic: None,
            last_mods: None,
        };
        ctrl.upload_keymap(None)?;
        Ok(ctrl)
    }

    fn flush(&self) {
        let _ = self.conn.flush();
    }

    fn sync_wayland(&self) {
        if self.conn.roundtrip().is_err() {
            self.flush();
        }
    }

    fn time_ms(&self) -> u32 {
        self.started.elapsed().as_millis() as u32
    }

    fn upload_keymap(&mut self, dynamic: Option<char>) -> Result<(), String> {
        let text = build_keymap(dynamic);
        let file = create_memfd_with_bytes("comp-use-xkb", text.as_bytes())?;
        self.vk
            .keymap(XKB_KEYMAP_FORMAT_TEXT_V1, file.as_fd(), text.len() as u32);
        self.sync_wayland();
        self.current_dynamic = dynamic;
        self.last_mods = None;
        Ok(())
    }

    fn set_mods(&mut self, mods: u32, group: u32) {
        if !should_emit_mods(self.last_mods, mods, group) {
            return;
        }
        let prev_mods = self.last_mods.map_or(0, |(m, _)| m);
        let (to_press, to_release) = modifier_key_transitions(prev_mods, mods);
        for code in to_press {
            self.vk.key(self.time_ms(), code, KeyState::Pressed.into());
        }
        for code in to_release {
            self.vk.key(self.time_ms(), code, KeyState::Released.into());
        }
        self.vk.modifiers(mods, 0, 0, group);
        self.sync_wayland();
        if !self.timing.mod_settle.is_zero() {
            thread::sleep(self.timing.mod_settle);
        }
        self.last_mods = Some((mods, group));
    }

    fn tap_evdev(&self, code: u32) {
        self.vk.key(self.time_ms(), code, KeyState::Pressed.into());
        self.flush();
        thread::sleep(self.timing.key_hold);
        self.vk.key(self.time_ms(), code, KeyState::Released.into());
        self.sync_wayland();
        if !self.timing.inter_key.is_zero() {
            thread::sleep(self.timing.inter_key);
        }
    }

    fn resolve_key(&self, key: &str) -> Option<CharSpec> {
        if let Some(res) = named_evdev(key) {
            return Some(res);
        }
        let mut chars = key.chars();
        let ch = chars.next()?;
        if chars.next().is_some() {
            return None;
        }
        self.char_map.get(&ch).copied()
    }

    pub fn with_held_mods<T, F>(&mut self, held: &[String], f: F) -> T
    where
        F: FnOnce() -> T,
    {
        let mut temp_mods = 0u32;
        for k in held {
            if let Some(bit) = modifier_bit(k) {
                temp_mods |= bit;
            }
        }
        let added = temp_mods & !self.held_mods;
        if added != 0 {
            self.set_mods(self.held_mods | added, GROUP_US);
        }
        let out = f();
        if added != 0 {
            self.set_mods(self.held_mods, GROUP_US);
        }
        out
    }

    pub fn press(&mut self, keys: &[String], held: &[String], abort: &AtomicU8) {
        if is_aborted(abort) {
            self.release_all();
            return;
        }
        let mut temp_mods = 0u32;
        let mut plain = Vec::new();
        for k in keys.iter().chain(held.iter()) {
            if let Some(bit) = modifier_bit(k) {
                temp_mods |= bit;
            } else if keys.contains(k) {
                plain.push(k);
            }
        }
        let active_mods = self.held_mods | temp_mods;
        if plain.is_empty() {
            if temp_mods != 0 {
                self.set_mods(active_mods, GROUP_US);
                let _ = sleep_abortable(Duration::from_millis(8), abort);
                self.set_mods(self.held_mods, GROUP_US);
            }
            return;
        }
        for k in plain {
            if is_aborted(abort) {
                self.release_all();
                return;
            }
            let Some((code, needs_shift, group)) = self.resolve_key(k) else {
                continue;
            };
            let mods = if needs_shift { active_mods | MOD_SHIFT } else { active_mods };
            self.set_mods(mods, group);
            self.tap_evdev(code);
            self.set_mods(self.held_mods, GROUP_US);
        }
    }

    pub fn keydown(&mut self, keys: &[String]) {
        for k in keys {
            if let Some(bit) = modifier_bit(k) {
                self.held_mods |= bit;
                self.set_mods(self.held_mods, GROUP_US);
                continue;
            }
            if let Some((code, _, _)) = self.resolve_key(k) {
                if !self.held_keys.contains(&code) {
                    self.vk.key(self.time_ms(), code, KeyState::Pressed.into());
                    self.flush();
                    self.held_keys.push(code);
                }
            }
        }
    }

    pub fn keyup(&mut self, keys: &[String]) {
        if keys.is_empty() {
            self.release_all();
            return;
        }
        for k in keys {
            if let Some(bit) = modifier_bit(k) {
                self.held_mods &= !bit;
                self.set_mods(self.held_mods, GROUP_US);
                continue;
            }
            if let Some((code, _, _)) = self.resolve_key(k) {
                if let Some(pos) = self.held_keys.iter().position(|&c| c == code) {
                    self.vk.key(self.time_ms(), code, KeyState::Released.into());
                    self.flush();
                    self.held_keys.remove(pos);
                }
            }
        }
    }

    pub fn type_text(&mut self, text: &str, delay_ms: u64, abort: &AtomicU8) -> Result<(), String> {
        for ch in text.chars() {
            if is_aborted(abort) {
                self.release_all();
                return Ok(());
            }
            let (code, needs_shift, group) = if let Some(spec) = self.char_map.get(&ch).copied() {
                spec
            } else {
                if self.current_dynamic != Some(ch) {
                    self.upload_keymap(Some(ch))?;
                }
                (DYN_EVDEV_CODE, false, GROUP_US)
            };
            let mods = if needs_shift { self.held_mods | MOD_SHIFT } else { self.held_mods };
            self.set_mods(mods, group);
            self.tap_evdev(code);
            if delay_ms > 0 && sleep_abortable(Duration::from_millis(delay_ms), abort) {
                self.release_all();
                return Ok(());
            }
        }
        let active_group = self.last_mods.map_or(GROUP_US, |(_, g)| g);
        let (rest_mods, rest_group) = post_type_mods(self.held_mods, active_group);
        self.set_mods(rest_mods, rest_group);
        Ok(())
    }

    pub fn release_all(&mut self) {
        let ts = self.started.elapsed().as_millis() as u32;
        let released_any = !self.held_keys.is_empty();
        for code in self.held_keys.drain(..).rev() {
            self.vk.key(ts, code, KeyState::Released.into());
        }
        if released_any {
            self.flush();
        }
        if self.held_mods != 0 || self.last_mods.is_some_and(|(m, _)| m != 0) {
            self.held_mods = 0;
            self.set_mods(0, GROUP_US);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keymap_uses_two_groups_us_and_ru() {
        let map = build_keymap(Some('—'));
        assert!(map.contains("name[Group1] = \"US\";"));
        assert!(map.contains("name[Group2] = \"RU\";"));
        assert!(map.contains("Cyrillic_es, Cyrillic_ES"));
        assert!(map.contains("Cyrillic_yeru, Cyrillic_YERU"));
        assert!(map.contains("Cyrillic_io, Cyrillic_IO"));
        assert!(map.contains("U2014"));
        assert!(map.contains("Mod4 { <K125> }"));
    }

    #[test]
    fn char_map_avoids_media_keycodes_and_sets_groups() {
        let cm = build_char_map();
        for (&ch, &(ev, _, _)) in &cm {
            assert!(ev <= 125, "char {ch:?} mapped to unsafe evdev code {ev}");
        }
        assert_eq!(cm.get(&'a'), Some(&(30, false, GROUP_US)));
        assert_eq!(cm.get(&'а'), Some(&(33, false, GROUP_RU)));
        assert_eq!(cm.get(&'А'), Some(&(33, true, GROUP_RU)));
        assert_eq!(cm.get(&'ы'), Some(&(31, false, GROUP_RU)));
        assert_eq!(cm.get(&'е'), Some(&(20, false, GROUP_RU)));
        assert_eq!(cm.get(&'ё'), Some(&(41, false, GROUP_RU)));
        assert_eq!(cm.get(&'+'), Some(&(13, true, GROUP_US)));
        assert_eq!(modifier_bit("super"), Some(MOD_SUPER));
    }

    #[test]
    fn should_emit_mods_deduplicates_unchanged_state() {
        assert!(should_emit_mods(None, 0, GROUP_US));
        assert!(!should_emit_mods(Some((0, GROUP_US)), 0, GROUP_US));
        assert!(should_emit_mods(Some((0, GROUP_US)), MOD_SHIFT, GROUP_US));
        assert!(should_emit_mods(Some((0, GROUP_US)), 0, GROUP_RU));
    }

    #[test]
    fn modifier_key_transitions_presses_and_releases_in_order() {
        let (press, rel) = modifier_key_transitions(0, MOD_CTRL | MOD_SHIFT);
        assert_eq!(press, vec![42, 29]);
        assert!(rel.is_empty());

        let (press, rel) = modifier_key_transitions(MOD_CTRL | MOD_SHIFT, MOD_ALT);
        assert_eq!(press, vec![56]);
        assert_eq!(rel, vec![29, 42]);

        let (press, rel) = modifier_key_transitions(MOD_CTRL | MOD_SHIFT, 0);
        assert!(press.is_empty());
        assert_eq!(rel, vec![29, 42]);

        let (press, rel) = modifier_key_transitions(MOD_SHIFT, MOD_SHIFT);
        assert!(press.is_empty());
        assert!(rel.is_empty());
    }

    #[test]
    fn key_timing_and_aliases_match_qwen4_and_qt6_contract() {
        let timing = KeyTiming::default();
        assert_eq!(timing.mod_settle, Duration::from_millis(6));
        assert_eq!(timing.key_hold, Duration::from_millis(8));
        assert_eq!(timing.inter_key, Duration::from_millis(4));

        assert_eq!(named_evdev("arrowleft"), Some((105, false, GROUP_US)));
        assert_eq!(named_evdev("arrowright"), Some((106, false, GROUP_US)));
        assert_eq!(named_evdev("arrowup"), Some((103, false, GROUP_US)));
        assert_eq!(named_evdev("arrowdown"), Some((108, false, GROUP_US)));
        assert_eq!(named_evdev("print"), Some((99, false, GROUP_US)));
        assert_eq!(named_evdev("printscreen"), Some((99, false, GROUP_US)));
        assert_eq!(named_evdev("sysrq"), Some((99, false, GROUP_US)));

        let map = build_keymap(None);
        assert!(map.contains("<K99> = 107;"));
        assert!(map.contains("Print"));
        assert_eq!(post_type_mods(MOD_SHIFT | MOD_CTRL, GROUP_RU), (MOD_CTRL, GROUP_RU));
        assert_eq!(post_type_mods(0, GROUP_US), (0, GROUP_US));
    }

    #[test]
    fn sleep_abortable_exits_immediately_when_abort_is_set() {
        let abort = AtomicU8::new(failsafe::ABORT_NONE);
        assert!(!is_aborted(&abort));
        abort.store(failsafe::ABORT_DOUBLE_ESC, Ordering::Release);
        assert!(is_aborted(&abort));
        let t0 = Instant::now();
        assert!(sleep_abortable(Duration::from_millis(500), &abort));
        assert!(t0.elapsed() < Duration::from_millis(100));
    }
}
