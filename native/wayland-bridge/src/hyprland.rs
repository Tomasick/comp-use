//! Direct Unix socket IPC client for Hyprland (`.socket.sock`).

use std::env;
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::time::Duration;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SavedUserCursor {
    pub x: i32,
    pub y: i32,
    pub follow_mouse: i32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct HyprMonitor {
    pub name: String,
    pub width: i32,
    pub height: i32,
    pub x: i32,
    pub y: i32,
    pub scale: f64,
    #[serde(default)]
    pub focused: bool,
    #[serde(default)]
    pub disabled: bool,
    #[serde(default)]
    pub reserved: [i32; 4],
}

fn socket_path() -> Result<PathBuf, String> {
    let runtime = env::var("XDG_RUNTIME_DIR")
        .map_err(|_| "XDG_RUNTIME_DIR is not set".to_string())?;
    let sig = env::var("HYPRLAND_INSTANCE_SIGNATURE")
        .map_err(|_| "HYPRLAND_INSTANCE_SIGNATURE is not set".to_string())?;
    Ok(PathBuf::from(runtime).join("hypr").join(sig).join(".socket.sock"))
}

pub fn query(command: &str) -> Result<String, String> {
    let path = socket_path()?;
    let mut stream = UnixStream::connect(&path)
        .map_err(|e| format!("failed to connect to Hyprland socket {}: {e}", path.display()))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
    stream
        .write_all(command.as_bytes())
        .map_err(|e| format!("failed to write Hyprland command: {e}"))?;
    let mut response = String::new();
    stream
        .read_to_string(&mut response)
        .map_err(|e| format!("failed to read Hyprland response: {e}"))?;
    Ok(response)
}

pub fn parse_monitors(raw: &str) -> Result<Vec<HyprMonitor>, String> {
    serde_json::from_str(raw).map_err(|e| format!("invalid j/monitors JSON: {e}"))
}

pub fn list_monitors() -> Result<Vec<HyprMonitor>, String> {
    parse_monitors(&query("j/monitors")?)
}

pub fn parse_cursorpos(raw: &str) -> Result<(i32, i32), String> {
    let (xs, ys) = raw
        .trim()
        .split_once(',')
        .ok_or_else(|| format!("unexpected cursorpos response: {raw:?}"))?;
    let x = xs
        .trim()
        .parse::<i32>()
        .map_err(|e| format!("invalid cursor x {xs:?}: {e}"))?;
    let y = ys
        .trim()
        .parse::<i32>()
        .map_err(|e| format!("invalid cursor y {ys:?}: {e}"))?;
    Ok((x, y))
}

pub fn cursorpos() -> Result<(i32, i32), String> {
    parse_cursorpos(&query("cursorpos")?)
}

pub fn parse_follow_mouse(raw: &str) -> Option<i32> {
    raw.lines()
        .find_map(|line| line.trim().strip_prefix("int:")?.trim().parse::<i32>().ok())
}

pub fn parse_user_cursor_snapshot(raw: &str) -> Result<SavedUserCursor, String> {
    let mut parts = raw.split("\n\n\n");
    let pos_part = parts.next().unwrap_or("");
    let opt_part = parts.next().unwrap_or("");
    let (x, y) = parse_cursorpos(pos_part)?;
    let follow_mouse = parse_follow_mouse(opt_part).unwrap_or(1);
    Ok(SavedUserCursor { x, y, follow_mouse })
}

pub fn snapshot_user_cursor() -> Result<SavedUserCursor, String> {
    parse_user_cursor_snapshot(&query("[[BATCH]]cursorpos ; getoption input:follow_mouse")?)
}

pub fn format_move_cursor_lua(x: i32, y: i32) -> String {
    format!("dispatch hl.dsp.cursor.move({{ x = {x}, y = {y} }})")
}

pub fn format_restore_cursor_batch(x: i32, y: i32, orig_follow_mouse: i32, use_lua: bool) -> String {
    let move_cmd = if use_lua {
        format_move_cursor_lua(x, y)
    } else {
        format!("dispatch movecursor {x} {y}")
    };
    format!(
        "[[BATCH]]keyword input:follow_mouse 2 ; {move_cmd} ; keyword input:follow_mouse {orig_follow_mouse}"
    )
}

fn is_ok_reply(out: &str) -> bool {
    let trimmed = out.trim();
    trimmed.eq_ignore_ascii_case("ok") || trimmed.is_empty()
}

pub fn is_batch_ok_reply(out: &str) -> bool {
    !out.is_empty() && out.split("\n\n\n").all(is_ok_reply)
}

pub fn parse_active_window_class(raw: &str) -> Option<String> {
    let val: serde_json::Value = serde_json::from_str(raw).ok()?;
    for key in ["class", "initialClass"] {
        if let Some(cls) = val.get(key).and_then(|v| v.as_str()).map(str::trim) {
            if !cls.is_empty() {
                return Some(cls.to_string());
            }
        }
    }
    None
}

pub fn active_window_class() -> Option<String> {
    query("j/activewindow").ok().and_then(|s| parse_active_window_class(&s))
}

pub fn parse_active_window_sig(raw: &str) -> Option<String> {
    let val: serde_json::Value = serde_json::from_str(raw).ok()?;
    let cls = ["class", "initialClass"]
        .into_iter()
        .find_map(|k| {
            val.get(k)
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
        })
        .unwrap_or("");
    let title = val
        .get("title")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .unwrap_or("");
    if cls.is_empty() && title.is_empty() {
        return None;
    }
    Some(format!("{cls}|{title}"))
}

pub fn active_window_sig() -> Option<String> {
    query("j/activewindow").ok().and_then(|s| parse_active_window_sig(&s))
}

pub fn is_terminal_class(class: &str) -> bool {
    matches!(
        class.trim().to_ascii_lowercase().as_str(),
        "kitty"
            | "alacritty"
            | "foot"
            | "footclient"
            | "wezterm"
            | "wezterm-gui"
            | "org.wezfurlong.wezterm"
            | "ghostty"
            | "com.mitchellh.ghostty"
            | "konsole"
            | "org.kde.konsole"
            | "gnome-terminal"
            | "gnome-terminal-server"
            | "xterm"
            | "urxvt"
            | "st"
            | "tilix"
            | "terminator"
            | "rio"
            | "warp"
            | "dev.warp.warp"
            | "xfce4-terminal"
            | "lxterminal"
            | "sakura"
    )
}

pub fn move_cursor(x: i32, y: i32) -> Result<(), String> {
    let out = query(&format_move_cursor_lua(x, y))?;
    if is_ok_reply(&out) {
        return Ok(());
    }
    let out2 = query(&format!("dispatch movecursor {x} {y}"))?;
    if is_ok_reply(&out2) {
        return Ok(());
    }
    Err(format!("movecursor rejected: {} | {}", out.trim(), out2.trim()))
}

pub fn move_cursor_no_focus(x: i32, y: i32, orig_follow_mouse: i32) -> Result<(), String> {
    if orig_follow_mouse != 1 {
        return move_cursor(x, y);
    }
    let out = query(&format_restore_cursor_batch(x, y, orig_follow_mouse, true))?;
    if is_batch_ok_reply(&out) {
        return Ok(());
    }
    let out2 = query(&format_restore_cursor_batch(x, y, orig_follow_mouse, false))?;
    if is_batch_ok_reply(&out2) {
        return Ok(());
    }
    move_cursor(x, y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cursorpos_and_monitors() {
        assert_eq!(parse_cursorpos("960, 720\n").unwrap(), (960, 720));
        let raw = r#"[{"name":"HDMI-A-1","width":1920,"height":1080,"x":0,"y":180,"scale":1.0,"focused":true,"disabled":false,"reserved":[0,34,0,0]}]"#;
        let mons = parse_monitors(raw).unwrap();
        assert_eq!(mons.len(), 1);
        assert_eq!(mons[0].name, "HDMI-A-1");
        assert_eq!(mons[0].y, 180);
        assert_eq!(mons[0].reserved, [0, 34, 0, 0]);
    }

    #[test]
    fn formats_lua_move_cursor_and_checks_ok_reply() {
        assert_eq!(
            format_move_cursor_lua(3106, 690),
            "dispatch hl.dsp.cursor.move({ x = 3106, y = 690 })"
        );
        assert!(is_ok_reply("ok\n"));
        assert!(is_ok_reply(""));
        assert!(!is_ok_reply("error: 3"));
    }

    #[test]
    fn parses_user_cursor_snapshot_and_batch_restore() {
        let snap = parse_user_cursor_snapshot("4006, 493\n\n\nint: 1\nset: false").unwrap();
        assert_eq!(snap, SavedUserCursor { x: 4006, y: 493, follow_mouse: 1 });

        let snap_default = parse_user_cursor_snapshot("100, 200").unwrap();
        assert_eq!(snap_default, SavedUserCursor { x: 100, y: 200, follow_mouse: 1 });

        let snap_mode2 = parse_user_cursor_snapshot("10, 20\n\n\nint: 2\nset: true").unwrap();
        assert_eq!(snap_mode2.follow_mouse, 2);

        assert_eq!(
            format_restore_cursor_batch(4006, 493, 1, true),
            "[[BATCH]]keyword input:follow_mouse 2 ; dispatch hl.dsp.cursor.move({ x = 4006, y = 493 }) ; keyword input:follow_mouse 1"
        );
        assert_eq!(
            format_restore_cursor_batch(10, 20, 1, false),
            "[[BATCH]]keyword input:follow_mouse 2 ; dispatch movecursor 10 20 ; keyword input:follow_mouse 1"
        );
        assert!(is_batch_ok_reply("ok\n\n\nok\n\n\nok"));
        assert!(is_batch_ok_reply("ok\n\n\n\n\n\nok"));
        assert!(!is_batch_ok_reply(""));
        assert!(!is_batch_ok_reply("ok\n\n\nerror: bad\n\n\nok"));
    }

    #[test]
    fn parses_active_window_class_and_detects_terminals() {
        assert_eq!(
            parse_active_window_class(r#"{"class":"kitty","title":"zsh"}"#),
            Some("kitty".into())
        );
        assert_eq!(
            parse_active_window_class(r#"{"class":"","initialClass":"Alacritty"}"#),
            Some("Alacritty".into())
        );
        assert_eq!(parse_active_window_class(r#"{}"#), None);
        assert!(is_terminal_class("kitty"));
        assert!(is_terminal_class("Alacritty"));
        assert!(is_terminal_class("org.wezfurlong.wezterm"));
        assert!(!is_terminal_class("google-chrome"));
        assert!(!is_terminal_class("firefox"));
        assert!(!is_terminal_class("telegram-desktop"));
    }

    #[test]
    fn parses_active_window_sig_with_class_and_title() {
        assert_eq!(
            parse_active_window_sig(r#"{"class":"google-chrome","title":"YouTube - Chrome"}"#),
            Some("google-chrome|YouTube - Chrome".into())
        );
        assert_eq!(
            parse_active_window_sig(r#"{"class":"","initialClass":"kitty","title":""}"#),
            Some("kitty|".into())
        );
        assert_eq!(parse_active_window_sig(r#"{}"#), None);
    }
}
