//! Hyprland-aware clipboard paste accelerator for long single-line `type_text` calls.

use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::sync::atomic::AtomicU8;
use std::thread;
use std::time::{Duration, Instant};

use crate::keyboard::{is_aborted, KeyboardController};

pub const CLIPBOARD_PASTE_MIN_CHARS: usize = 20;
const MAX_SAVED_BYTES: usize = 4 * 1024 * 1024;
const MAX_STDERR_BYTES: usize = 512;
const PASTE_TIMEOUT: Duration = Duration::from_millis(150);
const COPY_TIMEOUT: Duration = Duration::from_millis(300);
const SELECTION_SETTLE: Duration = Duration::from_millis(15);
const APP_READ_SETTLE: Duration = Duration::from_millis(100);

struct SavedClipboard {
    mime: String,
    bytes: Vec<u8>,
}

#[derive(Debug, PartialEq, Eq)]
enum PasteResult {
    Data(Vec<u8>),
    Empty,
    Failed,
}

enum ClipboardSnapshot {
    Saved(SavedClipboard),
    Empty,
    Failed,
}

pub fn should_use_clipboard_paste(text: &str, delay_ms: u64) -> bool {
    if delay_ms > 0 || text.chars().count() < CLIPBOARD_PASTE_MIN_CHARS {
        return false;
    }
    !text.chars().any(|c| c.is_control() && c != '\n' && c != '\t')
}

pub fn pick_clipboard_mime(types_output: &str) -> Option<String> {
    let mut first_valid: Option<String> = None;
    let preferred = ["text/plain;charset=utf-8", "UTF8_STRING", "text/plain"];
    let types: Vec<&str> = types_output.lines().map(str::trim).filter(|s| !s.is_empty()).collect();
    for want in preferred {
        if types.iter().any(|&t| t == want) {
            return Some(want.to_string());
        }
    }
    for t in types {
        if !matches!(t, "TARGETS" | "TIMESTAMP" | "MULTIPLE" | "SAVE_TARGETS") {
            first_valid = Some(t.to_string());
            break;
        }
    }
    first_valid
}

fn classify_paste_failure(stderr: &[u8]) -> PasteResult {
    let msg = String::from_utf8_lossy(stderr).to_lowercase();
    if msg.contains("nothing is copied") || msg.contains("no selection") {
        PasteResult::Empty
    } else {
        PasteResult::Failed
    }
}

fn run_wl_paste(args: &[&str]) -> PasteResult {
    let Ok(mut child) = Command::new("wl-paste")
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    else {
        return PasteResult::Failed;
    };
    let (Some(stdout), Some(stderr)) = (child.stdout.take(), child.stderr.take()) else {
        let _ = child.kill();
        let _ = child.wait();
        return PasteResult::Failed;
    };
    // Drain stdout and stderr concurrently so large clipboards never deadlock the pipe buffer.
    let out_reader = thread::spawn(move || {
        let mut buf = Vec::new();
        let ok = stdout.take((MAX_SAVED_BYTES + 1) as u64).read_to_end(&mut buf).is_ok();
        (ok, buf)
    });
    let err_reader = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr.take(MAX_STDERR_BYTES as u64).read_to_end(&mut buf);
        buf
    });
    let deadline = Instant::now() + PASTE_TIMEOUT;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(5)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };
    let out_res = out_reader.join().unwrap_or((false, Vec::new()));
    let err_buf = err_reader.join().unwrap_or_default();
    let Some(status) = status else {
        return PasteResult::Failed;
    };
    if !status.success() {
        return classify_paste_failure(&err_buf);
    }
    if !out_res.0 || out_res.1.len() > MAX_SAVED_BYTES {
        return PasteResult::Failed;
    }
    PasteResult::Data(out_res.1)
}

fn run_wl_copy(mime: &str, bytes: &[u8]) -> Result<(), String> {
    // CRITICAL: stdout/stderr MUST be null so wl-copy's forked selection server never hangs wait().
    let mut child = Command::new("wl-copy")
        .args(["--type", mime])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("wl-copy spawn failed: {e}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(bytes).map_err(|e| format!("wl-copy stdin failed: {e}"))?;
    }
    let deadline = Instant::now() + COPY_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => return Ok(()),
            Ok(Some(status)) => return Err(format!("wl-copy exited with {status}")),
            Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(5)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return Err("wl-copy timed out".into());
            }
        }
    }
}

fn snapshot_clipboard() -> ClipboardSnapshot {
    let raw_types = match run_wl_paste(&["--list-types"]) {
        PasteResult::Data(b) => b,
        PasteResult::Empty => return ClipboardSnapshot::Empty,
        PasteResult::Failed => return ClipboardSnapshot::Failed,
    };
    let Ok(types_str) = std::str::from_utf8(&raw_types) else {
        return ClipboardSnapshot::Failed;
    };
    let Some(mime) = pick_clipboard_mime(types_str) else {
        return ClipboardSnapshot::Empty;
    };
    match run_wl_paste(&["--no-newline", "--type", &mime]) {
        PasteResult::Data(bytes) => ClipboardSnapshot::Saved(SavedClipboard { mime, bytes }),
        PasteResult::Empty => ClipboardSnapshot::Empty,
        PasteResult::Failed => ClipboardSnapshot::Failed,
    }
}

fn restore_clipboard(saved: ClipboardSnapshot) {
    match saved {
        ClipboardSnapshot::Saved(prev) => {
            let _ = run_wl_copy(&prev.mime, &prev.bytes);
        }
        ClipboardSnapshot::Empty => {
            let _ = Command::new("wl-copy")
                .arg("--clear")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .and_then(|mut c| c.wait());
        }
        ClipboardSnapshot::Failed => {}
    }
}

pub fn paste_via_clipboard(
    text: &str,
    is_terminal: bool,
    keyboard: &mut KeyboardController,
    abort: &AtomicU8,
) -> Result<(), String> {
    if is_aborted(abort) {
        return Ok(());
    }
    let saved = snapshot_clipboard();
    if matches!(saved, ClipboardSnapshot::Failed) {
        return Err("clipboard snapshot failed; falling back to key typing".into());
    }
    if let Err(err) = run_wl_copy("text/plain;charset=utf-8", text.as_bytes()) {
        return Err(err);
    }
    thread::sleep(SELECTION_SETTLE);
    if !is_aborted(abort) {
        let keys = vec!["v".to_string()];
        let held = if is_terminal {
            vec!["ctrl".to_string(), "shift".to_string()]
        } else {
            vec!["ctrl".to_string()]
        };
        keyboard.press(&keys, &held, abort);
        thread::sleep(APP_READ_SETTLE);
    }
    restore_clipboard(saved);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn should_use_clipboard_paste_respects_length_delay_and_control_chars() {
        assert!(!should_use_clipboard_paste("short text", 0));
        assert!(!should_use_clipboard_paste("1234567890123456789", 0));
        assert!(should_use_clipboard_paste("12345678901234567890", 0));
        assert!(should_use_clipboard_paste("Привет, это длинная русская строка!", 0));
        assert!(should_use_clipboard_paste("--flag-like-long-string-value", 0));
        assert!(!should_use_clipboard_paste("12345678901234567890", 5));
        assert!(should_use_clipboard_paste("первая строка\nвторая длинная строка", 0));
        assert!(should_use_clipboard_paste("первая\tвторая длинная строка", 0));
        assert!(!should_use_clipboard_paste("text with carriage\rreturn here!!", 0));
        assert!(!should_use_clipboard_paste("text with null\0byte padding here", 0));
        assert!(!should_use_clipboard_paste("text with escape\x1bsequence padding", 0));
    }

    #[test]
    fn pick_clipboard_mime_prefers_utf8_text_and_skips_meta() {
        assert_eq!(
            pick_clipboard_mime("TARGETS\nTIMESTAMP\ntext/plain\ntext/plain;charset=utf-8\n"),
            Some("text/plain;charset=utf-8".into())
        );
        assert_eq!(pick_clipboard_mime("TARGETS\nimage/png\n"), Some("image/png".into()));
        assert_eq!(pick_clipboard_mime("TARGETS\nSAVE_TARGETS\n"), None);
    }

    #[test]
    fn classify_paste_failure_distinguishes_empty_from_error() {
        assert_eq!(classify_paste_failure(b"Nothing is copied\n"), PasteResult::Empty);
        assert_eq!(classify_paste_failure(b"No selection\n"), PasteResult::Empty);
        assert_eq!(classify_paste_failure(b"Failed to connect to a compositor"), PasteResult::Failed);
        assert_eq!(classify_paste_failure(b""), PasteResult::Failed);
    }
}
