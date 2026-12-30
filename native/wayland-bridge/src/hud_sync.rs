//! RAII client guard asking `comp-use-hud` to hide around `zwlr_screencopy`.

use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

pub fn default_hud_socket() -> PathBuf {
    let runtime = std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/tmp".into());
    PathBuf::from(runtime).join("comp-use-hud.sock")
}

pub struct HudHideGuard {
    stream: Option<UnixStream>,
}

/// Ask `comp-use-hud` to swap to its empty transparent buffer while capturing.
/// Returns a no-op guard in `<0.1 ms` if the HUD is not running.
pub fn hide_during_capture(path: &Path) -> HudHideGuard {
    let Ok(mut stream) = UnixStream::connect(path) else {
        return HudHideGuard { stream: None };
    };
    let timeout = Some(Duration::from_millis(50));
    let _ = stream.set_read_timeout(timeout);
    let _ = stream.set_write_timeout(timeout);
    if stream.write_all(b"hide\n").is_err() || stream.flush().is_err() {
        return HudHideGuard { stream: None };
    }
    let mut ack = String::new();
    let _ = BufReader::new(&stream).read_line(&mut ack);
    HudHideGuard { stream: Some(stream) }
}

impl Drop for HudHideGuard {
    fn drop(&mut self) {
        if let Some(mut stream) = self.stream.take() {
            let _ = stream.write_all(b"show\n");
            let _ = stream.flush();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::net::UnixListener;
    use std::thread;

    #[test]
    fn missing_socket_is_noop_and_live_socket_sends_hide_then_show() {
        let missing = std::env::temp_dir().join(format!("comp-use-no-hud-{}.sock", std::process::id()));
        let _ = std::fs::remove_file(&missing);
        let noop = hide_during_capture(&missing);
        assert!(noop.stream.is_none());
        drop(noop);

        let path = std::env::temp_dir().join(format!("comp-use-hud-sync-test-{}.sock", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let listener = UnixListener::bind(&path).expect("bind mock hud");
        let server = thread::spawn(move || {
            let (mut s, _) = listener.accept().expect("accept");
            let clone = s.try_clone().unwrap();
            let mut r = BufReader::new(clone);
            let mut line1 = String::new();
            r.read_line(&mut line1).unwrap();
            assert_eq!(line1, "hide\n");
            s.write_all(b"ok\n").unwrap();
            s.flush().unwrap();
            let mut line2 = String::new();
            r.read_line(&mut line2).unwrap();
            assert_eq!(line2, "show\n");
        });

        let guard = hide_during_capture(&path);
        assert!(guard.stream.is_some());
        drop(guard);
        server.join().unwrap();
        let _ = std::fs::remove_file(&path);
    }
}
