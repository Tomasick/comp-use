//! Local Unix socket IPC allowing `wayland-bridge` to hide/show the HUD around screencopy.

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::thread::JoinHandle;

#[derive(Debug)]
pub enum HideCmd {
    Hide(Sender<()>),
    Show,
}

pub fn default_ipc_socket_path() -> PathBuf {
    let runtime = std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/tmp".into());
    PathBuf::from(runtime).join("comp-use-hud.sock")
}

#[cfg(target_os = "linux")]
pub fn spawn_hide_ipc(
    path: PathBuf,
    tx: Sender<HideCmd>,
    stop: Arc<AtomicBool>,
) -> Result<JoinHandle<()>, String> {
    use std::io::{BufRead, BufReader, Write};
    use std::os::fd::AsRawFd;
    use std::os::unix::net::UnixListener;
    use std::sync::atomic::Ordering;
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    let _ = std::fs::remove_file(&path);
    let listener = UnixListener::bind(&path)
        .map_err(|e| format!("bind HUD IPC socket {}: {e}", path.display()))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("set_nonblocking HUD IPC socket: {e}"))?;

    Ok(thread::spawn(move || {
        while !stop.load(Ordering::Acquire) {
            let mut pfd = libc::pollfd {
                fd: listener.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            let ready = unsafe { libc::poll(&mut pfd, 1, 100) };
            if ready <= 0 || (pfd.revents & libc::POLLIN) == 0 {
                continue;
            }
            let Ok((mut stream, _)) = listener.accept() else {
                continue;
            };
            let _ = stream.set_nonblocking(false);
            let _ = stream.set_read_timeout(Some(Duration::from_millis(250)));
            let _ = stream.set_write_timeout(Some(Duration::from_millis(50)));
            let Ok(clone) = stream.try_clone() else {
                continue;
            };
            let mut reader = BufReader::new(clone);
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => match line.trim() {
                        "hide" => {
                            let (ack_tx, ack_rx) = mpsc::channel();
                            if tx.send(HideCmd::Hide(ack_tx)).is_err() {
                                break;
                            }
                            let _ = ack_rx.recv_timeout(Duration::from_millis(50));
                            if stream.write_all(b"ok\n").is_err() || stream.flush().is_err() {
                                break;
                            }
                        }
                        "show" => {
                            if tx.send(HideCmd::Show).is_err() {
                                break;
                            }
                        }
                        _ => {}
                    },
                }
            }
        }
        let _ = std::fs::remove_file(&path);
    }))
}

#[cfg(not(target_os = "linux"))]
pub fn spawn_hide_ipc(
    _path: PathBuf,
    _tx: Sender<HideCmd>,
    _stop: Arc<AtomicBool>,
) -> Result<JoinHandle<()>, String> {
    Ok(std::thread::spawn(|| {}))
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::net::UnixStream;
    use std::sync::atomic::Ordering;
    use std::sync::mpsc;
    use std::time::Duration;

    #[test]
    fn hide_and_show_roundtrip_over_unix_socket() {
        let path = std::env::temp_dir().join(format!("comp-use-hud-ipc-test-{}.sock", std::process::id()));
        let (tx, rx) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let handle = spawn_hide_ipc(path.clone(), tx, Arc::clone(&stop)).expect("spawn ipc");

        let client = std::thread::spawn(move || {
            let mut s = UnixStream::connect(&path).expect("connect ipc");
            s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            s.write_all(b"hide\n").unwrap();
            s.flush().unwrap();
            let mut resp = String::new();
            BufReader::new(&s).read_line(&mut resp).unwrap();
            assert_eq!(resp, "ok\n");
            s.write_all(b"show\n").unwrap();
            s.flush().unwrap();
        });

        match rx.recv_timeout(Duration::from_secs(2)).expect("hide cmd") {
            HideCmd::Hide(ack) => {
                ack.send(()).unwrap();
            }
            other => panic!("expected Hide, got {other:?}"),
        }
        assert!(matches!(rx.recv_timeout(Duration::from_secs(2)).expect("show cmd"), HideCmd::Show));
        client.join().unwrap();
        stop.store(true, Ordering::Release);
        handle.join().unwrap();
    }
}
