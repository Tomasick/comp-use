//! Reconnecting loopback WebSocket v1 client thread and CLI argument parser.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use tungstenite::Message;

use crate::config::Anchor;
use crate::protocol::ServerMessage;

pub const DEFAULT_WS_URL: &str = "ws://127.0.0.1:8765/ws";

#[derive(Clone, Debug)]
pub enum WsEvent {
    Connected,
    Message(ServerMessage),
    Disconnected,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CliArgs {
    pub ws_url: String,
    pub monitor: Option<String>,
    pub anchor: Anchor,
    pub size: Option<f32>,
}

/// Resolve CLI arguments with WS URL precedence: `--ws` > `COMP_USE_HUD_WS` > default.
pub fn parse_cli_args<I, S>(args: I, env_ws: Option<&str>) -> CliArgs
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut ws_url: Option<String> = None;
    let mut monitor: Option<String> = None;
    let mut anchor = Anchor::BottomRight;
    let mut size: Option<f32> = None;

    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        let tok = arg.as_ref();
        if tok == "--ws" {
            if let Some(v) = iter.next() {
                let t = v.as_ref().trim();
                if !t.is_empty() {
                    ws_url = Some(t.to_string());
                }
            }
        } else if let Some(v) = tok.strip_prefix("--ws=") {
            let t = v.trim();
            if !t.is_empty() {
                ws_url = Some(t.to_string());
            }
        } else if tok == "--monitor" {
            if let Some(v) = iter.next() {
                let t = v.as_ref().trim();
                if !t.is_empty() {
                    monitor = Some(t.to_string());
                }
            }
        } else if let Some(v) = tok.strip_prefix("--monitor=") {
            let t = v.trim();
            if !t.is_empty() {
                monitor = Some(t.to_string());
            }
        } else if tok == "--anchor" {
            if let Some(v) = iter.next() {
                if let Ok(a) = v.as_ref().parse::<Anchor>() {
                    anchor = a;
                }
            }
        } else if let Some(v) = tok.strip_prefix("--anchor=") {
            if let Ok(a) = v.parse::<Anchor>() {
                anchor = a;
            }
        } else if tok == "--size" {
            if let Some(v) = iter.next() {
                if let Ok(n) = v.as_ref().parse::<f32>() {
                    if n.is_finite() {
                        size = Some(n);
                    }
                }
            }
        } else if let Some(v) = tok.strip_prefix("--size=") {
            if let Ok(n) = v.parse::<f32>() {
                if n.is_finite() {
                    size = Some(n);
                }
            }
        }
    }

    let final_ws = ws_url
        .or_else(|| env_ws.map(str::trim).filter(|s| !s.is_empty()).map(str::to_string))
        .unwrap_or_else(|| DEFAULT_WS_URL.to_string());
    CliArgs { ws_url: final_ws, monitor, anchor, size }
}

pub fn spawn_ws_client(url: String) -> (Receiver<WsEvent>, Arc<AtomicBool>) {
    let (tx, rx) = mpsc::channel();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);

    thread::spawn(move || {
        let mut backoff_ms = 500u64;
        while !stop_bg.load(Ordering::Acquire) {
            match tungstenite::connect(url.as_str()) {
                Ok((mut socket, _resp)) => {
                    backoff_ms = 500;
                    if tx.send(WsEvent::Connected).is_err() {
                        return;
                    }
                    while !stop_bg.load(Ordering::Acquire) {
                        match socket.read() {
                            Ok(Message::Text(text)) => {
                                match serde_json::from_str::<ServerMessage>(&text) {
                                    Ok(msg) => {
                                        if tx.send(WsEvent::Message(msg)).is_err() {
                                            return;
                                        }
                                    }
                                    Err(err) => {
                                        eprintln!("[comp-use-hud] ignoring WS message: {err}");
                                    }
                                }
                            }
                            Ok(Message::Ping(payload)) => {
                                let _ = socket.send(Message::Pong(payload));
                            }
                            Ok(Message::Close(_)) => break,
                            Ok(_) => {}
                            Err(_) => break,
                        }
                    }
                    if tx.send(WsEvent::Disconnected).is_err() {
                        return;
                    }
                }
                Err(_) => {
                    if stop_bg.load(Ordering::Acquire) {
                        return;
                    }
                }
            }
            thread::sleep(Duration::from_millis(backoff_ms));
            backoff_ms = (backoff_ms * 2).min(2_000);
        }
    });

    (rx, stop)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn cli_ws_precedence_and_flags() {
        let a = parse_cli_args(
            ["--ws", "ws://127.0.0.1:9001/ws", "--monitor", "DP-1", "--anchor", "top-left", "--size", "120"],
            Some("ws://127.0.0.1:9002/ws"),
        );
        assert_eq!(a.ws_url, "ws://127.0.0.1:9001/ws");
        assert_eq!(a.monitor.as_deref(), Some("DP-1"));
        assert_eq!(a.anchor, Anchor::TopLeft);
        assert_eq!(a.size, Some(120.0));

        let env_only = parse_cli_args(Vec::<&str>::new(), Some("ws://127.0.0.1:9002/ws"));
        assert_eq!(env_only.ws_url, "ws://127.0.0.1:9002/ws");
        assert_eq!(env_only.anchor, Anchor::BottomRight);

        let def = parse_cli_args(Vec::<&str>::new(), None);
        assert_eq!(def.ws_url, DEFAULT_WS_URL);
    }

    #[test]
    fn loopback_ws_delivers_snapshot_delta_and_disconnect() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().unwrap();
        let url = format!("ws://{addr}/ws");

        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut ws = tungstenite::accept(stream).unwrap();
            ws.send(Message::Text(
                r#"{"v":1,"type":"snapshot","state":"idle","monitor":"DP-1"}"#.into(),
            ))
            .unwrap();
            ws.send(Message::Text(
                r#"{"v":1,"type":"llm_delta","channel":"answer","delta":"Привет","reset":true}"#.into(),
            ))
            .unwrap();
            let _ = ws.close(None);
        });

        let (rx, stop) = spawn_ws_client(url);
        let ev1 = rx.recv_timeout(Duration::from_secs(3)).expect("Connected");
        let ev2 = rx.recv_timeout(Duration::from_secs(3)).expect("Snapshot");
        let ev3 = rx.recv_timeout(Duration::from_secs(3)).expect("LlmDelta");
        let ev4 = rx.recv_timeout(Duration::from_secs(3)).expect("Disconnected");
        stop.store(true, Ordering::Release);
        server.join().unwrap();

        assert!(matches!(ev1, WsEvent::Connected));
        assert!(matches!(ev2, WsEvent::Message(ServerMessage::Snapshot { .. })));
        assert!(matches!(ev3, WsEvent::Message(ServerMessage::LlmDelta { .. })));
        assert!(matches!(ev4, WsEvent::Disconnected));
    }
}
