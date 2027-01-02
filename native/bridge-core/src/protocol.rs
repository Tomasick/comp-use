//! NDJSON wire protocol between Python adapter and native desktop bridges.

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum Request {
    Auth {
        token: String,
    },
    Monitors,
    Capture {
        monitor: Option<String>,
        canvas_w: u32,
        canvas_h: u32,
        #[serde(default)]
        active_w: Option<u32>,
        active_h: u32,
        #[serde(default)]
        force: bool,
        #[serde(default)]
        probe_only: bool,
        #[serde(default)]
        encode_cached: bool,
        #[serde(default)]
        thumb_w: Option<u32>,
        #[serde(default)]
        thumb_h: Option<u32>,
        #[serde(default)]
        focus: Option<[i32; 2]>,
        #[serde(default)]
        focus_radius: Option<u32>,
        #[serde(default)]
        capture_format: Option<String>,
    },
    Move {
        x: i32,
        y: i32,
    },
    Click {
        x: Option<i32>,
        y: Option<i32>,
        #[serde(default = "default_left_button")]
        button: u8,
        #[serde(default = "default_one")]
        count: u8,
        #[serde(default)]
        held: Vec<String>,
    },
    Button {
        x: Option<i32>,
        y: Option<i32>,
        #[serde(default = "default_left_button")]
        button: u8,
        down: bool,
        #[serde(default)]
        held: Vec<String>,
    },
    Drag {
        x1: i32,
        y1: i32,
        x2: i32,
        y2: i32,
        #[serde(default)]
        held: Vec<String>,
    },
    Scroll {
        delta: i32,
        x: Option<i32>,
        y: Option<i32>,
        #[serde(default)]
        held: Vec<String>,
    },
    Key {
        keys: Vec<String>,
        #[serde(default)]
        held: Vec<String>,
    },
    Keydown {
        keys: Vec<String>,
    },
    Keyup {
        keys: Vec<String>,
    },
    TypeText {
        text: String,
        #[serde(default)]
        delay_ms: u64,
    },
    ReleaseAll,
    Shutdown,
}

fn default_left_button() -> u8 {
    1
}

fn default_one() -> u8 {
    1
}

#[derive(Debug, Deserialize)]
pub struct RequestEnvelope {
    #[serde(default)]
    pub id: Option<u64>,
    #[serde(flatten)]
    pub req: Request,
}

#[derive(Debug, Serialize)]
pub struct Response {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<u64>,
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl Response {
    pub fn ok(data: Value) -> Self {
        Self { id: None, ok: true, data: Some(data), error: None }
    }

    pub fn err(message: impl Into<String>) -> Self {
        Self { id: None, ok: false, data: None, error: Some(message.into()) }
    }

    pub fn with_id(mut self, id: Option<u64>) -> Self {
        self.id = id;
        self
    }
}

#[derive(Debug, Serialize)]
pub struct PushEvent<'a> {
    pub event: &'a str,
    pub reason: &'a str,
    pub ts_ms: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct SpanRecord {
    pub name: &'static str,
    pub proc: &'static str,
    pub start_ns: i64,
    pub dur_ns: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub meta: Option<Value>,
}

/// Monotonic clock in nanoseconds (matches Python `time.monotonic_ns()`).
#[cfg(target_os = "linux")]
pub fn mono_ns() -> i64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe {
        libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts);
    }
    (ts.tv_sec as i64).saturating_mul(1_000_000_000).saturating_add(ts.tv_nsec as i64)
}

/// Monotonic clock in nanoseconds via `QueryPerformanceCounter` (matches Python `time.monotonic_ns()`).
#[cfg(target_os = "windows")]
pub fn mono_ns() -> i64 {
    use windows::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
    let mut freq = 0i64;
    let mut count = 0i64;
    unsafe {
        let _ = QueryPerformanceFrequency(&mut freq);
        let _ = QueryPerformanceCounter(&mut count);
    }
    if freq <= 0 {
        return 0;
    }
    ((count as i128) * 1_000_000_000i128 / (freq as i128)) as i64
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
pub fn mono_ns() -> i64 {
    use std::sync::OnceLock;
    use std::time::Instant;
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_nanos() as i64
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parse_auth_capture_and_type_requests() {
        let auth: Request = serde_json::from_str(r#"{"cmd":"auth","token":"abc123"}"#).unwrap();
        assert!(matches!(auth, Request::Auth { ref token } if token == "abc123"));

        let cap: Request = serde_json::from_str(
            r#"{"cmd":"capture","monitor":"DISPLAY1","canvas_w":1536,"canvas_h":864,"active_h":864}"#,
        )
        .unwrap();
        assert!(matches!(
            cap,
            Request::Capture {
                force: false,
                probe_only: false,
                encode_cached: false,
                thumb_w: None,
                thumb_h: None,
                focus: None,
                focus_radius: None,
                ..
            }
        ));

        let cap_ext: Request = serde_json::from_str(
            r#"{"cmd":"capture","monitor":"DP-1","canvas_w":1536,"canvas_h":864,"active_h":864,"thumb_w":512,"thumb_h":288,"focus":[100,200],"focus_radius":24}"#,
        )
        .unwrap();
        assert!(matches!(
            cap_ext,
            Request::Capture {
                thumb_w: Some(512),
                thumb_h: Some(288),
                focus: Some([100, 200]),
                focus_radius: Some(24),
                ..
            }
        ));

        let typed: Request =
            serde_json::from_str(r#"{"cmd":"type_text","text":"Привет, мир!"}"#).unwrap();
        assert!(matches!(typed, Request::TypeText { delay_ms: 0, .. }));
    }

    #[test]
    fn serialize_responses_and_events() {
        let ok = serde_json::to_string(&Response::ok(json!({"pong": true}))).unwrap();
        assert!(ok.contains(r#""ok":true"#));
        assert!(!ok.contains("error"));
        let ok_id = serde_json::to_string(&Response::ok(json!({"pong": true})).with_id(Some(42)))
            .unwrap();
        assert!(ok_id.contains(r#""id":42"#));
        let ev = PushEvent { event: "abort", reason: "double_esc", ts_ms: 123 };
        assert!(serde_json::to_string(&ev).unwrap().contains("double_esc"));
    }

    #[test]
    fn mono_ns_is_positive_and_non_decreasing() {
        let t0 = mono_ns();
        let t1 = mono_ns();
        assert!(t0 > 0);
        assert!(t1 >= t0);
    }
}
