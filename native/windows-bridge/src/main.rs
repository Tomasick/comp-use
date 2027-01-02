//! Native Windows 10/11 desktop bridge daemon (loopback TCP + token auth + stdin EOF watchdog).

mod capture;
mod clipboard;
mod failsafe;
mod keyboard;
mod monitors;
mod pointer;

#[cfg(target_os = "windows")]
mod app {
    use std::env;
    use std::io::{self, BufRead, BufReader, Write};
    use std::net::{TcpListener, TcpStream};
    use std::path::PathBuf;
    use std::process;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    use bridge_core::bmp::FrameRing;
    use bridge_core::failsafe_logic::{
        ABORT_MOUSE_OVERRIDE, ABORT_NONE, arm_agent_active, disarm_agent_active, unix_ms,
    };
    use bridge_core::protocol::{PushEvent, Request, RequestEnvelope, Response, SpanRecord, mono_ns};
    use serde_json::json;

    use crate::capture::{CaptureMode, Capturer};
    use crate::clipboard;
    use crate::failsafe;
    use crate::keyboard::KeyboardController;
    use crate::monitors;
    use crate::pointer::{ClickMode, PointerController};

    struct Config {
        port: u16,
        frame_dir: PathBuf,
        double_esc_ms: u64,
        mouse_override: bool,
        click_mode: ClickMode,
    }

    fn parse_args() -> Config {
        let mut cfg = Config {
            port: 0,
            frame_dir: env::temp_dir().join(format!("comp-use-bridge-{}", process::id())),
            double_esc_ms: 450,
            mouse_override: false,
            click_mode: ClickMode::Mouse,
        };
        let mut iter = env::args().skip(1);
        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "--port" => {
                    if let Some(p) = iter.next().and_then(|s| s.parse::<u16>().ok()) {
                        cfg.port = p;
                    }
                }
                "--frame-dir" => {
                    if let Some(d) = iter.next() {
                        cfg.frame_dir = PathBuf::from(d);
                    }
                }
                "--double-esc-ms" => {
                    if let Some(ms) = iter.next().and_then(|s| s.parse::<u64>().ok()) {
                        cfg.double_esc_ms = ms;
                    }
                }
                "--mouse-override" => cfg.mouse_override = true,
                "--no-mouse-override" => cfg.mouse_override = false,
                "--click-mode" => {
                    if let Some(m) = iter.next() {
                        cfg.click_mode = if m == "pen" { ClickMode::Pen } else { ClickMode::Mouse };
                    }
                }
                _ => {}
            }
        }
        cfg
    }

    fn write_json<T: serde::Serialize>(stream: &mut TcpStream, value: &T) -> io::Result<()> {
        let mut line = serde_json::to_string(value)
            .unwrap_or_else(|_| r#"{"ok":false,"error":"serialize"}"#.into());
        line.push('\n');
        stream.write_all(line.as_bytes())?;
        stream.flush()
    }

    fn make_trace(bridge_in: i64, spans: Vec<SpanRecord>) -> serde_json::Value {
        json!({ "marks": { "bridge_in": bridge_in, "bridge_out": mono_ns() }, "spans": spans })
    }

    fn input_ok(bridge_in: i64, start_ns: i64, meta: serde_json::Value) -> Response {
        let span = SpanRecord {
            name: "exec_os_input",
            proc: "bridge",
            start_ns,
            dur_ns: (mono_ns() - start_ns).max(0),
            meta: Some(meta),
        };
        Response::ok(json!({ "trace": make_trace(bridge_in, vec![span]) }))
    }

    fn find_monitor(name: Option<&str>) -> Result<monitors::WinMonitor, String> {
        let mons = monitors::list_monitors()?;
        if let Some(want) = name {
            if let Some(found) = mons.iter().find(|m| m.name == want) {
                return Ok(found.clone());
            }
            return Err(format!("monitor {want:?} not found"));
        }
        mons.iter()
            .find(|m| m.focused)
            .or_else(|| mons.first())
            .cloned()
            .ok_or_else(|| "no active Windows monitors".into())
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_request(
        req: Request,
        capturer: &mut Capturer,
        pointer: &mut PointerController,
        keyboard: &mut KeyboardController,
        abort_reason: &Arc<AtomicU8>,
        agent_active_until_ms: &AtomicU64,
    ) -> (Response, bool) {
        let bridge_in = mono_ns();
        match req {
            Request::ReleaseAll | Request::Shutdown => {
                disarm_agent_active(agent_active_until_ms);
                abort_reason.store(ABORT_NONE, Ordering::SeqCst);
            }
            Request::Monitors | Request::Auth { .. } => {}
            _ => arm_agent_active(agent_active_until_ms),
        }
        let resp = match req {
            Request::Auth { .. } => Response::ok(json!({})),
            Request::Monitors => match monitors::list_monitors() {
                Ok(mons) => Response::ok(json!({ "monitors": mons })),
                Err(e) => Response::err(e),
            },
            Request::Capture {
                monitor,
                canvas_w,
                canvas_h,
                active_w,
                active_h,
                force,
                probe_only,
                encode_cached,
                thumb_w,
                thumb_h,
                focus,
                focus_radius,
                capture_format: _,
            } => {
                let res = (|| {
                    let meta_s = mono_ns();
                    let mon = find_monitor(monitor.as_deref())?;
                    let cursor = pointer.agent_pos();
                    let meta_dur = (mono_ns() - meta_s).max(0);
                    let thumb_dims = thumb_w.zip(thumb_h).filter(|&(w, h)| w > 0 && h > 0);
                    let mode = CaptureMode {
                        force,
                        probe_only,
                        encode_cached,
                        thumb_dims,
                        focus: focus.map(|[x, y]| (x, y)),
                        focus_radius: focus_radius.unwrap_or(16),
                    };
                    let out = capturer.capture(&mon, (canvas_w, canvas_h, active_w.unwrap_or(canvas_w), active_h), mode, cursor)?;
                    let mut spans = vec![SpanRecord { name: "cap_meta", proc: "bridge", start_ns: meta_s, dur_ns: meta_dur, meta: None }];
                    if out.grab_start_ns > 0 {
                        spans.push(SpanRecord { name: "cap_grab", proc: "bridge", start_ns: out.grab_start_ns, dur_ns: out.grab_dur_ns, meta: Some(json!({"raw_bytes": out.raw_bytes, "src": [out.src_w, out.src_h]})) });
                    }
                    if out.hash_start_ns > 0 {
                        spans.push(SpanRecord { name: "cap_hash_diff", proc: "bridge", start_ns: out.hash_start_ns, dur_ns: out.hash_dur_ns, meta: Some(json!({"changed": out.changed})) });
                    }
                    if out.encode_start_ns > 0 {
                        spans.push(SpanRecord { name: "img_transform_encode", proc: "bridge", start_ns: out.encode_start_ns, dur_ns: out.encode_dur_ns, meta: Some(json!({"bmp_bytes": out.bmp_bytes, "mode": out.resize_mode})) });
                    }
                    Ok::<_, String>(json!({
                        "monitor": mon.name,
                        "path": out.path,
                        "thumb_path": out.thumb_path,
                        "changed": out.changed,
                        "changed_pct": out.changed_pct,
                        "window_sig": monitors::active_window_sig(),
                        "roi_changed": out.roi_changed,
                        "taken_ms": out.taken_ms,
                        "content_w": out.content_w,
                        "content_h": out.content_h,
                        "pad_x": out.pad_x,
                        "pad_y": out.pad_y,
                        "cursor": cursor.map(|(x, y)| json!([x, y])),
                        "trace": make_trace(bridge_in, spans),
                    }))
                })();
                match res { Ok(v) => Response::ok(v), Err(e) => Response::err(e) }
            }
            Request::Move { x, y } => {
                let s = mono_ns();
                match pointer.move_virtual(x, y, abort_reason) {
                    Ok(()) => input_ok(bridge_in, s, json!({"action": "move"})),
                    Err(e) => Response::err(e),
                }
            }
            Request::Click { x, y, button, count, held } => {
                let s = mono_ns();
                let held_empty = held.is_empty();
                match keyboard.with_held_mods(&held, || pointer.click(x.zip(y), button, count, held_empty, abort_reason)) {
                    Ok(()) => input_ok(bridge_in, s, json!({"action": "click"})),
                    Err(e) => Response::err(e),
                }
            }
            Request::Button { x, y, button, down, held } => {
                let s = mono_ns();
                match keyboard.with_held_mods(&held, || pointer.button(x.zip(y), button, down, abort_reason)) {
                    Ok(()) => input_ok(bridge_in, s, json!({"action": "button"})),
                    Err(e) => Response::err(e),
                }
            }
            Request::Drag { x1, y1, x2, y2, held } => {
                let s = mono_ns();
                match keyboard.with_held_mods(&held, || pointer.drag(x1, y1, x2, y2, abort_reason)) {
                    Ok(()) => input_ok(bridge_in, s, json!({"action": "drag"})),
                    Err(e) => Response::err(e),
                }
            }
            Request::Scroll { delta, x, y, held } => {
                let s = mono_ns();
                match keyboard.with_held_mods(&held, || pointer.scroll(delta, x.zip(y), abort_reason)) {
                    Ok(()) => input_ok(bridge_in, s, json!({"action": "scroll"})),
                    Err(e) => Response::err(e),
                }
            }
            Request::Key { keys, held } => {
                let s = mono_ns();
                keyboard.press(&keys, &held, abort_reason);
                input_ok(bridge_in, s, json!({"action": "key"}))
            }
            Request::Keydown { keys } => {
                let s = mono_ns();
                keyboard.keydown(&keys);
                input_ok(bridge_in, s, json!({"action": "keydown"}))
            }
            Request::Keyup { keys } => {
                let s = mono_ns();
                keyboard.keyup(&keys);
                input_ok(bridge_in, s, json!({"action": "keyup"}))
            }
            Request::TypeText { text, delay_ms } => {
                let s = mono_ns();
                if clipboard::should_use_clipboard_paste(&text, delay_ms) {
                    let is_term = monitors::active_window_exe().is_some_and(|e| monitors::is_terminal_exe(&e));
                    if clipboard::paste_via_clipboard(&text, is_term, keyboard, abort_reason).is_ok() {
                        return (input_ok(bridge_in, s, json!({"action": "type_text", "method": "clipboard"})), false);
                    }
                }
                match keyboard.type_text(&text, delay_ms, abort_reason) {
                    Ok(()) => input_ok(bridge_in, s, json!({"action": "type_text", "method": "keys"})),
                    Err(e) => Response::err(e),
                }
            }
            Request::ReleaseAll => {
                keyboard.release_all();
                pointer.release_all();
                Response::ok(json!({}))
            }
            Request::Shutdown => {
                keyboard.release_all();
                pointer.release_all();
                return (Response::ok(json!({"bye": true})), true);
            }
        };
        (resp, false)
    }

    pub fn run() {
        monitors::enable_dpi_awareness();
        let cfg = parse_args();
        let expected_token = env::var("COMP_USE_BRIDGE_TOKEN").unwrap_or_default();
        let listener = TcpListener::bind(("127.0.0.1", cfg.port)).expect("bind 127.0.0.1 failed");
        let actual_port = listener.local_addr().expect("local_addr failed").port();
        let _ = writeln!(io::stdout(), r#"{{"port":{actual_port}}}"#);
        let _ = io::stdout().flush();

        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let watchdog_stop = Arc::clone(&shutdown_flag);
        thread::spawn(move || {
            let mut buf = String::new();
            let stdin = io::stdin();
            let mut reader = BufReader::new(stdin.lock());
            while reader.read_line(&mut buf).unwrap_or(0) > 0 {
                buf.clear();
            }
            watchdog_stop.store(true, Ordering::SeqCst);
        });

        let (stream, _) = listener.accept().expect("accept failed");
        drop(listener); // Strictly accept exactly one client.
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(Duration::from_millis(50)));

        let ring = FrameRing::new(cfg.frame_dir.clone()).expect("create frame ring dir failed");
        let thumb_ring = FrameRing::with_prefix(cfg.frame_dir, "thumb", false)
            .expect("create thumb ring dir failed");
        let mut capturer = Capturer::new(ring, thumb_ring);
        let mut pointer = PointerController::new(cfg.click_mode);
        let mut keyboard = KeyboardController::new();
        let abort_reason = Arc::new(AtomicU8::new(ABORT_NONE));
        let agent_active_until_ms = Arc::new(AtomicU64::new(0));
        let fs_guard = failsafe::spawn_listener(
            cfg.double_esc_ms,
            cfg.mouse_override,
            Arc::clone(&abort_reason),
            Arc::clone(&agent_active_until_ms),
            Arc::clone(&shutdown_flag),
        );

        let mut writer = stream.try_clone().expect("clone stream failed");
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        let mut authed = expected_token.is_empty();

        while !shutdown_flag.load(Ordering::SeqCst) {
            let code = abort_reason.swap(ABORT_NONE, Ordering::SeqCst);
            if code != ABORT_NONE && authed {
                keyboard.release_all();
                pointer.release_all();
                disarm_agent_active(&agent_active_until_ms);
                let reason = if code == ABORT_MOUSE_OVERRIDE { "mouse_override" } else { "double_esc" };
                let ev = PushEvent { event: "abort", reason, ts_ms: unix_ms() };
                if write_json(&mut writer, &ev).is_err() {
                    break;
                }
            }
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let env: RequestEnvelope = match serde_json::from_str(trimmed) {
                        Ok(r) => r,
                        Err(e) => {
                            let _ = write_json(&mut writer, &Response::err(format!("bad json: {e}")));
                            continue;
                        }
                    };
                    if !authed {
                        match env.req {
                            Request::Auth { token } if token == expected_token => {
                                authed = true;
                                if write_json(&mut writer, &Response::ok(json!({})).with_id(env.id)).is_err() {
                                    break;
                                }
                            }
                            _ => {
                                let _ = write_json(&mut writer, &Response::err("unauthorized").with_id(env.id));
                                break;
                            }
                        }
                        continue;
                    }
                    let (resp, quit) = handle_request(
                        env.req,
                        &mut capturer,
                        &mut pointer,
                        &mut keyboard,
                        &abort_reason,
                        &agent_active_until_ms,
                    );
                    if write_json(&mut writer, &resp.with_id(env.id)).is_err() || quit {
                        break;
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock || e.kind() == io::ErrorKind::TimedOut => continue,
                Err(_) => break,
            }
        }

        shutdown_flag.store(true, Ordering::SeqCst);
        fs_guard.stop();
        keyboard.release_all();
        pointer.release_all();
    }
}

fn main() {
    #[cfg(target_os = "windows")]
    app::run();
    #[cfg(not(target_os = "windows"))]
    eprintln!("windows-bridge is only supported on Windows");
}
