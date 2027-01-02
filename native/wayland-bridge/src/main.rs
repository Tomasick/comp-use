//! Native Hyprland/Wayland daemon replacing `grim`, `hyprctl`, `ydotool`, and `wtype`.

mod bmp;
mod capture;
mod clipboard;
mod failsafe;
mod hud_sync;
mod hyprland;
mod keyboard;
mod pointer;
mod protocol;
mod shm;

use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::{self, BufRead, BufReader, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::process;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Duration;

use serde_json::json;
use wayland_client::protocol::{wl_buffer, wl_output, wl_registry, wl_seat, wl_shm, wl_shm_pool};
use wayland_client::{Connection, Dispatch, EventQueue, QueueHandle};
use wayland_protocols_misc::zwp_virtual_keyboard_v1::client::{
    zwp_virtual_keyboard_manager_v1, zwp_virtual_keyboard_v1,
};
use wayland_protocols_wlr::screencopy::v1::client::{
    zwlr_screencopy_frame_v1, zwlr_screencopy_manager_v1,
};
use wayland_protocols_wlr::virtual_pointer::v1::client::{
    zwlr_virtual_pointer_manager_v1, zwlr_virtual_pointer_v1,
};

use bmp::ShmRing;
use capture::{CaptureMode, Capturer, FrameState};
use keyboard::KeyboardController;
use pointer::{CursorParkMode, PointerController};
use protocol::{mono_ns, PushEvent, Request, RequestEnvelope, Response, SpanRecord};

struct OutputEntry {
    output: wl_output::WlOutput,
    name: Option<String>,
}

struct WaylandState {
    shm: Option<wl_shm::WlShm>,
    seat: Option<wl_seat::WlSeat>,
    screencopy: Option<zwlr_screencopy_manager_v1::ZwlrScreencopyManagerV1>,
    vptr_mgr: Option<zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1>,
    vkb_mgr: Option<zwp_virtual_keyboard_manager_v1::ZwpVirtualKeyboardManagerV1>,
    outputs: HashMap<u32, OutputEntry>,
    cached_monitors: Vec<hyprland::HyprMonitor>,
    frame: FrameState,
}

impl WaylandState {
    fn new() -> Self {
        Self {
            shm: None,
            seat: None,
            screencopy: None,
            vptr_mgr: None,
            vkb_mgr: None,
            outputs: HashMap::new(),
            cached_monitors: Vec::new(),
            frame: FrameState::default(),
        }
    }

    fn refresh_monitors(&mut self) -> Result<Vec<hyprland::HyprMonitor>, String> {
        let mons = hyprland::list_monitors()?;
        self.cached_monitors = mons.clone();
        Ok(mons)
    }

    fn ensure_monitor(&mut self, name: &str) -> Option<hyprland::HyprMonitor> {
        if let Some(m) = self.cached_monitors.iter().find(|m| m.name == name) {
            return Some(m.clone());
        }
        let _ = self.refresh_monitors();
        self.cached_monitors.iter().find(|m| m.name == name).cloned()
    }

    fn find_output(&mut self, name: Option<&str>) -> Result<(String, wl_output::WlOutput), String> {
        if let Some(target) = name {
            for entry in self.outputs.values() {
                if entry.name.as_deref() == Some(target) {
                    return Ok((target.to_string(), entry.output.clone()));
                }
            }
            return Err(format!("Wayland output {target:?} not found"));
        }
        if self.cached_monitors.is_empty() {
            let _ = self.refresh_monitors();
        }
        if let Some(focused) = self.cached_monitors.iter().find(|m| m.focused && !m.disabled) {
            if let Some(entry) = self
                .outputs
                .values()
                .find(|e| e.name.as_deref() == Some(focused.name.as_str()))
            {
                return Ok((focused.name.clone(), entry.output.clone()));
            }
        }
        let first = self
            .outputs
            .values()
            .next()
            .ok_or_else(|| "no Wayland outputs available".to_string())?;
        Ok((first.name.clone().unwrap_or_else(|| "unknown".into()), first.output.clone()))
    }
}

impl Dispatch<wl_registry::WlRegistry, ()> for WaylandState {
    fn event(
        state: &mut Self,
        registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_registry::Event::Global { name, interface, version } = event {
            match interface.as_str() {
                "wl_shm" => state.shm = Some(registry.bind(name, version.min(2), qh, ())),
                "wl_seat" => state.seat = Some(registry.bind(name, version.min(7), qh, ())),
                "wl_output" => {
                    let output = registry.bind(name, version.min(4), qh, name);
                    state.outputs.insert(name, OutputEntry { output, name: None });
                }
                "zwlr_screencopy_manager_v1" => {
                    state.screencopy = Some(registry.bind(name, version.min(3), qh, ()));
                }
                "zwlr_virtual_pointer_manager_v1" => {
                    state.vptr_mgr = Some(registry.bind(name, version.min(2), qh, ()));
                }
                "zwp_virtual_keyboard_manager_v1" => {
                    state.vkb_mgr = Some(registry.bind(name, version.min(1), qh, ()));
                }
                _ => {}
            }
        }
    }
}

impl Dispatch<wl_output::WlOutput, u32> for WaylandState {
    fn event(
        state: &mut Self,
        _: &wl_output::WlOutput,
        event: wl_output::Event,
        &id: &u32,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_output::Event::Name { name } = event {
            if let Some(entry) = state.outputs.get_mut(&id) {
                entry.name = Some(name);
            }
        }
    }
}

impl Dispatch<zwlr_screencopy_frame_v1::ZwlrScreencopyFrameV1, ()> for WaylandState {
    fn event(
        state: &mut Self,
        _: &zwlr_screencopy_frame_v1::ZwlrScreencopyFrameV1,
        event: zwlr_screencopy_frame_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            zwlr_screencopy_frame_v1::Event::Buffer { format, width, height, stride } => {
                if let wayland_client::WEnum::Value(fmt) = format {
                    state.frame.format = Some(fmt);
                }
                state.frame.width = width;
                state.frame.height = height;
                state.frame.stride = stride;
            }
            zwlr_screencopy_frame_v1::Event::BufferDone => state.frame.buffer_done = true,
            zwlr_screencopy_frame_v1::Event::Flags { flags } => {
                if let wayland_client::WEnum::Value(f) = flags {
                    state.frame.flags = f.bits();
                }
            }
            zwlr_screencopy_frame_v1::Event::Ready { .. } => state.frame.ready = true,
            zwlr_screencopy_frame_v1::Event::Failed => state.frame.failed = true,
            _ => {}
        }
    }
}

wayland_client::delegate_noop!(WaylandState: ignore wl_shm::WlShm);
wayland_client::delegate_noop!(WaylandState: ignore wl_shm_pool::WlShmPool);
wayland_client::delegate_noop!(WaylandState: ignore wl_buffer::WlBuffer);
wayland_client::delegate_noop!(WaylandState: ignore wl_seat::WlSeat);
wayland_client::delegate_noop!(WaylandState: ignore zwlr_screencopy_manager_v1::ZwlrScreencopyManagerV1);
wayland_client::delegate_noop!(WaylandState: ignore zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1);
wayland_client::delegate_noop!(WaylandState: ignore zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1);
wayland_client::delegate_noop!(WaylandState: ignore zwp_virtual_keyboard_manager_v1::ZwpVirtualKeyboardManagerV1);
wayland_client::delegate_noop!(WaylandState: ignore zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1);

struct Config {
    socket: PathBuf,
    shm_dir: PathBuf,
    double_esc_ms: u64,
    mouse_override: bool,
    cursor_park: CursorParkMode,
}

fn parse_args_from<I, S>(args: I) -> Config
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let runtime = env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/tmp".into());
    let mut cfg = Config {
        socket: PathBuf::from(runtime).join("comp-use-bridge.sock"),
        shm_dir: PathBuf::from(format!("/dev/shm/comp-use-bridge-{}", process::id())),
        double_esc_ms: 450,
        mouse_override: false,
        cursor_park: CursorParkMode::Direct,
    };
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_ref() {
            "--socket" => {
                if let Some(v) = iter.next() {
                    cfg.socket = PathBuf::from(v.as_ref());
                }
            }
            "--shm-dir" => {
                if let Some(v) = iter.next() {
                    cfg.shm_dir = PathBuf::from(v.as_ref());
                }
            }
            "--double-esc-ms" => {
                if let Some(v) = iter.next().and_then(|s| s.as_ref().parse::<u64>().ok()) {
                    cfg.double_esc_ms = v;
                }
            }
            "--mouse-override" => {
                cfg.mouse_override = true;
            }
            "--no-mouse-override" => {
                cfg.mouse_override = false;
            }
            "--cursor-park" => {
                if let Some(v) = iter.next() {
                    cfg.cursor_park = match v.as_ref() {
                        "direct" => CursorParkMode::Direct,
                        "task" => CursorParkMode::Task,
                        "action" => CursorParkMode::Action,
                        _ => CursorParkMode::Direct,
                    };
                }
            }
            _ => {}
        }
    }
    cfg
}

fn parse_args() -> Config {
    parse_args_from(env::args().skip(1))
}

fn write_json<T: serde::Serialize>(stream: &mut UnixStream, value: &T) -> io::Result<()> {
    let mut line = serde_json::to_string(value).unwrap_or_else(|_| r#"{"ok":false,"error":"serialize"}"#.into());
    line.push('\n');
    stream.write_all(line.as_bytes())?;
    stream.flush()
}

fn make_trace(bridge_in: i64, spans: Vec<SpanRecord>) -> serde_json::Value {
    let bridge_out = mono_ns();
    json!({
        "marks": {"bridge_in": bridge_in, "bridge_out": bridge_out},
        "spans": spans,
    })
}

fn input_ok_meta(bridge_in: i64, start_ns: i64, meta: serde_json::Value) -> Response {
    let dur_ns = (mono_ns() - start_ns).max(0);
    let span = SpanRecord {
        name: "exec_os_input",
        proc: "bridge",
        start_ns,
        dur_ns,
        meta: Some(meta),
    };
    Response::ok(json!({"trace": make_trace(bridge_in, vec![span])}))
}

fn input_ok(bridge_in: i64, start_ns: i64, action: &'static str) -> Response {
    input_ok_meta(bridge_in, start_ns, json!({"action": action}))
}

fn handle_request(
    req: Request,
    eq: &mut EventQueue<WaylandState>,
    state: &mut WaylandState,
    capturer: &mut Capturer,
    pointer: &mut PointerController,
    keyboard: &mut KeyboardController,
    abort_reason: &Arc<AtomicU8>,
    agent_active_until_ms: &AtomicU64,
) -> (Response, bool) {
    let bridge_in = mono_ns();
    match req {
        Request::ReleaseAll | Request::Shutdown => {
            failsafe::disarm_agent_active(agent_active_until_ms);
            abort_reason.store(failsafe::ABORT_NONE, Ordering::SeqCst);
        }
        Request::Monitors => {}
        _ => failsafe::arm_agent_active(agent_active_until_ms),
    }
    let resp = match req {
        Request::Auth { .. } => Response::ok(json!({})),
        Request::Monitors => match state.refresh_monitors() {
            Ok(mons) => Response::ok(json!({"monitors": mons})),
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
            capture_format,
        } => {
            let res = (|| {
                let (name, output) = state.find_output(monitor.as_deref())?;
                let mgr = state.screencopy.clone().ok_or("missing zwlr_screencopy_manager_v1")?;
                let shm = state.shm.clone().ok_or("missing wl_shm")?;
                let meta_start_ns = mono_ns();
                let cursor = pointer.cursor_for_capture();
                let mon_opt = state.ensure_monitor(&name);
                let meta_dur_ns = (mono_ns() - meta_start_ns).max(0);
                let cursor_ctx = (cursor, mon_opt.as_ref());
                let thumb_dims = thumb_w.zip(thumb_h).filter(|&(w, h)| w > 0 && h > 0);
                let mode = CaptureMode {
                    force,
                    probe_only,
                    encode_cached,
                    thumb_dims,
                    focus: focus.map(|[x, y]| (x, y)),
                    focus_radius: focus_radius.unwrap_or(16),
                    capture_format: match capture_format.as_deref() {
                        Some("bmp") => capture::CaptureFormat::Bmp,
                        _ => capture::CaptureFormat::Cshm,
                    },
                };
                let hud_guard = if encode_cached && capturer.has_cached_grab(&name) {
                    None
                } else {
                    Some(hud_sync::hide_during_capture(&hud_sync::default_hud_socket()))
                };
                let out = capturer.capture(
                    eq,
                    state,
                    &mgr,
                    &shm,
                    &output,
                    &name,
                    (canvas_w, canvas_h, active_w.unwrap_or(canvas_w), active_h),
                    mode,
                    cursor_ctx,
                    |s| &mut s.frame,
                )?;
                drop(hud_guard);
                let mut spans = Vec::with_capacity(4);
                if out.grab_start_ns > 0 {
                    spans.push(SpanRecord {
                        name: "cap_grab",
                        proc: "bridge",
                        start_ns: out.grab_start_ns,
                        dur_ns: out.grab_dur_ns,
                        meta: Some(json!({"raw_bytes": out.raw_bytes, "src": [out.src_w, out.src_h]})),
                    });
                }
                if out.hash_start_ns > 0 {
                    spans.push(SpanRecord {
                        name: "cap_hash_diff",
                        proc: "bridge",
                        start_ns: out.hash_start_ns,
                        dur_ns: out.hash_dur_ns,
                        meta: Some(json!({"changed": out.changed})),
                    });
                }
                if out.encode_start_ns > 0 {
                    spans.push(SpanRecord {
                        name: "img_transform_encode",
                        proc: "bridge",
                        start_ns: out.encode_start_ns,
                        dur_ns: out.encode_dur_ns,
                        meta: Some(json!({"bmp_bytes": out.bmp_bytes, "mode": out.resize_mode})),
                    });
                }
                spans.push(SpanRecord {
                    name: "cap_hypr_meta",
                    proc: "bridge",
                    start_ns: meta_start_ns,
                    dur_ns: meta_dur_ns,
                    meta: None,
                });
                Ok::<_, String>(json!({
                    "monitor": name,
                    "path": out.path,
                    "thumb_path": out.thumb_path,
                    "changed": out.changed,
                    "changed_pct": out.changed_pct,
                    "window_sig": hyprland::active_window_sig(),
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
            match res {
                Ok(v) => Response::ok(v),
                Err(e) => Response::err(e),
            }
        }
        Request::Move { x, y } => {
            let s = mono_ns();
            match pointer.move_virtual(x, y, abort_reason.as_ref()) {
                Ok(()) => input_ok(bridge_in, s, "move"),
                Err(e) => Response::err(e),
            }
        }
        Request::Click { x, y, button, count, held } => {
            let s = mono_ns();
            let pos = x.zip(y);
            match keyboard.with_held_mods(&held, || {
                pointer.click(pos, button, count, abort_reason.as_ref())
            }) {
                Ok(()) => input_ok(bridge_in, s, "click"),
                Err(e) => Response::err(e),
            }
        }
        Request::Button { x, y, button, down, held } => {
            let s = mono_ns();
            let pos = x.zip(y);
            match keyboard.with_held_mods(&held, || {
                pointer.button(pos, button, down, abort_reason.as_ref())
            }) {
                Ok(()) => input_ok(bridge_in, s, "button"),
                Err(e) => Response::err(e),
            }
        }
        Request::Drag { x1, y1, x2, y2, held } => {
            let s = mono_ns();
            match keyboard.with_held_mods(&held, || {
                pointer.drag(x1, y1, x2, y2, abort_reason.as_ref())
            }) {
                Ok(()) => input_ok(bridge_in, s, "drag"),
                Err(e) => Response::err(e),
            }
        }
        Request::Scroll { delta, x, y, held } => {
            let s = mono_ns();
            match keyboard.with_held_mods(&held, || {
                pointer.scroll(delta, x.zip(y), abort_reason.as_ref())
            }) {
                Ok(()) => input_ok(bridge_in, s, "scroll"),
                Err(e) => Response::err(e),
            }
        }
        Request::Key { keys, held } => {
            let s = mono_ns();
            keyboard.press(&keys, &held, abort_reason.as_ref());
            input_ok(bridge_in, s, "key")
        }
        Request::Keydown { keys } => {
            let s = mono_ns();
            keyboard.keydown(&keys);
            input_ok(bridge_in, s, "keydown")
        }
        Request::Keyup { keys } => {
            let s = mono_ns();
            keyboard.keyup(&keys);
            input_ok(bridge_in, s, "keyup")
        }
        Request::TypeText { text, delay_ms } => {
            let s = mono_ns();
            if clipboard::should_use_clipboard_paste(&text, delay_ms) {
                let is_term = hyprland::active_window_class()
                    .is_some_and(|c| hyprland::is_terminal_class(&c));
                if clipboard::paste_via_clipboard(&text, is_term, keyboard, abort_reason.as_ref())
                    .is_ok()
                {
                    return (
                        input_ok_meta(
                            bridge_in,
                            s,
                            json!({"action": "type_text", "method": "clipboard"}),
                        ),
                        false,
                    );
                }
            }
            match keyboard.type_text(&text, delay_ms, abort_reason.as_ref()) {
                Ok(()) => input_ok_meta(
                    bridge_in,
                    s,
                    json!({"action": "type_text", "method": "keys"}),
                ),
                Err(e) => Response::err(e),
            }
        }
        Request::ReleaseAll => {
            keyboard.release_all();
            pointer.release_all(false);
            Response::ok(json!({}))
        }
        Request::Shutdown => {
            keyboard.release_all();
            pointer.release_all(false);
            return (Response::ok(json!({"bye": true})), true);
        }
    };
    (resp, false)
}

static TERM_REQUESTED: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_term_signal(_: libc::c_int) {
    TERM_REQUESTED.store(true, Ordering::SeqCst);
}

fn install_signal_handlers() {
    unsafe {
        libc::signal(libc::SIGINT, handle_term_signal as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, handle_term_signal as *const () as libc::sighandler_t);
    }
}

fn serve_client(
    stream: UnixStream,
    conn: &Connection,
    eq: &mut EventQueue<WaylandState>,
    state: &mut WaylandState,
    capturer: &mut Capturer,
    pointer: &mut PointerController,
    keyboard: &mut KeyboardController,
    abort_reason: &Arc<AtomicU8>,
    agent_active_until_ms: &Arc<AtomicU64>,
) -> bool {
    let _ = stream.set_read_timeout(Some(Duration::from_millis(50)));
    let mut writer = match stream.try_clone() {
        Ok(w) => w,
        Err(_) => return false,
    };
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    loop {
        if TERM_REQUESTED.load(Ordering::Relaxed) {
            return true;
        }
        let code = abort_reason.swap(failsafe::ABORT_NONE, Ordering::SeqCst);
        if code != failsafe::ABORT_NONE {
            keyboard.release_all();
            pointer.release_all(code == failsafe::ABORT_MOUSE_OVERRIDE);
            failsafe::disarm_agent_active(agent_active_until_ms);
            let _ = conn.flush();
            let reason = if code == failsafe::ABORT_MOUSE_OVERRIDE {
                "mouse_override"
            } else {
                "double_esc"
            };
            let ev = PushEvent {
                event: "abort",
                reason,
                ts_ms: failsafe::unix_ms(),
            };
            if write_json(&mut writer, &ev).is_err() {
                return false;
            }
        }
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => return false,
            Ok(_) => {
                let trimmed = line.trim();
                let env: RequestEnvelope = match serde_json::from_str(trimmed) {
                    Ok(r) => r,
                    Err(e) => {
                        let bad_id = serde_json::from_str::<serde_json::Value>(trimmed)
                            .ok()
                            .and_then(|v| v.get("id").and_then(|i| i.as_u64()));
                        let _ = write_json(
                            &mut writer,
                            &Response::err(format!("bad json: {e}")).with_id(bad_id),
                        );
                        continue;
                    }
                };
                let (resp, quit) = handle_request(
                    env.req,
                    eq,
                    state,
                    capturer,
                    pointer,
                    keyboard,
                    abort_reason,
                    agent_active_until_ms,
                );
                let _ = conn.flush();
                if write_json(&mut writer, &resp.with_id(env.id)).is_err() || quit {
                    return quit;
                }
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock || e.kind() == io::ErrorKind::TimedOut => {
                continue;
            }
            Err(_) => return false,
        }
    }
}

fn main() {
    install_signal_handlers();
    let cfg = parse_args();
    let conn = Connection::connect_to_env().expect("failed to connect to Wayland display");
    let display = conn.display();
    let mut eq: EventQueue<WaylandState> = conn.new_event_queue();
    let qh = eq.handle();
    let _registry = display.get_registry(&qh, ());
    let mut state = WaylandState::new();
    eq.roundtrip(&mut state).expect("initial Wayland roundtrip failed");
    eq.roundtrip(&mut state).expect("secondary Wayland roundtrip failed");
    state.cached_monitors = hyprland::list_monitors().unwrap_or_default();

    let seat = state.seat.clone().expect("missing wl_seat");
    let vptr_mgr = state.vptr_mgr.clone().expect("missing zwlr_virtual_pointer_manager_v1");
    let vkb_mgr = state.vkb_mgr.clone().expect("missing zwp_virtual_keyboard_manager_v1");
    let vp = vptr_mgr.create_virtual_pointer(Some(&seat), &qh, ());
    let vk = vkb_mgr.create_virtual_keyboard(&seat, &qh, ());
    let mut pointer = PointerController::new(conn.clone(), vp, cfg.cursor_park);
    let mut keyboard = KeyboardController::new(conn.clone(), vk).expect("failed to upload XKB keymap");
    let _ = conn.flush();

    if let Some(parent) = cfg.shm_dir.parent() {
        bmp::cleanup_stale_shm_dirs(parent, "comp-use-bridge-");
    }
    let ring = ShmRing::new(cfg.shm_dir.clone()).expect("failed to create /dev/shm ring dir");
    let thumb_ring = ShmRing::with_prefix(cfg.shm_dir.clone(), "thumb", false)
        .expect("failed to create /dev/shm thumb ring");
    let mut capturer = Capturer::new(ring, thumb_ring);

    let abort_reason = Arc::new(AtomicU8::new(failsafe::ABORT_NONE));
    let agent_active_until_ms = Arc::new(AtomicU64::new(0));
    let shutdown_flag = Arc::new(AtomicBool::new(false));
    let fs_handle = failsafe::spawn_listener(
        cfg.double_esc_ms,
        cfg.mouse_override,
        Arc::clone(&abort_reason),
        Arc::clone(&agent_active_until_ms),
        Arc::clone(&shutdown_flag),
    );

    let _ = fs::remove_file(&cfg.socket);
    let listener = UnixListener::bind(&cfg.socket).expect("failed to bind bridge Unix socket");
    let _ = listener.set_nonblocking(true);
    loop {
        if TERM_REQUESTED.load(Ordering::Relaxed) {
            break;
        }
        let stream = match listener.accept() {
            Ok((stream, _)) => stream,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(50));
                continue;
            }
            Err(_) => continue,
        };
        let quit = serve_client(
            stream,
            &conn,
            &mut eq,
            &mut state,
            &mut capturer,
            &mut pointer,
            &mut keyboard,
            &abort_reason,
            &agent_active_until_ms,
        );
        if quit {
            break;
        }
    }

    shutdown_flag.store(true, Ordering::Relaxed);
    let _ = fs_handle.join();
    keyboard.release_all();
    pointer.release_all(false);
    let _ = conn.flush();
    let _ = fs::remove_file(&cfg.socket);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_args_handles_socket_timeout_and_mouse_override() {
        let def = parse_args_from(Vec::<&str>::new());
        assert_eq!(def.double_esc_ms, 450);
        assert!(!def.mouse_override);
        let enabled = parse_args_from(["--double-esc-ms", "300", "--mouse-override"]);
        assert_eq!(enabled.double_esc_ms, 300);
        assert!(enabled.mouse_override);
        let disabled = parse_args_from(["--mouse-override", "--no-mouse-override"]);
        assert!(!disabled.mouse_override);
        assert_eq!(def.cursor_park, CursorParkMode::Direct);
        let direct_park = parse_args_from(["--cursor-park", "direct"]);
        assert_eq!(direct_park.cursor_park, CursorParkMode::Direct);
        let action_park = parse_args_from(["--cursor-park", "action"]);
        assert_eq!(action_park.cursor_park, CursorParkMode::Action);
        let task_park = parse_args_from(["--cursor-park", "task"]);
        assert_eq!(task_park.cursor_park, CursorParkMode::Task);
    }
}
