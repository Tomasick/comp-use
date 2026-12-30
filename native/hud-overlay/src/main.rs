//! Standalone `comp-use-hud` binary entry point (Tactile Hi-Fi × Monochrome Ink Lain overlay).

use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

use comp_use_hud::assets::MascotAssets;
use comp_use_hud::config::{default_layout_path, load_layout, save_layout};
use comp_use_hud::ipc::{default_ipc_socket_path, spawn_hide_ipc, HideCmd};
use comp_use_hud::platform::create_platform_surface;
use comp_use_hud::protocol::ServerMessage;
use comp_use_hud::render::{DamageRect, HudRenderer};
use comp_use_hud::state::HudState;
use comp_use_hud::ws::{parse_cli_args, spawn_ws_client, WsEvent};

const ACTIVE_TICK: Duration = Duration::from_millis(16);
const IDLE_POLL: Duration = Duration::from_millis(40);
const HIDE_SAFETY_TIMEOUT: Duration = Duration::from_millis(250);

enum LoopEvent {
    Ws(WsEvent),
    Hide(Sender<()>),
    Show,
}

fn main() {
    let env_ws = std::env::var("COMP_USE_HUD_WS").ok();
    let cli = parse_cli_args(std::env::args().skip(1), env_ws.as_deref());

    let assets = MascotAssets::load().expect("failed to decode embedded Lain assets");
    let mut surface =
        create_platform_surface(cli.monitor.clone()).expect("failed to create overlay surface");
    let (mon_w, mon_h) = surface.logical_size();
    let cfg_path = default_layout_path();
    let layout = load_layout(&cfg_path, mon_w, mon_h, cli.anchor, cli.size);

    let mut state = HudState::new(mon_w, mon_h, layout);
    let mut renderer = HudRenderer::new(surface.scale_factor());
    surface.set_interactive_rect(state.mascot_interactive_rect(), state.is_dragging());

    let (ev_tx, ev_rx) = mpsc::channel::<LoopEvent>();
    let (ws_rx, stop_flag) = spawn_ws_client(cli.ws_url);
    let ws_tx = ev_tx.clone();
    std::thread::spawn(move || {
        while let Ok(wev) = ws_rx.recv() {
            if ws_tx.send(LoopEvent::Ws(wev)).is_err() {
                break;
            }
        }
    });

    let (ipc_tx, ipc_rx) = mpsc::channel::<HideCmd>();
    let ipc_ev_tx = ev_tx;
    std::thread::spawn(move || {
        while let Ok(cmd) = ipc_rx.recv() {
            let mapped = match cmd {
                HideCmd::Hide(ack) => LoopEvent::Hide(ack),
                HideCmd::Show => LoopEvent::Show,
            };
            if ipc_ev_tx.send(mapped).is_err() {
                break;
            }
        }
    });

    let ipc_handle = match spawn_hide_ipc(default_ipc_socket_path(), ipc_tx, stop_flag.clone()) {
        Ok(h) => Some(h),
        Err(err) => {
            eprintln!("[comp-use-hud] capture-hide IPC disabled: {err}");
            None
        }
    };

    let start = Instant::now();
    let mut prev_dirty: Option<DamageRect> = None;
    let mut force_render = true;
    let mut hidden_until: Option<Instant> = None;

    loop {
        let pre_ms = start.elapsed().as_millis() as u64;
        let wait = if hidden_until.is_some() {
            ACTIVE_TICK
        } else if state.needs_frame() || state.is_dragging() || force_render {
            ACTIVE_TICK
        } else if let Some(rem) = state.next_timer_wait_ms(pre_ms) {
            IDLE_POLL.min(Duration::from_millis(rem))
        } else {
            IDLE_POLL
        };

        let first_ev = match ev_rx.recv_timeout(wait) {
            Ok(ev) => Some(ev),
            Err(RecvTimeoutError::Timeout) => None,
            Err(RecvTimeoutError::Disconnected) => break,
        };
        // Sample `now_ms` AFTER blocking wait so launch/unfold animations start at t=0.
        let now_ms = start.elapsed().as_millis() as u64;
        if let Some(ev) = first_ev {
            handle_loop_event(ev, cli.monitor.is_none(), &mut *surface, &mut state, &mut renderer, &mut prev_dirty, &mut hidden_until, &mut force_render, now_ms);
        }
        while let Ok(ev) = ev_rx.try_recv() {
            handle_loop_event(ev, cli.monitor.is_none(), &mut *surface, &mut state, &mut renderer, &mut prev_dirty, &mut hidden_until, &mut force_render, now_ms);
        }

        if let Some(until) = hidden_until {
            if Instant::now() >= until {
                hidden_until = None;
                surface.set_hidden(false);
                force_render = true;
            }
        }

        let ptr_events = surface.poll_pointer_events();
        for pev in ptr_events {
            if state.apply_pointer(pev, now_ms) {
                force_render = true;
            }
        }
        surface.set_interactive_rect(state.mascot_interactive_rect(), state.is_dragging());

        if let Some(cfg) = state.take_layout_dirty() {
            if let Err(err) = save_layout(&cfg_path, &cfg) {
                eprintln!("[comp-use-hud] failed to save layout: {err}");
            }
        }

        let tick_ms = start.elapsed().as_millis() as u64;
        state.tick(tick_ms);
        if hidden_until.is_none() && (force_render || state.needs_frame() || state.is_dragging()) {
            let mut next_prev = prev_dirty;
            let _ = surface.present(&mut |buf, w, h| {
                let (commit, p) = renderer.render_frame(&mut state, &assets, buf, w, h, prev_dirty);
                next_prev = p;
                commit
            });
            prev_dirty = next_prev;
            force_render = false;
        }
    }

    stop_flag.store(true, Ordering::Release);
    if let Some(h) = ipc_handle {
        let _ = h.join();
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_loop_event(
    ev: LoopEvent,
    follow_snapshot_monitor: bool,
    surface: &mut dyn comp_use_hud::platform::OverlaySurface,
    state: &mut HudState,
    renderer: &mut HudRenderer,
    prev_dirty: &mut Option<DamageRect>,
    hidden_until: &mut Option<Instant>,
    force_render: &mut bool,
    now_ms: u64,
) {
    match ev {
        LoopEvent::Hide(ack) => {
            if hidden_until.is_none() {
                surface.set_hidden(true);
            }
            *hidden_until = Some(Instant::now() + HIDE_SAFETY_TIMEOUT);
            let _ = ack.send(());
        }
        LoopEvent::Show => {
            if hidden_until.take().is_some() {
                surface.set_hidden(false);
                *force_render = true;
            }
        }
        LoopEvent::Ws(WsEvent::Connected) => *force_render = true,
        LoopEvent::Ws(WsEvent::Disconnected) => {
            state.apply_disconnected(now_ms);
            *force_render = true;
        }
        LoopEvent::Ws(WsEvent::Message(msg)) => {
            if follow_snapshot_monitor {
                if let ServerMessage::Snapshot { ref monitor, .. } = msg {
                    if !monitor.is_empty() && monitor != "dry-run" {
                        if let Ok(true) = surface.rebind_monitor(monitor) {
                            let (mw, mh) = surface.logical_size();
                            state.resize_monitor(mw, mh);
                            renderer.set_scale(surface.scale_factor());
                            *prev_dirty = None;
                        }
                    }
                }
            }
            state.apply_message(msg, now_ms);
            *force_render = true;
        }
    }
}
