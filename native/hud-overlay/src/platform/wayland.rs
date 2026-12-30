//! Linux/Wayland `zwlr_layer_shell_v1` backend with `wl_shm` and dynamic click-through input mask.

use std::collections::HashMap;
use std::ffi::CString;
use std::fs::File;
use std::os::fd::{AsFd, AsRawFd, FromRawFd};
use std::ptr;

use wayland_client::protocol::{
    wl_buffer, wl_compositor, wl_output, wl_pointer, wl_region, wl_registry, wl_seat, wl_shm,
    wl_shm_pool, wl_surface,
};
use wayland_client::{Connection, Dispatch, EventQueue, QueueHandle, WEnum};
use wayland_protocols_wlr::layer_shell::v1::client::{zwlr_layer_shell_v1, zwlr_layer_surface_v1};

use crate::platform::{compute_interactive_region, OverlaySurface};
use crate::render::DamageRect;
use crate::state::{PointerInputEvent, Rect};

const BTN_LEFT: u32 = 0x110;
const LAYER_NAMESPACE: &str = "comp-use-hud";

fn create_memfd(name: &str, len: usize) -> Result<File, String> {
    let cname = CString::new(name).map_err(|e| format!("memfd name: {e}"))?;
    let fd = unsafe { libc::memfd_create(cname.as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return Err(format!("memfd_create failed: {}", std::io::Error::last_os_error()));
    }
    let file = unsafe { File::from_raw_fd(fd) };
    file.set_len(len as u64).map_err(|e| format!("memfd ftruncate: {e}"))?;
    Ok(file)
}

struct OutputInfo {
    output: wl_output::WlOutput,
    name: Option<String>,
    scale: i32,
}

struct WlState {
    compositor: Option<wl_compositor::WlCompositor>,
    shm: Option<wl_shm::WlShm>,
    seat: Option<wl_seat::WlSeat>,
    layer_shell: Option<zwlr_layer_shell_v1::ZwlrLayerShellV1>,
    outputs: HashMap<u32, OutputInfo>,
    active_output_id: Option<u32>,
    target_monitor: Option<String>,
    configured: bool,
    logical_w: u32,
    logical_h: u32,
    pointer_events: Vec<PointerInputEvent>,
    pointer_obj: Option<wl_pointer::WlPointer>,
}

impl WlState {
    fn new(target_monitor: Option<String>) -> Self {
        Self {
            compositor: None,
            shm: None,
            seat: None,
            layer_shell: None,
            outputs: HashMap::new(),
            active_output_id: None,
            target_monitor,
            configured: false,
            logical_w: 0,
            logical_h: 0,
            pointer_events: Vec::new(),
            pointer_obj: None,
        }
    }

    fn selected_output(&self) -> Option<(u32, &OutputInfo)> {
        if let Some(target) = self.target_monitor.as_deref() {
            if let Some((&id, info)) = self.outputs.iter().find(|(_, i)| i.name.as_deref() == Some(target)) {
                return Some((id, info));
            }
        }
        if let Some(id) = self.active_output_id {
            if let Some(info) = self.outputs.get(&id) {
                return Some((id, info));
            }
        }
        self.outputs.iter().next().map(|(&id, info)| (id, info))
    }

    fn current_scale(&self) -> i32 {
        self.selected_output().map(|(_, i)| i.scale.max(1)).unwrap_or(1)
    }
}

impl Dispatch<wl_registry::WlRegistry, ()> for WlState {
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
                "wl_compositor" => state.compositor = Some(registry.bind(name, version.min(4), qh, ())),
                "wl_shm" => state.shm = Some(registry.bind(name, version.min(1), qh, ())),
                "wl_seat" => {
                    let seat: wl_seat::WlSeat = registry.bind(name, version.min(7), qh, ());
                    state.seat = Some(seat);
                }
                "zwlr_layer_shell_v1" => {
                    state.layer_shell = Some(registry.bind(name, version.min(4), qh, ()));
                }
                "wl_output" => {
                    let output = registry.bind(name, version.min(4), qh, name);
                    if state.active_output_id.is_none() {
                        state.active_output_id = Some(name);
                    }
                    state.outputs.insert(name, OutputInfo { output, name: None, scale: 1 });
                }
                _ => {}
            }
        }
    }
}

impl Dispatch<wl_output::WlOutput, u32> for WlState {
    fn event(
        state: &mut Self,
        _: &wl_output::WlOutput,
        event: wl_output::Event,
        &id: &u32,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let Some(info) = state.outputs.get_mut(&id) {
            match event {
                wl_output::Event::Name { name } => info.name = Some(name),
                wl_output::Event::Scale { factor } => info.scale = factor.max(1),
                _ => {}
            }
        }
    }
}

impl Dispatch<wl_seat::WlSeat, ()> for WlState {
    fn event(
        state: &mut Self,
        seat: &wl_seat::WlSeat,
        event: wl_seat::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_seat::Event::Capabilities { capabilities: WEnum::Value(caps) } = event {
            if caps.contains(wl_seat::Capability::Pointer) && state.pointer_obj.is_none() {
                state.pointer_obj = Some(seat.get_pointer(qh, ()));
            }
        }
    }
}

impl Dispatch<wl_pointer::WlPointer, ()> for WlState {
    fn event(
        state: &mut Self,
        _: &wl_pointer::WlPointer,
        event: wl_pointer::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_pointer::Event::Enter { surface_x, surface_y, .. } => {
                state.pointer_events.push(PointerInputEvent::Enter);
                state.pointer_events.push(PointerInputEvent::Motion(surface_x as f32, surface_y as f32));
            }
            wl_pointer::Event::Leave { .. } => state.pointer_events.push(PointerInputEvent::Leave),
            wl_pointer::Event::Motion { surface_x, surface_y, .. } => {
                state.pointer_events.push(PointerInputEvent::Motion(surface_x as f32, surface_y as f32));
            }
            wl_pointer::Event::Button { button, state: WEnum::Value(btn_state), .. } => {
                if button == BTN_LEFT {
                    match btn_state {
                        wl_pointer::ButtonState::Pressed => state.pointer_events.push(PointerInputEvent::ButtonLeftDown),
                        wl_pointer::ButtonState::Released => state.pointer_events.push(PointerInputEvent::ButtonLeftUp),
                        _ => {}
                    }
                }
            }
            wl_pointer::Event::Axis { axis: WEnum::Value(wl_pointer::Axis::VerticalScroll), value, .. } => {
                // Wheel up (negative Wayland value) grows Lain (+1.0); wheel down shrinks (-1.0).
                if value.abs() > 0.01 {
                    let delta = if value < 0.0 { 1.0 } else { -1.0 };
                    state.pointer_events.push(PointerInputEvent::WheelDelta(delta));
                }
            }
            _ => {}
        }
    }
}

impl Dispatch<zwlr_layer_surface_v1::ZwlrLayerSurfaceV1, ()> for WlState {
    fn event(
        state: &mut Self,
        surface: &zwlr_layer_surface_v1::ZwlrLayerSurfaceV1,
        event: zwlr_layer_surface_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let zwlr_layer_surface_v1::Event::Configure { serial, width, height } = event {
            surface.ack_configure(serial);
            if width > 0 {
                state.logical_w = width;
            }
            if height > 0 {
                state.logical_h = height;
            }
            state.configured = true;
        }
    }
}

wayland_client::delegate_noop!(WlState: ignore wl_compositor::WlCompositor);
wayland_client::delegate_noop!(WlState: ignore wl_surface::WlSurface);
wayland_client::delegate_noop!(WlState: ignore wl_region::WlRegion);
wayland_client::delegate_noop!(WlState: ignore wl_shm::WlShm);
wayland_client::delegate_noop!(WlState: ignore wl_shm_pool::WlShmPool);
wayland_client::delegate_noop!(WlState: ignore wl_buffer::WlBuffer);
wayland_client::delegate_noop!(WlState: ignore zwlr_layer_shell_v1::ZwlrLayerShellV1);

struct ShmCanvas {
    _file: File,
    _pool: wl_shm_pool::WlShmPool,
    buffer: wl_buffer::WlBuffer,
    _empty_file: File,
    _empty_pool: wl_shm_pool::WlShmPool,
    empty_buffer: wl_buffer::WlBuffer,
    ptr: *mut u8,
    phys_w: u32,
    phys_h: u32,
    len: usize,
}

impl ShmCanvas {
    fn new(shm: &wl_shm::WlShm, qh: &QueueHandle<WlState>, phys_w: u32, phys_h: u32) -> Result<Self, String> {
        let len = (phys_w as usize) * (phys_h as usize) * 4;
        let file = create_memfd("comp-use-hud", len)?;
        let ptr = unsafe {
            libc::mmap(ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, file.as_raw_fd(), 0)
        };
        if ptr == libc::MAP_FAILED {
            return Err("mmap failed for comp-use-hud".into());
        }
        unsafe { ptr::write_bytes(ptr as *mut u8, 0, len) };
        let pool = shm.create_pool(file.as_fd(), len as i32, qh, ());
        let buffer = pool.create_buffer(0, phys_w as i32, phys_h as i32, (phys_w * 4) as i32, wl_shm::Format::Argb8888, qh, ());
        // Permanently zeroed buffer attached during `set_hidden(true)` for instant capture hiding.
        let empty_file = create_memfd("comp-use-hud-empty", len)?;
        let empty_pool = shm.create_pool(empty_file.as_fd(), len as i32, qh, ());
        let empty_buffer = empty_pool.create_buffer(0, phys_w as i32, phys_h as i32, (phys_w * 4) as i32, wl_shm::Format::Argb8888, qh, ());
        Ok(Self {
            _file: file,
            _pool: pool,
            buffer,
            _empty_file: empty_file,
            _empty_pool: empty_pool,
            empty_buffer,
            ptr: ptr as *mut u8,
            phys_w,
            phys_h,
            len,
        })
    }

    fn slice_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for ShmCanvas {
    fn drop(&mut self) {
        self.buffer.destroy();
        self._pool.destroy();
        self.empty_buffer.destroy();
        self._empty_pool.destroy();
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.len);
        }
    }
}

pub struct WaylandSurface {
    conn: Connection,
    eq: EventQueue<WlState>,
    state: WlState,
    compositor: wl_compositor::WlCompositor,
    shm: wl_shm::WlShm,
    layer_shell: zwlr_layer_shell_v1::ZwlrLayerShellV1,
    wl_surface: wl_surface::WlSurface,
    layer_surface: zwlr_layer_surface_v1::ZwlrLayerSurfaceV1,
    canvas: ShmCanvas,
    scale: i32,
    last_input_region: Option<(i32, i32, i32, i32)>,
    last_damage: Option<DamageRect>,
}

impl WaylandSurface {
    fn create_layer(
        eq: &mut EventQueue<WlState>,
        state: &mut WlState,
        compositor: &wl_compositor::WlCompositor,
        shm: &wl_shm::WlShm,
        layer_shell: &zwlr_layer_shell_v1::ZwlrLayerShellV1,
    ) -> Result<(wl_surface::WlSurface, zwlr_layer_surface_v1::ZwlrLayerSurfaceV1, ShmCanvas, i32), String> {
        let qh = eq.handle();
        let wl_surface = compositor.create_surface(&qh, ());
        let output = state.selected_output().map(|(_, i)| i.output.clone());
        let scale = state.current_scale().max(1);
        state.configured = false;
        let layer_surface = layer_shell.get_layer_surface(
            &wl_surface,
            output.as_ref(),
            zwlr_layer_shell_v1::Layer::Overlay,
            LAYER_NAMESPACE.to_string(),
            &qh,
            (),
        );
        use zwlr_layer_surface_v1::Anchor;
        layer_surface.set_anchor(Anchor::Top | Anchor::Bottom | Anchor::Left | Anchor::Right);
        layer_surface.set_exclusive_zone(-1);
        layer_surface.set_keyboard_interactivity(zwlr_layer_surface_v1::KeyboardInteractivity::None);
        wl_surface.set_buffer_scale(scale);
        wl_surface.commit();
        eq.roundtrip(state).map_err(|e| format!("layer configure: {e}"))?;
        if !state.configured || state.logical_w == 0 || state.logical_h == 0 {
            return Err("layer surface failed to configure".into());
        }
        let phys_w = state.logical_w * scale as u32;
        let phys_h = state.logical_h * scale as u32;
        let canvas = ShmCanvas::new(shm, &qh, phys_w, phys_h)?;
        Ok((wl_surface, layer_surface, canvas, scale))
    }

    pub fn new(target_monitor: Option<String>) -> Result<Self, String> {
        let conn = Connection::connect_to_env().map_err(|e| format!("wayland connect: {e}"))?;
        let mut eq: EventQueue<WlState> = conn.new_event_queue();
        let qh = eq.handle();
        let _reg = conn.display().get_registry(&qh, ());
        let mut state = WlState::new(target_monitor);
        eq.roundtrip(&mut state).map_err(|e| format!("roundtrip 1: {e}"))?;
        eq.roundtrip(&mut state).map_err(|e| format!("roundtrip 2: {e}"))?;

        let compositor = state.compositor.clone().ok_or("missing wl_compositor")?;
        let shm = state.shm.clone().ok_or("missing wl_shm")?;
        let layer_shell = state.layer_shell.clone().ok_or("missing zwlr_layer_shell_v1")?;
        let (wl_surface, layer_surface, canvas, scale) =
            Self::create_layer(&mut eq, &mut state, &compositor, &shm, &layer_shell)?;
        Ok(Self {
            conn,
            eq,
            state,
            compositor,
            shm,
            layer_shell,
            wl_surface,
            layer_surface,
            canvas,
            scale,
            last_input_region: None,
            last_damage: None,
        })
    }
}

impl OverlaySurface for WaylandSurface {
    fn logical_size(&self) -> (f32, f32) {
        (self.state.logical_w as f32, self.state.logical_h as f32)
    }

    fn physical_size(&self) -> (u32, u32) {
        (self.canvas.phys_w, self.canvas.phys_h)
    }

    fn scale_factor(&self) -> f32 {
        self.scale as f32
    }

    fn set_interactive_rect(&mut self, rect: Rect, dragging: bool) {
        let (mw, mh) = self.logical_size();
        let next = compute_interactive_region(rect, dragging, mw, mh);
        if self.last_input_region == Some(next) {
            return;
        }
        let qh = self.eq.handle();
        let region = self.compositor.create_region(&qh, ());
        if next.2 > 0 && next.3 > 0 {
            region.add(next.0, next.1, next.2, next.3);
        }
        self.wl_surface.set_input_region(Some(&region));
        region.destroy();
        self.wl_surface.commit();
        let _ = self.conn.flush();
        self.last_input_region = Some(next);
    }

    fn set_hidden(&mut self, hidden: bool) {
        let (pw, ph) = (self.canvas.phys_w as i32, self.canvas.phys_h as i32);
        let dmg = self.last_damage.unwrap_or(DamageRect { x: 0, y: 0, w: pw, h: ph });
        if hidden {
            self.wl_surface.attach(Some(&self.canvas.empty_buffer), 0, 0);
            self.wl_surface.damage_buffer(dmg.x, dmg.y, dmg.w, dmg.h);
            self.wl_surface.commit();
            let _ = self.conn.roundtrip();
        } else {
            self.wl_surface.attach(Some(&self.canvas.buffer), 0, 0);
            self.wl_surface.damage_buffer(dmg.x, dmg.y, dmg.w, dmg.h);
            self.wl_surface.commit();
            let _ = self.conn.flush();
        }
    }

    fn poll_pointer_events(&mut self) -> Vec<PointerInputEvent> {
        let _ = self.conn.flush();
        let _ = self.eq.dispatch_pending(&mut self.state);
        if let Some(guard) = self.conn.prepare_read() {
            let mut pfd = libc::pollfd {
                fd: guard.connection_fd().as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            let ready = unsafe { libc::poll(&mut pfd, 1, 0) };
            if ready > 0 && (pfd.revents & libc::POLLIN) != 0 {
                let _ = guard.read();
            }
        }
        let _ = self.eq.dispatch_pending(&mut self.state);
        std::mem::take(&mut self.state.pointer_events)
    }

    fn present(
        &mut self,
        draw: &mut dyn FnMut(&mut [u8], u32, u32) -> Option<DamageRect>,
    ) -> Result<(), String> {
        let (pw, ph) = (self.canvas.phys_w, self.canvas.phys_h);
        let Some(damage) = draw(self.canvas.slice_mut(), pw, ph) else {
            return Ok(());
        };
        self.last_damage = Some(damage);
        self.wl_surface.attach(Some(&self.canvas.buffer), 0, 0);
        self.wl_surface.damage_buffer(damage.x, damage.y, damage.w, damage.h);
        self.wl_surface.commit();
        let _ = self.conn.flush();
        Ok(())
    }

    fn rebind_monitor(&mut self, monitor_name: &str) -> Result<bool, String> {
        let target_id = self
            .state
            .outputs
            .iter()
            .find(|(_, info)| info.name.as_deref() == Some(monitor_name))
            .map(|(&id, _)| id);
        let Some(id) = target_id else {
            return Ok(false);
        };
        if self.state.active_output_id == Some(id) {
            return Ok(false);
        }
        self.state.target_monitor = Some(monitor_name.to_string());
        self.state.active_output_id = Some(id);
        self.layer_surface.destroy();
        self.wl_surface.destroy();
        let (wl_surface, layer_surface, canvas, scale) = Self::create_layer(
            &mut self.eq,
            &mut self.state,
            &self.compositor,
            &self.shm,
            &self.layer_shell,
        )?;
        self.wl_surface = wl_surface;
        self.layer_surface = layer_surface;
        self.canvas = canvas;
        self.scale = scale;
        self.last_input_region = None;
        self.last_damage = None;
        Ok(true)
    }
}
