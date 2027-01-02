//! Persistent `zwlr_screencopy_manager_v1` capture with reusable `wl_shm` buffer.

use std::collections::HashMap;
use std::fs::File;
use std::os::fd::AsFd;
use std::ptr;
use std::time::Instant;

use wayland_client::protocol::{wl_buffer, wl_output, wl_shm, wl_shm_pool};
use wayland_client::{Dispatch, EventQueue, QueueHandle};
use wayland_protocols_wlr::screencopy::v1::client::{
    zwlr_screencopy_frame_v1, zwlr_screencopy_manager_v1,
};

use crate::bmp::{
    draw_cursor_hotspot, encode_cshm_v2_into, encode_letterbox_bmp, encode_thumb_bmp,
    fast_frame_hash_region, fast_roi_hash, resize_mode_name, LetterboxParams, PixelOrder, ShmRing,
};
use bridge_core::bmp::{fast_tile_hashes, tile_diff_ratio, TILE_COUNT};
use crate::hyprland::HyprMonitor;
use crate::protocol::mono_ns;
use crate::shm::create_memfd;

/// Return `(skip_top_px, skip_bottom_px)` to exclude Waybar/panel noise from frame hashing
/// unless the pointer is currently inside a reserved panel band.
pub fn hash_insets(cursor_ctx: Option<((i32, i32), &HyprMonitor)>) -> (u32, u32) {
    let Some((cursor, mon)) = cursor_ctx else {
        return (0, 0);
    };
    let scale = mon.scale.max(1e-6);
    let logical_h = (mon.height as f64 / scale).round().max(1.0);
    let top_l = mon.reserved[1].max(0) as f64;
    let bot_l = mon.reserved[3].max(0) as f64;
    let ly = cursor.1 as f64 - mon.y as f64;
    if (top_l > 0.0 && ly >= 0.0 && ly < top_l)
        || (bot_l > 0.0 && ly >= logical_h - bot_l && ly < logical_h)
    {
        return (0, 0);
    }
    ((top_l * scale).round() as u32, (bot_l * scale).round() as u32)
}

/// Convert a global Hyprland logical cursor position into canvas coordinates.
/// Matches `src/core/coords.py::logical_to_model()`.
pub fn cursor_to_canvas(
    cursor: (i32, i32),
    mon: &HyprMonitor,
    box_cfg: LetterboxParams,
) -> Option<(u32, u32)> {
    let logical_w = (mon.width as f64 / mon.scale.max(1e-6)).round().max(1.0);
    let logical_h = (mon.height as f64 / mon.scale.max(1e-6)).round().max(1.0);
    let lx = cursor.0 as f64 - mon.x as f64;
    let ly = cursor.1 as f64 - mon.y as f64;
    if lx < 0.0 || lx >= logical_w || ly < 0.0 || ly >= logical_h {
        return None;
    }
    let denom_x = (logical_w - 1.0).max(1.0);
    let denom_y = (logical_h - 1.0).max(1.0);
    let mx = box_cfg.pad_x
        + ((lx / denom_x) * box_cfg.content_w.saturating_sub(1) as f64).round() as u32;
    let my = box_cfg.pad_y
        + ((ly / denom_y) * box_cfg.content_h.saturating_sub(1) as f64).round() as u32;
    Some((mx, my))
}

pub struct ShmBuffer {
    _file: File,
    pool: wl_shm_pool::WlShmPool,
    pub buffer: wl_buffer::WlBuffer,
    ptr: *mut u8,
    pub len: usize,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub format: wl_shm::Format,
}

impl ShmBuffer {
    pub fn allocate<D>(
        shm: &wl_shm::WlShm,
        qh: &QueueHandle<D>,
        width: u32,
        height: u32,
        stride: u32,
        format: wl_shm::Format,
    ) -> Result<Self, String>
    where
        D: Dispatch<wl_shm_pool::WlShmPool, ()> + Dispatch<wl_buffer::WlBuffer, ()> + 'static,
    {
        let len = (stride as usize) * (height as usize);
        let file = create_memfd("comp-use-cap", len)?;
        let ptr = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                std::os::fd::AsRawFd::as_raw_fd(&file),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(format!("mmap failed: {}", std::io::Error::last_os_error()));
        }
        let pool = shm.create_pool(file.as_fd(), len as i32, qh, ());
        let buffer = pool.create_buffer(0, width as i32, height as i32, stride as i32, format, qh, ());
        Ok(Self {
            _file: file,
            pool,
            buffer,
            ptr: ptr.cast::<u8>(),
            len,
            width,
            height,
            stride,
            format,
        })
    }

    pub fn matches(&self, width: u32, height: u32, stride: u32, format: wl_shm::Format) -> bool {
        self.width == width && self.height == height && self.stride == stride && self.format == format
    }

    pub fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for ShmBuffer {
    fn drop(&mut self) {
        self.buffer.destroy();
        self.pool.destroy();
        unsafe {
            libc::munmap(self.ptr.cast(), self.len);
        }
    }
}

#[derive(Default)]
pub struct FrameState {
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub format: Option<wl_shm::Format>,
    pub flags: u32,
    pub buffer_done: bool,
    pub ready: bool,
    pub failed: bool,
}

/// Convert a global desktop logical focus coordinate into physical monitor pixels.
pub fn focus_to_physical(focus: (i32, i32), mon: &HyprMonitor) -> Option<(i32, i32)> {
    let scale = mon.scale.max(1e-6);
    let logical_w = (mon.width as f64 / scale).round().max(1.0);
    let logical_h = (mon.height as f64 / scale).round().max(1.0);
    let lx = focus.0 as f64 - mon.x as f64;
    let ly = focus.1 as f64 - mon.y as f64;
    if lx < 0.0 || lx >= logical_w || ly < 0.0 || ly >= logical_h {
        return None;
    }
    Some(((lx * scale).round() as i32, (ly * scale).round() as i32))
}

fn scale_cursor_to_thumb(
    cursor_canvas: Option<(u32, u32)>,
    box_cfg: LetterboxParams,
    tw: u32,
    th: u32,
) -> Option<(u32, u32)> {
    let (cx, cy) = cursor_canvas?;
    let tx = ((cx as f64 / box_cfg.canvas_w.max(1) as f64) * tw.saturating_sub(1) as f64)
        .round()
        .clamp(0.0, tw.saturating_sub(1) as f64) as u32;
    let ty = ((cy as f64 / box_cfg.canvas_h.max(1) as f64) * th.saturating_sub(1) as f64)
        .round()
        .clamp(0.0, th.saturating_sub(1) as f64) as u32;
    Some((tx, ty))
}

pub struct CaptureOutput {
    pub path: Option<String>,
    pub thumb_path: Option<String>,
    pub changed: bool,
    pub changed_pct: f32,
    pub roi_changed: Option<bool>,
    pub taken_ms: f64,
    pub content_w: u32,
    pub content_h: u32,
    pub pad_x: u32,
    pub pad_y: u32,
    pub grab_start_ns: i64,
    pub grab_dur_ns: i64,
    pub hash_start_ns: i64,
    pub hash_dur_ns: i64,
    pub encode_start_ns: i64,
    pub encode_dur_ns: i64,
    pub raw_bytes: usize,
    pub bmp_bytes: usize,
    pub src_w: u32,
    pub src_h: u32,
    pub resize_mode: &'static str,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CaptureFormat {
    #[default]
    Bmp,
    Cshm,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CaptureMode {
    pub force: bool,
    pub probe_only: bool,
    pub encode_cached: bool,
    pub thumb_dims: Option<(u32, u32)>,
    pub focus: Option<(i32, i32)>,
    pub focus_radius: u32,
    pub capture_format: CaptureFormat,
}

#[derive(Debug, Clone, Copy)]
struct CachedGrab {
    w: u32,
    h: u32,
    stride: u32,
    order: PixelOrder,
    y_invert: bool,
    raw_bytes: usize,
    pending_sig: Option<(u64, u32, u32, Option<(u32, u32)>)>,
    pending_tiles: Option<[u64; TILE_COUNT]>,
    pending_roi_changed: Option<bool>,
}

struct GrabMeta {
    w: u32,
    h: u32,
    stride: u32,
    order: PixelOrder,
    y_invert: bool,
    grab_start_ns: i64,
    grab_dur_ns: i64,
}

pub fn frame_sig(
    hash: u64,
    w: u32,
    h: u32,
    cursor_canvas: Option<(u32, u32)>,
) -> (u64, u32, u32, Option<(u32, u32)>) {
    (hash, w, h, cursor_canvas)
}

pub struct Capturer {
    ring: ShmRing,
    thumb_ring: ShmRing,
    buffers: HashMap<String, ShmBuffer>,
    last_hashes: HashMap<String, (u64, u32, u32, Option<(u32, u32)>)>,
    last_tiles: HashMap<String, [u64; TILE_COUNT]>,
    last_grabs: HashMap<String, CachedGrab>,
    probe_roi_baselines: HashMap<String, ((i32, i32, u32), u64)>,
    cshm_scratch: Vec<u8>,
}

impl Capturer {
    pub fn new(ring: ShmRing, thumb_ring: ShmRing) -> Self {
        Self {
            ring,
            thumb_ring,
            buffers: HashMap::new(),
            last_hashes: HashMap::new(),
            last_tiles: HashMap::new(),
            last_grabs: HashMap::new(),
            probe_roi_baselines: HashMap::new(),
            cshm_scratch: Vec::new(),
        }
    }

    pub fn has_cached_grab(&self, monitor_name: &str) -> bool {
        self.buffers.contains_key(monitor_name) && self.last_grabs.contains_key(monitor_name)
    }

    #[allow(clippy::too_many_arguments)]
    fn write_thumb(
        thumb_ring: &mut ShmRing,
        bytes: &[u8],
        src: (u32, u32, u32),
        order: PixelOrder,
        y_invert: bool,
        box_cfg: LetterboxParams,
        cursor_canvas: Option<(u32, u32)>,
        thumb_dims: Option<(u32, u32)>,
    ) -> Result<Option<String>, String> {
        let Some((tw, th)) = thumb_dims.filter(|&(w, h)| w > 0 && h > 0) else {
            return Ok(None);
        };
        let thumb_cursor = scale_cursor_to_thumb(cursor_canvas, box_cfg, tw, th);
        let thumb_bmp =
            encode_thumb_bmp(bytes, src.0, src.1, src.2, order, y_invert, tw, th, thumb_cursor);
        let path = thumb_ring.write(&thumb_bmp)?;
        Ok(Some(path.to_string_lossy().into_owned()))
    }

    #[allow(clippy::too_many_arguments)]
    fn grab_frame<D>(
        &mut self,
        eq: &mut EventQueue<D>,
        state: &mut D,
        manager: &zwlr_screencopy_manager_v1::ZwlrScreencopyManagerV1,
        shm: &wl_shm::WlShm,
        output: &wl_output::WlOutput,
        monitor_name: &str,
        get_frame: fn(&mut D) -> &mut FrameState,
    ) -> Result<GrabMeta, String>
    where
        D: Dispatch<zwlr_screencopy_frame_v1::ZwlrScreencopyFrameV1, ()>
            + Dispatch<wl_shm_pool::WlShmPool, ()>
            + Dispatch<wl_buffer::WlBuffer, ()>
            + 'static,
    {
        let grab_start_ns = mono_ns();
        *get_frame(state) = FrameState::default();
        let qh = eq.handle();
        let frame = manager.capture_output(0, output, &qh, ());

        while !get_frame(state).buffer_done && !get_frame(state).failed {
            eq.blocking_dispatch(state)
                .map_err(|e| format!("wayland dispatch failed: {e}"))?;
        }
        let fs = get_frame(state);
        if fs.failed {
            frame.destroy();
            return Err("screencopy buffer negotiation failed".into());
        }
        let (w, h, stride) = (fs.width, fs.height, fs.stride);
        let fmt = fs.format.ok_or_else(|| "screencopy returned no shm format".to_string())?;
        let order = match fmt {
            wl_shm::Format::Xrgb8888 | wl_shm::Format::Argb8888 => PixelOrder::Bgrx,
            wl_shm::Format::Xbgr8888 | wl_shm::Format::Abgr8888 => PixelOrder::Rgbx,
            other => {
                frame.destroy();
                return Err(format!("unsupported shm pixel format: {other:?}"));
            }
        };

        let needs_alloc = self
            .buffers
            .get(monitor_name)
            .map(|b| !b.matches(w, h, stride, fmt))
            .unwrap_or(true);
        if needs_alloc {
            let buf = ShmBuffer::allocate(shm, &qh, w, h, stride, fmt)?;
            self.buffers.insert(monitor_name.to_string(), buf);
        }
        let shm_buf = self.buffers.get(monitor_name).unwrap();
        frame.copy(&shm_buf.buffer);

        while !get_frame(state).ready && !get_frame(state).failed {
            eq.blocking_dispatch(state)
                .map_err(|e| format!("wayland capture dispatch failed: {e}"))?;
        }
        let failed = get_frame(state).failed;
        let y_invert = (get_frame(state).flags & 1) != 0;
        frame.destroy();
        if failed {
            return Err("screencopy frame copy failed".into());
        }
        let grab_dur_ns = (mono_ns() - grab_start_ns).max(0);
        Ok(GrabMeta { w, h, stride, order, y_invert, grab_start_ns, grab_dur_ns })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn capture<D>(
        &mut self,
        eq: &mut EventQueue<D>,
        state: &mut D,
        manager: &zwlr_screencopy_manager_v1::ZwlrScreencopyManagerV1,
        shm: &wl_shm::WlShm,
        output: &wl_output::WlOutput,
        monitor_name: &str,
        canvas: (u32, u32, u32, u32),
        mode: CaptureMode,
        cursor_ctx: (Option<(i32, i32)>, Option<&HyprMonitor>),
        get_frame: fn(&mut D) -> &mut FrameState,
    ) -> Result<CaptureOutput, String>
    where
        D: Dispatch<zwlr_screencopy_frame_v1::ZwlrScreencopyFrameV1, ()>
            + Dispatch<wl_shm_pool::WlShmPool, ()>
            + Dispatch<wl_buffer::WlBuffer, ()>
            + 'static,
    {
        let (canvas_w, canvas_h, active_w, active_h) = canvas;
        let t0 = Instant::now();
        if mode.encode_cached {
            if let Some(&cached) = self.last_grabs.get(monitor_name) {
                if let Some(shm_buf) = self.buffers.get(monitor_name) {
                    let box_cfg = LetterboxParams::compute(
                        cached.w, cached.h, canvas_w, canvas_h, active_w, active_h,
                    );
                    let resize_mode = resize_mode_name(cached.w, cached.h, box_cfg);
                    let cursor_pair = cursor_ctx.0.zip(cursor_ctx.1);
                    let cursor_canvas =
                        cursor_pair.and_then(|(pos, mon)| cursor_to_canvas(pos, mon, box_cfg));
                    let cursor_phys = cursor_pair
                        .and_then(|(pos, mon)| focus_to_physical(pos, mon))
                        .map(|(x, y)| (x.max(0) as u32, y.max(0) as u32));
                    let encode_start_ns = mono_ns();
                    let use_cshm = mode.capture_format == CaptureFormat::Cshm
                        && box_cfg.pad_x == 0
                        && box_cfg.pad_y == 0
                        && box_cfg.canvas_w % 32 == 0
                        && box_cfg.canvas_h % 32 == 0;
                    let (path, bmp_bytes, actual_mode) = if use_cshm {
                        encode_cshm_v2_into(
                            &mut self.cshm_scratch,
                            shm_buf.bytes(),
                            cached.w,
                            cached.h,
                            cached.stride,
                            cached.order,
                            cached.y_invert,
                            (box_cfg.canvas_w, box_cfg.canvas_h),
                            0,
                            cursor_phys,
                        );
                        let len = self.cshm_scratch.len();
                        (self.ring.write_ext(&self.cshm_scratch, "cshm")?, len, "gpu_cshm")
                    } else {
                        let mut bmp = encode_letterbox_bmp(
                            shm_buf.bytes(),
                            cached.w,
                            cached.h,
                            cached.stride,
                            cached.order,
                            cached.y_invert,
                            box_cfg,
                        );
                        if let Some((cx, cy)) = cursor_canvas {
                            draw_cursor_hotspot(&mut bmp, box_cfg, cx, cy);
                        }
                        let len = bmp.len();
                        (self.ring.write(&bmp)?, len, resize_mode)
                    };
                    let resize_mode = actual_mode;
                    let thumb_path = Self::write_thumb(
                        &mut self.thumb_ring,
                        shm_buf.bytes(),
                        (cached.w, cached.h, cached.stride),
                        cached.order,
                        cached.y_invert,
                        box_cfg,
                        cursor_canvas,
                        mode.thumb_dims,
                    )?;
                    let encode_dur_ns = (mono_ns() - encode_start_ns).max(0);
                    let changed_pct = cached
                        .pending_tiles
                        .map(|t| {
                            self.last_tiles
                                .get(monitor_name)
                                .map_or(1.0, |prev| tile_diff_ratio(prev, &t))
                        })
                        .unwrap_or(1.0);
                    if let Some(sig) = cached.pending_sig {
                        self.last_hashes.insert(monitor_name.to_string(), sig);
                    }
                    if let Some(tiles) = cached.pending_tiles {
                        self.last_tiles.insert(monitor_name.to_string(), tiles);
                    }
                    self.probe_roi_baselines.remove(monitor_name);
                    return Ok(CaptureOutput {
                        path: Some(path.to_string_lossy().into_owned()),
                        thumb_path,
                        changed: true,
                        changed_pct,
                        roi_changed: cached.pending_roi_changed,
                        taken_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        content_w: box_cfg.content_w,
                        content_h: box_cfg.content_h,
                        pad_x: box_cfg.pad_x,
                        pad_y: box_cfg.pad_y,
                        grab_start_ns: 0,
                        grab_dur_ns: 0,
                        hash_start_ns: 0,
                        hash_dur_ns: 0,
                        encode_start_ns,
                        encode_dur_ns,
                        raw_bytes: cached.raw_bytes,
                        bmp_bytes,
                        src_w: cached.w,
                        src_h: cached.h,
                        resize_mode,
                    });
                }
            }
        }
        let focus_px = if mode.probe_only {
            mode.focus.and_then(|f| cursor_ctx.1.and_then(|mon| focus_to_physical(f, mon)))
        } else {
            None
        };
        let prev_roi_hash = focus_px.and_then(|(fx, fy)| {
            let key = (fx, fy, mode.focus_radius);
            if let Some(&(saved_key, saved_hash)) = self.probe_roi_baselines.get(monitor_name) {
                if saved_key == key {
                    return Some(saved_hash);
                }
            }
            let cached = self.last_grabs.get(monitor_name)?;
            let buf = self.buffers.get(monitor_name)?;
            let h = fast_roi_hash(
                buf.bytes(),
                cached.w,
                cached.h,
                cached.stride,
                cached.y_invert,
                fx,
                fy,
                mode.focus_radius,
            );
            self.probe_roi_baselines.insert(monitor_name.to_string(), (key, h));
            Some(h)
        });
        let meta = self.grab_frame(eq, state, manager, shm, output, monitor_name, get_frame)?;
        let (w, h, stride, order, y_invert) =
            (meta.w, meta.h, meta.stride, meta.order, meta.y_invert);
        let box_cfg = LetterboxParams::compute(w, h, canvas_w, canvas_h, active_w, active_h);
        let bytes = self.buffers.get(monitor_name).unwrap().bytes();
        let raw_bytes = bytes.len();
        let hash_start_ns = mono_ns();
        let cursor_pair = cursor_ctx.0.zip(cursor_ctx.1);
        let (skip_top, skip_bottom) = hash_insets(cursor_pair);
        let hash = fast_frame_hash_region(bytes, h, stride, y_invert, skip_top, skip_bottom);
        let curr_tiles = fast_tile_hashes(bytes, w, h, stride, y_invert, skip_top, skip_bottom);
        let hash_dur_ns = (mono_ns() - hash_start_ns).max(0);
        let resize_mode = resize_mode_name(w, h, box_cfg);
        let cursor_canvas = cursor_pair.and_then(|(pos, mon)| cursor_to_canvas(pos, mon, box_cfg));
        let sig = frame_sig(hash, w, h, cursor_canvas);
        let changed = mode.force || self.last_hashes.get(monitor_name) != Some(&sig);
        let changed_pct = if !changed {
            0.0
        } else {
            self.last_tiles
                .get(monitor_name)
                .map_or(1.0, |prev| tile_diff_ratio(prev, &curr_tiles))
        };
        let roi_changed = focus_px.map(|(fx, fy)| {
            let curr = fast_roi_hash(bytes, w, h, stride, y_invert, fx, fy, mode.focus_radius);
            prev_roi_hash.map(|prev| prev != curr).unwrap_or(changed)
        });
        self.last_grabs.insert(
            monitor_name.to_string(),
            CachedGrab {
                w,
                h,
                stride,
                order,
                y_invert,
                raw_bytes,
                pending_sig: Some(sig),
                pending_tiles: Some(curr_tiles),
                pending_roi_changed: roi_changed,
            },
        );
        if mode.probe_only || !changed {
            return Ok(CaptureOutput {
                path: None,
                thumb_path: None,
                changed,
                changed_pct,
                roi_changed,
                taken_ms: t0.elapsed().as_secs_f64() * 1000.0,
                content_w: box_cfg.content_w,
                content_h: box_cfg.content_h,
                pad_x: box_cfg.pad_x,
                pad_y: box_cfg.pad_y,
                grab_start_ns: meta.grab_start_ns,
                grab_dur_ns: meta.grab_dur_ns,
                hash_start_ns,
                hash_dur_ns,
                encode_start_ns: 0,
                encode_dur_ns: 0,
                raw_bytes,
                bmp_bytes: 0,
                src_w: w,
                src_h: h,
                resize_mode,
            });
        }
        self.last_hashes.insert(monitor_name.to_string(), sig);
        self.last_tiles.insert(monitor_name.to_string(), curr_tiles);
        self.probe_roi_baselines.remove(monitor_name);
        let encode_start_ns = mono_ns();
        let cursor_phys = cursor_pair
            .and_then(|(pos, mon)| focus_to_physical(pos, mon))
            .map(|(x, y)| (x.max(0) as u32, y.max(0) as u32));
        let use_cshm = mode.capture_format == CaptureFormat::Cshm
            && box_cfg.pad_x == 0
            && box_cfg.pad_y == 0
            && box_cfg.canvas_w % 32 == 0
            && box_cfg.canvas_h % 32 == 0;
        let (path, bmp_bytes, resize_mode) = if use_cshm {
            encode_cshm_v2_into(
                &mut self.cshm_scratch,
                bytes,
                w,
                h,
                stride,
                order,
                y_invert,
                (box_cfg.canvas_w, box_cfg.canvas_h),
                0,
                cursor_phys,
            );
            let len = self.cshm_scratch.len();
            (self.ring.write_ext(&self.cshm_scratch, "cshm")?, len, "gpu_cshm")
        } else {
            let mut bmp = encode_letterbox_bmp(bytes, w, h, stride, order, y_invert, box_cfg);
            if let Some((cx, cy)) = cursor_canvas {
                draw_cursor_hotspot(&mut bmp, box_cfg, cx, cy);
            }
            let len = bmp.len();
            (self.ring.write(&bmp)?, len, resize_mode)
        };
        let thumb_path = Self::write_thumb(
            &mut self.thumb_ring,
            bytes,
            (w, h, stride),
            order,
            y_invert,
            box_cfg,
            cursor_canvas,
            mode.thumb_dims,
        )?;
        let encode_dur_ns = (mono_ns() - encode_start_ns).max(0);
        Ok(CaptureOutput {
            path: Some(path.to_string_lossy().into_owned()),
            thumb_path,
            changed: true,
            changed_pct,
            roi_changed: None,
            taken_ms: t0.elapsed().as_secs_f64() * 1000.0,
            content_w: box_cfg.content_w,
            content_h: box_cfg.content_h,
            pad_x: box_cfg.pad_x,
            pad_y: box_cfg.pad_y,
            grab_start_ns: meta.grab_start_ns,
            grab_dur_ns: meta.grab_dur_ns,
            hash_start_ns,
            hash_dur_ns,
            encode_start_ns,
            encode_dur_ns,
            raw_bytes,
            bmp_bytes,
            src_w: w,
            src_h: h,
            resize_mode,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cursor_to_canvas_matches_coords_py() {
        let mon = HyprMonitor {
            name: "DP-1".into(),
            width: 2560,
            height: 1440,
            x: 1920,
            y: 0,
            scale: 1.0,
            focused: true,
            disabled: false,
            reserved: [0, 0, 0, 0],
        };
        let cfg = LetterboxParams::compute(2560, 1440, 1280, 720, 1280, 720);
        assert_eq!(cursor_to_canvas((3160, 1173), &mon, cfg), Some((620, 586)));
        assert_eq!(cursor_to_canvas((1920, 0), &mon, cfg), Some((0, 0)));
        assert_eq!(cursor_to_canvas((1919, 100), &mon, cfg), None);
        assert_eq!(cursor_to_canvas((4480, 100), &mon, cfg), None);
    }

    #[test]
    fn frame_dedup_sig_changes_when_cursor_moves_on_static_screen() {
        let s1 = frame_sig(42, 2560, 1440, Some((100, 200)));
        let s2 = frame_sig(42, 2560, 1440, Some((100, 200)));
        let s3 = frame_sig(42, 2560, 1440, Some((120, 200)));
        let s4 = frame_sig(42, 2560, 1440, None);
        assert_eq!(s1, s2);
        assert_ne!(s1, s3);
        assert_ne!(s1, s4);
    }

    #[test]
    fn hash_insets_skips_reserved_bands_unless_pointer_is_inside() {
        let mon = HyprMonitor {
            name: "DP-1".into(),
            width: 2560,
            height: 1440,
            x: 1920,
            y: 0,
            scale: 1.25,
            focused: true,
            disabled: false,
            reserved: [0, 32, 0, 16],
        };
        // Pointer in middle of screen -> skip top and bottom bands scaled by 1.25.
        assert_eq!(hash_insets(Some(((2500, 500), &mon))), (40, 20));
        // Pointer inside top bar (y < 32) -> hash full frame.
        assert_eq!(hash_insets(Some(((2500, 10), &mon))), (0, 0));
        // Pointer inside bottom bar (logical_h = 1152, y >= 1136) -> hash full frame.
        assert_eq!(hash_insets(Some(((2500, 1140), &mon))), (0, 0));
        assert_eq!(hash_insets(None), (0, 0));
    }

    #[test]
    fn focus_to_physical_scales_and_bounds_checks() {
        let mon = HyprMonitor {
            name: "DP-1".into(),
            width: 2560,
            height: 1440,
            x: 1920,
            y: 0,
            scale: 1.25,
            focused: true,
            disabled: false,
            reserved: [0, 0, 0, 0],
        };
        assert_eq!(focus_to_physical((1920, 0), &mon), Some((0, 0)));
        assert_eq!(focus_to_physical((2020, 80), &mon), Some((125, 100)));
        assert_eq!(focus_to_physical((1919, 10), &mon), None);
        assert_eq!(focus_to_physical((4000, 10), &mon), None);
    }

    #[test]
    fn cached_grab_preserves_pending_roi_changed_and_baseline_resets() {
        let dir = std::env::temp_dir().join(format!("comp-use-cap-test-{}", std::process::id()));
        let mut cap = Capturer::new(
            ShmRing::new(dir.join("main")).unwrap(),
            ShmRing::new(dir.join("thumb")).unwrap(),
        );
        cap.probe_roi_baselines
            .insert("DP-1".to_string(), ((10, 20, 32), 0xABCD));
        cap.last_grabs.insert(
            "DP-1".to_string(),
            CachedGrab {
                w: 16,
                h: 16,
                stride: 64,
                order: PixelOrder::Bgrx,
                y_invert: false,
                raw_bytes: 1024,
                pending_sig: Some((1, 16, 16, None)),
                pending_tiles: None,
                pending_roi_changed: Some(false),
            },
        );
        assert_eq!(
            cap.last_grabs.get("DP-1").unwrap().pending_roi_changed,
            Some(false)
        );
        assert_eq!(
            cap.probe_roi_baselines.get("DP-1").copied(),
            Some(((10, 20, 32), 0xABCD))
        );
        cap.probe_roi_baselines.remove("DP-1");
        assert!(!cap.probe_roi_baselines.contains_key("DP-1"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
