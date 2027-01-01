//! DXGI Desktop Duplication capture with persistent static-frame cache and GDI `BitBlt` fallback.

#[cfg(target_os = "windows")]
mod imp {
    use crate::monitors::WinMonitor;
    use bridge_core::bmp::{
        FrameRing, LetterboxParams, PixelOrder, TILE_COUNT, draw_cursor_hotspot,
        encode_letterbox_bmp, encode_thumb_bmp, fast_frame_hash_region, fast_roi_hash,
        fast_tile_hashes, resize_mode_name, tile_diff_ratio,
    };
    use bridge_core::protocol::mono_ns;
    use std::collections::HashMap;
    use std::ffi::OsString;
    use std::mem;
    use std::os::windows::ffi::OsStringExt;
    use std::ptr;
    use std::time::Instant;
    use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE_HARDWARE, D3D_FEATURE_LEVEL_11_0};
    use windows::Win32::Graphics::Direct3D11::{
        D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_MAP_READ,
        D3D11_MAPPED_SUBRESOURCE, D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING,
        D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, ID3D11Texture2D,
    };
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_MODE_ROTATION, DXGI_MODE_ROTATION_ROTATE90,
        DXGI_MODE_ROTATION_ROTATE180, DXGI_MODE_ROTATION_ROTATE270, DXGI_SAMPLE_DESC,
    };
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, DXGI_ERROR_ACCESS_LOST, DXGI_ERROR_INVALID_CALL,
        DXGI_ERROR_WAIT_TIMEOUT, DXGI_OUTDUPL_FRAME_INFO, IDXGIFactory1, IDXGIOutput1,
        IDXGIOutputDuplication, IDXGIResource,
    };
    use windows::Win32::Graphics::Gdi::{
        BI_RGB, BITMAPINFO, BITMAPINFOHEADER, CreateCompatibleDC, CreateDIBSection,
        DIB_RGB_COLORS, DeleteDC, DeleteObject, GetDC, ReleaseDC, SRCCOPY, SelectObject, BitBlt,
    };
    use windows::core::Interface;

    #[derive(Debug, Clone, Copy)]
    pub struct CaptureMode {
        pub force: bool,
        pub probe_only: bool,
        pub encode_cached: bool,
        pub thumb_dims: Option<(u32, u32)>,
        pub focus: Option<(i32, i32)>,
        pub focus_radius: u32,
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

    fn capture_gdi_monitor(mon: &WinMonitor) -> Result<Vec<u8>, String> {
        let w = mon.width.max(1) as u32;
        let h = mon.height.max(1) as u32;
        let len = (w as usize) * (h as usize) * 4;
        let mut out = vec![0u8; len];
        unsafe {
            let screen_dc = GetDC(None);
            if screen_dc.0.is_null() {
                return Err("GetDC(NULL) failed".into());
            }
            let mem_dc = CreateCompatibleDC(screen_dc);
            let bmi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: mem::size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: w as i32,
                    biHeight: -(h as i32), // top-down
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB.0,
                    ..Default::default()
                },
                ..Default::default()
            };
            let mut bits: *mut std::ffi::c_void = ptr::null_mut();
            let hbm = CreateDIBSection(mem_dc, &bmi, DIB_RGB_COLORS, &mut bits, None, 0)
                .map_err(|e| format!("CreateDIBSection failed: {e}"))?;
            let old = SelectObject(mem_dc, hbm);
            let _ = BitBlt(mem_dc, 0, 0, w as i32, h as i32, screen_dc, mon.x, mon.y, SRCCOPY);
            if !bits.is_null() {
                ptr::copy_nonoverlapping(bits as *const u8, out.as_mut_ptr(), len);
            }
            SelectObject(mem_dc, old);
            let _ = DeleteObject(hbm);
            let _ = DeleteDC(mem_dc);
            ReleaseDC(None, screen_dc);
        }
        Ok(out)
    }

    fn unrotate_bgra(
        src: &[u8],
        src_w: usize,
        src_h: usize,
        src_pitch: usize,
        rotation: DXGI_MODE_ROTATION,
        dst: &mut Vec<u8>,
        out_w: usize,
        out_h: usize,
    ) {
        dst.resize(out_w * out_h * 4, 0);
        if rotation == DXGI_MODE_ROTATION_ROTATE90 {
            for sy in 0..src_h {
                for sx in 0..src_w {
                    let dx = (out_w - 1).saturating_sub(sy);
                    let dy = sx;
                    let si = sy * src_pitch + sx * 4;
                    let di = (dy * out_w + dx) * 4;
                    dst[di..di + 4].copy_from_slice(&src[si..si + 4]);
                }
            }
        } else if rotation == DXGI_MODE_ROTATION_ROTATE180 {
            for sy in 0..src_h {
                for sx in 0..src_w {
                    let dx = (out_w - 1).saturating_sub(sx);
                    let dy = (out_h - 1).saturating_sub(sy);
                    let si = sy * src_pitch + sx * 4;
                    let di = (dy * out_w + dx) * 4;
                    dst[di..di + 4].copy_from_slice(&src[si..si + 4]);
                }
            }
        } else if rotation == DXGI_MODE_ROTATION_ROTATE270 {
            for sy in 0..src_h {
                for sx in 0..src_w {
                    let dx = sy;
                    let dy = (out_h - 1).saturating_sub(sx);
                    let si = sy * src_pitch + sx * 4;
                    let di = (dy * out_w + dx) * 4;
                    dst[di..di + 4].copy_from_slice(&src[si..si + 4]);
                }
            }
        } else {
            let row_bytes = out_w * 4;
            for y in 0..out_h {
                let si = y * src_pitch;
                let di = y * row_bytes;
                dst[di..di + row_bytes].copy_from_slice(&src[si..si + row_bytes]);
            }
        }
    }

    struct OutputDuplicator {
        _device: ID3D11Device,
        ctx: ID3D11DeviceContext,
        dupl: IDXGIOutputDuplication,
        staging: ID3D11Texture2D,
        rotation: DXGI_MODE_ROTATION,
        width: u32,
        height: u32,
        last_frame: Vec<u8>,
    }

    impl OutputDuplicator {
        fn new(mon: &WinMonitor) -> Result<Self, String> {
            unsafe {
                let factory: IDXGIFactory1 = CreateDXGIFactory1()
                    .map_err(|e| format!("CreateDXGIFactory1: {e}"))?;
                let mut target_adapter = None;
                let mut target_output = None;
                let mut a_idx = 0u32;
                'outer: while let Ok(adapter) = factory.EnumAdapters1(a_idx) {
                    let mut o_idx = 0u32;
                    while let Ok(output) = adapter.EnumOutputs(o_idx) {
                        if let Ok(desc) = output.GetDesc() {
                            let len = desc
                                .DeviceName
                                .iter()
                                .position(|&c| c == 0)
                                .unwrap_or(desc.DeviceName.len());
                            let name = OsString::from_wide(&desc.DeviceName[..len])
                                .to_string_lossy()
                                .into_owned();
                            if name.eq_ignore_ascii_case(&mon.device_name) {
                                target_adapter = Some(adapter);
                                target_output = Some(output);
                                break 'outer;
                            }
                        }
                        o_idx += 1;
                    }
                    a_idx += 1;
                }
                let (Some(adapter), Some(output)) = (target_adapter, target_output) else {
                    return Err(format!("DXGI output {} not found", mon.device_name));
                };
                let mut device = None;
                let mut ctx = None;
                D3D11CreateDevice(
                    &adapter,
                    D3D_DRIVER_TYPE_HARDWARE,
                    None,
                    D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                    Some(&[D3D_FEATURE_LEVEL_11_0]),
                    D3D11_SDK_VERSION,
                    Some(&mut device),
                    None,
                    Some(&mut ctx),
                )
                .map_err(|e| format!("D3D11CreateDevice: {e}"))?;
                let device = device.ok_or("D3D11CreateDevice returned null device")?;
                let ctx = ctx.ok_or("D3D11CreateDevice returned null context")?;
                let output1: IDXGIOutput1 = output.cast().map_err(|e| format!("IDXGIOutput1: {e}"))?;
                let dupl = output1
                    .DuplicateOutput(&device)
                    .map_err(|e| format!("DuplicateOutput: {e}"))?;
                let ddesc = dupl.GetDesc();
                let tex_w = ddesc.ModeDesc.Width.max(1);
                let tex_h = ddesc.ModeDesc.Height.max(1);
                let staging_desc = D3D11_TEXTURE2D_DESC {
                    Width: tex_w,
                    Height: tex_h,
                    MipLevels: 1,
                    ArraySize: 1,
                    Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Usage: D3D11_USAGE_STAGING,
                    BindFlags: 0,
                    CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                    MiscFlags: 0,
                };
                let mut staging = None;
                device
                    .CreateTexture2D(&staging_desc, None, Some(&mut staging))
                    .map_err(|e| format!("CreateTexture2D staging: {e}"))?;
                let staging = staging.ok_or("CreateTexture2D returned null")?;
                let mut me = Self {
                    _device: device,
                    ctx,
                    dupl,
                    staging,
                    rotation: ddesc.Rotation,
                    width: mon.width.max(1) as u32,
                    height: mon.height.max(1) as u32,
                    last_frame: Vec::new(),
                };
                // Warm up to first real frame (LastPresentTime != 0) or seed via GDI BitBlt.
                let mut warmed = false;
                for _ in 0..3 {
                    if let Ok(true) = me.acquire(16) {
                        warmed = true;
                        break;
                    }
                }
                if !warmed {
                    me.last_frame = capture_gdi_monitor(mon)?;
                }
                Ok(me)
            }
        }

        /// Returns `Ok(true)` if `last_frame` was updated, `Ok(false)` on WAIT_TIMEOUT / empty frame.
        fn acquire(&mut self, timeout_ms: u32) -> Result<bool, windows::core::Error> {
            unsafe {
                let mut info = DXGI_OUTDUPL_FRAME_INFO::default();
                let mut res: Option<IDXGIResource> = None;
                match self.dupl.AcquireNextFrame(timeout_ms, &mut info, &mut res) {
                    Ok(()) => {}
                    Err(e) if e.code() == DXGI_ERROR_WAIT_TIMEOUT => return Ok(false),
                    Err(e) => return Err(e),
                }
                let updated = if info.LastPresentTime != 0 {
                    if let Some(r) = res {
                        let tex: ID3D11Texture2D = r.cast()?;
                        let mut src_desc = D3D11_TEXTURE2D_DESC::default();
                        tex.GetDesc(&mut src_desc);
                        self.ctx.CopyResource(&self.staging, &tex);
                        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
                        self.ctx.Map(&self.staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
                        let pitch = mapped.RowPitch as usize;
                        let total = pitch * src_desc.Height as usize;
                        let slice = std::slice::from_raw_parts(mapped.pData as *const u8, total);
                        unrotate_bgra(
                            slice,
                            src_desc.Width as usize,
                            src_desc.Height as usize,
                            pitch,
                            self.rotation,
                            &mut self.last_frame,
                            self.width as usize,
                            self.height as usize,
                        );
                        self.ctx.Unmap(&self.staging, 0);
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                let _ = self.dupl.ReleaseFrame();
                Ok(updated)
            }
        }
    }

    pub struct Capturer {
        ring: FrameRing,
        thumb_ring: FrameRing,
        duplicators: HashMap<String, OutputDuplicator>,
        last_sig: HashMap<String, (u64, u32, u32, Option<(u32, u32)>)>,
        last_tiles: HashMap<String, [u64; TILE_COUNT]>,
        cached_raw: HashMap<String, (Vec<u8>, u32, u32)>,
        probe_roi_baselines: HashMap<String, ((i32, i32, u32), u64)>,
        pending_roi_changed: HashMap<String, Option<bool>>,
        bmp_buf: Vec<u8>,
        thumb_buf: Vec<u8>,
    }

    impl Capturer {
        pub fn new(ring: FrameRing, thumb_ring: FrameRing) -> Self {
            Self {
                ring,
                thumb_ring,
                duplicators: HashMap::new(),
                last_sig: HashMap::new(),
                last_tiles: HashMap::new(),
                cached_raw: HashMap::new(),
                probe_roi_baselines: HashMap::new(),
                pending_roi_changed: HashMap::new(),
                bmp_buf: Vec::new(),
                thumb_buf: Vec::new(),
            }
        }

        fn grab_raw(&mut self, mon: &WinMonitor) -> Result<(Vec<u8>, u32, u32), String> {
            let key = mon.name.clone();
            if !self.duplicators.contains_key(&key) {
                if let Ok(dupl) = OutputDuplicator::new(mon) {
                    self.duplicators.insert(key.clone(), dupl);
                }
            }
            if let Some(dupl) = self.duplicators.get_mut(&key) {
                match dupl.acquire(0) {
                    Ok(_) => return Ok((dupl.last_frame.clone(), dupl.width, dupl.height)),
                    Err(e)
                        if e.code() == DXGI_ERROR_ACCESS_LOST
                            || e.code() == DXGI_ERROR_INVALID_CALL =>
                    {
                        self.duplicators.remove(&key);
                        if let Ok(new_dupl) = OutputDuplicator::new(mon) {
                            let snap = (new_dupl.last_frame.clone(), new_dupl.width, new_dupl.height);
                            self.duplicators.insert(key, new_dupl);
                            return Ok(snap);
                        }
                    }
                    Err(_) => {
                        self.duplicators.remove(&key);
                    }
                }
            }
            let raw = capture_gdi_monitor(mon)?;
            Ok((raw, mon.width.max(1) as u32, mon.height.max(1) as u32))
        }

        pub fn capture(
            &mut self,
            mon: &WinMonitor,
            dims: (u32, u32, u32, u32),
            mode: CaptureMode,
            cursor: Option<(i32, i32)>,
        ) -> Result<CaptureOutput, String> {
            let t0 = Instant::now();
            let (canvas_w, canvas_h, active_w, active_h) = dims;
            let focus_px = if mode.probe_only {
                mode.focus.and_then(|(fx, fy)| {
                    let lx = fx - mon.x;
                    let ly = fy - mon.y;
                    if lx < 0 || ly < 0 || lx >= mon.width || ly >= mon.height {
                        return None;
                    }
                    Some((lx, ly))
                })
            } else {
                None
            };
            let prev_roi_hash = focus_px.and_then(|(fx, fy)| {
                let key = (fx, fy, mode.focus_radius);
                if let Some(&(saved_key, saved_hash)) = self.probe_roi_baselines.get(&mon.name) {
                    if saved_key == key {
                        return Some(saved_hash);
                    }
                }
                let (prev_raw, pw, ph) = self.cached_raw.get(&mon.name)?;
                let h = fast_roi_hash(prev_raw, *pw, *ph, pw * 4, false, fx, fy, mode.focus_radius);
                self.probe_roi_baselines.insert(mon.name.clone(), (key, h));
                Some(h)
            });
            let grab_start_ns = mono_ns();
            let (raw, src_w, src_h) = if mode.encode_cached {
                if let Some(c) = self.cached_raw.get(&mon.name) {
                    c.clone()
                } else {
                    self.grab_raw(mon)?
                }
            } else {
                let g = self.grab_raw(mon)?;
                self.cached_raw.insert(mon.name.clone(), g.clone());
                g
            };
            let grab_dur_ns = (mono_ns() - grab_start_ns).max(0);
            let box_cfg = LetterboxParams::compute(src_w, src_h, canvas_w, canvas_h, active_w, active_h);
            let cursor_canvas = cursor.and_then(|(cx, cy)| {
                let lx = cx - mon.x;
                let ly = cy - mon.y;
                if lx < 0 || ly < 0 || lx >= mon.width || ly >= mon.height {
                    return None;
                }
                let mx = box_cfg.pad_x
                    + ((lx as f64 / (mon.width.max(2) - 1) as f64)
                        * box_cfg.content_w.saturating_sub(1) as f64)
                        .round() as u32;
                let my = box_cfg.pad_y
                    + ((ly as f64 / (mon.height.max(2) - 1) as f64)
                        * box_cfg.content_h.saturating_sub(1) as f64)
                        .round() as u32;
                Some((mx, my))
            });
            let hash_start_ns = mono_ns();
            let hash = fast_frame_hash_region(&raw, src_w, src_h, src_w * 4, 0, 0);
            let curr_tiles = fast_tile_hashes(&raw, src_w, src_h, src_w * 4, false, 0, 0);
            let hash_dur_ns = (mono_ns() - hash_start_ns).max(0);
            let sig = (hash, src_w, src_h, cursor_canvas);
            let changed = mode.force || self.last_sig.get(&mon.name) != Some(&sig);
            let changed_pct = if !changed {
                0.0
            } else {
                self.last_tiles
                    .get(&mon.name)
                    .map_or(1.0, |prev| tile_diff_ratio(prev, &curr_tiles))
            };
            let roi_changed = if mode.encode_cached {
                self.pending_roi_changed.remove(&mon.name).flatten()
            } else {
                let rc = focus_px.map(|(fx, fy)| {
                    let curr = fast_roi_hash(&raw, src_w, src_h, src_w * 4, false, fx, fy, mode.focus_radius);
                    prev_roi_hash.map(|p| p != curr).unwrap_or(changed)
                });
                if mode.probe_only {
                    self.pending_roi_changed.insert(mon.name.clone(), rc);
                }
                rc
            };
            let mut encode_start_ns = 0i64;
            let mut encode_dur_ns = 0i64;
            let mut path = None;
            let mut thumb_path = None;
            let mut bmp_bytes = 0usize;
            if changed && !mode.probe_only {
                encode_start_ns = mono_ns();
                encode_letterbox_bmp(&raw, src_w, src_h, src_w * 4, PixelOrder::Bgrx, box_cfg, &mut self.bmp_buf);
                if let Some((cx, cy)) = cursor_canvas {
                    draw_cursor_hotspot(&mut self.bmp_buf, canvas_w, canvas_h, cx, cy);
                }
                bmp_bytes = self.bmp_buf.len();
                path = Some(self.ring.write(&self.bmp_buf)?);
                if let Some((tw, th)) = mode.thumb_dims.filter(|&(w, h)| w > 0 && h > 0) {
                    let thumb_cursor = cursor_canvas.map(|(cx, cy)| {
                        let tx = ((cx as f64 / canvas_w.max(1) as f64) * tw.saturating_sub(1) as f64)
                            .round()
                            .clamp(0.0, tw.saturating_sub(1) as f64) as u32;
                        let ty = ((cy as f64 / canvas_h.max(1) as f64) * th.saturating_sub(1) as f64)
                            .round()
                            .clamp(0.0, th.saturating_sub(1) as f64) as u32;
                        (tx, ty)
                    });
                    encode_thumb_bmp(
                        &raw,
                        src_w,
                        src_h,
                        src_w * 4,
                        PixelOrder::Bgrx,
                        tw,
                        th,
                        thumb_cursor,
                        &mut self.thumb_buf,
                    );
                    thumb_path = Some(self.thumb_ring.write(&self.thumb_buf)?);
                }
                encode_dur_ns = (mono_ns() - encode_start_ns).max(0);
                self.last_sig.insert(mon.name.clone(), sig);
                self.last_tiles.insert(mon.name.clone(), curr_tiles);
                self.probe_roi_baselines.remove(&mon.name);
                self.pending_roi_changed.remove(&mon.name);
            }
            Ok(CaptureOutput {
                path,
                thumb_path,
                changed,
                changed_pct,
                roi_changed,
                taken_ms: t0.elapsed().as_secs_f64() * 1000.0,
                content_w: box_cfg.content_w,
                content_h: box_cfg.content_h,
                pad_x: box_cfg.pad_x,
                pad_y: box_cfg.pad_y,
                grab_start_ns,
                grab_dur_ns,
                hash_start_ns,
                hash_dur_ns,
                encode_start_ns,
                encode_dur_ns,
                raw_bytes: raw.len(),
                bmp_bytes,
                src_w,
                src_h,
                resize_mode: resize_mode_name(src_w, src_h, box_cfg),
            })
        }
    }
}

#[cfg(target_os = "windows")]
pub use imp::{CaptureMode, Capturer};
