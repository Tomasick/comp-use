//! Windows 10/11 layered topmost click-through overlay surface (`UpdateLayeredWindow`).
//!
//! Uses a top-down 32-bit DIB section (`biHeight = -(h as i32)`) directly matching the
//! premultiplied BGRA output of `HudRenderer::render_frame()`, `WM_MOUSEACTIVATE -> MA_NOACTIVATE`
//! so dragging the mascot never steals focus, and `WDA_EXCLUDEFROMCAPTURE` so Qwen4 never sees it.

use std::ffi::OsString;
use std::mem;
use std::os::windows::ffi::OsStringExt;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::{BOOL, COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, POINT, RECT, SIZE, WPARAM};
use windows::Win32::Graphics::Gdi::{
    AC_SRC_ALPHA, AC_SRC_OVER, BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BLENDFUNCTION,
    CreateCompatibleDC, CreateDIBSection, DIB_RGB_COLORS, DeleteDC, DeleteObject,
    EnumDisplayMonitors, GetDC, GetMonitorInfoW, HBITMAP, HDC, HGDIOBJ, HMONITOR,
    MONITORINFOEXW, ReleaseDC, SelectObject,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, GetDpiForMonitor, MDT_EFFECTIVE_DPI,
    SetProcessDpiAwarenessContext,
};
use windows::Win32::UI::Input::KeyboardAndMouse::{ReleaseCapture, SetCapture};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GWL_EXSTYLE, GetCursorPos,
    GetWindowLongW, HTCLIENT, HTTRANSPARENT, HWND_TOPMOST, MA_NOACTIVATE, MSG, PM_REMOVE,
    PeekMessageW, RegisterClassW, SW_HIDE, SW_SHOWNA, SWP_NOACTIVATE, SWP_NOZORDER,
    SetWindowDisplayAffinity, SetWindowLongW, SetWindowPos, ShowWindow, TranslateMessage,
    ULW_ALPHA, UpdateLayeredWindow, WDA_EXCLUDEFROMCAPTURE, WM_LBUTTONDOWN, WM_LBUTTONUP,
    WM_MOUSEACTIVATE, WM_MOUSEMOVE, WM_MOUSEWHEEL, WM_NCHITTEST, WNDCLASSW, WS_EX_LAYERED,
    WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP,
};
use windows::core::PCWSTR;

use crate::platform::{OverlaySurface, compute_interactive_region};
use crate::render::DamageRect;
use crate::state::{PointerInputEvent, Rect};

static INTERACTIVE_X: AtomicI32 = AtomicI32::new(0);
static INTERACTIVE_Y: AtomicI32 = AtomicI32::new(0);
static INTERACTIVE_W: AtomicI32 = AtomicI32::new(0);
static INTERACTIVE_H: AtomicI32 = AtomicI32::new(0);
static DRAGGING: AtomicBool = AtomicBool::new(false);
static MON_ORIGIN_X: AtomicI32 = AtomicI32::new(0);
static MON_ORIGIN_Y: AtomicI32 = AtomicI32::new(0);
static SCALE_MILLI: AtomicI32 = AtomicI32::new(1000);
static EVENT_QUEUE: OnceLock<Mutex<Vec<PointerInputEvent>>> = OnceLock::new();

fn queue() -> &'static Mutex<Vec<PointerInputEvent>> {
    EVENT_QUEUE.get_or_init(|| Mutex::new(Vec::new()))
}

fn push_event(ev: PointerInputEvent) {
    if let Ok(mut q) = queue().lock() {
        q.push(ev);
    }
}

fn lparam_xy(lp: LPARAM) -> (f32, f32) {
    let px = (lp.0 & 0xFFFF) as i16 as f32;
    let py = ((lp.0 >> 16) & 0xFFFF) as i16 as f32;
    let scale = (SCALE_MILLI.load(Ordering::Relaxed).max(500) as f32) / 1000.0;
    (px / scale, py / scale)
}

unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    match msg {
        WM_MOUSEACTIVATE => LRESULT(MA_NOACTIVATE as isize),
        WM_NCHITTEST => {
            if DRAGGING.load(Ordering::Relaxed) {
                return LRESULT(HTCLIENT as isize);
            }
            let sx = (lp.0 & 0xFFFF) as i16 as i32;
            let sy = ((lp.0 >> 16) & 0xFFFF) as i16 as i32;
            let scale = (SCALE_MILLI.load(Ordering::Relaxed).max(500) as f32) / 1000.0;
            let lx = ((sx - MON_ORIGIN_X.load(Ordering::Relaxed)) as f32 / scale).round() as i32;
            let ly = ((sy - MON_ORIGIN_Y.load(Ordering::Relaxed)) as f32 / scale).round() as i32;
            let ix = INTERACTIVE_X.load(Ordering::Relaxed);
            let iy = INTERACTIVE_Y.load(Ordering::Relaxed);
            let iw = INTERACTIVE_W.load(Ordering::Relaxed);
            let ih = INTERACTIVE_H.load(Ordering::Relaxed);
            if lx >= ix && lx < ix + iw && ly >= iy && ly < iy + ih {
                LRESULT(HTCLIENT as isize)
            } else {
                LRESULT(HTTRANSPARENT as isize)
            }
        }
        WM_MOUSEMOVE => {
            let (x, y) = lparam_xy(lp);
            push_event(PointerInputEvent::Motion(x, y));
            LRESULT(0)
        }
        WM_LBUTTONDOWN => {
            let _ = SetCapture(hwnd);
            push_event(PointerInputEvent::ButtonLeftDown);
            LRESULT(0)
        }
        WM_LBUTTONUP => {
            let _ = ReleaseCapture();
            push_event(PointerInputEvent::ButtonLeftUp);
            LRESULT(0)
        }
        WM_MOUSEWHEEL => {
            let delta = ((wp.0 >> 16) & 0xFFFF) as i16 as f32;
            // Positive wheel delta = scroll up (matches Wayland convention in HudState).
            push_event(PointerInputEvent::WheelDelta(-delta / 120.0));
            LRESULT(0)
        }
        _ => DefWindowProcW(hwnd, msg, wp, lp),
    }
}

#[derive(Clone)]
struct MonDesc {
    name: String,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    scale: f32,
    primary: bool,
}

unsafe extern "system" fn enum_mon_cb(
    hmon: HMONITOR,
    _hdc: HDC,
    _rect: *mut RECT,
    data: LPARAM,
) -> BOOL {
    let list = &mut *(data.0 as *mut Vec<MonDesc>);
    let mut info = MONITORINFOEXW::default();
    info.monitorInfo.cbSize = mem::size_of::<MONITORINFOEXW>() as u32;
    if GetMonitorInfoW(hmon, &mut info.monitorInfo).as_bool() {
        let rc = info.monitorInfo.rcMonitor;
        let len = info.szDevice.iter().position(|&c| c == 0).unwrap_or(info.szDevice.len());
        let raw = OsString::from_wide(&info.szDevice[..len]).to_string_lossy().into_owned();
        let name = raw.trim_start_matches(r"\\.\").to_string();
        let mut dpi_x = 96u32;
        let mut dpi_y = 96u32;
        let _ = GetDpiForMonitor(hmon, MDT_EFFECTIVE_DPI, &mut dpi_x, &mut dpi_y);
        list.push(MonDesc {
            name,
            x: rc.left,
            y: rc.top,
            w: (rc.right - rc.left).max(1),
            h: (rc.bottom - rc.top).max(1),
            scale: (dpi_x.max(48) as f32) / 96.0,
            primary: (info.monitorInfo.dwFlags & 1) != 0,
        });
    }
    BOOL(1)
}

fn find_monitor(target: Option<&str>) -> Result<MonDesc, String> {
    let mut mons: Vec<MonDesc> = Vec::new();
    unsafe {
        let ok = EnumDisplayMonitors(
            HDC::default(),
            None,
            Some(enum_mon_cb),
            LPARAM(&mut mons as *mut Vec<MonDesc> as isize),
        );
        if !ok.as_bool() {
            return Err("EnumDisplayMonitors failed".into());
        }
    }
    if let Some(want) = target {
        if let Some(m) = mons.iter().find(|m| m.name.eq_ignore_ascii_case(want)) {
            return Ok(m.clone());
        }
    }
    mons.iter()
        .find(|m| m.primary)
        .or_else(|| mons.first())
        .cloned()
        .ok_or_else(|| "no Windows monitors found".into())
}

fn create_top_down_dib(w: u32, h: u32) -> Result<(HDC, HBITMAP, HGDIOBJ, *mut u8), String> {
    unsafe {
        let screen = GetDC(None);
        let mem_dc = CreateCompatibleDC(screen);
        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: w as i32,
                biHeight: -(h as i32), // top-down premultiplied BGRA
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
        ReleaseDC(None, screen);
        if bits.is_null() {
            let _ = DeleteObject(hbm);
            let _ = DeleteDC(mem_dc);
            return Err("CreateDIBSection returned null buffer".into());
        }
        let old = SelectObject(mem_dc, hbm);
        Ok((mem_dc, hbm, old, bits as *mut u8))
    }
}

fn wide_z(s: &str) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    std::ffi::OsStr::new(s).encode_wide().chain(std::iter::once(0)).collect()
}

pub struct WindowsSurface {
    hwnd: HWND,
    mem_dc: HDC,
    dib: HBITMAP,
    old_obj: HGDIOBJ,
    bits: *mut u8,
    mon: MonDesc,
    hidden: bool,
    click_through: bool,
    interactive: (i32, i32, i32, i32),
    dragging: bool,
    was_hovering: bool,
}

impl WindowsSurface {
    pub fn new(target_monitor: Option<String>) -> Result<Self, String> {
        unsafe {
            let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        }
        let mon = find_monitor(target_monitor.as_deref())?;
        let class_name = wide_z("CompUseHudOverlayWindow");
        let title = wide_z("comp-use-hud");
        let hinst: HINSTANCE = unsafe { GetModuleHandleW(None).unwrap_or_default().into() };
        let wc = WNDCLASSW {
            lpfnWndProc: Some(wnd_proc),
            hInstance: hinst,
            lpszClassName: PCWSTR(class_name.as_ptr()),
            ..Default::default()
        };
        unsafe {
            let _ = RegisterClassW(&wc);
        }
        // Start with WS_EX_TRANSPARENT so clicks ALWAYS pass through to other processes
        // (HTTRANSPARENT in WM_NCHITTEST only forwards to same-thread siblings on Windows).
        let ex_style =
            WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_TRANSPARENT;
        let hwnd = unsafe {
            CreateWindowExW(
                ex_style,
                PCWSTR(class_name.as_ptr()),
                PCWSTR(title.as_ptr()),
                WS_POPUP,
                mon.x,
                mon.y,
                mon.w,
                mon.h,
                None,
                None,
                hinst,
                None,
            )
        }
        .map_err(|e| format!("CreateWindowExW failed: {e}"))?;

        unsafe {
            let _ = SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE);
            let _ = ShowWindow(hwnd, SW_SHOWNA);
        }

        let (mem_dc, dib, old_obj, bits) = create_top_down_dib(mon.w as u32, mon.h as u32)?;
        MON_ORIGIN_X.store(mon.x, Ordering::Relaxed);
        MON_ORIGIN_Y.store(mon.y, Ordering::Relaxed);
        SCALE_MILLI.store((mon.scale * 1000.0).round() as i32, Ordering::Relaxed);

        Ok(Self {
            hwnd,
            mem_dc,
            dib,
            old_obj,
            bits,
            mon,
            hidden: false,
            click_through: true,
            interactive: (0, 0, 0, 0),
            dragging: false,
            was_hovering: false,
        })
    }

    fn sync_click_through(&mut self) {
        let (ix, iy, iw, ih) = self.interactive;
        let hit = if self.dragging {
            true
        } else if iw <= 0 || ih <= 0 {
            false
        } else {
            let mut pt = POINT::default();
            if unsafe { GetCursorPos(&mut pt) }.is_ok() {
                let scale = self.mon.scale.max(0.5);
                let lx = ((pt.x - self.mon.x) as f32 / scale).round() as i32;
                let ly = ((pt.y - self.mon.y) as f32 / scale).round() as i32;
                lx >= ix && lx < ix + iw && ly >= iy && ly < iy + ih
            } else {
                false
            }
        };
        let want_passthrough = !hit;
        if want_passthrough != self.click_through {
            unsafe {
                let cur = GetWindowLongW(self.hwnd, GWL_EXSTYLE);
                let next = if want_passthrough {
                    cur | (WS_EX_TRANSPARENT.0 as i32)
                } else {
                    cur & !(WS_EX_TRANSPARENT.0 as i32)
                };
                let _ = SetWindowLongW(self.hwnd, GWL_EXSTYLE, next);
            }
            self.click_through = want_passthrough;
        }
        if !hit && self.was_hovering && !self.dragging {
            push_event(PointerInputEvent::Leave);
        }
        self.was_hovering = hit;
    }
}

impl Drop for WindowsSurface {
    fn drop(&mut self) {
        unsafe {
            SelectObject(self.mem_dc, self.old_obj);
            let _ = DeleteObject(self.dib);
            let _ = DeleteDC(self.mem_dc);
            let _ = DestroyWindow(self.hwnd);
        }
    }
}

impl OverlaySurface for WindowsSurface {
    fn logical_size(&self) -> (f32, f32) {
        (self.mon.w as f32 / self.mon.scale.max(0.5), self.mon.h as f32 / self.mon.scale.max(0.5))
    }

    fn physical_size(&self) -> (u32, u32) {
        (self.mon.w as u32, self.mon.h as u32)
    }

    fn scale_factor(&self) -> f32 {
        self.mon.scale.max(0.5)
    }

    fn set_interactive_rect(&mut self, rect: Rect, dragging: bool) {
        let (lw, lh) = self.logical_size();
        let (x, y, w, h) = compute_interactive_region(rect, dragging, lw, lh);
        INTERACTIVE_X.store(x, Ordering::Relaxed);
        INTERACTIVE_Y.store(y, Ordering::Relaxed);
        INTERACTIVE_W.store(w, Ordering::Relaxed);
        INTERACTIVE_H.store(h, Ordering::Relaxed);
        DRAGGING.store(dragging, Ordering::Relaxed);
        self.interactive = (x, y, w, h);
        self.dragging = dragging;
        self.sync_click_through();
    }

    fn set_hidden(&mut self, hidden: bool) {
        if self.hidden == hidden {
            return;
        }
        self.hidden = hidden;
        unsafe {
            let _ = ShowWindow(self.hwnd, if hidden { SW_HIDE } else { SW_SHOWNA });
        }
    }

    fn poll_pointer_events(&mut self) -> Vec<PointerInputEvent> {
        self.sync_click_through();
        unsafe {
            let mut msg = MSG::default();
            while PeekMessageW(&mut msg, self.hwnd, 0, 0, PM_REMOVE).as_bool() {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
        queue().lock().map(|mut q| std::mem::take(&mut *q)).unwrap_or_default()
    }

    fn present(
        &mut self,
        draw: &mut dyn FnMut(&mut [u8], u32, u32) -> Option<DamageRect>,
    ) -> Result<(), String> {
        let (w, h) = self.physical_size();
        let len = (w as usize) * (h as usize) * 4;
        let buf = unsafe { std::slice::from_raw_parts_mut(self.bits, len) };
        let damage = draw(buf, w, h);
        if damage.is_none() {
            return Ok(());
        }
        let dst_pt = POINT { x: self.mon.x, y: self.mon.y };
        let size = SIZE { cx: self.mon.w, cy: self.mon.h };
        let src_pt = POINT { x: 0, y: 0 };
        let blend = BLENDFUNCTION {
            BlendOp: AC_SRC_OVER as u8,
            BlendFlags: 0,
            SourceConstantAlpha: 255,
            AlphaFormat: AC_SRC_ALPHA as u8,
        };
        unsafe {
            let screen = GetDC(None);
            let _ = UpdateLayeredWindow(
                self.hwnd,
                screen,
                Some(&dst_pt),
                Some(&size),
                self.mem_dc,
                Some(&src_pt),
                COLORREF(0),
                Some(&blend),
                ULW_ALPHA,
            );
            ReleaseDC(None, screen);
        }
        Ok(())
    }

    fn rebind_monitor(&mut self, monitor_name: &str) -> Result<bool, String> {
        if self.mon.name.eq_ignore_ascii_case(monitor_name) {
            return Ok(false);
        }
        let next = find_monitor(Some(monitor_name))?;
        if next.name == self.mon.name {
            return Ok(false);
        }
        let (mem_dc, dib, old_obj, bits) = create_top_down_dib(next.w as u32, next.h as u32)?;
        unsafe {
            SelectObject(self.mem_dc, self.old_obj);
            let _ = DeleteObject(self.dib);
            let _ = DeleteDC(self.mem_dc);
            let _ = SetWindowPos(self.hwnd, HWND_TOPMOST, next.x, next.y, next.w, next.h, SWP_NOACTIVATE | SWP_NOZORDER);
        }
        self.mem_dc = mem_dc;
        self.dib = dib;
        self.old_obj = old_obj;
        self.bits = bits;
        self.mon = next;
        MON_ORIGIN_X.store(self.mon.x, Ordering::Relaxed);
        MON_ORIGIN_Y.store(self.mon.y, Ordering::Relaxed);
        SCALE_MILLI.store((self.mon.scale * 1000.0).round() as i32, Ordering::Relaxed);
        Ok(true)
    }
}
