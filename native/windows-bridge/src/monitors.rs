//! Win32 monitor enumeration, Per-Monitor DPI Awareness v2, cursor, and active process detection.

use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct WinMonitor {
    pub name: String,
    #[serde(skip_serializing)]
    pub device_name: String,
    pub width: i32,
    pub height: i32,
    pub x: i32,
    pub y: i32,
    /// Always `1.0` under `PER_MONITOR_AWARE_V2` because all Win32 coords are physical pixels.
    pub scale: f64,
    pub dpi_scale: f64,
    pub focused: bool,
    pub disabled: bool,
}

pub fn is_terminal_exe(exe: &str) -> bool {
    let lower = exe.trim().to_ascii_lowercase();
    let base = lower.rsplit(['\\', '/']).next().unwrap_or(&lower);
    matches!(
        base,
        "windowsterminal.exe"
            | "wt.exe"
            | "cmd.exe"
            | "powershell.exe"
            | "pwsh.exe"
            | "conhost.exe"
            | "wezterm-gui.exe"
            | "alacritty.exe"
            | "mintty.exe"
            | "kitty.exe"
            | "openconsole.exe"
    )
}

#[cfg(target_os = "windows")]
mod imp {
    use super::WinMonitor;
    use std::ffi::OsString;
    use std::mem;
    use std::os::windows::ffi::OsStringExt;
    use windows::Win32::Foundation::{BOOL, CloseHandle, HWND, LPARAM, POINT, RECT};
    use windows::Win32::Graphics::Gdi::{
        EnumDisplayMonitors, GetMonitorInfoW, HDC, HMONITOR, MONITOR_DEFAULTTOPRIMARY,
        MONITORINFOEXW, MonitorFromPoint, MonitorFromWindow,
    };
    use windows::Win32::System::Threading::{
        OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION, QueryFullProcessImageNameW,
        PROCESS_NAME_WIN32,
    };
    use windows::Win32::UI::HiDpi::{
        DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, GetDpiForMonitor, MDT_EFFECTIVE_DPI,
        SetProcessDpiAwarenessContext,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        GetCursorPos, GetForegroundWindow, GetSystemMetrics, GetWindowTextW,
        GetWindowThreadProcessId, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN,
        SM_YVIRTUALSCREEN,
    };

    pub fn enable_dpi_awareness() {
        unsafe {
            let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        }
    }

    pub fn cursor_pos() -> Option<(i32, i32)> {
        let mut pt = POINT::default();
        if unsafe { GetCursorPos(&mut pt) }.is_ok() {
            Some((pt.x, pt.y))
        } else {
            None
        }
    }

    pub fn virtual_desktop_rect() -> (i32, i32, i32, i32) {
        unsafe {
            let x = GetSystemMetrics(SM_XVIRTUALSCREEN);
            let y = GetSystemMetrics(SM_YVIRTUALSCREEN);
            let w = GetSystemMetrics(SM_CXVIRTUALSCREEN).max(1);
            let h = GetSystemMetrics(SM_CYVIRTUALSCREEN).max(1);
            (x, y, w, h)
        }
    }

    fn focused_hmonitor() -> HMONITOR {
        unsafe {
            let fg: HWND = GetForegroundWindow();
            if !fg.0.is_null() {
                return MonitorFromWindow(fg, MONITOR_DEFAULTTOPRIMARY);
            }
            let pt = cursor_pos().map(|(x, y)| POINT { x, y }).unwrap_or_default();
            MonitorFromPoint(pt, MONITOR_DEFAULTTOPRIMARY)
        }
    }

    struct EnumCtx {
        focused: HMONITOR,
        out: Vec<WinMonitor>,
    }

    unsafe extern "system" fn enum_cb(
        hmon: HMONITOR,
        _hdc: HDC,
        _rect: *mut RECT,
        data: LPARAM,
    ) -> BOOL {
        let ctx = &mut *(data.0 as *mut EnumCtx);
        let mut info = MONITORINFOEXW::default();
        info.monitorInfo.cbSize = mem::size_of::<MONITORINFOEXW>() as u32;
        if GetMonitorInfoW(hmon, &mut info.monitorInfo).as_bool() {
            let rc = info.monitorInfo.rcMonitor;
            let len = info.szDevice.iter().position(|&c| c == 0).unwrap_or(info.szDevice.len());
            let device_name = OsString::from_wide(&info.szDevice[..len]).to_string_lossy().into_owned();
            let short_name = device_name
                .trim_start_matches(r"\\.\")
                .to_string();
            let mut dpi_x = 96u32;
            let mut dpi_y = 96u32;
            let _ = GetDpiForMonitor(hmon, MDT_EFFECTIVE_DPI, &mut dpi_x, &mut dpi_y);
            let dpi_scale = (dpi_x.max(48) as f64) / 96.0;
            ctx.out.push(WinMonitor {
                name: short_name,
                device_name,
                width: (rc.right - rc.left).max(1),
                height: (rc.bottom - rc.top).max(1),
                x: rc.left,
                y: rc.top,
                scale: 1.0,
                dpi_scale,
                focused: hmon == ctx.focused,
                disabled: false,
            });
        }
        BOOL(1)
    }

    pub fn list_monitors() -> Result<Vec<WinMonitor>, String> {
        let mut ctx = EnumCtx { focused: focused_hmonitor(), out: Vec::new() };
        unsafe {
            let ok = EnumDisplayMonitors(
                HDC::default(),
                None,
                Some(enum_cb),
                LPARAM(&mut ctx as *mut EnumCtx as isize),
            );
            if !ok.as_bool() {
                return Err("EnumDisplayMonitors failed".into());
            }
        }
        if !ctx.out.iter().any(|m| m.focused) {
            if let Some(first) = ctx.out.first_mut() {
                first.focused = true;
            }
        }
        Ok(ctx.out)
    }

    pub fn active_window_exe() -> Option<String> {
        unsafe {
            let hwnd = GetForegroundWindow();
            if hwnd.0.is_null() {
                return None;
            }
            let mut pid = 0u32;
            GetWindowThreadProcessId(hwnd, Some(&mut pid));
            if pid == 0 {
                return None;
            }
            let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid).ok()?;
            let mut buf = vec![0u16; 1024];
            let mut size = buf.len() as u32;
            let ok = QueryFullProcessImageNameW(
                handle,
                PROCESS_NAME_WIN32,
                windows::core::PWSTR(buf.as_mut_ptr()),
                &mut size,
            );
            let _ = CloseHandle(handle);
            if ok.is_ok() && size > 0 {
                Some(OsString::from_wide(&buf[..size as usize]).to_string_lossy().into_owned())
            } else {
                None
            }
        }
    }

    pub fn active_window_sig() -> Option<String> {
        unsafe {
            let hwnd = GetForegroundWindow();
            if hwnd.0.is_null() {
                return None;
            }
            let mut buf = [0u16; 512];
            let len = GetWindowTextW(hwnd, &mut buf);
            let title = if len > 0 {
                OsString::from_wide(&buf[..len as usize]).to_string_lossy().into_owned()
            } else {
                String::new()
            };
            super::format_window_sig(hwnd.0 as usize, active_window_exe().as_deref(), &title)
        }
    }
}

pub fn format_window_sig(hwnd: usize, exe: Option<&str>, title: &str) -> Option<String> {
    let clean_title = title.trim();
    let clean_exe = exe.map(str::trim).filter(|s| !s.is_empty());
    if hwnd == 0 && clean_exe.is_none() && clean_title.is_empty() {
        return None;
    }
    let owner = clean_exe
        .and_then(|p| p.rsplit(['\\', '/']).next())
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
        .unwrap_or_else(|| format!("hwnd:{hwnd:x}"));
    Some(format!("{owner}|{clean_title}"))
}

#[cfg(target_os = "windows")]
pub use imp::{
    active_window_exe, active_window_sig, cursor_pos, enable_dpi_awareness, list_monitors,
    virtual_desktop_rect,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terminal_exe_detection_matches_common_windows_terminals() {
        assert!(is_terminal_exe(r"C:\Program Files\WindowsApps\wt\WindowsTerminal.exe"));
        assert!(is_terminal_exe(r"C:\Windows\System32\cmd.exe"));
        assert!(is_terminal_exe("pwsh.exe"));
        assert!(is_terminal_exe("wezterm-gui.exe"));
        assert!(!is_terminal_exe(r"C:\Program Files\Google\Chrome\Application\chrome.exe"));
        assert!(!is_terminal_exe("notepad.exe"));
    }

    #[test]
    fn format_window_sig_handles_exe_hwnd_fallback_and_empty() {
        assert_eq!(
            format_window_sig(
                0x1a,
                Some(r"C:\Program Files\Google\Chrome\chrome.exe"),
                "YouTube - Chrome"
            ),
            Some("chrome.exe|YouTube - Chrome".into())
        );
        assert_eq!(
            format_window_sig(0x2b, None, "Settings"),
            Some("hwnd:2b|Settings".into())
        );
        assert_eq!(format_window_sig(0, None, "  "), None);
    }
}
