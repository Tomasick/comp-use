//! Win32 clipboard accelerator with `HWND_MESSAGE` owner and `Win+V` history exclusion.

pub use bridge_core::clipboard_logic::should_use_clipboard_paste;

#[cfg(target_os = "windows")]
mod imp {
    use crate::keyboard::KeyboardController;
    use bridge_core::failsafe_logic::ABORT_NONE;
    use std::ffi::OsStr;
    use std::iter::once;
    use std::os::windows::ffi::OsStrExt;
    use std::ptr;
    use std::sync::atomic::{AtomicU8, Ordering};
    use std::thread;
    use std::time::Duration;
    use windows::Win32::Foundation::{GlobalFree, HANDLE, HGLOBAL, HWND};
    use windows::Win32::System::DataExchange::{
        CloseClipboard, EmptyClipboard, GetClipboardData, OpenClipboard, RegisterClipboardFormatW,
        SetClipboardData,
    };
    use windows::Win32::System::Memory::{
        GMEM_MOVEABLE, GlobalAlloc, GlobalLock, GlobalUnlock,
    };
    use windows::Win32::UI::WindowsAndMessaging::{CreateWindowExW, DestroyWindow, HWND_MESSAGE};
    use windows::core::PCWSTR;

    const CF_UNICODETEXT: u32 = 13;

    fn wide_z(s: &str) -> Vec<u16> {
        OsStr::new(s).encode_wide().chain(once(0)).collect()
    }

    struct MsgWindow(HWND);
    impl MsgWindow {
        fn new() -> Result<Self, String> {
            let class = wide_z("STATIC");
            let hwnd = unsafe {
                CreateWindowExW(
                    Default::default(),
                    PCWSTR(class.as_ptr()),
                    PCWSTR::null(),
                    Default::default(),
                    0,
                    0,
                    0,
                    0,
                    HWND_MESSAGE,
                    None,
                    None,
                    None,
                )
            }
            .map_err(|e| format!("CreateWindowExW(HWND_MESSAGE) failed: {e}"))?;
            Ok(Self(hwnd))
        }
    }
    impl Drop for MsgWindow {
        fn drop(&mut self) {
            unsafe {
                let _ = DestroyWindow(self.0);
            }
        }
    }

    fn open_clipboard_retry(hwnd: HWND) -> Result<(), String> {
        for _ in 0..6 {
            if unsafe { OpenClipboard(hwnd) }.is_ok() {
                return Ok(());
            }
            thread::sleep(Duration::from_millis(5));
        }
        Err("OpenClipboard timed out".into())
    }

    fn read_unicode_text() -> Option<String> {
        let handle: HANDLE = unsafe { GetClipboardData(CF_UNICODETEXT) }.ok()?;
        let ptr = unsafe { GlobalLock(HGLOBAL(handle.0)) } as *const u16;
        if ptr.is_null() {
            return None;
        }
        let mut len = 0usize;
        unsafe {
            while *ptr.add(len) != 0 && len < 2 * 1024 * 1024 {
                len += 1;
            }
            let slice = std::slice::from_raw_parts(ptr, len);
            let out = String::from_utf16_lossy(slice);
            let _ = GlobalUnlock(HGLOBAL(handle.0));
            Some(out)
        }
    }

    fn set_global_bytes(format: u32, bytes: &[u8]) -> Result<(), String> {
        unsafe {
            let hmem = GlobalAlloc(GMEM_MOVEABLE, bytes.len())
                .map_err(|e| format!("GlobalAlloc failed: {e}"))?;
            let dst = GlobalLock(hmem) as *mut u8;
            if dst.is_null() {
                let _ = GlobalFree(hmem);
                return Err("GlobalLock failed".into());
            }
            ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
            let _ = GlobalUnlock(hmem);
            // After SetClipboardData succeeds, the OS owns `hmem` — do NOT call GlobalFree.
            if SetClipboardData(format, HANDLE(hmem.0)).is_err() {
                let _ = GlobalFree(hmem);
                return Err("SetClipboardData failed".into());
            }
        }
        Ok(())
    }

    fn mark_excluded_from_history() {
        let zero = 0u32.to_le_bytes();
        for name in [
            "ExcludeClipboardContentFromMonitorProcessing",
            "CanIncludeInClipboardHistory",
        ] {
            let w = wide_z(name);
            let fmt = unsafe { RegisterClipboardFormatW(PCWSTR(w.as_ptr())) };
            if fmt != 0 {
                let _ = set_global_bytes(fmt, &zero);
            }
        }
    }

    fn write_unicode_text(hwnd: HWND, text: &str, exclude_history: bool) -> Result<(), String> {
        open_clipboard_retry(hwnd)?;
        let res = (|| {
            unsafe {
                EmptyClipboard().map_err(|e| format!("EmptyClipboard failed: {e}"))?;
            }
            let units = wide_z(text);
            let bytes = unsafe {
                std::slice::from_raw_parts(units.as_ptr() as *const u8, units.len() * 2)
            };
            set_global_bytes(CF_UNICODETEXT, bytes)?;
            if exclude_history {
                mark_excluded_from_history();
            }
            Ok(())
        })();
        unsafe {
            let _ = CloseClipboard();
        }
        res
    }

    pub fn paste_via_clipboard(
        text: &str,
        is_terminal: bool,
        keyboard: &mut KeyboardController,
        abort: &AtomicU8,
    ) -> Result<(), String> {
        if abort.load(Ordering::SeqCst) != ABORT_NONE {
            return Ok(());
        }
        let win = MsgWindow::new()?;
        open_clipboard_retry(win.0)?;
        let prev = read_unicode_text();
        unsafe {
            let _ = CloseClipboard();
        }
        write_unicode_text(win.0, text, true)?;
        thread::sleep(Duration::from_millis(15));
        if abort.load(Ordering::SeqCst) == ABORT_NONE {
            let (keys, held) = if is_terminal {
                (vec!["insert".into()], vec!["shift".into()])
            } else {
                (vec!["v".into()], vec!["ctrl".into()])
            };
            keyboard.press(&keys, &held, abort);
            thread::sleep(Duration::from_millis(90));
        }
        if let Some(old) = prev {
            let _ = write_unicode_text(win.0, &old, false);
        } else if open_clipboard_retry(win.0).is_ok() {
            unsafe {
                let _ = EmptyClipboard();
                let _ = CloseClipboard();
            }
        }
        Ok(())
    }
}

#[cfg(target_os = "windows")]
pub use imp::paste_via_clipboard;
