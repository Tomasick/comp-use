//! Lock-free Win32 low-level keyboard/mouse hooks for Double-Esc and Mouse Override failsafe.

#[cfg(target_os = "windows")]
mod imp {
    use bridge_core::failsafe_logic::{
        ABORT_DOUBLE_ESC, ABORT_MOUSE_OVERRIDE, DoubleEscDetector, MOUSE_THRESHOLD,
        MOUSE_WINDOW_MS, MouseOverrideDetector, is_agent_active, unix_ms,
    };
    use crossbeam_channel::{Sender, bounded};
    use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
    use std::sync::{Arc, OnceLock};
    use std::thread::{self, JoinHandle};
    use windows::Win32::Foundation::{LPARAM, LRESULT, WPARAM};
    use windows::Win32::Security::{GetTokenInformation, TOKEN_ELEVATION, TOKEN_QUERY, TokenElevation};
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};
    use windows::Win32::UI::WindowsAndMessaging::{
        CallNextHookEx, DispatchMessageW, GetMessageW, HHOOK, KBDLLHOOKSTRUCT, LLKHF_INJECTED,
        LLMHF_INJECTED, MSG, MSLLHOOKSTRUCT, PostThreadMessageW, SetWindowsHookExW,
        TranslateMessage, UnhookWindowsHookEx, WH_KEYBOARD_LL, WH_MOUSE_LL, WM_KEYDOWN,
        WM_MOUSEMOVE, WM_QUIT, WM_SYSKEYDOWN,
    };

    const VK_ESCAPE: u32 = 0x1B;

    #[derive(Clone, Copy)]
    enum RawHookEvent {
        EscPress(u64),
        MouseMove(u64, i32, i32),
    }

    static HOOK_TX: OnceLock<Sender<RawHookEvent>> = OnceLock::new();
    static HOOK_THREAD_ID: AtomicU32 = AtomicU32::new(0);

    unsafe extern "system" fn kb_hook(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        if code >= 0 && (wparam.0 as u32 == WM_KEYDOWN || wparam.0 as u32 == WM_SYSKEYDOWN) {
            let kb = &*(lparam.0 as *const KBDLLHOOKSTRUCT);
            if (kb.flags.0 & LLKHF_INJECTED.0) == 0 && kb.vkCode == VK_ESCAPE {
                if let Some(tx) = HOOK_TX.get() {
                    let _ = tx.try_send(RawHookEvent::EscPress(unix_ms()));
                }
            }
        }
        CallNextHookEx(HHOOK::default(), code, wparam, lparam)
    }

    unsafe extern "system" fn mouse_hook(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        if code >= 0 && wparam.0 as u32 == WM_MOUSEMOVE {
            let ms = &*(lparam.0 as *const MSLLHOOKSTRUCT);
            if (ms.flags & LLMHF_INJECTED) == 0 {
                if let Some(tx) = HOOK_TX.get() {
                    let _ = tx.try_send(RawHookEvent::MouseMove(unix_ms(), ms.pt.x, ms.pt.y));
                }
            }
        }
        CallNextHookEx(HHOOK::default(), code, wparam, lparam)
    }

    pub fn is_elevated() -> bool {
        unsafe {
            let mut token = Default::default();
            if OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token).is_err() {
                return false;
            }
            let mut elev = TOKEN_ELEVATION::default();
            let mut ret_len = 0u32;
            let ok = GetTokenInformation(
                token,
                TokenElevation,
                Some(&mut elev as *mut _ as *mut _),
                std::mem::size_of::<TOKEN_ELEVATION>() as u32,
                &mut ret_len,
            );
            let _ = windows::Win32::Foundation::CloseHandle(token);
            ok.is_ok() && elev.TokenIsElevated != 0
        }
    }

    pub struct FailsafeGuard {
        hook_thread: Option<JoinHandle<()>>,
        consumer_thread: Option<JoinHandle<()>>,
    }

    impl FailsafeGuard {
        pub fn stop(mut self) {
            let tid = HOOK_THREAD_ID.load(Ordering::Acquire);
            if tid != 0 {
                unsafe {
                    let _ = PostThreadMessageW(tid, WM_QUIT, WPARAM(0), LPARAM(0));
                }
            }
            if let Some(h) = self.hook_thread.take() {
                let _ = h.join();
            }
            if let Some(c) = self.consumer_thread.take() {
                let _ = c.join();
            }
        }
    }

    pub fn spawn_listener(
        double_esc_ms: u64,
        mouse_override: bool,
        abort_reason: Arc<AtomicU8>,
        agent_active_until_ms: Arc<AtomicU64>,
        shutdown: Arc<AtomicBool>,
    ) -> FailsafeGuard {
        let (tx, rx) = bounded::<RawHookEvent>(512);
        let _ = HOOK_TX.set(tx);

        if !is_elevated() {
            eprintln!(
                "[windows-bridge] running non-elevated: UIPI blocks SendInput and LL hooks on elevated windows (Task Manager, Admin PowerShell, UAC)."
            );
        }

        let consumer = thread::spawn(move || {
            let mut esc_det = DoubleEscDetector::new(double_esc_ms);
            let mut mouse_det = MouseOverrideDetector::new(MOUSE_WINDOW_MS, MOUSE_THRESHOLD);
            let mut last_pt: Option<(i32, i32)> = None;
            while !shutdown.load(Ordering::Relaxed) {
                match rx.recv_timeout(std::time::Duration::from_millis(50)) {
                    Ok(RawHookEvent::EscPress(now)) => {
                        if esc_det.on_esc_press(now) {
                            abort_reason.store(ABORT_DOUBLE_ESC, Ordering::SeqCst);
                        }
                    }
                    Ok(RawHookEvent::MouseMove(now, x, y)) => {
                        if let Some((lx, ly)) = last_pt {
                            let delta = (x - lx).abs() as i64 + (y - ly).abs() as i64;
                            if mouse_override && is_agent_active(&agent_active_until_ms) && mouse_det.on_motion(now, delta) {
                                abort_reason.store(ABORT_MOUSE_OVERRIDE, Ordering::SeqCst);
                            }
                        }
                        last_pt = Some((x, y));
                    }
                    Err(crossbeam_channel::RecvTimeoutError::Timeout) => continue,
                    Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
                }
            }
        });

        let hook_thread = thread::spawn(move || unsafe {
            HOOK_THREAD_ID.store(windows::Win32::System::Threading::GetCurrentThreadId(), Ordering::Release);
            let hmod = GetModuleHandleW(None).unwrap_or_default();
            let hkb = SetWindowsHookExW(WH_KEYBOARD_LL, Some(kb_hook), hmod, 0).ok();
            let hms = SetWindowsHookExW(WH_MOUSE_LL, Some(mouse_hook), hmod, 0).ok();
            let mut msg = MSG::default();
            while GetMessageW(&mut msg, None, 0, 0).as_bool() {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            if let Some(h) = hkb {
                let _ = UnhookWindowsHookEx(h);
            }
            if let Some(h) = hms {
                let _ = UnhookWindowsHookEx(h);
            }
            HOOK_THREAD_ID.store(0, Ordering::Release);
        });

        FailsafeGuard { hook_thread: Some(hook_thread), consumer_thread: Some(consumer) }
    }
}

#[cfg(target_os = "windows")]
pub use imp::spawn_listener;
