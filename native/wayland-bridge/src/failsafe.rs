//! Global evdev Double-Esc failsafe + Skydive-style physical mouse override ("Your Mouse Wins").

use std::collections::VecDeque;
use std::ffi::CStr;
use std::fs;
use std::mem;
use std::os::raw::{c_char, c_int, c_ulong};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const EV_KEY: u16 = 1;
const EV_REL: u16 = 2;
const KEY_ESC: u16 = 1;
const REL_X: u16 = 0;
const REL_Y: u16 = 1;
const BUS_VIRTUAL: u16 = 0x06;
const EVIOCGNAME_256: c_ulong = 0x8100_4506;
const EVIOCGID: c_ulong = 0x8008_4502;
const EVIOCGBIT_EV_KEY_256: c_ulong = 0x8100_4521;
const EVIOCGBIT_EV_REL_256: c_ulong = 0x8100_4522;

pub const ABORT_NONE: u8 = 0;
pub const ABORT_DOUBLE_ESC: u8 = 1;
pub const ABORT_MOUSE_OVERRIDE: u8 = 2;
const MOUSE_WINDOW_MS: u64 = 180;
const MOUSE_THRESHOLD: i64 = 180;
const AGENT_ACTIVE_TTL_MS: u64 = 6_000;

#[repr(C)]
struct InputId {
    bustype: u16,
    vendor: u16,
    product: u16,
    version: u16,
}

#[repr(C)]
struct InputEvent {
    tv_sec: libc::time_t,
    tv_usec: libc::suseconds_t,
    kind: u16,
    code: u16,
    value: i32,
}

#[derive(Debug)]
pub struct DoubleEscDetector {
    window_ms: u64,
    last_press_ms: Option<u64>,
}

impl DoubleEscDetector {
    pub fn new(window_ms: u64) -> Self {
        Self {
            window_ms,
            last_press_ms: None,
        }
    }

    pub fn on_esc_press(&mut self, now_ms: u64) -> bool {
        if let Some(prev) = self.last_press_ms {
            if now_ms.saturating_sub(prev) <= self.window_ms {
                self.last_press_ms = None;
                return true;
            }
        }
        self.last_press_ms = Some(now_ms);
        false
    }
}

/// Detects deliberate physical mouse movement inside a sliding time window.
#[derive(Debug)]
pub struct MouseOverrideDetector {
    window_ms: u64,
    threshold: i64,
    samples: VecDeque<(u64, i64)>,
    total: i64,
}

impl MouseOverrideDetector {
    pub fn new(window_ms: u64, threshold: i64) -> Self {
        Self {
            window_ms,
            threshold,
            samples: VecDeque::new(),
            total: 0,
        }
    }

    pub fn on_motion(&mut self, now_ms: u64, abs_delta: i64) -> bool {
        if abs_delta <= 0 {
            return false;
        }
        while let Some(&(ts, val)) = self.samples.front() {
            if now_ms.saturating_sub(ts) > self.window_ms {
                self.samples.pop_front();
                self.total -= val;
            } else {
                break;
            }
        }
        self.samples.push_back((now_ms, abs_delta));
        self.total += abs_delta;
        if self.total >= self.threshold {
            self.samples.clear();
            self.total = 0;
            return true;
        }
        false
    }

    pub fn reset(&mut self) {
        self.samples.clear();
        self.total = 0;
    }
}

pub fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn is_physical_device(fd: c_int) -> bool {
    let mut id = InputId {
        bustype: 0,
        vendor: 0,
        product: 0,
        version: 0,
    };
    let rc_id = unsafe { libc::ioctl(fd, EVIOCGID as _, &mut id) };
    if rc_id < 0 || id.bustype == BUS_VIRTUAL {
        return false;
    }
    let mut name_buf = [0 as c_char; 256];
    let rc_name = unsafe { libc::ioctl(fd, EVIOCGNAME_256 as _, name_buf.as_mut_ptr()) };
    if rc_name >= 0 {
        let name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
            .to_string_lossy()
            .to_lowercase();
        if name.contains("virtual") || name.contains("ydotool") || name.contains("comp-use") {
            return false;
        }
    }
    true
}

fn is_useful_input_fd(fd: c_int, mouse_override: bool) -> bool {
    if !is_physical_device(fd) {
        return false;
    }
    let mut key_bits = [0u8; 256];
    let rc_bits = unsafe { libc::ioctl(fd, EVIOCGBIT_EV_KEY_256 as _, key_bits.as_mut_ptr()) };
    if rc_bits >= 0 && (key_bits[0] & (1 << KEY_ESC)) != 0 {
        return true;
    }
    if mouse_override {
        let mut rel_bits = [0u8; 256];
        let rc_rel = unsafe { libc::ioctl(fd, EVIOCGBIT_EV_REL_256 as _, rel_bits.as_mut_ptr()) };
        if rc_rel >= 0 && (rel_bits[0] & ((1 << REL_X) | (1 << REL_Y))) != 0 {
            return true;
        }
    }
    false
}

fn open_input_devices(mouse_override: bool) -> Vec<c_int> {
    let mut fds = Vec::new();
    let Ok(entries) = fs::read_dir("/dev/input") else {
        return fds;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if !fname.starts_with("event") {
            continue;
        }
        let Ok(cpath) = std::ffi::CString::new(path.to_string_lossy().as_bytes()) else {
            continue;
        };
        let fd = unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY | libc::O_NONBLOCK) };
        if fd < 0 {
            continue;
        }
        if is_useful_input_fd(fd, mouse_override) {
            fds.push(fd);
        } else {
            unsafe { libc::close(fd) };
        }
    }
    fds
}

pub fn spawn_listener(
    window_ms: u64,
    mouse_override: bool,
    abort_reason: Arc<AtomicU8>,
    agent_active_until_ms: Arc<AtomicU64>,
    shutdown_flag: Arc<AtomicBool>,
) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        let fds = open_input_devices(mouse_override);
        let mut pollfds: Vec<libc::pollfd> = fds
            .iter()
            .map(|&fd| libc::pollfd {
                fd,
                events: libc::POLLIN,
                revents: 0,
            })
            .collect();
        let mut esc_det = DoubleEscDetector::new(window_ms);
        let mut mouse_det = MouseOverrideDetector::new(MOUSE_WINDOW_MS, MOUSE_THRESHOLD);
        let started = Instant::now();
        let ev_size = mem::size_of::<InputEvent>();

        while !shutdown_flag.load(Ordering::Relaxed) {
            if pollfds.is_empty() {
                thread::sleep(std::time::Duration::from_millis(100));
                continue;
            }
            let ready = unsafe { libc::poll(pollfds.as_mut_ptr(), pollfds.len() as _, 100) };
            if ready <= 0 {
                continue;
            }
            for pfd in &pollfds {
                if (pfd.revents & libc::POLLIN) == 0 {
                    continue;
                }
                let mut ev: InputEvent = unsafe { mem::zeroed() };
                loop {
                    let n = unsafe {
                        libc::read(pfd.fd, (&mut ev as *mut InputEvent).cast(), ev_size)
                    };
                    if n != ev_size as isize {
                        break;
                    }
                    let now_mono = started.elapsed().as_millis() as u64;
                    if ev.kind == EV_KEY && ev.code == KEY_ESC && ev.value == 1 {
                        if esc_det.on_esc_press(now_mono) {
                            abort_reason.store(ABORT_DOUBLE_ESC, Ordering::SeqCst);
                        }
                    } else if mouse_override
                        && ev.kind == EV_REL
                        && (ev.code == REL_X || ev.code == REL_Y)
                    {
                        let active = unix_ms() <= agent_active_until_ms.load(Ordering::Relaxed);
                        if !active {
                            mouse_det.reset();
                            continue;
                        }
                        if mouse_det.on_motion(now_mono, (ev.value as i64).abs()) {
                            abort_reason.store(ABORT_MOUSE_OVERRIDE, Ordering::SeqCst);
                        }
                    }
                }
            }
        }
        for fd in fds {
            unsafe { libc::close(fd) };
        }
    })
}

pub fn arm_agent_active(agent_active_until_ms: &AtomicU64) {
    agent_active_until_ms.store(unix_ms() + AGENT_ACTIVE_TTL_MS, Ordering::Relaxed);
}

pub fn disarm_agent_active(agent_active_until_ms: &AtomicU64) {
    agent_active_until_ms.store(0, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn double_esc_detection_respects_window_and_resets() {
        let mut det = DoubleEscDetector::new(450);
        assert!(!det.on_esc_press(100));
        assert!(!det.on_esc_press(700));
        assert!(det.on_esc_press(1100));
        assert!(!det.on_esc_press(1200));
    }

    #[test]
    fn mouse_override_ignores_jitter_and_expires_window() {
        let mut det = MouseOverrideDetector::new(180, 180);
        assert!(!det.on_motion(100, 40));
        assert!(!det.on_motion(140, 50));
        // Window expires before next jitter
        assert!(!det.on_motion(400, 80));
        assert!(!det.on_motion(450, 99));
        assert!(det.on_motion(500, 1));
        // Reset after trigger
        assert!(!det.on_motion(510, 50));
    }
}
