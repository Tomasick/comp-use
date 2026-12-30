//! OS-independent Double-Esc failsafe and physical mouse-override detectors.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

pub const ABORT_NONE: u8 = 0;
pub const ABORT_DOUBLE_ESC: u8 = 1;
pub const ABORT_MOUSE_OVERRIDE: u8 = 2;
pub const MOUSE_WINDOW_MS: u64 = 180;
pub const MOUSE_THRESHOLD: i64 = 180;
pub const AGENT_ACTIVE_TTL_MS: u64 = 6_000;

#[derive(Debug)]
pub struct DoubleEscDetector {
    window_ms: u64,
    last_press_ms: Option<u64>,
}

impl DoubleEscDetector {
    pub fn new(window_ms: u64) -> Self {
        Self { window_ms, last_press_ms: None }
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
        Self { window_ms, threshold, samples: VecDeque::new(), total: 0 }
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
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

pub fn arm_agent_active(until_ms: &AtomicU64) {
    until_ms.store(unix_ms().saturating_add(AGENT_ACTIVE_TTL_MS), Ordering::Relaxed);
}

pub fn disarm_agent_active(until_ms: &AtomicU64) {
    until_ms.store(0, Ordering::Relaxed);
}

pub fn is_agent_active(until_ms: &AtomicU64) -> bool {
    let deadline = until_ms.load(Ordering::Relaxed);
    deadline > 0 && unix_ms() <= deadline
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn double_esc_triggers_within_window_and_resets() {
        let mut det = DoubleEscDetector::new(450);
        assert!(!det.on_esc_press(1000));
        assert!(det.on_esc_press(1400));
        assert!(!det.on_esc_press(1500));
        assert!(!det.on_esc_press(2000));
        assert!(det.on_esc_press(2450));
    }

    #[test]
    fn mouse_override_accumulates_and_expires() {
        let mut det = MouseOverrideDetector::new(180, 180);
        assert!(!det.on_motion(100, 100));
        assert!(!det.on_motion(350, 100));
        assert!(det.on_motion(400, 100));
        assert!(!det.on_motion(410, 50));
    }
}
