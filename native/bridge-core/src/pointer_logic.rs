//! OS-independent Pointer Lock detection and relative motion chunking.

/// Maximum cursor drift (in pixels) still considered "unchanged" during Pointer Lock checks.
pub const LOCK_DETECT_TOLERANCE_PX: i32 = 2;

/// Return `true` when an attempted warp to `target` far from `before` left the cursor at `after`
/// (within [`LOCK_DETECT_TOLERANCE_PX`]), indicating compositor/game Pointer Lock is active.
pub fn is_pointer_locked(before: (i32, i32), after: (i32, i32), target: (i32, i32)) -> bool {
    let target_far = (target.0 - before.0).abs() > LOCK_DETECT_TOLERANCE_PX
        || (target.1 - before.1).abs() > LOCK_DETECT_TOLERANCE_PX;
    if !target_far {
        return false;
    }
    (after.0 - before.0).abs() <= LOCK_DETECT_TOLERANCE_PX
        && (after.1 - before.1).abs() <= LOCK_DETECT_TOLERANCE_PX
}

/// Split a relative mouse delta `(dx, dy)` into `4..=16` smooth integer steps whose sum is exact.
/// Returns an empty vector when both `dx` and `dy` are zero.
pub fn split_relative_motion(dx: i32, dy: i32) -> Vec<(i32, i32)> {
    if dx == 0 && dy == 0 {
        return Vec::new();
    }
    let max_axis = dx.abs().max(dy.abs()) as f64;
    let steps = ((max_axis / 24.0).ceil() as usize).clamp(4, 16);
    let mut out = Vec::with_capacity(steps);
    let mut prev_x = 0i32;
    let mut prev_y = 0i32;
    for i in 1..=steps {
        let nx = (dx as i64 * i as i64 / steps as i64) as i32;
        let ny = (dy as i64 * i as i64 / steps as i64) as i32;
        out.push((nx - prev_x, ny - prev_y));
        prev_x = nx;
        prev_y = ny;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_pointer_lock_only_when_target_is_far_and_cursor_stays_frozen() {
        // Normal desktop move: cursor reached target.
        assert!(!is_pointer_locked((100, 100), (500, 300), (500, 300)));
        // Small 1-2 px rounding near target on HiDPI.
        assert!(!is_pointer_locked((100, 100), (499, 301), (500, 300)));
        // Micro-target within tolerance is not treated as locked.
        assert!(!is_pointer_locked((100, 100), (100, 100), (102, 101)));
        // Frozen cursor under Pointer Lock (exact or +/-2 px jitter).
        assert!(is_pointer_locked((443, 608), (443, 608), (650, 608)));
        assert!(is_pointer_locked((443, 608), (444, 607), (300, 500)));
    }

    #[test]
    fn split_relative_motion_is_exact_and_clamped_to_4_to_16_steps() {
        assert!(split_relative_motion(0, 0).is_empty());

        for (dx, dy, expected_len) in [
            (12, -8, 4),
            (-360, 180, 15),
            (2000, -1500, 16),
            (24, 0, 4),
        ] {
            let parts = split_relative_motion(dx, dy);
            assert_eq!(parts.len(), expected_len, "delta=({dx},{dy})");
            let sum_x: i32 = parts.iter().map(|p| p.0).sum();
            let sum_y: i32 = parts.iter().map(|p| p.1).sum();
            assert_eq!((sum_x, sum_y), (dx, dy), "sum mismatch for ({dx},{dy})");
        }
    }
}
