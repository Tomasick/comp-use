//! Fast uncompressed 24-bit BGR BMP letterbox encoder backed by `/dev/shm`.

use std::fs::{self, File};
use std::io::Write;
use std::path::PathBuf;
use std::sync::OnceLock;

pub(crate) const BMP_HEADER_LEN: usize = 54;
pub(crate) const CSHM_V2_HEADER_LEN: usize = 40;
pub(crate) const CSHM_V2_MAGIC: u32 = 0x3248_5343; // "CSH2"
const RING_SLOTS: u64 = 32;
const LIN_LUT_MAX: usize = 8192;

static SRGB_TO_LIN: OnceLock<[f32; 256]> = OnceLock::new();
static SRGB_TO_LIN_U16: OnceLock<[u16; 256]> = OnceLock::new();
static LIN_TO_SRGB: OnceLock<[u8; LIN_LUT_MAX + 1]> = OnceLock::new();

fn srgb_to_lin_lut() -> &'static [f32; 256] {
    SRGB_TO_LIN.get_or_init(|| {
        let mut lut = [0.0f32; 256];
        for (i, slot) in lut.iter_mut().enumerate() {
            let c = i as f32 / 255.0;
            *slot = if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            };
        }
        lut
    })
}

fn srgb_to_lin_u16_lut() -> &'static [u16; 256] {
    SRGB_TO_LIN_U16.get_or_init(|| {
        let f_lut = srgb_to_lin_lut();
        let mut lut = [0u16; 256];
        for (i, slot) in lut.iter_mut().enumerate() {
            *slot = (f_lut[i] * LIN_LUT_MAX as f32).round() as u16;
        }
        lut
    })
}

fn lin_to_srgb_lut() -> &'static [u8; LIN_LUT_MAX + 1] {
    LIN_TO_SRGB.get_or_init(|| {
        let mut lut = [0u8; LIN_LUT_MAX + 1];
        for (i, slot) in lut.iter_mut().enumerate() {
            let v = i as f32 / LIN_LUT_MAX as f32;
            let s = if v <= 0.0031308 {
                12.92 * v
            } else {
                1.055 * v.powf(1.0 / 2.4) - 0.055
            };
            *slot = (s * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        lut
    })
}

#[cfg(test)]
#[inline]
fn srgb_to_lin_val(lut: &[f32; 256], v: u8) -> f32 {
    lut[v as usize]
}

#[cfg(test)]
#[inline]
fn lin_to_srgb_val(lut: &[u8; LIN_LUT_MAX + 1], v: f32) -> u8 {
    let idx = ((v.clamp(0.0, 1.0) * LIN_LUT_MAX as f32) + 0.5) as usize;
    lut[idx.min(LIN_LUT_MAX)]
}

#[cfg(test)]
#[inline]
fn srgb_to_lin(v: u8) -> f32 {
    srgb_to_lin_val(srgb_to_lin_lut(), v)
}

#[cfg(test)]
#[inline]
fn lin_to_srgb(v: f32) -> u8 {
    lin_to_srgb_val(lin_to_srgb_lut(), v)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LetterboxParams {
    pub canvas_w: u32,
    pub canvas_h: u32,
    pub content_w: u32,
    pub content_h: u32,
    pub pad_x: u32,
    pub pad_y: u32,
}

impl LetterboxParams {
    pub fn compute(
        src_w: u32,
        src_h: u32,
        canvas_w: u32,
        canvas_h: u32,
        active_w: u32,
        active_h: u32,
    ) -> Self {
        let aw = active_w.clamp(1, canvas_w);
        let ah = active_h.clamp(1, canvas_h);
        let src_aspect = src_w.max(1) as f64 / src_h.max(1) as f64;
        let dst_aspect = aw as f64 / ah as f64;
        let (content_w, content_h) = if ((src_aspect / dst_aspect) - 1.0).abs() <= 0.03 {
            (aw, ah)
        } else {
            let scale = (aw as f64 / src_w.max(1) as f64).min(ah as f64 / src_h.max(1) as f64);
            (
                ((src_w as f64 * scale).round() as u32).clamp(1, aw),
                ((src_h as f64 * scale).round() as u32).clamp(1, ah),
            )
        };
        Self {
            canvas_w,
            canvas_h,
            content_w,
            content_h,
            pad_x: (aw - content_w) / 2,
            pad_y: (ah - content_h) / 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelOrder {
    /// Little-endian `[B, G, R, X]` (Wayland `Xrgb8888` / `Argb8888`).
    Bgrx,
    /// Little-endian `[R, G, B, X]` (Wayland `Xbgr8888` / `Abgr8888`).
    Rgbx,
}

#[inline]
pub(crate) fn read_bgr(src: &[u8], offset: usize, order: PixelOrder) -> (u8, u8, u8) {
    match order {
        PixelOrder::Bgrx => (src[offset], src[offset + 1], src[offset + 2]),
        PixelOrder::Rgbx => (src[offset + 2], src[offset + 1], src[offset]),
    }
}

pub(crate) fn write_header(buf: &mut [u8], width: u32, height: u32, row_stride: usize) {
    let image_bytes = (row_stride * height as usize) as u32;
    let file_size = BMP_HEADER_LEN as u32 + image_bytes;
    buf[0..2].copy_from_slice(b"BM");
    buf[2..6].copy_from_slice(&file_size.to_le_bytes());
    buf[10..14].copy_from_slice(&(BMP_HEADER_LEN as u32).to_le_bytes());
    buf[14..18].copy_from_slice(&40u32.to_le_bytes());
    buf[18..22].copy_from_slice(&(width as i32).to_le_bytes());
    buf[22..26].copy_from_slice(&(height as i32).to_le_bytes());
    buf[26..28].copy_from_slice(&1u16.to_le_bytes());
    buf[28..30].copy_from_slice(&24u16.to_le_bytes());
    buf[34..38].copy_from_slice(&image_bytes.to_le_bytes());
}

/// Return the resampling mode used by `encode_letterbox_bmp()` for diagnostics/tracing.
pub fn resize_mode_name(src_w: u32, src_h: u32, box_cfg: LetterboxParams) -> &'static str {
    if src_w == box_cfg.content_w * 2 && src_h == box_cfg.content_h * 2 {
        "box2x_lin_sharp"
    } else if src_w > box_cfg.content_w || src_h > box_cfg.content_h {
        "area_lin_sharp"
    } else {
        "bilinear"
    }
}

/// Encode `src` into a bottom-up 24-bit BGR BMP with uniform letterbox fit and black padding.
///
/// Uses gamma-correct linear-light 2x2 box averaging (e.g. 2560x1440 -> 1280x720) or area
/// resampling for other downscales followed by a mild 3x3 Gaussian unsharp mask (`amount=0.30`).
/// Uses bilinear interpolation when not downscaling.
#[allow(clippy::too_many_arguments)]
pub fn encode_letterbox_bmp(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    stride: u32,
    order: PixelOrder,
    y_invert: bool,
    box_cfg: LetterboxParams,
) -> Vec<u8> {
    let row_stride = ((box_cfg.canvas_w as usize * 3) + 3) & !3;
    let mut out = vec![0u8; BMP_HEADER_LEN + row_stride * box_cfg.canvas_h as usize];
    write_header(&mut out, box_cfg.canvas_w, box_cfg.canvas_h, row_stride);

    if src_w == box_cfg.content_w * 2 && src_h == box_cfg.content_h * 2 {
        encode_box_2x(src, src_h, stride, order, y_invert, box_cfg, &mut out, row_stride);
        apply_unsharp_mask(&mut out, box_cfg, row_stride);
    } else if src_w > box_cfg.content_w || src_h > box_cfg.content_h {
        encode_area(src, src_w, src_h, stride, order, y_invert, box_cfg, &mut out, row_stride);
        apply_unsharp_mask(&mut out, box_cfg, row_stride);
    } else {
        encode_bilinear(src, src_w, src_h, stride, order, y_invert, box_cfg, &mut out, row_stride);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn encode_box_2x(
    src: &[u8],
    src_h: u32,
    stride: u32,
    order: PixelOrder,
    y_invert: bool,
    box_cfg: LetterboxParams,
    out: &mut [u8],
    row_stride: usize,
) {
    match order {
        PixelOrder::Bgrx => {
            encode_box_2x_order::<false>(src, src_h, stride, y_invert, box_cfg, out, row_stride);
        }
        PixelOrder::Rgbx => {
            encode_box_2x_order::<true>(src, src_h, stride, y_invert, box_cfg, out, row_stride);
        }
    }
}

fn encode_box_2x_order<const SWAP_RB: bool>(
    src: &[u8],
    src_h: u32,
    stride: u32,
    y_invert: bool,
    box_cfg: LetterboxParams,
    out: &mut [u8],
    row_stride: usize,
) {
    let to_lin = srgb_to_lin_u16_lut();
    let to_srgb = lin_to_srgb_lut();
    let max_y = src_h.saturating_sub(1) as usize;
    let stride_us = stride as usize;
    let pad_x_bytes = box_cfg.pad_x as usize * 3;
    let src_row_bytes = box_cfg.content_w as usize * 8;
    let active_stride = box_cfg.content_w as usize * 3;
    let (bi, ri) = if SWAP_RB { (2, 0) } else { (0, 2) };

    for dy in 0..box_cfg.content_h {
        let sy0 = (dy * 2) as usize;
        let sy1 = (sy0 + 1).min(max_y);
        let ry0 = if y_invert { max_y - sy0 } else { sy0 };
        let ry1 = if y_invert { max_y - sy1 } else { sy1 };
        let row0 = ry0 * stride_us;
        let row1 = ry1 * stride_us;
        let r0 = &src[row0..row0 + src_row_bytes];
        let r1 = &src[row1..row1 + src_row_bytes];

        let canvas_y = box_cfg.pad_y + dy;
        let bmp_row = (box_cfg.canvas_h - 1 - canvas_y) as usize;
        let dst_row = BMP_HEADER_LEN + bmp_row * row_stride + pad_x_bytes;
        let dst_slice = &mut out[dst_row..dst_row + active_stride];

        for ((p0, p1), dst) in r0
            .chunks_exact(8)
            .zip(r1.chunks_exact(8))
            .zip(dst_slice.chunks_exact_mut(3))
        {
            let b = (to_lin[p0[bi] as usize] as usize
                + to_lin[p0[bi + 4] as usize] as usize
                + to_lin[p1[bi] as usize] as usize
                + to_lin[p1[bi + 4] as usize] as usize
                + 2)
                >> 2;
            let g = (to_lin[p0[1] as usize] as usize
                + to_lin[p0[5] as usize] as usize
                + to_lin[p1[1] as usize] as usize
                + to_lin[p1[5] as usize] as usize
                + 2)
                >> 2;
            let r = (to_lin[p0[ri] as usize] as usize
                + to_lin[p0[ri + 4] as usize] as usize
                + to_lin[p1[ri] as usize] as usize
                + to_lin[p1[ri + 4] as usize] as usize
                + 2)
                >> 2;
            dst[0] = to_srgb[b];
            dst[1] = to_srgb[g];
            dst[2] = to_srgb[r];
        }
    }
}

const AREA_WEIGHT_SHIFT: u32 = 14;
const AREA_WEIGHT_SCALE: u32 = 1 << AREA_WEIGHT_SHIFT;
const AREA_WEIGHT_HALF: u32 = AREA_WEIGHT_SCALE >> 1;

struct FixedAxisEntry {
    start: usize,
    offset: usize,
    len: usize,
}

struct FixedAxisPlan {
    entries: Vec<FixedAxisEntry>,
    weights: Vec<u16>,
    max_taps: usize,
}

fn build_fixed_axis_plan(src_len: u32, dst_len: u32) -> FixedAxisPlan {
    let s = src_len as f64;
    let d = dst_len as f64;
    let max_idx = src_len.saturating_sub(1) as usize;
    let mut entries = Vec::with_capacity(dst_len as usize);
    let mut weights = Vec::with_capacity(dst_len as usize * 3);
    let mut max_taps = 1usize;

    for i in 0..dst_len {
        let f0 = (i as f64) * s / d;
        let f1 = ((i + 1) as f64) * s / d;
        let start = (f0.floor() as usize).min(max_idx);
        let end = ((f1.ceil() as usize).saturating_sub(1)).clamp(start, max_idx);
        let taps = end - start + 1;
        let offset = weights.len();
        let mut raw_sum = 0.0f64;
        for idx in start..=end {
            let w = if start == end {
                f1 - f0
            } else if idx == start {
                (start + 1) as f64 - f0
            } else if idx == end {
                f1 - end as f64
            } else {
                1.0
            };
            raw_sum += w;
        }
        let inv = if raw_sum > 0.0 { AREA_WEIGHT_SCALE as f64 / raw_sum } else { 0.0 };
        let mut q_sum = 0u32;
        let mut max_pos = 0usize;
        let mut max_w = 0u16;
        for (k, idx) in (start..=end).enumerate() {
            let w = if start == end {
                f1 - f0
            } else if idx == start {
                (start + 1) as f64 - f0
            } else if idx == end {
                f1 - end as f64
            } else {
                1.0
            };
            let q = (w * inv).round().clamp(0.0, AREA_WEIGHT_SCALE as f64) as u16;
            q_sum += q as u32;
            if q >= max_w {
                max_w = q;
                max_pos = k;
            }
            weights.push(q);
        }
        let diff = AREA_WEIGHT_SCALE as i32 - q_sum as i32;
        if diff != 0 {
            let slot = offset + max_pos;
            weights[slot] = (weights[slot] as i32 + diff).clamp(0, AREA_WEIGHT_SCALE as i32) as u16;
        }
        max_taps = max_taps.max(taps);
        entries.push(FixedAxisEntry { start, offset, len: taps });
    }
    FixedAxisPlan { entries, weights, max_taps }
}

#[allow(clippy::too_many_arguments)]
fn encode_area_separable<const SWAP_RB: bool>(
    src: &[u8],
    src_total_h: u32,
    stride: u32,
    y_invert: bool,
    rect: [u32; 4],
    box_cfg: LetterboxParams,
    out: &mut [u8],
    row_stride: usize,
) {
    let [x0, y0, src_rw, src_rh] = rect;
    let to_lin = srgb_to_lin_u16_lut();
    let to_srgb = lin_to_srgb_lut();
    let x_plan = build_fixed_axis_plan(src_rw, box_cfg.content_w);
    let y_plan = build_fixed_axis_plan(src_rh, box_cfg.content_h);
    let max_y = src_total_h.saturating_sub(1) as usize;
    let stride_us = stride as usize;
    let x0_us = x0 as usize;
    let y0_us = y0 as usize;
    let dst_w = box_cfg.content_w as usize;
    let dst_ch = dst_w * 3;
    let pad_x_bytes = box_cfg.pad_x as usize * 3;
    let (bi, ri) = if SWAP_RB { (2, 0) } else { (0, 2) };

    let ring_cap = y_plan.max_taps.max(1);
    let mut ring = vec![0u16; ring_cap * dst_ch];
    let mut ring_sy = vec![usize::MAX; ring_cap];
    let mut acc = vec![0u32; dst_ch];

    for (dy, ye) in y_plan.entries.iter().enumerate() {
        for sy in ye.start..ye.start + ye.len {
            let slot = sy % ring_cap;
            if ring_sy[slot] == sy {
                continue;
            }
            let abs_y = y0_us + sy;
            let ry = if y_invert { max_y - abs_y } else { abs_y };
            let src_row = &src[ry * stride_us..];
            let h_row = &mut ring[slot * dst_ch..(slot + 1) * dst_ch];
            for (dx, xe) in x_plan.entries.iter().enumerate() {
                let mut sb = 0u32;
                let mut sg = 0u32;
                let mut sr = 0u32;
                let ws = &x_plan.weights[xe.offset..xe.offset + xe.len];
                for (k, &w) in ws.iter().enumerate() {
                    let off = (x0_us + xe.start + k) * 4;
                    let wu = w as u32;
                    sb += to_lin[src_row[off + bi] as usize] as u32 * wu;
                    sg += to_lin[src_row[off + 1] as usize] as u32 * wu;
                    sr += to_lin[src_row[off + ri] as usize] as u32 * wu;
                }
                let doff = dx * 3;
                h_row[doff] = ((sb + AREA_WEIGHT_HALF) >> AREA_WEIGHT_SHIFT) as u16;
                h_row[doff + 1] = ((sg + AREA_WEIGHT_HALF) >> AREA_WEIGHT_SHIFT) as u16;
                h_row[doff + 2] = ((sr + AREA_WEIGHT_HALF) >> AREA_WEIGHT_SHIFT) as u16;
            }
            ring_sy[slot] = sy;
        }

        acc.fill(0);
        let yws = &y_plan.weights[ye.offset..ye.offset + ye.len];
        for (k, &wy) in yws.iter().enumerate() {
            let slot = (ye.start + k) % ring_cap;
            let h_row = &ring[slot * dst_ch..(slot + 1) * dst_ch];
            let wyu = wy as u32;
            for (a, &v) in acc.iter_mut().zip(h_row.iter()) {
                *a += v as u32 * wyu;
            }
        }

        let canvas_y = box_cfg.pad_y + dy as u32;
        let bmp_row = (box_cfg.canvas_h - 1 - canvas_y) as usize;
        let dst_row = BMP_HEADER_LEN + bmp_row * row_stride + pad_x_bytes;
        let dst_slice = &mut out[dst_row..dst_row + dst_ch];
        for (d, &a) in dst_slice.iter_mut().zip(acc.iter()) {
            let lin = ((a + AREA_WEIGHT_HALF) >> AREA_WEIGHT_SHIFT) as usize;
            *d = to_srgb[lin.min(LIN_LUT_MAX)];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_area(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    stride: u32,
    order: PixelOrder,
    y_invert: bool,
    box_cfg: LetterboxParams,
    out: &mut [u8],
    row_stride: usize,
) {
    match order {
        PixelOrder::Bgrx => encode_area_separable::<false>(
            src, src_h, stride, y_invert, [0, 0, src_w, src_h], box_cfg, out, row_stride,
        ),
        PixelOrder::Rgbx => encode_area_separable::<true>(
            src, src_h, stride, y_invert, [0, 0, src_w, src_h], box_cfg, out, row_stride,
        ),
    }
}

/// Apply a mild 3x3 Gaussian unsharp mask (`amount ~= 0.30`, integer 77/256) with a 3-row ring.
fn apply_unsharp_mask(out: &mut [u8], box_cfg: LetterboxParams, row_stride: usize) {
    let w = box_cfg.content_w as usize;
    let h = box_cfg.content_h as usize;
    if w < 3 || h < 3 {
        return;
    }
    let active_stride = w * 3;
    let pad_x_bytes = box_cfg.pad_x as usize * 3;
    let row_off = |dy: usize| -> usize {
        let canvas_y = box_cfg.pad_y + dy as u32;
        let bmp_row = (box_cfg.canvas_h - 1 - canvas_y) as usize;
        BMP_HEADER_LEN + bmp_row * row_stride + pad_x_bytes
    };
    let mut prev = vec![0u8; active_stride];
    let mut curr = vec![0u8; active_stride];
    let mut next = vec![0u8; active_stride];
    let r0 = row_off(0);
    let r1 = row_off(1);
    prev.copy_from_slice(&out[r0..r0 + active_stride]);
    curr.copy_from_slice(&out[r1..r1 + active_stride]);

    for dy in 1..(h - 1) {
        let rn = row_off(dy + 1);
        next.copy_from_slice(&out[rn..rn + active_stride]);
        let dst_row = row_off(dy);
        let dst = &mut out[dst_row..dst_row + active_stride];
        for col in 3..(active_stride - 3) {
            let center = curr[col] as i32;
            let n = prev[col] as i32;
            let s = next[col] as i32;
            let west = curr[col - 3] as i32;
            let east = curr[col + 3] as i32;
            let nw = prev[col - 3] as i32;
            let ne = prev[col + 3] as i32;
            let sw = next[col - 3] as i32;
            let se = next[col + 3] as i32;
            let blur = (4 * center + 2 * (n + s + west + east) + nw + ne + sw + se + 8) >> 4;
            let diff = center - blur;
            let adj = (diff * 77 + 128) >> 8;
            dst[col] = (center + adj).clamp(0, 255) as u8;
        }
        std::mem::swap(&mut prev, &mut curr);
        std::mem::swap(&mut curr, &mut next);
    }
}

/// Draw a high-contrast 19x19 bright red crosshair (`+`) with a crisp white outline and center pixel.
pub fn draw_cursor_hotspot(out: &mut [u8], box_cfg: LetterboxParams, cx: u32, cy: u32) {
    let row_stride = ((box_cfg.canvas_w as usize * 3) + 3) & !3;
    let x_min = box_cfg.pad_x as i32;
    let x_max = (box_cfg.pad_x + box_cfg.content_w) as i32;
    let y_min = box_cfg.pad_y as i32;
    let y_max = (box_cfg.pad_y + box_cfg.content_h) as i32;
    let paint = |buf: &mut [u8], px: i32, py: i32, bgr: (u8, u8, u8)| {
        if px >= x_min && px < x_max && py >= y_min && py < y_max {
            let bmp_row = (box_cfg.canvas_h - 1 - py as u32) as usize;
            let off = BMP_HEADER_LEN + bmp_row * row_stride + px as usize * 3;
            buf[off] = bgr.0;
            buf[off + 1] = bgr.1;
            buf[off + 2] = bgr.2;
        }
    };
    let (ix, iy) = (cx as i32, cy as i32);
    for d in -10i32..=10 {
        for off in -2i32..=2 {
            paint(out, ix + d, iy + off, (255, 255, 255));
            paint(out, ix + off, iy + d, (255, 255, 255));
        }
    }
    for d in -9i32..=9 {
        for off in -1i32..=1 {
            paint(out, ix + d, iy + off, (0, 40, 255));
            paint(out, ix + off, iy + d, (0, 40, 255));
        }
    }
    paint(out, ix, iy, (255, 255, 255));
}

#[allow(clippy::too_many_arguments)]
fn encode_bilinear(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    stride: u32,
    order: PixelOrder,
    y_invert: bool,
    box_cfg: LetterboxParams,
    out: &mut [u8],
    row_stride: usize,
) {
    let sx_step = if box_cfg.content_w > 1 {
        ((src_w.saturating_sub(1)) as u64 * 65536) / (box_cfg.content_w - 1) as u64
    } else {
        0
    };
    let sy_step = if box_cfg.content_h > 1 {
        ((src_h.saturating_sub(1)) as u64 * 65536) / (box_cfg.content_h - 1) as u64
    } else {
        0
    };
    let max_x = src_w.saturating_sub(1) as usize;
    let max_y = src_h.saturating_sub(1) as usize;
    let stride_us = stride as usize;
    let pad_x_bytes = box_cfg.pad_x as usize * 3;

    for dy in 0..box_cfg.content_h {
        let fy_fp = dy as u64 * sy_step;
        let y0 = (fy_fp >> 16) as usize;
        let wy = (fy_fp & 0xFFFF) as u32;
        let wy_inv = 65536 - wy;
        let y1 = (y0 + 1).min(max_y);
        let ry0 = if y_invert { max_y - y0 } else { y0 };
        let ry1 = if y_invert { max_y - y1 } else { y1 };
        let row0 = ry0 * stride_us;
        let row1 = ry1 * stride_us;

        let canvas_y = box_cfg.pad_y + dy;
        let bmp_row = (box_cfg.canvas_h - 1 - canvas_y) as usize;
        let dst_row = BMP_HEADER_LEN + bmp_row * row_stride + pad_x_bytes;

        for dx in 0..box_cfg.content_w {
            let fx_fp = dx as u64 * sx_step;
            let x0 = (fx_fp >> 16) as usize;
            let wx = (fx_fp & 0xFFFF) as u32;
            let wx_inv = 65536 - wx;
            let x1 = (x0 + 1).min(max_x);

            let (b00, g00, r00) = read_bgr(src, row0 + x0 * 4, order);
            let (b10, g10, r10) = read_bgr(src, row0 + x1 * 4, order);
            let (b01, g01, r01) = read_bgr(src, row1 + x0 * 4, order);
            let (b11, g11, r11) = read_bgr(src, row1 + x1 * 4, order);

            let top_b = (b00 as u32 * wx_inv + b10 as u32 * wx) >> 16;
            let bot_b = (b01 as u32 * wx_inv + b11 as u32 * wx) >> 16;
            let top_g = (g00 as u32 * wx_inv + g10 as u32 * wx) >> 16;
            let bot_g = (g01 as u32 * wx_inv + g11 as u32 * wx) >> 16;
            let top_r = (r00 as u32 * wx_inv + r10 as u32 * wx) >> 16;
            let bot_r = (r01 as u32 * wx_inv + r11 as u32 * wx) >> 16;

            let dst = dst_row + dx as usize * 3;
            out[dst] = ((top_b * wy_inv + bot_b * wy) >> 16) as u8;
            out[dst + 1] = ((top_g * wy_inv + bot_g * wy) >> 16) as u8;
            out[dst + 2] = ((top_r * wy_inv + bot_r * wy) >> 16) as u8;
        }
    }
}

fn hash_slice(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let step = 64usize;
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let word = u64::from_ne_bytes(bytes[i..i + 8].try_into().unwrap_or([0; 8]));
        hash ^= word;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
        i += step;
    }
    hash ^ (bytes.len() as u64)
}

/// Sampled FNV-1a hash excluding top/bottom panel bands (e.g. Waybar reserved insets).
pub fn fast_frame_hash_region(
    bytes: &[u8],
    h: u32,
    stride: u32,
    y_invert: bool,
    skip_top: u32,
    skip_bottom: u32,
) -> u64 {
    let y_start = skip_top.min(h);
    let y_end = h.saturating_sub(skip_bottom).max(y_start);
    if y_start >= y_end || stride == 0 {
        return hash_slice(bytes);
    }
    let (r0, r1) = if y_invert { (h - y_end, h - y_start) } else { (y_start, y_end) };
    let stride_us = stride as usize;
    let b0 = (r0 as usize).saturating_mul(stride_us).min(bytes.len());
    let b1 = (r1 as usize).saturating_mul(stride_us).min(bytes.len());
    if b0 >= b1 {
        return hash_slice(bytes);
    }
    hash_slice(&bytes[b0..b1])
}

pub use bridge_core::bmp::fast_roi_hash;

/// Encode `src` into a compact thumbnail BMP (`tw x th`) without unsharp mask for `<1 ms` speed.
#[allow(clippy::too_many_arguments)]
pub fn encode_thumb_bmp(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    stride: u32,
    order: PixelOrder,
    y_invert: bool,
    tw: u32,
    th: u32,
    cursor_canvas: Option<(u32, u32)>,
) -> Vec<u8> {
    let box_cfg = LetterboxParams::compute(src_w, src_h, tw, th, tw, th);
    let row_stride = ((box_cfg.canvas_w as usize * 3) + 3) & !3;
    let mut out = vec![0u8; BMP_HEADER_LEN + row_stride * box_cfg.canvas_h as usize];
    write_header(&mut out, box_cfg.canvas_w, box_cfg.canvas_h, row_stride);
    if src_w == box_cfg.content_w * 2 && src_h == box_cfg.content_h * 2 {
        encode_box_2x(src, src_h, stride, order, y_invert, box_cfg, &mut out, row_stride);
    } else if src_w > box_cfg.content_w || src_h > box_cfg.content_h {
        encode_area(src, src_w, src_h, stride, order, y_invert, box_cfg, &mut out, row_stride);
    } else {
        encode_bilinear(src, src_w, src_h, stride, order, y_invert, box_cfg, &mut out, row_stride);
    }
    if let Some((cx, cy)) = cursor_canvas {
        bridge_core::bmp::draw_cursor_hotspot_small(&mut out, tw, th, cx, cy);
    }
    out
}

pub struct ShmRing {
    dir: PathBuf,
    prefix: &'static str,
    seq: u64,
    cleanup_dir: bool,
}

impl ShmRing {
    pub fn new(dir: PathBuf) -> Result<Self, String> {
        Self::with_prefix(dir, "frame", true)
    }

    pub fn with_prefix(dir: PathBuf, prefix: &'static str, cleanup_dir: bool) -> Result<Self, String> {
        fs::create_dir_all(&dir)
            .map_err(|e| format!("failed to create shm dir {}: {e}", dir.display()))?;
        Ok(Self { dir, prefix, seq: 0, cleanup_dir })
    }

    pub fn write(&mut self, data: &[u8]) -> Result<PathBuf, String> {
        self.write_ext(data, "bmp")
    }

    pub fn write_ext(&mut self, data: &[u8], ext: &str) -> Result<PathBuf, String> {
        let seq = self.seq;
        self.seq = self.seq.wrapping_add(1);
        let path = self.dir.join(format!("{}_{seq:06}.{ext}", self.prefix));
        let tmp = self.dir.join(format!(".tmp_{}_{seq:06}.{ext}", self.prefix));
        let mut file =
            File::create(&tmp).map_err(|e| format!("failed to create {}: {e}", tmp.display()))?;
        file.write_all(data)
            .map_err(|e| format!("failed to write {}: {e}", tmp.display()))?;
        drop(file);
        fs::rename(&tmp, &path)
            .map_err(|e| format!("failed to rename {} -> {}: {e}", tmp.display(), path.display()))?;
        if seq >= RING_SLOTS {
            let old = seq - RING_SLOTS;
            for old_ext in ["bmp", "cshm"] {
                let _ = fs::remove_file(
                    self.dir.join(format!("{}_{old:06}.{old_ext}", self.prefix)),
                );
            }
        }
        Ok(path)
    }
}

/// Draw a scaled bright red crosshair (`+`) directly onto a packed 4-bpp raw pixel buffer.
fn draw_cursor_raw(
    buf: &mut [u8],
    w: u32,
    h: u32,
    order: PixelOrder,
    y_invert: bool,
    cursor_phys: (u32, u32),
    scale: f32,
) {
    let row_bytes = w as usize * 4;
    let s = scale.max(1.0);
    let arm_out = (10.0 * s).round() as i32;
    let thk_out = (2.0 * s).round().max(1.0) as i32;
    let arm_in = (9.0 * s).round() as i32;
    let thk_in = s.round().max(1.0) as i32;
    let red = match order {
        PixelOrder::Bgrx => [0u8, 40, 255, 255],
        PixelOrder::Rgbx => [255u8, 40, 0, 255],
    };
    let white = [255u8, 255, 255, 255];
    let (ix, iy) = (cursor_phys.0 as i32, cursor_phys.1 as i32);
    let (iw, ih) = (w as i32, h as i32);
    let paint = |data: &mut [u8], px: i32, py: i32, px_val: [u8; 4]| {
        if px >= 0 && px < iw && py >= 0 && py < ih {
            let ry = if y_invert { ih - 1 - py } else { py } as usize;
            let off = ry * row_bytes + px as usize * 4;
            data[off..off + 4].copy_from_slice(&px_val);
        }
    };
    for d in -arm_out..=arm_out {
        for off in -thk_out..=thk_out {
            paint(buf, ix + d, iy + off, white);
            paint(buf, ix + off, iy + d, white);
        }
    }
    for d in -arm_in..=arm_in {
        for off in -thk_in..=thk_in {
            paint(buf, ix + d, iy + off, red);
            paint(buf, ix + off, iy + d, red);
        }
    }
    for dy in -thk_in.max(1) / 2..=thk_in.max(1) / 2 {
        for dx in -thk_in.max(1) / 2..=thk_in.max(1) / 2 {
            paint(buf, ix + dx, iy + dy, white);
        }
    }
}

/// Encode raw 4-bpp captured pixels with a 40-byte `CSH2` header into a reusable buffer.
#[allow(clippy::too_many_arguments)]
pub fn encode_cshm_v2_into(
    out: &mut Vec<u8>,
    src: &[u8],
    src_w: u32,
    src_h: u32,
    stride: u32,
    order: PixelOrder,
    y_invert: bool,
    dst: (u32, u32),
    frame_id: u64,
    cursor_phys: Option<(u32, u32)>,
) {
    let row_bytes = src_w as usize * 4;
    let payload_bytes = row_bytes * src_h as usize;
    let total = CSHM_V2_HEADER_LEN + payload_bytes;
    out.clear();
    out.reserve(total);
    let fmt: u32 = match order {
        PixelOrder::Bgrx => 2, // PixelFormat::BGRA32
        PixelOrder::Rgbx => 3, // PixelFormat::RGBA32
    };
    let flags: u32 = u32::from(y_invert);
    let mut hdr = [0u8; CSHM_V2_HEADER_LEN];
    hdr[0..4].copy_from_slice(&CSHM_V2_MAGIC.to_le_bytes());
    hdr[4..8].copy_from_slice(&src_w.to_le_bytes());
    hdr[8..12].copy_from_slice(&src_h.to_le_bytes());
    hdr[12..16].copy_from_slice(&(row_bytes as u32).to_le_bytes());
    hdr[16..20].copy_from_slice(&fmt.to_le_bytes());
    hdr[20..24].copy_from_slice(&flags.to_le_bytes());
    hdr[24..32].copy_from_slice(&frame_id.to_le_bytes());
    hdr[32..36].copy_from_slice(&dst.0.to_le_bytes());
    hdr[36..40].copy_from_slice(&dst.1.to_le_bytes());
    out.extend_from_slice(&hdr);
    let src_stride = stride as usize;
    if src_stride == row_bytes && src.len() >= payload_bytes {
        out.extend_from_slice(&src[..payload_bytes]);
    } else {
        for y in 0..src_h as usize {
            let s0 = y * src_stride;
            out.extend_from_slice(&src[s0..s0 + row_bytes]);
        }
    }
    if let Some(cp) = cursor_phys {
        let scale = src_w as f32 / dst.0.max(1) as f32;
        draw_cursor_raw(&mut out[CSHM_V2_HEADER_LEN..], src_w, src_h, order, y_invert, cp, scale);
    }
}

/// Encode raw 4-bpp captured pixels with a 40-byte `CSH2` header for zero-CPU-resize GPU upload.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn encode_cshm_v2(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    stride: u32,
    order: PixelOrder,
    y_invert: bool,
    dst: (u32, u32),
    frame_id: u64,
    cursor_phys: Option<(u32, u32)>,
) -> Vec<u8> {
    let mut out = Vec::new();
    encode_cshm_v2_into(
        &mut out,
        src,
        src_w,
        src_h,
        stride,
        order,
        y_invert,
        dst,
        frame_id,
        cursor_phys,
    );
    out
}

impl Drop for ShmRing {
    fn drop(&mut self) {
        if self.cleanup_dir {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }
}

fn cleanup_stale_shm_dirs_with<F: Fn(u32) -> bool>(
    root: &std::path::Path,
    prefix: &str,
    self_pid: u32,
    is_alive: F,
) -> usize {
    let Ok(entries) = fs::read_dir(root) else {
        return 0;
    };
    let mut removed = 0usize;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        let Some(pid_str) = name_str.strip_prefix(prefix) else {
            continue;
        };
        let Ok(pid) = pid_str.parse::<u32>() else {
            continue;
        };
        if pid == self_pid || is_alive(pid) {
            continue;
        }
        if entry.file_type().is_ok_and(|t| t.is_dir()) {
            let _ = fs::remove_dir_all(entry.path());
            removed += 1;
        }
    }
    removed
}

pub fn cleanup_stale_shm_dirs(root: &std::path::Path, prefix: &str) -> usize {
    cleanup_stale_shm_dirs_with(root, prefix, std::process::id(), |pid| {
        std::path::Path::new(&format!("/proc/{pid}")).exists()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letterbox_16_9_and_bmp_padding_are_exact() {
        let cfg = LetterboxParams::compute(2560, 1440, 1280, 720, 1280, 720);
        assert_eq!((cfg.content_w, cfg.content_h, cfg.pad_x, cfg.pad_y), (1280, 720, 0, 0));

        // 4x4 bright red source in BGRX ([0, 0, 255, 255]).
        let mut src = vec![0u8; 4 * 4 * 4];
        for px in src.chunks_exact_mut(4) {
            px.copy_from_slice(&[10, 20, 240, 255]);
        }
        let small = LetterboxParams::compute(4, 4, 32, 32, 32, 16);
        let bmp = encode_letterbox_bmp(&src, 4, 4, 16, PixelOrder::Bgrx, false, small);
        assert_eq!(&bmp[0..2], b"BM");
        assert_eq!(bmp.len(), BMP_HEADER_LEN + 32 * 32 * 3);

        // Bottom padding rows (canvas_y >= 16) must be black (0, 0, 0) -> BMP row 0 is canvas_y 31.
        assert_eq!(&bmp[BMP_HEADER_LEN..BMP_HEADER_LEN + 3], &[0, 0, 0]);

        // Active pixel at canvas_y = pad_y, canvas_x = pad_x should match BGR (10, 20, 240).
        let bmp_row = (small.canvas_h - 1 - small.pad_y) as usize;
        let off = BMP_HEADER_LEN + bmp_row * 32 * 3 + small.pad_x as usize * 3;
        assert_eq!(&bmp[off..off + 3], &[10, 20, 240]);
    }

    #[test]
    fn rgbx_swaps_red_and_blue() {
        let src = [200u8, 100, 50, 255]; // R=200, G=100, B=50
        let cfg = LetterboxParams {
            canvas_w: 1,
            canvas_h: 1,
            content_w: 1,
            content_h: 1,
            pad_x: 0,
            pad_y: 0,
        };
        let bmp = encode_letterbox_bmp(&src, 1, 1, 4, PixelOrder::Rgbx, false, cfg);
        assert_eq!(&bmp[BMP_HEADER_LEN..BMP_HEADER_LEN + 3], &[50, 100, 200]);
    }

    #[test]
    fn srgb_linear_roundtrip_is_exact() {
        let to_lin_u16 = srgb_to_lin_u16_lut();
        let to_srgb = lin_to_srgb_lut();
        for v in 0u8..=255 {
            assert_eq!(lin_to_srgb(srgb_to_lin(v)), v, "roundtrip failed for {v}");
            assert_eq!(
                to_srgb[to_lin_u16[v as usize] as usize],
                v,
                "u16 roundtrip failed for {v}"
            );
        }
    }

    #[test]
    fn downscale_2x_preserves_odd_pixel_stripes() {
        let (w, h) = (8u32, 8u32);
        let mut src = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let off = ((y * w + x) * 4) as usize;
                let v = if x % 2 == 1 { 255 } else { 0 };
                src[off..off + 4].copy_from_slice(&[v, v, v, 255]);
            }
        }
        let cfg = LetterboxParams {
            canvas_w: 4,
            canvas_h: 4,
            content_w: 4,
            content_h: 4,
            pad_x: 0,
            pad_y: 0,
        };
        let bmp = encode_letterbox_bmp(&src, w, h, w * 4, PixelOrder::Bgrx, false, cfg);
        let row_stride = ((4 * 3) + 3) & !3;
        for y in 0..4usize {
            let off = BMP_HEADER_LEN + y * row_stride;
            for x in 0..4usize {
                let px = &bmp[off + x * 3..off + x * 3 + 3];
                // Linear-light 50% energy maps to sRGB 188 (vs naive sRGB 128).
                assert_eq!(px, &[188, 188, 188]);
            }
        }
    }

    #[test]
    fn downscale_2x_single_bright_pixel_stays_visible_on_dark_bg() {
        let (w, h) = (4u32, 4u32);
        let mut src = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let off = ((y * w + x) * 4) as usize;
                let v = if x % 2 == 0 && y % 2 == 0 { 255 } else { 0 };
                src[off..off + 4].copy_from_slice(&[v, v, v, 255]);
            }
        }
        let cfg = LetterboxParams {
            canvas_w: 2,
            canvas_h: 2,
            content_w: 2,
            content_h: 2,
            pad_x: 0,
            pad_y: 0,
        };
        let bmp = encode_letterbox_bmp(&src, w, h, w * 4, PixelOrder::Bgrx, false, cfg);
        // 1 white pixel in 2x2 block: linear 0.25 -> sRGB ~137 (vs old sRGB 64).
        let px = &bmp[BMP_HEADER_LEN..BMP_HEADER_LEN + 3];
        assert!(px[0] >= 130 && px[1] >= 130 && px[2] >= 130, "got {px:?}");
    }

    #[test]
    fn downscale_1_5x_area_averages_smoothly() {
        // 6x6 with alternating columns: x in {1, 3, 5} = 255, x in {0, 2, 4} = 0.
        let (w, h) = (6u32, 6u32);
        let mut src = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let off = ((y * w + x) * 4) as usize;
                let v = if x % 2 == 1 { 255 } else { 0 };
                src[off..off + 4].copy_from_slice(&[v, v, v, 255]);
            }
        }
        let cfg = LetterboxParams {
            canvas_w: 4,
            canvas_h: 4,
            content_w: 4,
            content_h: 4,
            pad_x: 0,
            pad_y: 0,
        };
        let bmp = encode_letterbox_bmp(&src, w, h, w * 4, PixelOrder::Bgrx, false, cfg);
        let row_stride = ((4 * 3) + 3) & !3;
        let off = BMP_HEADER_LEN + 3 * row_stride;
        let vals: [u8; 4] = [
            bmp[off],
            bmp[off + 3],
            bmp[off + 6],
            bmp[off + 9],
        ];
        // Linear-light 1/3 -> ~155, 2/3 -> ~213; mild unsharp keeps monotonic ordering.
        assert!(vals[0] <= vals[1] && vals[1] < vals[2] && vals[2] <= vals[3], "got {vals:?}");
        assert!(vals[0] >= 145 && vals[3] >= 205, "got {vals:?}");
    }

    #[test]
    fn unsharp_enhances_thin_line_and_preserves_flat_areas() {
        let cfg = LetterboxParams {
            canvas_w: 8,
            canvas_h: 8,
            content_w: 8,
            content_h: 8,
            pad_x: 0,
            pad_y: 0,
        };
        let row_stride = ((8 * 3) + 3) & !3;
        let mut flat = vec![64u8; BMP_HEADER_LEN + row_stride * 8];
        let flat_orig = flat.clone();
        apply_unsharp_mask(&mut flat, cfg, row_stride);
        assert_eq!(flat, flat_orig);

        let mut lined = vec![30u8; BMP_HEADER_LEN + row_stride * 8];
        let line_y = 4u32;
        let bmp_row = (cfg.canvas_h - 1 - line_y) as usize;
        for x in 0..8usize {
            let off = BMP_HEADER_LEN + bmp_row * row_stride + x * 3;
            lined[off..off + 3].copy_from_slice(&[180, 180, 180]);
        }
        apply_unsharp_mask(&mut lined, cfg, row_stride);
        let center = lined[BMP_HEADER_LEN + bmp_row * row_stride + 4 * 3];
        let adj_row = (cfg.canvas_h - 1 - (line_y - 1)) as usize;
        let adj = lined[BMP_HEADER_LEN + adj_row * row_stride + 4 * 3];
        assert!(center > 180, "expected line center sharpened > 180, got {center}");
        assert!(adj < 30, "expected adjacent pixel darkened < 30, got {adj}");
    }

    #[test]
    fn cursor_hotspot_draws_crosshair_and_clips_edges() {
        let cfg = LetterboxParams {
            canvas_w: 32,
            canvas_h: 32,
            content_w: 32,
            content_h: 28,
            pad_x: 0,
            pad_y: 0,
        };
        let row_stride = ((32 * 3) + 3) & !3;
        let mut bmp = vec![10u8; BMP_HEADER_LEN + row_stride * 32];
        draw_cursor_hotspot(&mut bmp, cfg, 16, 14);
        let get_px = |buf: &[u8], x: u32, y: u32| -> [u8; 3] {
            let r = (cfg.canvas_h - 1 - y) as usize;
            let o = BMP_HEADER_LEN + r * row_stride + x as usize * 3;
            [buf[o], buf[o + 1], buf[o + 2]]
        };
        let red = [0, 40, 255];
        let white = [255, 255, 255];
        assert_eq!(get_px(&bmp, 16, 14), white);
        for d in 1u32..=9 {
            assert_eq!(get_px(&bmp, 16 - d, 14), red);
            assert_eq!(get_px(&bmp, 16 + d, 14), red);
            assert_eq!(get_px(&bmp, 16, 14 - d), red);
            assert_eq!(get_px(&bmp, 16, 14 + d), red);
        }
        assert_eq!(get_px(&bmp, 16 + 10, 14), white);
        assert_eq!(get_px(&bmp, 16 + 5, 14 + 2), white);
        assert_eq!(get_px(&bmp, 16 + 5, 14 + 3), [10, 10, 10]);

        // Edge clipping must not panic or paint padding rows.
        draw_cursor_hotspot(&mut bmp, cfg, 0, 0);
        draw_cursor_hotspot(&mut bmp, cfg, 31, 27);
        assert_eq!(get_px(&bmp, 0, 0), white);
        assert_eq!(get_px(&bmp, 31, 27), white);
        assert_eq!(get_px(&bmp, 31, 28), [10, 10, 10]);
    }

    #[test]
    fn frame_hash_region_ignores_top_band_and_detects_active_changes() {
        let (h, stride) = (10u32, 64u32);
        let mut a = vec![0u8; (h * stride) as usize];
        let mut b = a.clone();
        // Mutate top band (row 0) — ignored when skip_top = 2.
        b[0..8].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(
            fast_frame_hash_region(&a, h, stride, false, 2, 0),
            fast_frame_hash_region(&b, h, stride, false, 2, 0)
        );
        // Same check with y_invert=true (top band sits at physical row h-1).
        let mut c = a.clone();
        let inv_top = ((h - 1) * stride) as usize;
        c[inv_top..inv_top + 8].copy_from_slice(&[9, 9, 9, 9, 9, 9, 9, 9]);
        assert_eq!(
            fast_frame_hash_region(&a, h, stride, true, 2, 0),
            fast_frame_hash_region(&c, h, stride, true, 2, 0)
        );
        // Mutate active row 5 — must change hash in both orientations.
        let mid = (5 * stride) as usize;
        a[mid..mid + 8].copy_from_slice(&[42; 8]);
        assert_ne!(
            fast_frame_hash_region(&a, h, stride, false, 2, 0),
            fast_frame_hash_region(&b, h, stride, false, 2, 0)
        );
        assert_ne!(
            fast_frame_hash_region(&a, h, stride, true, 2, 0),
            fast_frame_hash_region(&c, h, stride, true, 2, 0)
        );
    }

    #[test]
    fn shm_ring_uses_monotonic_names_and_keeps_at_most_32_files() {
        let dir = std::env::temp_dir()
            .join(format!("comp-use-shm-ring-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut ring = ShmRing::new(dir.clone()).expect("create temp ring dir");
        let mut seen = std::collections::HashSet::new();
        let mut first = PathBuf::new();
        for i in 0..50 {
            let path = ring.write(&[i as u8]).expect("write ring slot");
            if i == 0 {
                first = path.clone();
            }
            assert!(seen.insert(path), "duplicate path at index {i}");
        }
        assert_eq!(seen.len(), 50);
        assert_eq!(first.file_name().and_then(|n| n.to_str()), Some("frame_000000.bmp"));
        assert!(!first.exists(), "evicted oldest frame must be deleted");
        let remaining = fs::read_dir(&dir).unwrap().count();
        assert_eq!(remaining, 32);
        drop(ring);
        assert!(!dir.exists());
    }

    #[test]
    fn cleanup_stale_shm_dirs_removes_only_dead_pid_dirs() {
        let root = std::env::temp_dir()
            .join(format!("comp-use-stale-shm-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let dead = root.join("comp-use-bridge-100");
        let alive = root.join("comp-use-bridge-200");
        let self_dir = root.join("comp-use-bridge-300");
        let other = root.join("unrelated-dir");
        for d in [&dead, &alive, &self_dir, &other] {
            fs::create_dir_all(d).unwrap();
        }
        let removed = cleanup_stale_shm_dirs_with(&root, "comp-use-bridge-", 300, |pid| pid == 200);
        assert_eq!(removed, 1);
        assert!(!dead.exists());
        assert!(alive.exists());
        assert!(self_dir.exists());
        assert!(other.exists());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn separable_area_matches_solid_and_reference_for_5_3_and_5_4() {
        let to_lin = srgb_to_lin_lut();
        let to_srgb = lin_to_srgb_lut();
        for (src_w, src_h) in [(2560u32, 1440u32), (1920u32, 1080u32)] {
            let (dst_w, dst_h) = (1536u32, 864u32);
            let cfg = LetterboxParams::compute(src_w, src_h, dst_w, dst_h, dst_w, dst_h);
            // Solid color must remain bit-exact after fixed-point normalization.
            let mut solid = vec![0u8; (src_w * src_h * 4) as usize];
            for px in solid.chunks_exact_mut(4) {
                px.copy_from_slice(&[73, 146, 219, 255]);
            }
            let bmp = encode_letterbox_bmp(&solid, src_w, src_h, src_w * 4, PixelOrder::Bgrx, false, cfg);
            let rs = ((dst_w as usize * 3) + 3) & !3;
            let mid = BMP_HEADER_LEN + (dst_h as usize / 2) * rs + (dst_w as usize / 2) * 3;
            assert_eq!(&bmp[mid..mid + 3], &[73, 146, 219], "solid mismatch for {src_w}x{src_h}");
        }

        // Compare separable fixed-point linear area against f64 reference on a gradient pattern.
        let (sw, sh, dw, dh) = (25u32, 15u32, 15u32, 9u32);
        let mut src = vec![0u8; (sw * sh * 4) as usize];
        for y in 0..sh {
            for x in 0..sw {
                let off = ((y * sw + x) * 4) as usize;
                src[off] = ((x * 10 + y * 5) % 256) as u8;
                src[off + 1] = ((x * 3 + y * 15) % 256) as u8;
                src[off + 2] = ((x * 7 + y * 9) % 256) as u8;
                src[off + 3] = 255;
            }
        }
        let cfg = LetterboxParams::compute(sw, sh, dw, dh, dw, dh);
        let rs = ((dw as usize * 3) + 3) & !3;
        let mut out = vec![0u8; BMP_HEADER_LEN + rs * dh as usize];
        encode_area_separable::<false>(&src, sh, sw * 4, false, [0, 0, sw, sh], cfg, &mut out, rs);

        let mut max_diff = 0i32;
        for dy in 0..dh {
            let fy0 = dy as f64 * sh as f64 / dh as f64;
            let fy1 = (dy + 1) as f64 * sh as f64 / dh as f64;
            for dx in 0..dw {
                let fx0 = dx as f64 * sw as f64 / dw as f64;
                let fx1 = (dx + 1) as f64 * sw as f64 / dw as f64;
                let (mut sb, mut sg, mut sr, mut sw_tot) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                for sy in fy0.floor() as u32..(fy1.ceil() as u32).min(sh) {
                    let wy = (fy1.min((sy + 1) as f64) - fy0.max(sy as f64)).max(0.0);
                    for sx in fx0.floor() as u32..(fx1.ceil() as u32).min(sw) {
                        let wx = (fx1.min((sx + 1) as f64) - fx0.max(sx as f64)).max(0.0);
                        let w = wx * wy;
                        let off = ((sy * sw + sx) * 4) as usize;
                        sb += srgb_to_lin_val(to_lin, src[off]) as f64 * w;
                        sg += srgb_to_lin_val(to_lin, src[off + 1]) as f64 * w;
                        sr += srgb_to_lin_val(to_lin, src[off + 2]) as f64 * w;
                        sw_tot += w;
                    }
                }
                let bmp_row = (dh - 1 - dy) as usize;
                let off = BMP_HEADER_LEN + bmp_row * rs + dx as usize * 3;
                let rb = lin_to_srgb_val(to_srgb, (sb / sw_tot) as f32) as i32;
                let rg = lin_to_srgb_val(to_srgb, (sg / sw_tot) as f32) as i32;
                let rr = lin_to_srgb_val(to_srgb, (sr / sw_tot) as f32) as i32;
                max_diff = max_diff
                    .max((out[off] as i32 - rb).abs())
                    .max((out[off + 1] as i32 - rg).abs())
                    .max((out[off + 2] as i32 - rr).abs());
            }
        }
        assert!(max_diff <= 2, "separable linear area max_diff={max_diff} > 2");
    }

    #[test]
    fn bench_encode_1536x864_release_timing() {
        for (sw, sh) in [(2560u32, 1440u32), (1920u32, 1080u32)] {
            let mut src = vec![0u8; (sw * sh * 4) as usize];
            for (i, b) in src.iter_mut().enumerate() {
                *b = (i as u32).wrapping_mul(37) as u8;
            }
            let cfg = LetterboxParams::compute(sw, sh, 1536, 864, 1536, 864);
            let t0 = std::time::Instant::now();
            let iters = 5u32;
            for _ in 0..iters {
                let bmp = encode_letterbox_bmp(&src, sw, sh, sw * 4, PixelOrder::Bgrx, false, cfg);
                std::hint::black_box(bmp);
            }
            let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            println!("BENCH {sw}x{sh}->1536x864 avg={avg_ms:.2}ms");
        }
    }

    #[test]
    fn letterbox_snaps_16_9_to_full_bleed_and_pads_ultrawide() {
        let fb = LetterboxParams::compute(2560, 1440, 1344, 768, 1344, 768);
        assert_eq!((fb.content_w, fb.content_h, fb.pad_x, fb.pad_y), (1344, 768, 0, 0));
        let uw = LetterboxParams::compute(3440, 1440, 1344, 768, 1344, 768);
        assert!(uw.pad_y > 0);
    }

    #[test]
    fn encode_cshm_v2_header_and_crosshair() {
        let src = vec![20u8; 8 * 8 * 4];
        let out = encode_cshm_v2(
            &src,
            8,
            8,
            32,
            PixelOrder::Bgrx,
            false,
            (4, 4),
            77,
            Some((4, 4)),
        );
        assert_eq!(out.len(), CSHM_V2_HEADER_LEN + 8 * 8 * 4);
        assert_eq!(&out[0..4], b"CSH2");
        assert_eq!(u32::from_le_bytes(out[4..8].try_into().unwrap()), 8);
        assert_eq!(u32::from_le_bytes(out[8..12].try_into().unwrap()), 8);
        assert_eq!(u32::from_le_bytes(out[12..16].try_into().unwrap()), 32);
        assert_eq!(u32::from_le_bytes(out[16..20].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(out[20..24].try_into().unwrap()), 0);
        assert_eq!(u64::from_le_bytes(out[24..32].try_into().unwrap()), 77);
        assert_eq!(u32::from_le_bytes(out[32..36].try_into().unwrap()), 4);
        assert_eq!(u32::from_le_bytes(out[36..40].try_into().unwrap()), 4);
        // Center pixel of crosshair is white [255, 255, 255, 255]
        let off = CSHM_V2_HEADER_LEN + (4 * 8 + 4) * 4;
        assert_eq!(&out[off..off + 4], &[255, 255, 255, 255]);
    }
}
