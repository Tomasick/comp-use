//! Fast uncompressed 24-bit BGR BMP letterbox encoder with a monotonic ring buffer.

use std::fs::{self, File};
use std::io::Write;
use std::path::PathBuf;
use std::sync::OnceLock;

pub const BMP_HEADER_LEN: usize = 54;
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
            *slot = if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) };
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
            let s = if v <= 0.0031308 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
            *slot = (s * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        lut
    })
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
    /// Little-endian `[B, G, R, X]` (Wayland `Xrgb8888`, DXGI `B8G8R8A8_UNORM`, Win32 GDI).
    Bgrx,
    /// Little-endian `[R, G, B, X]` (Wayland `Xbgr8888` / `Abgr8888`).
    Rgbx,
}

#[inline]
pub fn read_bgr(src: &[u8], offset: usize, order: PixelOrder) -> (u8, u8, u8) {
    match order {
        PixelOrder::Bgrx => (src[offset], src[offset + 1], src[offset + 2]),
        PixelOrder::Rgbx => (src[offset + 2], src[offset + 1], src[offset]),
    }
}

pub fn write_header(buf: &mut [u8], width: u32, height: u32, row_stride: usize) {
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

pub fn resize_mode_name(src_w: u32, src_h: u32, box_cfg: LetterboxParams) -> &'static str {
    if src_w == box_cfg.content_w * 2 && src_h == box_cfg.content_h * 2 {
        "box2x2_linear"
    } else if src_w == box_cfg.content_w && src_h == box_cfg.content_h {
        "exact_copy"
    } else {
        "bilinear_fixed"
    }
}

/// 16x9 tile grid used to measure localized screen change ratio (`changed_pct`).
pub const TILE_COLS: usize = 16;
pub const TILE_ROWS: usize = 9;
pub const TILE_COUNT: usize = TILE_COLS * TILE_ROWS;

/// Per-tile 64-bit FNV-1a hashes over `[skip_top, src_h - skip_bottom)` sampled every 4th pixel.
pub fn fast_tile_hashes(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    src_stride: u32,
    y_invert: bool,
    skip_top: u32,
    skip_bottom: u32,
) -> [u64; TILE_COUNT] {
    let mut tiles = [0xcbf2_9ce4_8422_2325u64; TILE_COUNT];
    let row_end = src_h.saturating_sub(skip_bottom);
    let row_start = skip_top.min(row_end);
    if src_w == 0 || row_end <= row_start {
        return tiles;
    }
    let active_h = (row_end - row_start) as usize;
    let w = src_w as usize;
    let stride = src_stride as usize;
    for y in row_start..row_end {
        let ty = (((y - row_start) as usize) * TILE_ROWS) / active_h;
        let raw_y = if y_invert { (src_h - 1 - y) as usize } else { y as usize };
        let row_off = raw_y * stride;
        let mut px_x = 0usize;
        while px_x < w {
            let off = row_off + px_x * 4;
            if off + 4 <= src.len() {
                let tx = (px_x * TILE_COLS) / w;
                let idx = ty * TILE_COLS + tx;
                let px = u32::from_le_bytes([src[off], src[off + 1], src[off + 2], 0]);
                tiles[idx] ^= px as u64;
                tiles[idx] = tiles[idx].wrapping_mul(0x0000_0100_0000_01b3);
            }
            px_x += 4;
        }
    }
    tiles
}

/// Fraction of tiles (`0.0 ..= 1.0`) whose hash changed between `prev` and `curr`.
pub fn tile_diff_ratio(prev: &[u64; TILE_COUNT], curr: &[u64; TILE_COUNT]) -> f32 {
    let diff = prev.iter().zip(curr.iter()).filter(|(a, b)| a != b).count();
    diff as f32 / TILE_COUNT as f32
}

/// 64-bit FNV-1a hash over rows in `[skip_top, src_h - skip_bottom)` sampled every 4th pixel.
pub fn fast_frame_hash_region(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    src_stride: u32,
    skip_top: u32,
    skip_bottom: u32,
) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let stride = src_stride as usize;
    let row_end = src_h.saturating_sub(skip_bottom);
    let row_start = skip_top.min(row_end);
    let x_bytes = (src_w as usize) * 4;
    for y in row_start..row_end {
        let base = (y as usize) * stride;
        let mut x = 0usize;
        while x + 4 <= x_bytes {
            let off = base + x;
            if off + 4 <= src.len() {
                let px = u32::from_le_bytes([src[off], src[off + 1], src[off + 2], 0]);
                hash ^= px as u64;
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
            x += 16;
        }
    }
    hash
}

/// Encode raw `Bgrx`/`Rgbx` pixels into a clean bottom-up 24-bit BGR BMP buffer.
pub fn encode_letterbox_bmp(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    src_stride: u32,
    order: PixelOrder,
    box_cfg: LetterboxParams,
    out: &mut Vec<u8>,
) {
    let row_stride = ((box_cfg.canvas_w as usize) * 3 + 3) & !3;
    let total = BMP_HEADER_LEN + row_stride * (box_cfg.canvas_h as usize);
    out.clear();
    out.resize(total, 0);
    write_header(out, box_cfg.canvas_w, box_cfg.canvas_h, row_stride);

    let to_lin = srgb_to_lin_u16_lut();
    let to_srgb = lin_to_srgb_lut();
    let s_stride = src_stride as usize;
    let cw = box_cfg.content_w;
    let ch = box_cfg.content_h;
    let mode = resize_mode_name(src_w, src_h, box_cfg);

    for dy in 0..ch {
        let dst_y = (box_cfg.canvas_h - 1 - (box_cfg.pad_y + dy)) as usize;
        let dst_row = BMP_HEADER_LEN + dst_y * row_stride + (box_cfg.pad_x as usize) * 3;
        if mode == "exact_copy" {
            let src_row = (dy as usize) * s_stride;
            for dx in 0..cw {
                let (b, g, r) = read_bgr(src, src_row + (dx as usize) * 4, order);
                let p = dst_row + (dx as usize) * 3;
                out[p] = b;
                out[p + 1] = g;
                out[p + 2] = r;
            }
            continue;
        }
        if mode == "box2x2_linear" {
            let y0 = (dy as usize) * 2 * s_stride;
            let y1 = y0 + s_stride;
            for dx in 0..cw {
                let xo = (dx as usize) * 8;
                let (b0, g0, r0) = read_bgr(src, y0 + xo, order);
                let (b1, g1, r1) = read_bgr(src, y0 + xo + 4, order);
                let (b2, g2, r2) = read_bgr(src, y1 + xo, order);
                let (b3, g3, r3) = read_bgr(src, y1 + xo + 4, order);
                let avg = |a: u8, b: u8, c: u8, d: u8| -> u8 {
                    let sum = to_lin[a as usize] as usize
                        + to_lin[b as usize] as usize
                        + to_lin[c as usize] as usize
                        + to_lin[d as usize] as usize;
                    to_srgb[((sum + 2) >> 2).min(LIN_LUT_MAX)]
                };
                let p = dst_row + (dx as usize) * 3;
                out[p] = avg(b0, b1, b2, b3);
                out[p + 1] = avg(g0, g1, g2, g3);
                out[p + 2] = avg(r0, r1, r2, r3);
            }
            continue;
        }
        let fy = ((dy as u64) * ((src_h.saturating_sub(1)) as u64) * 256) / (ch.saturating_sub(1).max(1) as u64);
        let sy0 = (fy >> 8) as usize;
        let sy1 = (sy0 + 1).min(src_h.saturating_sub(1) as usize);
        let wy = (fy & 255) as u64;
        let iwy = 256 - wy;
        for dx in 0..cw {
            let fx = ((dx as u64) * ((src_w.saturating_sub(1)) as u64) * 256) / (cw.saturating_sub(1).max(1) as u64);
            let sx0 = (fx >> 8) as usize;
            let sx1 = (sx0 + 1).min(src_w.saturating_sub(1) as usize);
            let wx = (fx & 255) as u64;
            let iwx = 256 - wx;
            let (b00, g00, r00) = read_bgr(src, sy0 * s_stride + sx0 * 4, order);
            let (b10, g10, r10) = read_bgr(src, sy0 * s_stride + sx1 * 4, order);
            let (b01, g01, r01) = read_bgr(src, sy1 * s_stride + sx0 * 4, order);
            let (b11, g11, r11) = read_bgr(src, sy1 * s_stride + sx1 * 4, order);
            let mix = |a: u8, b: u8, c: u8, d: u8| -> u8 {
                let top = a as u64 * iwx + b as u64 * wx;
                let bot = c as u64 * iwx + d as u64 * wx;
                ((top * iwy + bot * wy + 32768) >> 16).min(255) as u8
            };
            let p = dst_row + (dx as usize) * 3;
            out[p] = mix(b00, b10, b01, b11);
            out[p + 1] = mix(g00, g10, g01, g11);
            out[p + 2] = mix(r00, r10, r01, r11);
        }
    }
}

#[inline]
fn set_bmp_pixel(out: &mut [u8], width: u32, height: u32, row_stride: usize, x: i32, y: i32, bgr: (u8, u8, u8)) {
    if x < 0 || y < 0 || x >= width as i32 || y >= height as i32 {
        return;
    }
    let dst_y = (height - 1 - y as u32) as usize;
    let p = BMP_HEADER_LEN + dst_y * row_stride + (x as usize) * 3;
    if p + 3 <= out.len() {
        out[p] = bgr.0;
        out[p + 1] = bgr.1;
        out[p + 2] = bgr.2;
    }
}

/// Draw a high-contrast 19x19 bright red crosshair (`+`) with a crisp white outline and center pixel.
pub fn draw_cursor_hotspot(out: &mut [u8], width: u32, height: u32, cx: u32, cy: u32) {
    let row_stride = ((width as usize) * 3 + 3) & !3;
    let (ix, iy) = (cx as i32, cy as i32);
    for d in -10i32..=10 {
        for off in -2i32..=2 {
            set_bmp_pixel(out, width, height, row_stride, ix + d, iy + off, (255, 255, 255));
            set_bmp_pixel(out, width, height, row_stride, ix + off, iy + d, (255, 255, 255));
        }
    }
    for d in -9i32..=9 {
        for off in -1i32..=1 {
            set_bmp_pixel(out, width, height, row_stride, ix + d, iy + off, (0, 40, 255));
            set_bmp_pixel(out, width, height, row_stride, ix + off, iy + d, (0, 40, 255));
        }
    }
    set_bmp_pixel(out, width, height, row_stride, ix, iy, (255, 255, 255));
}

/// Dense per-pixel FNV-1a hash over the clamped square `[cx-r..=cx+r, cy-r..=cy+r]`.
/// Ignores the alpha byte and respects `y_invert`.
#[allow(clippy::too_many_arguments)]
pub fn fast_roi_hash(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    src_stride: u32,
    y_invert: bool,
    cx: i32,
    cy: i32,
    radius: u32,
) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    if src_w == 0 || src_h == 0 || src_stride == 0 {
        return hash;
    }
    let max_x = src_w as i32 - 1;
    let max_y = src_h as i32 - 1;
    let r = radius as i32;
    let x0 = cx.saturating_sub(r).clamp(0, max_x) as usize;
    let x1 = cx.saturating_add(r).clamp(0, max_x) as usize;
    let y0 = cy.saturating_sub(r).clamp(0, max_y) as usize;
    let y1 = cy.saturating_add(r).clamp(0, max_y) as usize;
    let stride = src_stride as usize;
    for y in y0..=y1 {
        let ry = if y_invert { max_y as usize - y } else { y };
        let row = ry * stride;
        for x in x0..=x1 {
            let off = row + x * 4;
            if off + 3 <= src.len() {
                let px = u32::from_le_bytes([src[off], src[off + 1], src[off + 2], 0]);
                hash ^= px as u64;
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
    }
    hash
}

/// Encode raw `Bgrx`/`Rgbx` pixels into a compact thumbnail BMP (`tw x th`) with optional cursor.
#[allow(clippy::too_many_arguments)]
pub fn encode_thumb_bmp(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    src_stride: u32,
    order: PixelOrder,
    tw: u32,
    th: u32,
    cursor_canvas: Option<(u32, u32)>,
    out: &mut Vec<u8>,
) {
    let box_cfg = LetterboxParams::compute(src_w, src_h, tw, th, tw, th);
    encode_letterbox_bmp(src, src_w, src_h, src_stride, order, box_cfg, out);
    if let Some((cx, cy)) = cursor_canvas {
        draw_cursor_hotspot_small(out, tw, th, cx, cy);
    }
}

/// Draw a compact 5px-radius red crosshair (`+`) with a white halo for history thumbnails.
pub fn draw_cursor_hotspot_small(out: &mut [u8], width: u32, height: u32, cx: u32, cy: u32) {
    let row_stride = ((width as usize) * 3 + 3) & !3;
    let (ix, iy) = (cx as i32, cy as i32);
    for d in -6i32..=6 {
        for off in -1i32..=1 {
            set_bmp_pixel(out, width, height, row_stride, ix + d, iy + off, (255, 255, 255));
            set_bmp_pixel(out, width, height, row_stride, ix + off, iy + d, (255, 255, 255));
        }
    }
    for d in -5i32..=5 {
        set_bmp_pixel(out, width, height, row_stride, ix + d, iy, (0, 40, 255));
        set_bmp_pixel(out, width, height, row_stride, ix, iy + d, (0, 40, 255));
    }
    set_bmp_pixel(out, width, height, row_stride, ix, iy, (255, 255, 255));
}

/// Monotonic 32-slot BMP ring buffer backing zero-copy local Basalt reads.
pub struct FrameRing {
    dir: PathBuf,
    prefix: &'static str,
    seq: u64,
    cleanup_dir: bool,
}

pub type ShmRing = FrameRing;

impl FrameRing {
    pub fn new(dir: PathBuf) -> Result<Self, String> {
        Self::with_prefix(dir, "frame", true)
    }

    pub fn with_prefix(dir: PathBuf, prefix: &'static str, cleanup_dir: bool) -> Result<Self, String> {
        fs::create_dir_all(&dir).map_err(|e| format!("create frame ring dir {}: {e}", dir.display()))?;
        Ok(Self { dir, prefix, seq: 0, cleanup_dir })
    }

    pub fn dir(&self) -> &PathBuf {
        &self.dir
    }

    pub fn write(&mut self, bytes: &[u8]) -> Result<String, String> {
        let idx = self.seq;
        self.seq = self.seq.wrapping_add(1);
        let path = self.dir.join(format!("{}_{idx:06}.bmp", self.prefix));
        let mut file = File::create(&path).map_err(|e| format!("create {}: {e}", path.display()))?;
        file.write_all(bytes).map_err(|e| format!("write {}: {e}", path.display()))?;
        if idx >= RING_SLOTS {
            let old = self.dir.join(format!("{}_{:06}.bmp", self.prefix, idx - RING_SLOTS));
            let _ = fs::remove_file(old);
        }
        Ok(path.to_string_lossy().into_owned())
    }
}

impl Drop for FrameRing {
    fn drop(&mut self) {
        if self.cleanup_dir {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_exact_copy_and_hash_detects_change() {
        let src = vec![0x20u8, 0x40, 0x80, 0xFF].repeat(4 * 4);
        let box_cfg = LetterboxParams::compute(4, 4, 4, 4, 4, 4);
        let mut out = Vec::new();
        encode_letterbox_bmp(&src, 4, 4, 16, PixelOrder::Bgrx, box_cfg, &mut out);
        assert_eq!(&out[0..2], b"BM");
        assert_eq!(out.len(), BMP_HEADER_LEN + 12 * 4);
        let h1 = fast_frame_hash_region(&src, 4, 4, 16, 0, 0);
        let mut changed = src.clone();
        changed[0] = 0x99;
        let h2 = fast_frame_hash_region(&changed, 4, 4, 16, 0, 0);
        assert_ne!(h1, h2);
    }

    #[test]
    fn frame_ring_writes_and_cleans_up() {
        let dir = std::env::temp_dir().join(format!("comp-use-ring-test-{}", std::process::id()));
        let mut ring = FrameRing::new(dir.clone()).unwrap();
        let mut thumb_ring = FrameRing::with_prefix(dir.clone(), "thumb", false).unwrap();
        let p = PathBuf::from(ring.write(b"BMtest").unwrap());
        let tp = PathBuf::from(thumb_ring.write(b"BMthumb").unwrap());
        assert!(p.is_file());
        assert!(tp.is_file());
        assert!(tp.file_name().unwrap().to_string_lossy().starts_with("thumb_"));
        drop(thumb_ring);
        assert!(dir.exists());
        drop(ring);
        assert!(!dir.exists());
    }

    #[test]
    fn fast_roi_hash_tracks_inside_and_ignores_outside_and_handles_invert() {
        let (w, h) = (10u32, 10u32);
        let stride = w * 4;
        let src = vec![10u8; (stride * h) as usize];
        let base = fast_roi_hash(&src, w, h, stride, false, 5, 5, 1);

        let mut inside = src.clone();
        inside[(5 * stride + 5 * 4) as usize] = 250;
        assert_ne!(base, fast_roi_hash(&inside, w, h, stride, false, 5, 5, 1));

        let mut outside = src.clone();
        outside[0] = 250;
        assert_eq!(base, fast_roi_hash(&outside, w, h, stride, false, 5, 5, 1));

        // Alpha byte change is ignored.
        let mut alpha_only = src.clone();
        alpha_only[(5 * stride + 5 * 4 + 3) as usize] = 250;
        assert_eq!(base, fast_roi_hash(&alpha_only, w, h, stride, false, 5, 5, 1));

        // Edge clamping and y_invert.
        let edge_base = fast_roi_hash(&src, w, h, stride, true, 0, 0, 4);
        let mut edge_mod = src.clone();
        // Logical y=0 with y_invert=true maps to row h-1=9.
        edge_mod[((h - 1) * stride) as usize] = 200;
        assert_ne!(edge_base, fast_roi_hash(&edge_mod, w, h, stride, true, 0, 0, 4));
    }

    #[test]
    fn encode_thumb_bmp_produces_512x288_valid_bmp() {
        let src = vec![0x30u8, 0x60, 0x90, 0xFF].repeat(64 * 36);
        let mut out = Vec::new();
        encode_thumb_bmp(&src, 64, 36, 64 * 4, PixelOrder::Bgrx, 512, 288, Some((256, 144)), &mut out);
        assert_eq!(&out[0..2], b"BM");
        let w = i32::from_le_bytes(out[18..22].try_into().unwrap());
        let h = i32::from_le_bytes(out[22..26].try_into().unwrap());
        assert_eq!((w, h), (512, 288));
        assert_eq!(out.len(), BMP_HEADER_LEN + 512 * 3 * 288);
    }

    #[test]
    fn draw_cursor_hotspot_paints_white_outline_red_core_and_clips() {
        let (w, h) = (32u32, 24u32);
        let stride = ((w as usize) * 3 + 3) & !3;
        let mut bmp = vec![10u8; BMP_HEADER_LEN + stride * h as usize];
        draw_cursor_hotspot(&mut bmp, w, h, 16, 12);
        let get_px = |buf: &[u8], x: u32, y: u32| -> [u8; 3] {
            let r = (h - 1 - y) as usize;
            let o = BMP_HEADER_LEN + r * stride + x as usize * 3;
            [buf[o], buf[o + 1], buf[o + 2]]
        };
        assert_eq!(get_px(&bmp, 16, 12), [255, 255, 255]);
        assert_eq!(get_px(&bmp, 16 + 9, 12), [0, 40, 255]);
        assert_eq!(get_px(&bmp, 16, 12 - 9), [0, 40, 255]);
        assert_eq!(get_px(&bmp, 16 + 10, 12), [255, 255, 255]);
        assert_eq!(get_px(&bmp, 16 + 5, 12 + 2), [255, 255, 255]);
        assert_eq!(get_px(&bmp, 16 + 5, 12 + 3), [10, 10, 10]);
        draw_cursor_hotspot(&mut bmp, w, h, 0, 0);
        assert_eq!(get_px(&bmp, 0, 0), [255, 255, 255]);
        assert_eq!(get_px(&bmp, 4, 0), [0, 40, 255]);
    }

    #[test]
    fn fast_tile_hashes_measures_localized_change_and_insets() {
        let (w, h) = (64u32, 36u32);
        let stride = w * 4;
        let src = vec![0x10u8; (h * stride) as usize];
        let base = fast_tile_hashes(&src, w, h, stride, false, 0, 0);
        assert_eq!(tile_diff_ratio(&base, &base), 0.0);

        let mut one = src.clone();
        one[0] = 0x99;
        let t_one = fast_tile_hashes(&one, w, h, stride, false, 0, 0);
        let expected = 1.0 / TILE_COUNT as f32;
        assert!((tile_diff_ratio(&base, &t_one) - expected).abs() < 1e-6);

        let base_skip = fast_tile_hashes(&src, w, h, stride, false, 4, 0);
        let t_skip = fast_tile_hashes(&one, w, h, stride, false, 4, 0);
        assert_eq!(tile_diff_ratio(&base_skip, &t_skip), 0.0);

        let all = vec![0x77u8; (h * stride) as usize];
        let t_all = fast_tile_hashes(&all, w, h, stride, false, 0, 0);
        assert_eq!(tile_diff_ratio(&base, &t_all), 1.0);

        let mut inv = src.clone();
        inv[((h - 1) * stride) as usize] = 0x99;
        let inv_base = fast_tile_hashes(&src, w, h, stride, true, 0, 0);
        let inv_one = fast_tile_hashes(&inv, w, h, stride, true, 0, 0);
        assert!((tile_diff_ratio(&inv_base, &inv_one) - expected).abs() < 1e-6);
    }

    #[test]
    fn letterbox_snaps_16_9_to_full_bleed_and_pads_ultrawide() {
        let fb = LetterboxParams::compute(2560, 1440, 1344, 768, 1344, 768);
        assert_eq!((fb.content_w, fb.content_h, fb.pad_x, fb.pad_y), (1344, 768, 0, 0));
        let uw = LetterboxParams::compute(3440, 1440, 1344, 768, 1344, 768);
        assert!(uw.pad_y > 0);
    }
}
