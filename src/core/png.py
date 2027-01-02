"""Pure-stdlib lossless 24-bit BGR BMP -> RGB PNG encoder for dataset screenshots."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

PNG_SIG = b"\x89PNG\r\n\x1a\n"
_MIN_BMP_HEADER = 30
_CSHM_V1_MAGIC = b"CSHM"
_CSHM_V2_MAGIC = b"CSH2"
_CSHM_V1_HEADER = 32
_CSHM_V2_HEADER = 40


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def _parse_bmp_header(bmp: bytes) -> tuple[int, int, int, bool]:
    if len(bmp) < _MIN_BMP_HEADER or bmp[:2] != b"BM":
        raise ValueError("input is not a valid BMP file")
    pixel_offset = struct.unpack_from("<I", bmp, 10)[0]
    width, raw_height = struct.unpack_from("<ii", bmp, 18)
    bpp = struct.unpack_from("<H", bmp, 28)[0]
    if bpp != 24:
        raise ValueError(f"only 24-bit BGR BMP is supported (got {bpp}-bit)")
    if width <= 0 or raw_height == 0:
        raise ValueError(f"invalid BMP dimensions: {width}x{raw_height}")
    return pixel_offset, width, abs(raw_height), raw_height > 0


def bmp_bytes_to_png(bmp: bytes) -> bytes:
    """Convert an uncompressed 24-bit BGR BMP byte buffer into lossless RGB PNG bytes."""
    pixel_offset, width, height, bottom_up = _parse_bmp_header(bmp)
    row_bytes = width * 3
    stride = (row_bytes + 3) & ~3
    raw = bytearray((row_bytes + 1) * height)
    rgb = bytearray(row_bytes)
    dst_stride = row_bytes + 1

    for dy in range(height):
        src_row = height - 1 - dy if bottom_up else dy
        start = pixel_offset + src_row * stride
        row = bmp[start : start + row_bytes]
        if len(row) < row_bytes:
            raise ValueError("truncated BMP pixel payload")
        rgb[0::3] = row[2:row_bytes:3]
        rgb[1::3] = row[1:row_bytes:3]
        rgb[2::3] = row[0:row_bytes:3]
        out_off = dy * dst_stride
        raw[out_off] = 0
        raw[out_off + 1 : out_off + dst_stride] = rgb

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=1)
    return (
        PNG_SIG + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")
    )


def _parse_cshm_header(data: bytes) -> tuple[int, int, int, int, int, bool, int, int]:
    magic = data[:4]
    is_v2 = magic == _CSHM_V2_MAGIC
    hdr_len = _CSHM_V2_HEADER if is_v2 else _CSHM_V1_HEADER
    if len(data) < hdr_len:
        raise ValueError("truncated CSHM header")
    width, height, stride, fmt, flags, _frame_id = struct.unpack_from("<IIIIIQ", data, 4)
    if width <= 0 or height <= 0 or fmt > 3:
        raise ValueError(f"invalid CSHM dimensions/format: {width}x{height} fmt={fmt}")
    dst_w, dst_h = struct.unpack_from("<II", data, _CSHM_V1_HEADER) if is_v2 else (0, 0)
    bpp = 4 if fmt >= 2 else 3
    min_stride = width * bpp
    eff_stride = stride if stride >= min_stride else min_stride
    return hdr_len, width, height, eff_stride, fmt, bool(flags & 1), dst_w, dst_h


def _cshm_row_to_rgb(
    row0: bytes, row1: bytes, width: int, fmt: int, dst_w: int, out_rgb: bytearray
) -> None:
    bpp = 4 if fmt >= 2 else 3
    r_idx, g_idx, b_idx = (2, 1, 0) if fmt in (1, 2) else (0, 1, 2)
    if dst_w == width:
        limit = width * bpp
        out_rgb[0::3] = row0[r_idx:limit:bpp]
        out_rgb[1::3] = row0[g_idx:limit:bpp]
        out_rgb[2::3] = row0[b_idx:limit:bpp]
        return
    max_x = width - 1
    for dx in range(dst_w):
        sx0 = (dx * width) // dst_w
        sx1 = sx0 + 1 if sx0 < max_x else max_x
        o0, o1, di = sx0 * bpp, sx1 * bpp, dx * 3
        out_rgb[di] = (
            row0[o0 + r_idx] + row0[o1 + r_idx] + row1[o0 + r_idx] + row1[o1 + r_idx]
        ) >> 2
        out_rgb[di + 1] = (
            row0[o0 + g_idx] + row0[o1 + g_idx] + row1[o0 + g_idx] + row1[o1 + g_idx]
        ) >> 2
        out_rgb[di + 2] = (
            row0[o0 + b_idx] + row0[o1 + b_idx] + row1[o0 + b_idx] + row1[o1 + b_idx]
        ) >> 2


def cshm_bytes_to_png(data: bytes) -> bytes:
    """Convert raw `CSHM`/`CSH2` frame bytes into lossless RGB PNG bytes (2x2 box downscale)."""
    hdr_len, width, height, stride, fmt, bottom_up, dst_w, dst_h = _parse_cshm_header(data)
    out_w = dst_w if dst_w > 0 else width
    out_h = dst_h if dst_h > 0 else height
    row_bytes = out_w * 3
    min_row = width * (4 if fmt >= 2 else 3)
    dst_stride = row_bytes + 1
    raw = bytearray(dst_stride * out_h)
    rgb = bytearray(row_bytes)
    for dy in range(out_h):
        sy0 = (dy * height) // out_h
        sy1 = min(sy0 + 1, height - 1)
        r0_idx = height - 1 - sy0 if bottom_up else sy0
        r1_idx = height - 1 - sy1 if bottom_up else sy1
        s0, s1 = hdr_len + r0_idx * stride, hdr_len + r1_idx * stride
        row0, row1 = data[s0 : s0 + stride], data[s1 : s1 + stride]
        if len(row0) < min_row or len(row1) < min_row:
            raise ValueError("truncated CSHM pixel payload")
        _cshm_row_to_rgb(row0, row1, width, fmt, out_w, rgb)
        off = dy * dst_stride
        raw[off] = 0
        raw[off + 1 : off + dst_stride] = rgb
    ihdr = struct.pack(">IIBBBBB", out_w, out_h, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=1)
    return (
        PNG_SIG + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")
    )


def frame_bytes_to_png(data: bytes) -> bytes:
    """Convert uncompressed BMP or `CSHM`/`CSH2` frame bytes into RGB PNG bytes."""
    if data[:4] in (_CSHM_V1_MAGIC, _CSHM_V2_MAGIC):
        return cshm_bytes_to_png(data)
    return bmp_bytes_to_png(data)


def bmp_file_to_png(src: Path, dst: Path) -> int:
    """Read a BMP or CSHM/CSH2 file, encode it to PNG atomically, and return PNG byte count."""
    png = frame_bytes_to_png(src.read_bytes())
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".png.tmp")
    tmp.write_bytes(png)
    tmp.replace(dst)
    return len(png)
