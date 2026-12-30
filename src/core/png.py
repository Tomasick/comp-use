"""Pure-stdlib lossless 24-bit BGR BMP -> RGB PNG encoder for dataset screenshots."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

PNG_SIG = b"\x89PNG\r\n\x1a\n"
_MIN_BMP_HEADER = 30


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


def bmp_file_to_png(src: Path, dst: Path) -> int:
    """Read a BMP file, encode it to PNG atomically, and return the PNG byte count."""
    png = bmp_bytes_to_png(src.read_bytes())
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".png.tmp")
    tmp.write_bytes(png)
    tmp.replace(dst)
    return len(png)
