"""Unit tests for pure-stdlib PNG encoding, monotonic tracing, GC tracking, and Perfetto."""

from __future__ import annotations

import gc
import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

from adapters.perfetto import export_perfetto
from core.png import PNG_SIG, bmp_bytes_to_png, bmp_file_to_png
from core.trace import (
    TurnTrace,
    format_live_trace,
    mono_ns,
    summarize_turn,
)
from engine.gc_tracker import GcPauseTracker


def _make_bmp(width: int, height: int, rgb_pixels: list[tuple[int, int, int]]) -> bytes:
    """Build an uncompressed 24-bit BGR BMP (bottom-up if height > 0, else top-down)."""
    h_abs = abs(height)
    stride = (width * 3 + 3) & ~3
    image_size = stride * h_abs
    file_size = 54 + image_size
    buf = bytearray(file_size)
    buf[0:2] = b"BM"
    struct.pack_into("<I", buf, 2, file_size)
    struct.pack_into("<I", buf, 10, 54)
    struct.pack_into("<I", buf, 14, 40)
    struct.pack_into("<ii", buf, 18, width, height)
    struct.pack_into("<HH", buf, 26, 1, 24)
    struct.pack_into("<I", buf, 34, image_size)
    bottom_up = height > 0
    for y in range(h_abs):
        dst_y = h_abs - 1 - y if bottom_up else y
        row_off = 54 + dst_y * stride
        for x in range(width):
            r, g, b = rgb_pixels[y * width + x]
            buf[row_off + x * 3 : row_off + x * 3 + 3] = bytes((b, g, r))
    return bytes(buf)


def _decode_png_rgb(png: bytes) -> tuple[int, int, bytes]:
    assert png.startswith(PNG_SIG)
    pos = len(PNG_SIG)
    w = h = 0
    idat = bytearray()
    while pos < len(png):
        length = struct.unpack_from(">I", png, pos)[0]
        tag = png[pos + 4 : pos + 8]
        payload = png[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            w, h = struct.unpack_from(">II", payload, 0)
        elif tag == b"IDAT":
            idat.extend(payload)
    raw = zlib.decompress(bytes(idat))
    out = bytearray()
    stride = w * 3 + 1
    for y in range(h):
        assert raw[y * stride] == 0
        out.extend(raw[y * stride + 1 : (y + 1) * stride])
    return w, h, bytes(out)


class TraceAndPngTest(unittest.TestCase):
    def test_bmp_to_png_roundtrip_bottom_up_and_top_down(self) -> None:
        pixels = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (12, 34, 56)]
        expected = bytes(c for px in pixels for c in px)
        for h in (2, -2):
            bmp = _make_bmp(2, h, pixels)
            png = bmp_bytes_to_png(bmp)
            w_out, h_out, rgb = _decode_png_rgb(png)
            self.assertEqual((w_out, h_out, rgb), (2, 2, expected))

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.bmp"
            dst = Path(tmp) / "out.png"
            src.write_bytes(_make_bmp(2, 2, pixels))
            size = bmp_file_to_png(src, dst)
            self.assertEqual(size, dst.stat().st_size)

    def _sample_trace(self) -> TurnTrace:
        t0 = mono_ns()
        tr = TurnTrace(turn_id="T001")
        tr.marks = {
            "turn_start": t0,
            "cli_req_start": t0 + 14_500_000,
            "cli_sent": t0 + 34_500_000,
            "cli_tok0": t0 + 115_000_000,
            "cli_content0": t0 + 165_000_000,
            "action_parsed": t0 + 195_000_000,
            "exec_done": t0 + 215_000_000,
            "cli_stream_done": t0 + 225_000_000,
        }
        tr.add_span("cap_total", t0, 14_000_000)
        tr.add_span("cap_grab", t0, 9_000_000, proc="bridge")
        tr.add_span("img_transform_encode", t0 + 9_000_000, 4_000_000, proc="bridge")
        tr.add_span("cap_hypr_meta", t0 + 13_000_000, 500_000, proc="bridge")
        tr.add_span("req_json_pack", t0 + 14_000_000, 500_000)
        tr.add_span("srv_vis_prep", t0 + 14_500_000, 20_000_000)
        tr.add_span("exec_coord_map", t0 + 195_000_000, 200_000)
        tr.add_span("exec_os_input", t0 + 195_200_000, 19_000_000, proc="bridge")
        tr.meta = {
            "prompt_ms": 60.0,
            "cache_n": 1000,
            "prompt_n": 950,
            "n_vis_tokens": 920,
            "n_txt_tokens": 30,
            "completion_tokens": 12,
            "reasoning_tokens": 8,
            "draft_n": 10,
            "draft_n_accepted": 6,
            "expert_hit_pct": 91.5,
            "grammar_ms": 1.2,
            "ichunk_max_ms": 14.0,
        }
        return tr

    def test_turn_trace_summary_and_live_line(self) -> None:
        tr = self._sample_trace()
        tr.add_span("preencode_wait", 10_000_000, 12_000_000)
        summary = summarize_turn(tr)
        self.assertEqual(summary["ttfa_ms"], 215.0)
        self.assertEqual(summary["preenc_ms"], 12.0)
        self.assertEqual(summary["srv_vis_prep_ms"], 20.0)
        self.assertEqual(summary["post_200_ms"], 20.5)
        self.assertEqual(summary["pre_vis_srv_ms"], 40.5)
        self.assertEqual(summary["think_ms"], 50.0)
        self.assertEqual(summary["ril_ms"], 30.0)
        self.assertAlmostEqual(summary["unaccounted_ms"], -11.2, places=1)
        line = format_live_trace(tr, summary)
        self.assertIn("[T001] TTFA=215.0ms", line)
        self.assertIn("pre=12.0", line)
        self.assertIn("hit=1000/1950", line)
        self.assertIn("exp=91.5%", line)
        self.assertIn("draft=6/10", line)
        self.assertNotIn("CAP!", line)
        tr.meta["thinking_wrapped"] = True
        self.assertIn("8t,CAP!", format_live_trace(tr, summary))

    def test_csh2_to_png_roundtrip(self) -> None:
        import struct

        from core.png import PNG_SIG, frame_bytes_to_png

        hdr = struct.pack("<IIIIIIQII", 0x32485343, 4, 4, 16, 2, 0, 1, 2, 2)
        px = bytes([10, 20, 240, 255] * 16)
        png = frame_bytes_to_png(hdr + px)
        self.assertTrue(png.startswith(PNG_SIG))
        w, h = struct.unpack_from(">II", png, 16)
        self.assertEqual((w, h), (2, 2))

    def test_gc_tracker_and_perfetto_export(self) -> None:
        tr = self._sample_trace()
        tr.meta["summary"] = summarize_turn(tr)
        tracker = GcPauseTracker()
        tracker.begin_turn(tr)
        try:
            gc.collect()
        finally:
            stats = tracker.end_turn()
            tracker.stop()
        self.assertGreaterEqual(stats["gc_gen2"], 1)
        self.assertTrue(any(s["name"] == "python_gc" for s in tr.spans))

        with tempfile.TemporaryDirectory() as tmp:
            jpath = Path(tmp) / "trace.jsonl"
            ppath = Path(tmp) / "perfetto.json"
            jpath.write_text(json.dumps(tr.to_dict()) + "\n", encoding="utf-8")
            count = export_perfetto(jpath, ppath)
            self.assertGreaterEqual(count, len(tr.spans) + 3)
            data = json.loads(ppath.read_text(encoding="utf-8"))
            self.assertEqual(
                {e["pid"] for e in data["traceEvents"]}, {"client", "bridge", "basalt"}
            )


if __name__ == "__main__":
    unittest.main()
