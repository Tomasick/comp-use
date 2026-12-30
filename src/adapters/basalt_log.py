"""Read-only tailer for Basalt's `~/.cache/basalt/*/engine.log` per-turn metrics."""

from __future__ import annotations

import re
import socket
from pathlib import Path
from typing import Any

from core.trace import TurnTrace, mono_ns

_EXPERT_RE = re.compile(
    r"decode expert cache hit rate:\s*(\d+(?:\.\d+)?)%\s*\((\d+)\s+hits\s*/\s*(\d+)\s+lookups\)"
)
_GRAMMAR_RE = re.compile(
    r"grammar:\s*(\d+)\s+windows checked,\s*(\d+)\s+masked resamples,.*?"
    r"(\d+(?:\.\d+)?)\s+ms in grammar code"
)
_LOAN_RE = re.compile(r"restored\s+(\d+)\s+slots")


def find_latest_engine_log(cache_root: Path | None = None) -> Path | None:
    """Locate the most recently modified Basalt `engine.log`, or `None`."""
    root = cache_root or (Path.home() / ".cache" / "basalt")
    if not root.is_dir():
        return None
    logs = sorted(
        (p for p in root.glob("*/engine.log") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return logs[0] if logs else None


def parse_engine_log_chunk(text: str) -> dict[str, Any]:
    """Extract expert cache, grammar, and slot-loan metrics from newly appended log lines."""
    stats: dict[str, Any] = {}
    for line in text.splitlines():
        if m := _EXPERT_RE.search(line):
            stats["expert_hit_pct"] = float(m.group(1))
            stats["expert_hits"] = int(m.group(2))
            stats["expert_lookups"] = int(m.group(3))
        if m := _GRAMMAR_RE.search(line):
            stats["grammar_windows"] = int(m.group(1))
            stats["grammar_resamples"] = int(m.group(2))
            stats["grammar_ms"] = float(m.group(3))
        if m := _LOAN_RE.search(line):
            stats["loan_slots"] = int(m.group(1))
    return stats


class BasaltEngineLogTailer:
    """Incrementally reads newly appended Basalt engine log lines without modifying `basalt/`."""

    def __init__(self, log_path: Path | None = None) -> None:
        self.log_path = log_path or find_latest_engine_log()
        self._offset = 0
        if self.log_path is not None and self.log_path.is_file():
            try:
                self._offset = self.log_path.stat().st_size
            except OSError:
                self._offset = 0

    def poll_turn_stats(self) -> dict[str, Any]:
        """Read bytes appended since the previous poll and return parsed engine metrics."""
        if self.log_path is None or not self.log_path.is_file():
            return {}
        try:
            size = self.log_path.stat().st_size
            if size < self._offset:
                self._offset = 0
            if size == self._offset:
                return {}
            with self.log_path.open("rb") as fh:
                fh.seek(self._offset)
                chunk = fh.read(size - self._offset)
            self._offset = size
        except OSError:
            return {}
        return parse_engine_log_chunk(chunk.decode("utf-8", errors="replace"))


def configure_tcp_nodelay(response: Any) -> bool | None:
    """Enable TCP_NODELAY on aiohttp's underlying loopback socket when accessible."""
    conn = getattr(response, "connection", None)
    transport = getattr(conn, "transport", None) if conn is not None else None
    sock = transport.get_extra_info("socket") if transport is not None else None
    if not isinstance(sock, socket.socket):
        return None
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return bool(sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY))
    except OSError:
        return None


def mark_http_sent(trace: TurnTrace | None, t_write: int, response: Any) -> None:
    """Record pre-200 OK Basalt vision+prepare span, marks, and `TCP_NODELAY` status."""
    if trace is not None:
        trace.marks["cli_req_start"] = t_write
        trace.add_span("srv_vis_prep", t_write, mono_ns() - t_write)
        trace.mark("cli_sent")
        trace.meta["tcp_nodelay"] = configure_tcp_nodelay(response)


def note_delta_arrival(
    trace: TurnTrace,
    has_text: bool,
    prev_ns: int | None,
    gaps_ms: list[float],
) -> int:
    """Record `cli_tok0`, `cli_content0`, and inter-chunk arrival gap."""
    t_now = mono_ns()
    if "cli_tok0" not in trace.marks:
        trace.marks["cli_tok0"] = t_now
    if has_text and "cli_content0" not in trace.marks:
        trace.marks["cli_content0"] = t_now
    if prev_ns is not None:
        gaps_ms.append((t_now - prev_ns) / 1e6)
    return t_now


def record_chunk_stats(trace: TurnTrace, gaps_ms: list[float]) -> None:
    """Finalize `cli_stream_done` and inter-chunk latency percentiles on `trace`."""
    trace.mark("cli_stream_done")
    trace.meta["sse_chunks"] = len(gaps_ms) + 1 if gaps_ms else 0
    if not gaps_ms:
        return
    ordered = sorted(gaps_ms)
    n = len(ordered)
    trace.meta["ichunk_p50_ms"] = round(ordered[n // 2], 2)
    trace.meta["ichunk_p95_ms"] = round(ordered[min(n - 1, int(n * 0.95))], 2)
    trace.meta["ichunk_max_ms"] = round(ordered[-1], 2)
    trace.meta["first_to_second_chunk_ms"] = round(gaps_ms[0], 2)
