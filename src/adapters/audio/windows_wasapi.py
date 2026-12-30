"""Windows WASAPI microphone capture via `sounddevice` with `auto_convert=True`."""

from __future__ import annotations

import contextlib
import importlib
import queue
import threading
from typing import Any

from adapters.audio.base import CHANNELS, FRAME_SAMPLES, SAMPLE_RATE


def _resolve_device(device: str | None) -> int | str | None:
    if device is None or not device.strip():
        return None
    stripped = device.strip()
    if stripped.isdigit():
        return int(stripped)
    return stripped


def _build_wasapi_settings(sd: Any, device: int | str | None) -> Any | None:
    wasapi_cls = getattr(sd, "WasapiSettings", None)
    if wasapi_cls is None:
        return None
    try:
        info = sd.query_devices(device, kind="input")
        hostapis = sd.query_hostapis()
        host_idx = int(info["hostapi"])
        host_name = str(hostapis[host_idx]["name"]).lower()
        if "wasapi" in host_name:
            return wasapi_cls(auto_convert=True)
    except Exception:
        return None
    return None


class WindowsWasapiAudioSource:
    """Streams 16 kHz mono s16le PCM from Windows WASAPI via `sounddevice.RawInputStream`."""

    def __init__(self, device: str | None = None, *, sd_module: Any | None = None) -> None:
        self._device_spec = device
        self._sd = sd_module
        self._stream: Any | None = None
        self._queue: queue.Queue[bytes | None] = queue.Queue(maxsize=128)
        self._stop = threading.Event()
        self._error: str | None = None

    def start(self) -> None:
        self._stop.clear()
        self._error = None
        sd = self._sd if self._sd is not None else importlib.import_module("sounddevice")
        device = _resolve_device(self._device_spec)
        extra = _build_wasapi_settings(sd, device)

        def _callback(indata: Any, _frames: int, _time_info: Any, status: Any) -> None:
            if status:
                self._error = str(status)
            chunk = bytes(indata)
            try:
                self._queue.put_nowait(chunk)
            except queue.Full:
                with contextlib.suppress(queue.Empty):
                    self._queue.get_nowait()
                with contextlib.suppress(queue.Full):
                    self._queue.put_nowait(chunk)

        kwargs: dict[str, Any] = {
            "samplerate": SAMPLE_RATE,
            "channels": CHANNELS,
            "dtype": "int16",
            "blocksize": FRAME_SAMPLES,
            "device": device,
            "callback": _callback,
        }
        if extra is not None:
            kwargs["extra_settings"] = extra
        stream = sd.RawInputStream(**kwargs)
        stream.start()
        self._stream = stream

    def read(self, max_bytes: int = 1024) -> bytes:
        del max_bytes
        while not self._stop.is_set():
            try:
                chunk = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            return b"" if chunk is None else chunk
        return b""

    def check_error(self) -> str | None:
        return self._error

    def stop(self) -> None:
        self._stop.set()
        with contextlib.suppress(queue.Full):
            self._queue.put_nowait(None)
        stream = self._stream
        self._stream = None
        if stream is not None:
            with contextlib.suppress(Exception):
                stream.stop()
            with contextlib.suppress(Exception):
                stream.close()
