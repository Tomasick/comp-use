"""OS-independent audio input source abstraction for CPU STT (Layer 1)."""

from __future__ import annotations

from typing import Protocol

SAMPLE_RATE = 16000
CHANNELS = 1
FRAME_SAMPLES = 512  # 32 ms at 16 kHz (matches Silero VAD)


class AudioSource(Protocol):
    """Streams raw 16 kHz mono signed 16-bit LE PCM chunks."""

    def start(self) -> None: ...

    def read(self, max_bytes: int = 1024) -> bytes: ...

    def stop(self) -> None: ...

    def check_error(self) -> str | None: ...
