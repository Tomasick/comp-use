"""Cross-platform `AudioSource` factory (Layer 1)."""

from __future__ import annotations

import sys
from pathlib import Path

from adapters.audio.base import AudioSource
from adapters.audio.subprocess_source import (
    SubprocessAudioSource,
    build_ffmpeg_cmd,
    build_parec_cmd,
)
from adapters.audio.windows_wasapi import WindowsWasapiAudioSource


def create_audio_source(
    audio_path: Path | None = None,
    source: str | None = None,
    *,
    platform: str | None = None,
) -> AudioSource:
    """Create the appropriate PCM audio source for file mode, Windows WASAPI, or Linux `parec`."""
    if audio_path is not None:
        return SubprocessAudioSource(build_ffmpeg_cmd(audio_path), check_exit=False)
    plat = platform if platform is not None else sys.platform
    if plat == "win32":
        return WindowsWasapiAudioSource(device=source)
    return SubprocessAudioSource(build_parec_cmd(source), check_exit=True)
