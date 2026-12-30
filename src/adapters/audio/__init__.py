"""Cross-platform PCM audio sources for CPU STT (Layer 1)."""

from adapters.audio.base import CHANNELS, FRAME_SAMPLES, SAMPLE_RATE, AudioSource
from adapters.audio.factory import create_audio_source
from adapters.audio.subprocess_source import (
    SubprocessAudioSource,
    build_ffmpeg_cmd,
    build_parec_cmd,
)
from adapters.audio.windows_wasapi import WindowsWasapiAudioSource

__all__ = [
    "CHANNELS",
    "FRAME_SAMPLES",
    "SAMPLE_RATE",
    "AudioSource",
    "SubprocessAudioSource",
    "WindowsWasapiAudioSource",
    "build_ffmpeg_cmd",
    "build_parec_cmd",
    "create_audio_source",
]
