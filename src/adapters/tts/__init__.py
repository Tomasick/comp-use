"""Optional local CPU-only OmniVoice and OpenAI-compatible HTTP TTS adapters (Layer 1)."""

from __future__ import annotations

from pathlib import Path

from adapters.tts.config import (
    VALID_TTS_BACKENDS,
    TtsConfig,
    default_tts_config,
    format_tts_config,
    parse_tts_config,
    validate_tts_config,
)
from adapters.tts.http_client import OpenAiHttpTtsClient
from adapters.tts.player import AudioPlayerPort, SubprocessAudioPlayer, detect_pcm_player_cmd
from adapters.tts.service import AsyncTtsService
from adapters.tts.supertonic_client import SupertonicClient
from adapters.tts.worker_client import OmniVoiceWorkerClient, TtsBackendPort


def create_tts_backend(cfg: TtsConfig, *, log_path: Path | None = None) -> TtsBackendPort:
    """Construct the configured streaming PCM synthesis backend."""
    if cfg.backend == "openai_http":
        return OpenAiHttpTtsClient(cfg)
    if cfg.backend == "supertonic":
        return SupertonicClient(cfg)
    return OmniVoiceWorkerClient(cfg, log_path=log_path)


def create_tts_service(
    cfg: TtsConfig, *, language: str = "ru", log_path: Path | None = None
) -> AsyncTtsService:
    """Construct an `AsyncTtsService` wired to the configured backend and PCM player."""
    backend = create_tts_backend(cfg, log_path=log_path)
    player = SubprocessAudioPlayer(device=cfg.audio_device)
    return AsyncTtsService(
        backend,
        player,
        language=language,
        stream_sentences=cfg.stream_sentences,
        normalize_numbers=cfg.normalize_numbers,
    )


__all__ = [
    "VALID_TTS_BACKENDS",
    "AsyncTtsService",
    "AudioPlayerPort",
    "OmniVoiceWorkerClient",
    "OpenAiHttpTtsClient",
    "SubprocessAudioPlayer",
    "SupertonicClient",
    "TtsBackendPort",
    "TtsConfig",
    "create_tts_backend",
    "create_tts_service",
    "default_tts_config",
    "detect_pcm_player_cmd",
    "format_tts_config",
    "parse_tts_config",
    "validate_tts_config",
]
