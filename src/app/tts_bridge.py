"""Connects `AgentSession` HUD events and barge-in interrupts to `AsyncTtsService` (Layer 3)."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

from adapters.tts import AsyncTtsService, TtsConfig, create_tts_service
from core.hud_protocol import (
    HudEvent,
    HudLlmDeltaEvent,
    HudSessionResetEvent,
    HudStateEvent,
    HudTaskResultEvent,
)
from engine.ports import SessionHooks


class TtsBridge:
    """Thread-safe adapter wiring HUD speech events and interrupts into `AsyncTtsService`."""

    def __init__(self, service: AsyncTtsService, loop: asyncio.AbstractEventLoop) -> None:
        self.service = service
        self._loop = loop

    def handle_event(self, event: HudEvent) -> None:
        """Route one domain HUD event to sentence streaming or immediate cancellation."""
        match event:
            case HudLlmDeltaEvent(channel="answer", delta=delta, reset=reset):
                self.service.on_answer_delta(delta, reset=reset)
            case HudTaskResultEvent(status=status, text=text):
                if status == "interrupted":
                    self.service.cancel()
                elif status in ("done", "answer", "fail"):
                    self.service.on_answer_final(text)
            case HudSessionResetEvent():
                self.service.cancel()
            case HudStateEvent(state="thinking", turn=0, task=task) if task:
                self.service.cancel()

    def attach_session_hooks(self, base: SessionHooks) -> SessionHooks:
        """Chain `base.on_hud_event` (if any) with live asynchronous TTS playback."""
        prev = base.on_hud_event

        def _emit(event: HudEvent) -> None:
            if prev is not None:
                prev(event)
            self.handle_event(event)

        return replace(base, on_hud_event=_emit)

    def cancel_threadsafe(self) -> None:
        """Cancel active synthesis/playback from STT or evdev background threads."""
        self._loop.call_soon_threadsafe(self.service.cancel)

    async def wait_idle(self, timeout_s: float = 15.0) -> None:
        """Wait briefly for queued speech to finish playing."""
        await self.service.wait_idle(timeout_s=timeout_s)

    async def close(self) -> None:
        """Stop playback and shut down the TTS backend cleanly."""
        await self.service.close()


def _check_omnivoice_files(cfg: TtsConfig) -> str | None:
    missing = [str(p) for p in (cfg.lib_path, cfg.model_path, cfg.codec_path) if not p.is_file()]
    if not missing:
        return None
    joined = ", ".join(missing)
    return (
        f"[tts] disabled: missing OmniVoice file(s): {joined}. "
        "Build via './install.sh --with-tts' and download Q4_K_M GGUFs to tts/models/omnivoice/."
    )


def _check_supertonic_files(cfg: TtsConfig) -> str | None:
    onnx_dir = cfg.supertonic_dir / "onnx"
    style_file = cfg.style_path or (
        cfg.supertonic_dir / "voice_styles" / f"{cfg.voice or 'F1'}.json"
    )
    required = (
        onnx_dir / "duration_predictor.onnx",
        onnx_dir / "text_encoder.onnx",
        onnx_dir / "vector_estimator.onnx",
        onnx_dir / "vocoder.onnx",
        onnx_dir / "tts.json",
        onnx_dir / "unicode_indexer.json",
        style_file,
    )
    missing = [str(p) for p in required if not p.is_file()]
    if not missing:
        return None
    return (
        f"[tts] disabled: missing Supertonic 3 file(s): {', '.join(missing)}. "
        "Download Supertone/supertonic-3 ONNX assets to tts/models/supertonic-3/."
    )


async def start_tts_bridge(
    cfg: TtsConfig,
    loop: asyncio.AbstractEventLoop,
    *,
    language: str = "ru",
    log_path: Path | None = None,
) -> TtsBridge | None:
    """Start the configured TTS service if enabled and its artifacts are available."""
    if not cfg.enabled:
        return None
    reason: str | None = None
    if cfg.backend == "omnivoice":
        reason = _check_omnivoice_files(cfg)
    elif cfg.backend == "supertonic":
        reason = _check_supertonic_files(cfg)
    if reason is not None:
        print(reason, flush=True)
        return None
    service = create_tts_service(cfg, language=language, log_path=log_path)
    try:
        await service.start()
    except Exception as exc:
        print(f"[tts] disabled: failed to start ({exc})", flush=True)
        await service.close()
        return None
    print(f"TTS ready ({cfg.backend}, steps={cfg.num_step}, lang={cfg.language}).", flush=True)
    return TtsBridge(service, loop)
