"""Connects `AgentSession`, `STTRouter`, and `voice --dry-run` to `HudServer` (Layer 3)."""

from __future__ import annotations

import asyncio
from dataclasses import replace

from adapters.stt import SttWorker
from adapters.stt_router import STTRouter
from app.hud_server import HudServer
from app.hud_store import HudStateStore
from core.hud_protocol import (
    HudEvent,
    HudVoiceEndEvent,
    HudVoiceLevelEvent,
    HudVoiceStartEvent,
)
from engine.ports import SessionHooks


class HudBridge:
    """Thread-safe adapter wiring session/STT callbacks into a running `HudServer`."""

    def __init__(self, server: HudServer, loop: asyncio.AbstractEventLoop) -> None:
        self.server = server
        self._loop = loop

    def publish_threadsafe(self, event: HudEvent) -> None:
        """Schedule a HUD event from a background STT or evdev thread."""
        self._loop.call_soon_threadsafe(self.server.publish, event)

    def attach_session_hooks(self, base: SessionHooks) -> SessionHooks:
        """Chain `base.on_hud_event` (if any) with live WS publishing."""
        prev = base.on_hud_event

        def _emit(event: HudEvent) -> None:
            if prev is not None:
                prev(event)
            self.server.publish(event)

        return replace(base, on_hud_event=_emit)

    def attach_stt_router(self, router: STTRouter) -> None:
        """Forward only STT VAD onset/end and RMS levels (never user spoken text) to the HUD."""
        router.set_voice_hooks(
            on_voice_start=lambda: self.publish_threadsafe(HudVoiceStartEvent()),
            on_voice_end=lambda: self.publish_threadsafe(HudVoiceEndEvent()),
            on_level=lambda rms, vad: self.publish_threadsafe(HudVoiceLevelEvent(rms, vad)),
        )


async def start_hud_bridge(
    loop: asyncio.AbstractEventLoop,
    *,
    monitor: str,
    port: int = 8765,
    show_reasoning: bool = False,
    language: str = "en",
) -> HudBridge:
    """Create and start a loopback `HudServer` wrapped in a `HudBridge`."""
    store = HudStateStore(monitor, show_reasoning=show_reasoning, language=language)
    server = HudServer(store, host="127.0.0.1", port=port)
    bound_port = await server.start()
    print(f"HUD WebSocket ready at ws://127.0.0.1:{bound_port}/ws", flush=True)
    return HudBridge(server, loop)


async def _run_dry_run_hud_async(
    worker: SttWorker, *, port: int, show_reasoning: bool, language: str = "en"
) -> int:
    loop = asyncio.get_running_loop()
    bridge = await start_hud_bridge(
        loop, monitor="dry-run", port=port, show_reasoning=show_reasoning, language=language
    )
    router = STTRouter(
        on_partial=lambda e2e, _d: print(f"[partial] {e2e}", flush=True) if e2e else None,
        on_barge=lambda word: print(f"[BARGE-IN] stop word: {word}", flush=True),
        on_utterance=lambda text: print(f"[VOICE COMMAND] {text}", flush=True),
    )
    bridge.attach_stt_router(router)
    try:
        await loop.run_in_executor(
            None,
            lambda: worker.run(
                router,
                on_ready=lambda: print(
                    f"{worker.backend_name} STT ready (dry-run+HUD).", flush=True
                ),
            ),
        )
    except KeyboardInterrupt:
        pass
    finally:
        worker.stop()
        await bridge.server.stop()
    return 0


def run_voice_dry_run_with_hud(
    worker: SttWorker, *, port: int = 8765, show_reasoning: bool = False, language: str = "en"
) -> int:
    """Run CPU STT dry-run alongside the HUD WebSocket server (no GPU required)."""
    return asyncio.run(
        _run_dry_run_hud_async(worker, port=port, show_reasoning=show_reasoning, language=language)
    )
