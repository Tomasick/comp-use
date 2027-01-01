"""OpenAI-compatible streaming HTTP TTS client (`POST /v1/audio/speech`, Layer 1)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

from adapters.tts.config import TtsConfig

if TYPE_CHECKING:
    import aiohttp

PCM_CHUNK_BYTES = 4096


class OpenAiHttpTtsClient:
    """Streams raw 24 kHz s16le PCM from `tts-server` or `0xShug0/audio.cpp`."""

    def __init__(self, cfg: TtsConfig, *, session: aiohttp.ClientSession | None = None) -> None:
        self._cfg = cfg
        self._http = session
        self._owns_http = session is None
        self._active_resp: aiohttp.ClientResponse | None = None

    @property
    def sample_rate(self) -> int:
        """Default PCM sample rate for OpenAI-compatible `tts-server` (24 kHz)."""
        return 24000

    async def start(self) -> None:
        if self._http is None:
            import aiohttp

            connector = aiohttp.TCPConnector(keepalive_timeout=60, limit=2)
            self._http = aiohttp.ClientSession(connector=connector)

    def _build_payload(self, text: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "input": text,
            "response_format": "pcm",
        }
        if self._cfg.voice:
            payload["voice"] = self._cfg.voice
        if self._cfg.language:
            payload["language"] = self._cfg.language
        if self._cfg.instruct:
            payload["instructions"] = self._cfg.instruct
        return payload

    async def synthesize_stream(self, text: str) -> AsyncIterator[bytes]:
        if self._http is None:
            await self.start()
        assert self._http is not None  # noqa: S101 - guaranteed by start()
        url = f"{self._cfg.url}/v1/audio/speech"
        async with self._http.post(url, json=self._build_payload(text)) as resp:
            if resp.status != 200:
                body = await resp.text()
                raise RuntimeError(f"TTS HTTP {resp.status}: {body[:200]}")
            self._active_resp = resp
            try:
                async for chunk in resp.content.iter_chunked(PCM_CHUNK_BYTES):
                    if chunk:
                        yield chunk
            finally:
                self._active_resp = None

    def cancel_active(self) -> None:
        resp = self._active_resp
        self._active_resp = None
        if resp is not None and not resp.closed:
            resp.close()

    async def close(self) -> None:
        self.cancel_active()
        if self._owns_http and self._http is not None:
            await self._http.close()
            self._http = None
