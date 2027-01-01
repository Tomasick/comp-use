"""Standalone RSS/RTF benchmark runner for local CPU-only OmniVoice (Layer 1)."""

from __future__ import annotations

import argparse
import asyncio
import time
from dataclasses import replace
from pathlib import Path

from adapters.tts.config import default_tts_config
from adapters.tts.player import SubprocessAudioPlayer
from adapters.tts.worker_client import OmniVoiceWorkerClient
from core.tts_text import normalize_for_tts

_SAMPLE_RATE = 24000
_BENCH_PHRASES = (
    "Готово, вкладка открыта.",
    "Скачал файл размером 16 ГБ за 12 секунд, загрузка 100%.",
    "Не удалось найти кнопку сохранения. Проверьте окно браузера и повторите команду.",
)


def _read_proc_mem(pid: int | None) -> tuple[float, float]:
    if pid is None:
        return (0.0, 0.0)
    status = Path(f"/proc/{pid}/status")
    if not status.is_file():
        return (0.0, 0.0)
    rss_mb = hwm_mb = 0.0
    for line in status.read_text(encoding="utf-8").splitlines():
        if line.startswith("VmRSS:"):
            rss_mb = int(line.split()[1]) / 1024.0
        elif line.startswith("VmHWM:"):
            hwm_mb = int(line.split()[1]) / 1024.0
    return (rss_mb, hwm_mb)


async def _run_bench(args: argparse.Namespace) -> int:
    repo_root = Path(__file__).resolve().parents[3]
    base_cfg = default_tts_config(repo_root)
    steps_list = [int(s.strip()) for s in args.steps.split(",") if s.strip()]
    player = SubprocessAudioPlayer(device=base_cfg.audio_device) if args.play else None
    for steps in steps_list:
        cfg = replace(
            base_cfg,
            enabled=True,
            num_step=steps,
            ref_audio=args.ref_audio,
            ref_text=args.ref_text,
        )
        client = OmniVoiceWorkerClient(cfg)
        await client.start()
        try:
            idle_rss, _ = _read_proc_mem(client.pid)
            print(f"\n=== steps={steps} version={client.version} idle_rss={idle_rss:.1f} MiB ===")
            for raw in _BENCH_PHRASES:
                text = normalize_for_tts(raw, lang="ru")
                t0 = time.perf_counter()
                pcm_parts = [chunk async for chunk in client.synthesize_stream(text)]
                wall_s = time.perf_counter() - t0
                pcm = b"".join(pcm_parts)
                audio_s = len(pcm) / (2 * _SAMPLE_RATE)
                rtf = wall_s / audio_s if audio_s > 0 else 0.0
                rss_mb, hwm_mb = _read_proc_mem(client.pid)
                print(
                    f"  wall={wall_s:.2f}s audio={audio_s:.2f}s rtf={rtf:.2f}x "
                    f"rss={rss_mb:.1f} MiB hwm={hwm_mb:.1f} MiB | {text}"
                )
                if player is not None and pcm:

                    async def _one(data: bytes = pcm) -> object:
                        yield data

                    await player.play_pcm_stream(_one())  # type: ignore[arg-type] - async generator
        finally:
            await client.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark local CPU-only OmniVoice TTS")
    parser.add_argument("--steps", default="16,12,10", help="Comma-separated num_step values")
    parser.add_argument("--ref-audio", type=Path, default=None)
    parser.add_argument("--ref-text", default="")
    parser.add_argument("--play", action="store_true", help="Play synthesized phrases")
    return asyncio.run(_run_bench(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
