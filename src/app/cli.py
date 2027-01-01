"""Clean CLI entry point for the comp-use local harness (`python -m app`)."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import shutil
import sys
from collections.abc import Callable
from dataclasses import replace

from adapters.basalt import BasaltClient
from adapters.basalt_log import BasaltEngineLogTailer
from adapters.desktop import create_desktop_backend
from adapters.perfetto import export_perfetto
from adapters.stt import (
    GigaAMOptions,
    SttCommonConfig,
    SttWorker,
    TinyASROptions,
    create_stt_worker,
)
from adapters.stt_stream import SttLogger
from app.cli_args import build_harness_config, build_parser, parse_cli_args
from app.dataset import DatasetRecorder, TaskCaptureHandle
from app.hud_bridge import HudBridge, run_voice_dry_run_with_hud, start_hud_bridge
from app.runlog import AsyncLogSaver, LogSaveJob, make_run_dir
from app.voice import VoiceController, build_voice_router, make_stt_log_path, run_voice_dry_run
from core.prompt import build_machine_description
from engine.history_models import HistoryBudget
from engine.ports import SessionHooks, SessionResult
from engine.session import AgentSession

__all__ = ["build_parser", "format_result_summary", "main"]


def format_result_summary(result: SessionResult) -> str:
    """Format a one-line summary with KV-cache hit telemetry."""
    prompt_tot = sum(t.prompt_tokens or 0 for t in result.turns)
    cached_tot = sum(t.cached_tokens or 0 for t in result.turns)
    pct = f"{cached_tot / prompt_tot * 100:.1f}%" if prompt_tot else "n/a"
    ttfts = [t.ttft_ms for t in result.turns if t.ttft_ms is not None]
    avg_ttft = f"{sum(ttfts) / len(ttfts):.0f} ms" if ttfts else "n/a"
    return (
        f"[{result.status}] turns={len(result.turns)} "
        f"cache={cached_tot}/{prompt_tot} ({pct}) avg_ttft={avg_ttft} | {result.text}"
    )


def _build_log_job(
    args: argparse.Namespace,
    session: AgentSession,
    task: str,
    result: SessionResult,
    *,
    handle: TaskCaptureHandle | None = None,
    recorder: DatasetRecorder | None = None,
) -> LogSaveJob:
    out = handle.out_dir if handle is not None else make_run_dir(args.runs_dir, task)
    sid, mon, cfg = session.inference.session_id, session.monitor.name, session.config
    meta = {
        "session_id": sid,
        "monitor": mon,
        "canvas": f"{session.box.content_w}x{session.box.content_h}",
        "effort": cfg.effort,
        "temperature": cfg.temperature,
    }
    return LogSaveJob(out, task, result, mon, sid, cfg, meta, recorder, handle)


def _run_look(args: argparse.Namespace) -> int:
    cfg = build_harness_config(args)
    backend = create_desktop_backend(args.backend, monitor_name=args.monitor, config=cfg)
    try:
        backend.transport.start()
        frame = backend.adapter.capture(force=True)
        print(
            f"monitor={frame.monitor.name} {frame.monitor.physical_w}x{frame.monitor.physical_h} "
            f"scale={frame.monitor.scale} dpi={frame.monitor.dpi_scale:.2f} "
            f"offset=({frame.monitor.x},{frame.monitor.y}) "
            f"box={frame.box.content_w}x{frame.box.content_h} in "
            f"{frame.box.canvas_w}x{frame.box.canvas_h} "
            f"taken={frame.taken_ms:.2f}ms ptr={frame.pointer} path={frame.path}"
        )
        if args.save is not None and frame.path is not None:
            shutil.copyfile(frame.path, args.save)
            print(f"saved: {args.save}")
        return 0
    finally:
        backend.transport.close()


async def _attach_session_hooks(
    args: argparse.Namespace,
    session: AgentSession,
    loop: asyncio.AbstractEventLoop,
    recorder: DatasetRecorder | None,
) -> HudBridge | None:
    on_trace = None if args.no_trace else (lambda _tr, line: print(f"  {line}", flush=True))
    on_mem = None if args.no_trace else (lambda ev: print(f"  [memory] {ev}", flush=True))
    on_frame = recorder.on_frame if recorder is not None else None
    hooks = SessionHooks(
        on_frame, on_trace, engine_log=BasaltEngineLogTailer(), on_memory_event=on_mem
    )
    hud: HudBridge | None = None
    if args.hud:
        hud = await start_hud_bridge(
            loop,
            monitor=session.monitor.name,
            port=args.hud_port,
            show_reasoning=args.hud_reasoning,
            language=args.language,
        )
        hooks = hud.attach_session_hooks(hooks)
    session.set_hooks(hooks)
    return hud


async def _run_async_mode(args: argparse.Namespace) -> int:
    cfg = build_harness_config(args)
    if args.command == "run":
        cfg = replace(cfg, idle_compaction=False)
    backend = create_desktop_backend(args.backend, monitor_name=args.monitor, config=cfg)
    loop = asyncio.get_running_loop()
    recorder = None if args.no_log else DatasetRecorder()
    saver = AsyncLogSaver()
    hud: HudBridge | None = None
    try:
        backend.transport.start()
        async with BasaltClient(cfg.basalt_url, cfg.basalt_model) as basalt:
            max_ctx = await basalt.check_health()
            session = AgentSession(
                backend.adapter,
                basalt,
                config=cfg,
                budget=HistoryBudget.for_context(max_ctx),
                machine=build_machine_description(
                    args.machine, args.keybinds, profile=backend.profile
                ),
            )
            try:
                hud = await _attach_session_hooks(args, session, loop, recorder)

                def _on_abort(reason: str) -> None:
                    loop.call_soon_threadsafe(session.interrupt, reason)

                backend.transport.set_abort_handler(_on_abort)
                if args.command == "run":
                    return await _exec_run(args, session, recorder, saver)
                if args.command == "chat":
                    return await _exec_chat(args, session, recorder, saver)
                return await _exec_voice(args, session, loop, recorder, saver, hud)
            finally:
                await session.close()
    finally:
        await saver.flush()
        if hud is not None:
            await hud.server.stop()
        if recorder is not None:
            recorder.close()
        with contextlib.suppress(Exception):
            backend.transport.close()


async def _exec_run(
    args: argparse.Namespace,
    session: AgentSession,
    recorder: DatasetRecorder | None,
    saver: AsyncLogSaver,
) -> int:
    handle = recorder.begin_task(make_run_dir(args.runs_dir, args.task)) if recorder else None
    result = await session.run_task(args.task, timeout_s=args.timeout, max_turns=args.max_turns)
    print(format_result_summary(result), flush=True)
    if not args.no_log:
        saver.schedule(
            _build_log_job(args, session, args.task, result, handle=handle, recorder=recorder)
        )
    await saver.flush()
    return 0 if result.status == "done" else 1


async def _exec_chat(
    args: argparse.Namespace,
    session: AgentSession,
    recorder: DatasetRecorder | None,
    saver: AsyncLogSaver,
) -> int:
    print(
        f"comp-use chat ({session.monitor.name}, ctx={session.history.budget.max_context}). "
        "Double-Esc to abort task, '/reset' to clear KV session, 'exit' to quit.",
        flush=True,
    )
    loop = asyncio.get_running_loop()
    while True:
        try:
            task = (await loop.run_in_executor(None, lambda: input("Task> "))).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            return 0
        if not task:
            continue
        if task.lower() in ("exit", "quit"):
            return 0
        if task.lower() == "/reset":
            session.reset()
            print("Session reset.", flush=True)
            continue
        handle = recorder.begin_task(make_run_dir(args.runs_dir, task)) if recorder else None
        result = await session.run_task(task, timeout_s=args.timeout, max_turns=args.max_turns)
        print(format_result_summary(result), flush=True)
        if not args.no_log:
            saver.schedule(
                _build_log_job(args, session, task, result, handle=handle, recorder=recorder)
            )


def _make_worker(args: argparse.Namespace) -> SttWorker:
    common = SttCommonConfig(
        vad_threshold=args.vad_threshold,
        silence_ms=args.silence_ms,
        audio_path=args.audio,
        source=args.mic_device,
    )
    if args.stt_backend == "tinyasr":
        langs = tuple(s.strip().lower() for s in str(args.stt_langs).split(",") if s.strip())
        options: TinyASROptions | GigaAMOptions = TinyASROptions(
            worker_bin=args.stt_bin,
            model_dir=args.stt_tinyasr_model_dir,
            lang=args.stt_lang,
            langs=langs or ("ru", "en"),
            lid_model=args.stt_lid_model,
            lid_window_ms=args.stt_lid_window_ms,
            lid_min_prob=args.stt_lid_min_prob,
            threads=args.stt_threads,
            beam=args.stt_beam,
            low_cpu=args.stt_low_cpu,
            eou=args.stt_eou,
            eou_max_silence_ms=args.stt_eou_max_silence_ms,
            hotwords=args.stt_hotwords,
            context_score=args.stt_context_score,
        )
    else:
        options = GigaAMOptions(
            python_bin=args.stt_python,
            script_path=args.stt_script,
            model_dir=args.stt_model_dir,
            future_ms=args.future_ms,
        )
    return create_stt_worker(args.stt_backend, common, options)


def _print_partial(e2e: str, _delta: str) -> None:
    if e2e:
        sys.stdout.write(f"\r[stt] {e2e[:100]:<100}")
        sys.stdout.flush()


def _make_voice_active_cb(
    loop: asyncio.AbstractEventLoop, session: AgentSession
) -> Callable[[bool], None]:
    def _cb(active: bool) -> None:
        loop.call_soon_threadsafe(session.notify_voice_active, active)

    return _cb


async def _exec_voice(
    args: argparse.Namespace,
    session: AgentSession,
    loop: asyncio.AbstractEventLoop,
    recorder: DatasetRecorder | None,
    saver: AsyncLogSaver,
    hud: HudBridge | None = None,
) -> int:
    active_handle: list[TaskCaptureHandle | None] = [None]

    def _on_task_start(task: str) -> None:
        if recorder is not None:
            active_handle[0] = recorder.begin_task(make_run_dir(args.runs_dir, task))

    def _on_result(task: str, res: SessionResult) -> None:
        print(f"\n{format_result_summary(res)}", flush=True)
        if not args.no_log:
            saver.schedule(
                _build_log_job(args, session, task, res, handle=active_handle[0], recorder=recorder)
            )

    stt_log = SttLogger(make_stt_log_path(args.runs_dir)) if not args.no_trace else None
    worker = _make_worker(args)
    controller = VoiceController(
        session, loop, timeout_s=args.timeout, max_turns=args.max_turns, on_result=_on_result
    )
    controller.set_task_start_hook(_on_task_start)
    cb = _make_voice_active_cb(loop, session)
    router = build_voice_router(
        controller, stt_log, _print_partial, cb, args.stt_stop_words, args.stt_correction_words
    )
    if hud is not None:
        hud.attach_stt_router(router)
    print(f"comp-use voice ({session.monitor.name}). Say 'stop'/'стоп' or Double-Esc.", flush=True)
    try:
        await loop.run_in_executor(
            None,
            lambda: worker.run(router, on_ready=lambda: print("GigaAM-v4 STT ready.", flush=True)),
        )
        if args.audio is not None:
            await controller.wait_idle()
    except KeyboardInterrupt:
        print("\nStopping voice mode...", flush=True)
    finally:
        worker.stop()
        if stt_log is not None:
            stt_log.close()
        session.interrupt("shutdown")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_cli_args(argv)
    if args.command == "look":
        return _run_look(args)
    if args.command == "trace":
        out = args.out or args.trace_jsonl.with_suffix(".perfetto.json")
        count = export_perfetto(args.trace_jsonl, out)
        print(f"wrote {count} events to {out}")
        return 0
    if args.command == "voice" and args.dry_run:
        if args.hud:
            return run_voice_dry_run_with_hud(
                _make_worker(args),
                port=args.hud_port,
                show_reasoning=args.hud_reasoning,
                language=args.language,
            )
        run_voice_dry_run(_make_worker(args))
        return 0
    return asyncio.run(_run_async_mode(args))
