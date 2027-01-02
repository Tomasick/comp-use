"""Clean CLI entry point for the comp-use local harness (`python -m app`)."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import shutil
from dataclasses import replace
from pathlib import Path

from adapters.basalt import BasaltClient
from adapters.basalt_log import BasaltEngineLogTailer
from adapters.desktop import create_desktop_backend
from adapters.perfetto import export_perfetto
from app.cli_args import build_harness_config, build_parser, parse_cli_args, resolve_tts_config
from app.cli_voice import (
    GoalSaveCtx,
    VoiceExecCtx,
    exec_voice,
    make_session_store,
    make_stt_worker,
    schedule_goal_save,
)
from app.dataset import DatasetRecorder
from app.hud_bridge import HudBridge, run_voice_dry_run_with_hud, start_hud_bridge
from app.keybinds import resolve_desktop_keybinds
from app.runlog import AsyncLogSaver
from app.tts_bridge import TtsBridge, start_tts_bridge
from app.voice import run_voice_dry_run
from core.hud_protocol import HudTtsStateEvent
from core.prompt import build_machine_description
from core.types import DesktopProfile, HarnessConfig
from engine.history_models import HistoryBudget
from engine.ports import SessionHooks, SessionResult
from engine.session import AgentSession

__all__ = [
    "build_parser",
    "format_result_summary",
    "format_startup_config_line",
    "main",
    "warn_config_mismatches",
]


def _short_config_source(config_source: str | None) -> str:
    if not config_source:
        return "defaults"
    parts = [Path(p.strip()).name for p in config_source.split("+") if p.strip()]
    return " + ".join(parts) if parts else "defaults"


def format_startup_config_line(cfg: HarnessConfig, config_source: str | None = None) -> str:
    """Format a compact one-line summary of the active effective harness settings."""
    budget = "unlimited" if cfg.reasoning_budget_tokens <= 0 else str(cfg.reasoning_budget_tokens)
    think_t = "none" if cfg.thinking_temperature is None else f"{cfg.thinking_temperature}"
    return (
        f"[config] source={_short_config_source(config_source)} "
        f"effort={cfg.effort} budget={budget} temp={cfg.temperature} think_temp={think_t} "
        f"think_mode={cfg.thinking_mode} dyn_think={cfg.dynamic_thinking} "
        f"grammar={cfg.use_grammar} chains={cfg.effective_max_chain_steps} "
        f"canvas={cfg.canvas_w}x{cfg.canvas_h} fmt={cfg.capture_format}"
    )


def warn_config_mismatches(cfg: HarnessConfig) -> str | None:
    """Return a concise warning when effective model settings are likely to cause truncation."""
    notes: list[str] = []
    if cfg.effort == "high" and 0 < cfg.reasoning_budget_tokens < 256:
        notes.append(
            f"effort=high with reasoning_budget={cfg.reasoning_budget_tokens} will truncate <think>"
        )
    if cfg.effort != "off" and cfg.thinking_temperature == 0.0:
        notes.append("thinking_temperature=0.0 is greedy and may loop after wrap-up")
    return f"[config warn] {'; '.join(notes)}" if notes else None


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
) -> tuple[HudBridge | None, TtsBridge | None]:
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
    tts_cfg = resolve_tts_config(args)
    tts_log = args.runs_dir.parent / "tts.log" if tts_cfg.enabled else None
    tts = await start_tts_bridge(tts_cfg, loop, language=args.language, log_path=tts_log)
    if tts is not None:
        hooks = tts.attach_session_hooks(hooks)
        if hud is not None:
            hud_ref = hud
            tts.service.set_speaking_hook(
                lambda speaking: hud_ref.publish_threadsafe(HudTtsStateEvent(speaking))
            )
    session.set_hooks(hooks)
    return hud, tts


async def _dispatch_command(
    args: argparse.Namespace,
    session: AgentSession,
    loop: asyncio.AbstractEventLoop,
    recorder: DatasetRecorder | None,
    saver: AsyncLogSaver,
    bridges: tuple[HudBridge | None, TtsBridge | None],
) -> int:
    hud, tts = bridges
    if args.command == "run":
        return await _exec_run(args, session, recorder, saver, tts)
    if args.command == "chat":
        return await _exec_chat(args, session, recorder, saver)
    ctx = VoiceExecCtx(session, loop, recorder, saver, format_result_summary, hud, tts)
    return await exec_voice(args, ctx)


def _print_startup_config(cfg: HarnessConfig, config_source: str | None) -> None:
    print(format_startup_config_line(cfg, config_source), flush=True)
    if warning := warn_config_mismatches(cfg):
        print(warning, flush=True)


def _build_machine(args: argparse.Namespace, profile: DesktopProfile) -> str:
    binds = resolve_desktop_keybinds(
        profile.os_id, keybinds_file=args.keybinds_file, inline_keybinds=args.keybinds
    )
    return build_machine_description(args.machine, binds, profile=profile)


async def _run_async_mode(args: argparse.Namespace) -> int:
    cfg = build_harness_config(args)
    if args.command == "run":
        cfg = replace(cfg, idle_compaction=False)
    backend = create_desktop_backend(args.backend, monitor_name=args.monitor, config=cfg)
    loop = asyncio.get_running_loop()
    recorder = None if args.no_log else DatasetRecorder()
    saver = AsyncLogSaver()
    hud: HudBridge | None = None
    tts: TtsBridge | None = None
    try:
        backend.transport.start()
        async with BasaltClient(cfg.basalt_url, cfg.basalt_model) as basalt:
            max_ctx = await basalt.check_health()
            session = AgentSession(
                backend.adapter,
                basalt,
                config=cfg,
                budget=HistoryBudget.for_context(max_ctx),
                machine=_build_machine(args, backend.profile),
            )
            try:
                _print_startup_config(cfg, getattr(args, "config_source", None))
                hud, tts = await _attach_session_hooks(args, session, loop, recorder)

                def _on_abort(reason: str) -> None:
                    loop.call_soon_threadsafe(session.interrupt, reason)
                    if tts is not None:
                        tts.cancel_threadsafe()

                backend.transport.set_abort_handler(_on_abort)
                return await _dispatch_command(args, session, loop, recorder, saver, (hud, tts))
            finally:
                await session.close()
    finally:
        await saver.flush()
        if tts is not None:
            await tts.close()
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
    tts: TtsBridge | None = None,
) -> int:
    store = make_session_store(args, session)
    goal = store.select_goal(args.task, "NEW_GOAL") if store else None
    handle = recorder.begin_task(goal.out_dir) if (recorder and goal) else None
    result = await session.run_task(args.task, timeout_s=args.timeout, max_turns=args.max_turns)
    print(format_result_summary(result), flush=True)
    if store is not None and goal is not None:
        schedule_goal_save(
            GoalSaveCtx(saver, store, session, recorder), goal, result, capture_handle=handle
        )
    if tts is not None:
        await tts.wait_idle(timeout_s=15.0)
    await saver.flush()
    return 0 if result.status == "done" else 1


async def _exec_chat(
    args: argparse.Namespace,
    session: AgentSession,
    recorder: DatasetRecorder | None,
    saver: AsyncLogSaver,
) -> int:
    store = make_session_store(args, session)
    save_ctx = GoalSaveCtx(saver, store, session, recorder) if store is not None else None
    print(
        f"comp-use chat ({session.monitor.name}, ctx={session.history.budget.max_context}). "
        "Double-Esc to abort task, '/reset' to clear KV session, 'exit' to quit.",
        flush=True,
    )
    loop = asyncio.get_running_loop()
    while True:
        try:
            task = (await loop.run_in_executor(None, lambda: input("Task> "))).strip()
        except (EOFError, KeyboardInterrupt, asyncio.CancelledError):
            print("\nBye.")
            return 0
        if not task:
            continue
        if task.lower() in ("exit", "quit"):
            return 0
        if task.lower() == "/reset":
            session.reset()
            if store is not None:
                store.reset_active_goal()
            print("Session reset.", flush=True)
            continue
        goal = store.select_goal(task, "NEW_GOAL") if store else None
        handle = recorder.begin_task(goal.out_dir) if (recorder and goal) else None
        result = await session.run_task(task, timeout_s=args.timeout, max_turns=args.max_turns)
        print(format_result_summary(result), flush=True)
        if save_ctx is not None and goal is not None:
            schedule_goal_save(save_ctx, goal, result, capture_handle=handle)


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
                make_stt_worker(args),
                port=args.hud_port,
                show_reasoning=args.hud_reasoning,
                language=args.language,
            )
        run_voice_dry_run(make_stt_worker(args))
        return 0
    try:
        return asyncio.run(_run_async_mode(args))
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
        return 130
