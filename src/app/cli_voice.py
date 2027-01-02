"""Voice execution loop and session-goal persistence helpers for the CLI (Layer 3)."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace

from adapters.semantic import AsyncSemanticWorker, SemanticRouterConfig, try_load_semantic_worker
from adapters.stt import SttCommonConfig, SttWorker, create_stt_worker, get_stt_plugin
from adapters.stt_router import STTRouter
from adapters.stt_stream import SttLogger
from app.dataset import DatasetRecorder, TaskCaptureHandle
from app.goal_store import GoalHandle, SessionRunStore
from app.hud_bridge import HudBridge
from app.runlog import AsyncLogSaver
from app.tts_bridge import TtsBridge
from app.voice import VoiceController, VoiceRouterOptions, build_voice_router, make_stt_log_path
from app.voice_goal import VoiceGoalTracker
from core.semantic_types import RouteDecision, RouteResult
from engine.ports import SessionResult
from engine.session import AgentSession


@dataclass(frozen=True, slots=True)
class GoalSaveCtx:
    """Bundled dependencies for background goal result persistence."""

    saver: AsyncLogSaver
    store: SessionRunStore
    session: AgentSession
    recorder: DatasetRecorder | None


@dataclass(frozen=True, slots=True)
class VoiceExecCtx:
    """Bundled runtime services passed into `exec_voice`."""

    session: AgentSession
    loop: asyncio.AbstractEventLoop
    recorder: DatasetRecorder | None
    saver: AsyncLogSaver
    format_summary: Callable[[SessionResult], str]
    hud: HudBridge | None = None
    tts: TtsBridge | None = None


def session_dataset_meta(session: AgentSession) -> dict[str, str | int | float | None]:
    """Build common metadata dict recorded on every `dataset.jsonl` row."""
    cfg = session.config
    return {
        "session_id": session.inference.session_id,
        "monitor": session.monitor.name,
        "canvas": f"{session.box.content_w}x{session.box.content_h}",
        "effort": cfg.effort,
        "reasoning_budget_tokens": cfg.reasoning_budget_tokens,
        "temperature": cfg.temperature,
        "thinking_temperature": cfg.thinking_temperature,
        "thinking_mode": cfg.thinking_mode,
        "max_chain_steps": cfg.effective_max_chain_steps,
    }


def make_session_store(args: argparse.Namespace, session: AgentSession) -> SessionRunStore | None:
    """Create one `SessionRunStore` per agent launch when logging is enabled."""
    if args.no_log:
        return None
    return SessionRunStore(
        args.runs_dir,
        mode=args.command,
        monitor_name=session.monitor.name,
        session_id=session.inference.session_id,
    )


def schedule_goal_save(
    ctx: GoalSaveCtx,
    goal: GoalHandle,
    result: SessionResult,
    *,
    capture_handle: TaskCaptureHandle | None,
) -> None:
    """Schedule append-only goal persistence on a background thread."""
    meta = session_dataset_meta(ctx.session)
    ctx.saver.schedule_fn(
        goal.out_dir,
        lambda: ctx.store.append_result(
            goal,
            result,
            config=ctx.session.config,
            recorder=ctx.recorder,
            capture_handle=capture_handle,
            dataset_meta=meta,
        ),
    )


def make_stt_worker(args: argparse.Namespace) -> SttWorker:
    """Instantiate the configured STT backend worker from parsed CLI arguments."""
    plugin = get_stt_plugin(args.stt_backend)
    common = SttCommonConfig(
        vad_threshold=args.vad_threshold,
        silence_ms=args.silence_ms,
        onset_ms=args.onset_ms,
        preroll_ms=args.preroll_ms,
        chunk_ms=args.chunk_ms,
        audio_path=args.audio,
        source=args.mic_device,
    )
    options = plugin.options_from_cli(args.stt_base_options[plugin.name], args)
    return create_stt_worker(plugin.name, common, options)


def _load_cli_semantic_worker(args: argparse.Namespace) -> AsyncSemanticWorker | None:
    base_cfg: SemanticRouterConfig = args.semantic_config
    cfg = replace(base_cfg, enabled=bool(args.semantic_enabled), model_dir=args.semantic_model_dir)
    worker, reason = try_load_semantic_worker(cfg)
    if reason is not None:
        print(f"[semantic] {reason}", flush=True)
    return worker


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


def _run_worker(worker: SttWorker, router: STTRouter) -> None:
    worker.run(router, on_ready=lambda: print(f"{worker.backend_name} STT ready.", flush=True))


def _build_controller_and_router(
    args: argparse.Namespace,
    ctx: VoiceExecCtx,
    store: SessionRunStore | None,
    stt_log: SttLogger | None,
    sem_worker: AsyncSemanticWorker | None,
) -> tuple[VoiceController, STTRouter]:
    active_goal: list[GoalHandle | None] = [None]
    active_handle: list[TaskCaptureHandle | None] = [None]
    tracker = VoiceGoalTracker(sem_worker, idle_reset_s=args.semantic_config.goal_idle_reset_s)
    save_ctx = (
        GoalSaveCtx(ctx.saver, store, ctx.session, ctx.recorder) if store is not None else None
    )

    def _on_goal_start(task: str, decision: RouteDecision) -> None:
        if store is None:
            return
        active_goal[0] = goal = store.select_goal(task, decision)
        active_handle[0] = ctx.recorder.begin_task(goal.out_dir) if ctx.recorder else None

    def _on_route_log(text: str, res: RouteResult) -> None:
        if stt_log is not None:
            meta = {"decision": res.decision, "conf": res.confidence, "ms": res.latency_ms}
            stt_log.log_action("goal_route", text, meta=meta)

    def _on_result(_task: str, res: SessionResult) -> None:
        print(f"\n{ctx.format_summary(res)}", flush=True)
        if save_ctx is not None and active_goal[0] is not None:
            schedule_goal_save(save_ctx, active_goal[0], res, capture_handle=active_handle[0])

    controller = VoiceController(
        ctx.session,
        ctx.loop,
        timeout_s=args.timeout,
        max_turns=args.max_turns,
        on_result=_on_result,
        goal_tracker=tracker,
    )
    controller.set_goal_hooks(on_goal_start=_on_goal_start, on_route_log=_on_route_log)
    if ctx.tts is not None:
        controller.set_interrupt_hook(ctx.tts.cancel_threadsafe)
    opts = VoiceRouterOptions(
        args.stt_stop_words, args.stt_correction_words, args.stt_stream_split, sem_worker
    )
    router = build_voice_router(
        controller, stt_log, _print_partial, _make_voice_active_cb(ctx.loop, ctx.session), opts
    )
    return controller, router


async def exec_voice(args: argparse.Namespace, ctx: VoiceExecCtx) -> int:
    """Run live voice mode wired to `SessionRunStore` and optional semantic router."""
    store = make_session_store(args, ctx.session)
    sem_worker = _load_cli_semantic_worker(args)
    stt_path = store.stt_log_path if store is not None else make_stt_log_path(args.runs_dir)
    stt_log = SttLogger(stt_path) if not args.no_trace else None
    worker = make_stt_worker(args)
    controller, router = _build_controller_and_router(args, ctx, store, stt_log, sem_worker)
    if ctx.hud is not None:
        ctx.hud.attach_stt_router(router)
    print(
        f"comp-use voice ({ctx.session.monitor.name}). Say 'stop'/'стоп' or Double-Esc.", flush=True
    )
    try:
        await ctx.loop.run_in_executor(None, _run_worker, worker, router)
        if args.audio is not None:
            await controller.wait_idle()
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("\nStopping voice mode...", flush=True)
    finally:
        worker.stop()
        if sem_worker is not None:
            sem_worker.close()
        if stt_log is not None:
            stt_log.close()
        ctx.session.interrupt("shutdown")
        with contextlib.suppress(asyncio.CancelledError, TimeoutError):
            await asyncio.wait_for(controller.wait_idle(), timeout=2.0)
    return 0
