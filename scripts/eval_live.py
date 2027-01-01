#!/usr/bin/env python3
"""Live local HTML sandbox E2E evaluation runner for comp-use."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from adapters.basalt import BasaltClient
from adapters.desktop import create_desktop_backend
from app.config import AppConfig, load_app_config
from app.dataset import DatasetRecorder, TaskCaptureHandle
from app.runlog import AsyncLogSaver, LogSaveJob, make_run_dir
from core.prompt import build_machine_description
from core.types import HarnessConfig
from engine.history_models import HistoryBudget
from engine.ports import SessionHooks, SessionResult
from engine.session import AgentSession
from scripts.eval_sandbox import (
    EVAL_TASKS,
    TASK_ORDER,
    SandboxServer,
    TaskEvalResult,
    evaluate_task_outcome,
    format_eval_table,
    write_eval_report,
)


@dataclass(frozen=True, slots=True)
class BrowserHandle:
    """Temporary isolated browser process opened for the live eval sandbox."""

    proc: subprocess.Popen[bytes]
    profile_dir: Path

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=3.0)
        shutil.rmtree(self.profile_dir, ignore_errors=True)


@dataclass(frozen=True, slots=True)
class EvalContext:
    """Bundled runtime dependencies shared across sandbox tasks."""

    args: argparse.Namespace
    session: AgentSession
    server: SandboxServer
    recorder: DatasetRecorder | None
    saver: AsyncLogSaver
    runs_dir: Path


def _find_browser(explicit: str | None) -> str | None:
    if explicit:
        return shutil.which(explicit) or explicit
    for candidate in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        if found := shutil.which(candidate):
            return found
    return None


def _run_hyprctl(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["hyprctl", *args], capture_output=True, text=True, check=False)


def _park_cursor_on_other_monitor(target_monitor: str | None) -> None:
    if not shutil.which("hyprctl"):
        return
    proc = _run_hyprctl("-j", "monitors")
    if proc.returncode != 0:
        return
    try:
        monitors = json.loads(proc.stdout)
    except ValueError:
        return
    if not isinstance(monitors, list) or len(monitors) < 2:
        return
    other = next(
        (m for m in monitors if isinstance(m, dict) and m.get("name") != target_monitor),
        None,
    )
    if other is None:
        return
    ox = int(other.get("x", 0)) + int(other.get("width", 200)) // 2
    oy = int(other.get("y", 0)) + int(other.get("height", 200)) // 2
    if _run_hyprctl("dispatch", f"hl.dsp.cursor.move({{ x = {ox}, y = {oy} }})").returncode != 0:
        _run_hyprctl("dispatch", "movecursor", str(ox), str(oy))


def _launch_browser(url: str, explicit_bin: str | None, monitor: str | None) -> BrowserHandle:
    browser_bin = _find_browser(explicit_bin)
    if not browser_bin:
        raise RuntimeError("No Chromium/Chrome binary found; pass --browser or --no-browser")
    if monitor and shutil.which("hyprctl"):
        _run_hyprctl("dispatch", "focusmonitor", monitor)
    profile_dir = Path(tempfile.mkdtemp(prefix="comp-use-eval-browser-"))
    cmd = [
        browser_bin,
        f"--app={url}",
        "--new-window",
        "--start-maximized",
        "--no-first-run",
        "--no-default-browser-check",
        f"--user-data-dir={profile_dir}",
    ]
    return BrowserHandle(
        proc=subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL),
        profile_dir=profile_dir,
    )


def _build_harness_config(cfg: AppConfig) -> HarnessConfig:
    return HarnessConfig(
        basalt_url=cfg.basalt_url,
        basalt_model=cfg.basalt_model,
        use_grammar=cfg.use_grammar,
        effort=cfg.effort,
        temperature=cfg.temperature,
        thinking_temperature=cfg.thinking_temperature,
        frequency_penalty=cfg.frequency_penalty,
        presence_penalty=cfg.presence_penalty,
        repetition_penalty=cfg.repetition_penalty,
        penalty_last_n=cfg.penalty_last_n,
        reasoning_budget_tokens=cfg.reasoning_budget,
        language=cfg.language,
        double_esc_ms=cfg.double_esc_ms,
        mouse_override=cfg.mouse_override,
        idle_compaction=False,
        thumb_w=cfg.thumb_w,
        thumb_h=cfg.thumb_h,
        voice_prime=False,
        cursor_park=cfg.cursor_park,
        windows_click_mode=cfg.windows_click_mode,
    )


def _schedule_log(
    ctx: EvalContext,
    out: Path,
    handle: TaskCaptureHandle | None,
    task_name: str,
    result: SessionResult,
) -> None:
    if ctx.recorder is None:
        return
    sid, mon, cfg = ctx.session.inference.session_id, ctx.session.monitor.name, ctx.session.config
    meta = {
        "eval_task": task_name,
        "session_id": sid,
        "monitor": mon,
        "canvas": f"{ctx.session.box.content_w}x{ctx.session.box.content_h}",
        "effort": cfg.effort,
        "temperature": cfg.temperature,
        "cursor_park": cfg.cursor_park,
    }
    prompt = EVAL_TASKS[task_name].prompt
    ctx.saver.schedule(LogSaveJob(out, prompt, result, mon, sid, cfg, meta, ctx.recorder, handle))


async def _run_single_eval(
    ctx: EvalContext, task_name: str, *, is_first: bool = False
) -> TaskEvalResult:
    spec = EVAL_TASKS[task_name]
    if is_first:
        ctx.server.store.reset_task(task_name, keep_ready=True)
        ready = await ctx.server.store.wait_ready(task_name, timeout_s=5.0)
    else:
        ctx.server.store.reset_task(task_name)
        ctx.server.store.set_active_task(task_name)
        ready = await ctx.server.store.wait_ready(task_name, timeout_s=5.0)
    if not ready:
        print(f"[eval] WARN: page '{task_name}' did not report ready within timeout", flush=True)
    await asyncio.sleep(0.15)
    if task_name == "search" and not ctx.args.no_park_away:
        _park_cursor_on_other_monitor(ctx.session.monitor.name)
        await asyncio.sleep(0.15)
    ctx.session.reset()
    out: Path | None = None
    handle: TaskCaptureHandle | None = None
    if not ctx.args.no_log and ctx.recorder is not None:
        out = make_run_dir(ctx.runs_dir, f"eval-{task_name}")
        handle = ctx.recorder.begin_task(out)
    print(f"\n[eval] === {spec.title} ===", flush=True)
    t0 = time.monotonic()
    result = await ctx.session.run_task(
        spec.prompt, timeout_s=ctx.args.timeout, max_turns=ctx.args.max_turns
    )
    scored = evaluate_task_outcome(
        spec, result, ctx.server.store.snapshot(task_name), time.monotonic() - t0
    )
    if out is not None:
        _schedule_log(ctx, out, handle, task_name, result)
    state = "PASS" if scored.passed else "FAIL"
    print(
        f"[eval] {spec.name}: {state} turns={scored.turns} hits={scored.clicks_hit}/"
        f"{scored.clicks_total} blind={scored.blind_turns} trunc={scored.think_truncations}",
        flush=True,
    )
    return scored


async def _run_tasks_on_session(
    args: argparse.Namespace,
    app_cfg: AppConfig,
    hcfg: HarnessConfig,
    server: SandboxServer,
    tasks: list[str],
    monitor: str | None,
) -> list[TaskEvalResult]:
    backend = create_desktop_backend(app_cfg.backend, monitor_name=monitor, config=hcfg)
    recorder = None if args.no_log else DatasetRecorder()
    saver = AsyncLogSaver()
    try:
        backend.transport.start()
        async with BasaltClient(hcfg.basalt_url, hcfg.basalt_model) as basalt:
            max_ctx = await basalt.check_health()
            session = AgentSession(
                backend.adapter,
                basalt,
                config=hcfg,
                budget=HistoryBudget.for_context(max_ctx),
                machine=build_machine_description(
                    app_cfg.desktop_machine, app_cfg.desktop_keybinds, profile=backend.profile
                ),
            )
            session.set_hooks(
                SessionHooks(
                    on_turn_trace=lambda _tr, line: print(f"  {line}", flush=True),
                    on_frame=recorder.on_frame if recorder is not None else None,
                )
            )
            loop = asyncio.get_running_loop()

            def _on_abort(reason: str) -> None:
                loop.call_soon_threadsafe(session.interrupt, reason)

            backend.transport.set_abort_handler(_on_abort)
            ctx = EvalContext(args, session, server, recorder, saver, app_cfg.runs_dir)
            try:
                return [
                    await _run_single_eval(ctx, name, is_first=idx == 0)
                    for idx, name in enumerate(tasks)
                ]
            finally:
                await session.close()
    finally:
        await saver.flush()
        if recorder is not None:
            recorder.close()
        with contextlib.suppress(Exception):
            backend.transport.close()


async def _run_suite(args: argparse.Namespace) -> int:
    app_cfg = load_app_config(args.config)
    monitor = args.monitor or app_cfg.monitor
    hcfg = _build_harness_config(app_cfg)
    tasks: list[str] = args.tasks or list(TASK_ORDER)
    server = SandboxServer()
    server.store.set_active_task(tasks[0])
    await server.start()
    browser: BrowserHandle | None = None
    try:
        first_url = f"{server.base_url}/task/{tasks[0]}"
        if args.no_browser:
            print(f"[eval] Open this URL on the target monitor: {first_url}", flush=True)
        else:
            browser = _launch_browser(first_url, args.browser, monitor)
        timeout_s = 15.0 if args.no_browser else 10.0
        await server.store.wait_ready(tasks[0], timeout_s=timeout_s)
        await asyncio.sleep(0.15)
        results = await _run_tasks_on_session(args, app_cfg, hcfg, server, tasks, monitor)
        print("\n" + format_eval_table(results), flush=True)
        meta = {
            "monitor": monitor,
            "cursor_park": hcfg.cursor_park,
            "temperature": hcfg.temperature,
            "frequency_penalty": hcfg.frequency_penalty,
            "reasoning_budget": hcfg.reasoning_budget_tokens,
        }
        print(f"[eval] report: {write_eval_report(app_cfg.runs_dir / 'evals', results, meta)}")
        return 0 if all(r.passed for r in results) else 1
    finally:
        if browser is not None:
            browser.close()
        await server.stop()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run live HTML sandbox E2E evals for comp-use.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--tasks", nargs="+", choices=list(TASK_ORDER), default=None)
    parser.add_argument("--monitor", default=None)
    parser.add_argument("--max-turns", type=int, default=18)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--browser", default=None)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--no-park-away", action="store_true")
    parser.add_argument("--no-log", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(_run_suite(build_parser().parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
