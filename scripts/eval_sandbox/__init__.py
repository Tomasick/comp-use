"""Live local HTML sandbox E2E evaluation helpers for comp-use."""

from scripts.eval_sandbox.pages import EVAL_TASKS, TASK_ORDER, EvalTaskSpec, render_task_page
from scripts.eval_sandbox.report import (
    TaskEvalResult,
    evaluate_task_outcome,
    format_eval_table,
    write_eval_report,
)
from scripts.eval_sandbox.server import SandboxServer, SandboxStore, TaskTelemetry

__all__ = [
    "EVAL_TASKS",
    "TASK_ORDER",
    "EvalTaskSpec",
    "SandboxServer",
    "SandboxStore",
    "TaskEvalResult",
    "TaskTelemetry",
    "evaluate_task_outcome",
    "format_eval_table",
    "render_task_page",
    "write_eval_report",
]
