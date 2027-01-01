"""Single-thread background worker with drop-stale split coalescing for semantic routing."""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from dataclasses import dataclass

from adapters.semantic.config import SemanticRouterConfig
from adapters.semantic.onnx_predictor import OnnxSemanticPredictor, SemanticModelUnavailable
from core.semantic_types import GoalStatus, RouteResult, SemanticPredictor, SplitResult

SplitCallback = Callable[[int, int, SplitResult], None]


@dataclass(frozen=True, slots=True)
class _SplitJob:
    utterance_id: int
    revision: int
    open_words: tuple[str, ...]
    tail_words: tuple[str, ...]
    callback: SplitCallback


@dataclass(frozen=True, slots=True)
class _RouteJob:
    status: GoalStatus
    goal_text: str
    chunk_text: str
    future: Future[RouteResult]


class AsyncSemanticWorker:
    """Runs Head 1/Head 2 predictions on one CPU thread without blocking STT or asyncio."""

    def __init__(self, predictor: SemanticPredictor) -> None:
        self._predictor = predictor
        self._cond = threading.Condition()
        self._pending_split: _SplitJob | None = None
        self._route_queue: deque[_RouteJob] = deque()
        self._closed = False
        self._thread = threading.Thread(target=self._loop, name="semantic-router", daemon=True)
        self._thread.start()

    def submit_split(
        self,
        utterance_id: int,
        revision: int,
        open_words: Sequence[str],
        tail_words: Sequence[str],
        callback: SplitCallback,
    ) -> None:
        """Schedule a Head 1 split check, replacing any unstarted stale split job."""
        job = _SplitJob(
            utterance_id=utterance_id,
            revision=revision,
            open_words=tuple(open_words),
            tail_words=tuple(tail_words),
            callback=callback,
        )
        with self._cond:
            if self._closed:
                return
            self._pending_split = job
            self._cond.notify()

    def route(
        self,
        status: GoalStatus,
        goal_text: str,
        chunk_text: str,
        *,
        timeout_s: float = 2.0,
    ) -> RouteResult:
        """Run Head 2 goal classification on the worker thread with priority over splits."""
        fut: Future[RouteResult] = Future()
        job = _RouteJob(status=status, goal_text=goal_text, chunk_text=chunk_text, future=fut)
        with self._cond:
            if self._closed:
                raise RuntimeError("semantic worker is closed")
            self._route_queue.append(job)
            self._cond.notify()
        return fut.result(timeout=timeout_s)

    def _next_job(self) -> _RouteJob | _SplitJob | None:
        with self._cond:
            while not self._closed and not self._route_queue and self._pending_split is None:
                self._cond.wait()
            if self._route_queue:
                return self._route_queue.popleft()
            if self._pending_split is not None:
                job = self._pending_split
                self._pending_split = None
                return job
            return None

    def _loop(self) -> None:
        while True:
            job = self._next_job()
            if job is None:
                break
            if isinstance(job, _RouteJob):
                try:
                    res = self._predictor.predict_route(job.status, job.goal_text, job.chunk_text)
                    job.future.set_result(res)
                except Exception as exc:
                    job.future.set_exception(exc)
                continue
            try:
                split_res = self._predictor.predict_split(job.open_words, job.tail_words)
            except Exception as exc:
                logging.getLogger(__name__).warning("semantic split failed: %s", exc)
                continue
            job.callback(job.utterance_id, job.revision, split_res)
        self._predictor.close()

    def close(self) -> None:
        """Stop the background worker thread and release predictor resources."""
        with self._cond:
            self._closed = True
            self._pending_split = None
            while self._route_queue:
                pending = self._route_queue.popleft()
                if not pending.future.done():
                    pending.future.cancel()
            self._cond.notify_all()
        self._thread.join(timeout=2.0)


def try_load_semantic_worker(
    cfg: SemanticRouterConfig,
) -> tuple[AsyncSemanticWorker | None, str | None]:
    """Load the ONNX semantic worker if enabled and available, else return fallback reason."""
    if not cfg.enabled:
        return None, "semantic router disabled in config"
    try:
        predictor = OnnxSemanticPredictor(cfg)
    except (SemanticModelUnavailable, OSError, RuntimeError) as exc:
        return (
            None,
            f"semantic model unavailable ({exc}) — falling back to 'committed' mode; "
            "use pre-trained weights or train on your runs",
        )
    return AsyncSemanticWorker(predictor), None
