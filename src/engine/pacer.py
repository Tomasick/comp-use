"""Unified action pacing, anti-double-press cooldown, and settle classification (Layer 2)."""

from __future__ import annotations

import asyncio
import contextlib
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from core.types import HarnessConfig, RilEvent, RilStep, RilText

_PRESS_EVENTS = frozenset({"click", "right", "middle", "double", "triple", "key"})
_CLICK_EVENTS = frozenset({"click", "right", "middle", "double", "triple"})
_TRANSITION_KEYS = frozenset({"return", "enter", "kp_enter", "tab", "escape", "esc"})
_TRANSITION_COMBOS = (
    ("alt", "left"),
    ("alt", "right"),
    ("ctrl", "t"),
    ("ctrl", "w"),
    ("ctrl", "l"),
    ("ctrl", "r"),
    ("ctrl", "tab"),
)
_CLICK_PREFIXES = ("click!", "right!", "middle!", "double!", "triple!")
_NAV_PREFIXES = (
    "key!alt,left",
    "key!alt,right",
    "key!ctrl,t",
    "key!ctrl,w",
    "key!ctrl,l",
    "key!ctrl,r",
    "key!ctrl,tab",
    "key!super,",
)
_REPEAT_CLICK_RADIUS = 16.0
type SettleMode = Literal["fixed", "first_change", "stabilize"]


@dataclass(frozen=True, slots=True)
class SettlePlan:
    """Timing parameters for waiting after an action (`poll_ms > 0` enables frame polling)."""

    initial_ms: int
    max_wait_ms: int
    poll_ms: int = 0
    debounce_ms: int = 0
    mode: SettleMode = "fixed"


async def cancellable_sleep(cancel_event: asyncio.Event, delay_ms: int) -> None:
    """Wait up to `delay_ms` milliseconds, waking immediately if `cancel_event` is set."""
    if delay_ms <= 0 or cancel_event.is_set():
        return
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(cancel_event.wait(), timeout=delay_ms / 1000.0)


@dataclass(frozen=True, slots=True)
class PacingProfile:
    """Single timing profile derived once from `HarnessConfig`."""

    instant_ms: int
    press_ms: int
    move_ms: int
    scroll_ms: int
    transition_ms: int
    wait_ms: int
    min_press_gap_ms: int
    repeat_cooldown_ms: int

    @classmethod
    def from_config(cls, config: HarnessConfig) -> PacingProfile:
        """Build a profile; `settle_ms <= 0` disables all pacing and cooldown delays."""
        if config.settle_ms <= 0:
            return cls(0, 0, 0, 0, 0, 0, 0, 0)
        return cls(
            instant_ms=max(0, config.settle_ms),
            press_ms=max(0, config.click_settle_ms),
            move_ms=max(0, config.move_settle_ms),
            scroll_ms=max(0, config.scroll_settle_ms),
            transition_ms=max(0, config.nav_settle_ms),
            wait_ms=max(0, config.noop_wait_ms),
            min_press_gap_ms=max(0, config.min_press_gap_ms),
            repeat_cooldown_ms=max(0, config.repeat_cooldown_ms),
        )

    def _is_transition_event(self, event: RilEvent) -> bool:
        if event.name == "key":
            lowered = tuple(k.lower() for k in event.args)
            if len(lowered) == 1 and lowered[0] in _TRANSITION_KEYS:
                return True
            if "super" in lowered or "meta" in lowered or "win" in lowered:
                return True
            return lowered in _TRANSITION_COMBOS
        if event.name == "type" and event.args:
            return "\n" in event.args[0] or "\\n" in event.args[0]
        return False

    def _is_transition_reply(self, inner: str) -> bool:
        if inner.startswith(_NAV_PREFIXES):
            return True
        if inner.startswith("key!") and inner[4:].strip().lower() in _TRANSITION_KEYS:
            return True
        return inner.startswith("type!") and ("\\n" in inner or "\n" in inner)

    def _action_kind(self, last_event: RilEvent | None, inner: str) -> str:
        name = last_event.name if last_event is not None else ""
        if name == "noop" or inner == "noop!":
            return "noop"
        if (last_event is not None and self._is_transition_event(last_event)) or (
            self._is_transition_reply(inner)
        ):
            return "transition"
        if name in ("keydown", "keyup") or inner.startswith(("keydown!", "keyup!")):
            return "key_hold"
        if name in _CLICK_EVENTS or inner.startswith(_CLICK_PREFIXES):
            return "click"
        for kind in ("scroll", "drag", "key", "move", "type"):
            if name == kind or inner.startswith(f"{kind}!"):
                return kind
        return "fixed"

    def _plan_for_kind(self, kind: str) -> SettlePlan:
        fixed = SettlePlan(self.instant_ms, self.instant_ms, mode="fixed")
        if kind == "fixed":
            return fixed
        if kind == "noop":
            return SettlePlan(
                min(40, self.wait_ms), self.wait_ms, poll_ms=35, debounce_ms=40, mode="first_change"
            )
        if kind == "transition":
            return SettlePlan(
                min(40, self.transition_ms),
                self.transition_ms,
                poll_ms=30,
                debounce_ms=40,
                mode="first_change",
            )
        if kind == "scroll":
            return SettlePlan(
                min(60, self.scroll_ms), self.scroll_ms, poll_ms=35, debounce_ms=0, mode="stabilize"
            )
        drag_cap = min(180, self.scroll_ms)
        if kind == "drag":
            return SettlePlan(
                min(40, drag_cap), drag_cap, poll_ms=30, debounce_ms=0, mode="stabilize"
            )
        type_cap = min(100, self.move_ms or 100)
        return {
            "click": SettlePlan(
                min(max(self.instant_ms, 80), self.press_ms),
                self.press_ms,
                poll_ms=25,
                debounce_ms=40,
                mode="first_change",
            ),
            "key": SettlePlan(
                min(self.instant_ms, self.move_ms), self.move_ms, poll_ms=25, mode="first_change"
            ),
            "key_hold": SettlePlan(
                min(25, self.instant_ms), max(60, self.instant_ms), 20, 0, "first_change"
            ),
            "move": SettlePlan(
                min(35, self.move_ms), self.move_ms, poll_ms=25, mode="first_change"
            ),
            "type": SettlePlan(
                min(self.instant_ms, 100), type_cap, poll_ms=25, mode="first_change"
            ),
        }.get(kind, fixed)

    def plan_settle(
        self,
        last_event: RilEvent | None,
        reply: str,
        *,
        last_step: RilStep | None = None,
    ) -> SettlePlan:
        """Classify the finished turn into a fixed, first-change, or stabilize `SettlePlan`."""
        if self.instant_ms <= 0:
            return SettlePlan(0, 0)
        if isinstance(last_step, RilText):
            return self._plan_for_kind("type")
        inner = _last_chain_segment(reply)
        return self._plan_for_kind(self._action_kind(last_event, inner))


def _last_chain_segment(reply: str) -> str:
    """Extract the final `>`-separated action segment from `reply`, ignoring `;note!`."""
    body = reply.strip().removeprefix("«").removesuffix("»")
    in_quote = False
    escaped = False
    seg_start = 0
    for idx, ch in enumerate(body):
        if escaped:
            escaped = False
            continue
        if in_quote:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_quote = False
            continue
        if ch == '"':
            in_quote = True
        elif ch == ">":
            seg_start = idx + 1
        elif ch == ";":
            return body[seg_start:idx].strip()
    return body[seg_start:].strip()


def _step_signature(step: RilStep) -> tuple[str, tuple[str, ...]] | None:
    if not isinstance(step, RilEvent) or step.name not in _PRESS_EVENTS:
        return None
    if step.name == "key":
        return ("key", tuple(sorted(k.lower() for k in (*step.held, *step.args))))
    return (step.name, step.args)


def _same_action(
    prev: tuple[str, tuple[str, ...]],
    curr: tuple[str, tuple[str, ...]],
) -> bool:
    if prev[0] != curr[0]:
        return False
    if prev[0] == "key":
        return prev[1] == curr[1]
    if prev[0] in _CLICK_EVENTS and len(prev[1]) >= 2 and len(curr[1]) >= 2:
        try:
            dx = float(prev[1][0]) - float(curr[1][0])
            dy = float(prev[1][1]) - float(curr[1][1])
            return math.hypot(dx, dy) <= _REPEAT_CLICK_RADIUS
        except ValueError:
            return prev[1] == curr[1]
    return prev[1] == curr[1]


class ActionPacer:
    """Tracks recent input timing to enforce minimum press gap and prevent double-presses."""

    def __init__(
        self,
        profile: PacingProfile,
        *,
        clock_ms: Callable[[], float] | None = None,
    ) -> None:
        self.profile = profile
        self._clock_ms = clock_ms or (lambda: time.perf_counter() * 1000.0)
        self._last_sig: tuple[str, tuple[str, ...]] | None = None
        self._last_at_ms: float | None = None

    def reset(self) -> None:
        """Forget last executed action timing."""
        self._last_sig = None
        self._last_at_ms = None

    def compute_pre_delay_ms(self, step: RilStep, *, frame_changed: bool) -> int:
        """Return milliseconds to wait before executing `step`."""
        sig = _step_signature(step)
        if sig is None or self._last_at_ms is None or self._last_sig is None:
            return 0
        elapsed = max(0.0, self._clock_ms() - self._last_at_ms)
        delay = max(0.0, self.profile.min_press_gap_ms - elapsed)
        if not frame_changed and _same_action(self._last_sig, sig):
            delay = max(delay, self.profile.repeat_cooldown_ms - elapsed)
        return math.ceil(delay) if delay > 0 else 0

    def record_step(self, step: RilStep) -> None:
        """Record execution time for press events (clicks and key chords)."""
        sig = _step_signature(step)
        if sig is None:
            return
        self._last_sig = sig
        self._last_at_ms = self._clock_ms()

    async def pace_before_execute(
        self,
        step: RilStep,
        cancel_event: asyncio.Event,
        *,
        frame_changed: bool,
    ) -> int:
        """Sleep for the required pre-execution gap unless cancelled; return planned delay."""
        delay_ms = self.compute_pre_delay_ms(step, frame_changed=frame_changed)
        if delay_ms > 0:
            await cancellable_sleep(cancel_event, delay_ms)
        return delay_ms

    def plan_settle(
        self,
        last_event: RilEvent | None,
        reply: str,
        *,
        last_step: RilStep | None = None,
    ) -> SettlePlan:
        """Delegate post-turn settle plan computation to the active profile."""
        return self.profile.plan_settle(last_event, reply, last_step=last_step)
