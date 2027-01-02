"""Multi-step periodic action-loop detector scoped to the active task (Layer 2)."""

from __future__ import annotations

from collections.abc import Sequence

from engine.history_models import SCREEN_UNCHANGED_MARKER, HistoryTurn

LOOP_MIN_STREAK = 2
NOOP_STREAK_MIN = 3
CYCLE_MAX_PERIOD = 8
SATURATION_WINDOW = 10
SATURATION_MIN_COUNT = 4
COORD_BUCKET = 32

_TERMINAL_PREFIXES = ("«done!", "«answer!", "«fail!")
_POINTER_PREFIXES = (
    "click!",
    "double!",
    "right!",
    "middle!",
    "triple!",
    "move!",
    "mousedown!",
    "mouseup!",
)


def canonicalize_action(reply: str) -> str:
    """Normalize a RIL action reply so jittered clicks and scrolls compare stably."""
    text = reply.strip().strip("«»").strip()
    if not text:
        return ""
    low = " ".join(text.split()).lower()
    if low.startswith("noop!"):
        return "noop!"
    if low.startswith("scroll!") and ">" not in low:
        arg = low[len("scroll!") :].split(",", 1)[0].strip()
        return "scroll!down" if arg.startswith("-") else "scroll!up"
    if ">" not in low and low.startswith(_POINTER_PREFIXES):
        name, rest = low.split("!", 1)
        parts = rest.split(",")
        if len(parts) >= 2:
            try:
                bx = int(float(parts[0])) // COORD_BUCKET
                by = int(float(parts[1])) // COORD_BUCKET
                return f"{name}!{bx},{by}"
            except ValueError:
                return low
    return low


def _current_task_turns(turns: Sequence[HistoryTurn]) -> list[HistoryTurn]:
    if not turns:
        return []
    cur_tid = turns[-1].task_id
    if cur_tid is None:
        return list(turns)
    out: list[HistoryTurn] = []
    for turn in reversed(turns):
        if turn.task_id != cur_tid:
            break
        out.append(turn)
    out.reverse()
    return out


_CLICK_HINT_PREFIXES = ("«click!", "«double!", "«right!")


def _repeat_hint(action: str, detail: str) -> str:
    clean = action.strip()
    if clean.startswith(_CLICK_HINT_PREFIXES):
        return (
            f"{clean} {detail} — do NOT repeat the same spot; "
            "check where the red (+) crosshair landed vs the target and shift X,Y"
        )
    return f"{clean} {detail} — do NOT repeat it, try a different approach!"


def _detect_no_effect_repeat(task_turns: Sequence[HistoryTurn], frame_changed: bool) -> str | None:
    if frame_changed or not task_turns:
        return None
    action = task_turns[-1].reply.strip()
    if not action or action.startswith(("«noop!", *_TERMINAL_PREFIXES)):
        return None
    target = canonicalize_action(action)
    streak = 1
    for idx in range(len(task_turns) - 2, -1, -1):
        if SCREEN_UNCHANGED_MARKER not in task_turns[idx + 1].stamp:
            break
        if canonicalize_action(task_turns[idx].reply) != target:
            break
        streak += 1
    if streak < LOOP_MIN_STREAK:
        return None
    if action.startswith("«scroll!"):
        edge = "bottom boundary" if action.startswith("«scroll!-") else "top boundary"
        return (
            f"{action} had no effect {streak}x ({edge}? negative=down, positive=up; do not repeat)"
        )
    if action.startswith(_CLICK_HINT_PREFIXES):
        return _repeat_hint(action, f"had no effect {streak}x")
    return f"{action} had no effect {streak}x — do NOT repeat it, try a different action or answer!"


def _detect_noop_streak(canons: Sequence[str]) -> str | None:
    streak = 0
    for item in reversed(canons):
        if item != "noop!":
            break
        streak += 1
    if streak < NOOP_STREAK_MIN:
        return None
    return (
        f"{streak} consecutive «noop!» turns — stop waiting, inspect the screen "
        "and act (click/scroll/navigate) or answer!"
    )


def _is_monotonic_scroll(seq: Sequence[str]) -> bool:
    return bool(seq) and all(item == seq[0] and item.startswith("scroll!") for item in seq)


def _detect_periodic_cycle(canons: Sequence[str], raw_replies: Sequence[str]) -> str | None:
    last = canons[-1]
    if (
        len(canons) >= 3
        and last
        and last != "noop!"
        and not last.startswith("scroll!")
        and canons[-2] == last
        and canons[-3] == last
    ):
        return _repeat_hint(raw_replies[-1], "repeated 3x in a row")
    max_p = min(CYCLE_MAX_PERIOD, len(canons) // 2)
    for period in range(2, max_p + 1):
        tail = canons[-period:]
        if tail != canons[-2 * period : -period]:
            continue
        if not any(item and item != "noop!" for item in tail):
            continue
        if _is_monotonic_scroll(tail):
            continue
        return (
            f"Repeating {period}-step action cycle detected ({raw_replies[-1].strip()}) — "
            "STOP repeating this sequence and change strategy!"
        )
    return None


def _detect_action_saturation(canons: Sequence[str], raw_replies: Sequence[str]) -> str | None:
    last = canons[-1]
    if not last or last == "noop!" or last.startswith("scroll!"):
        return None
    window = canons[-SATURATION_WINDOW:]
    count = sum(1 for item in window if item == last)
    if count < SATURATION_MIN_COUNT:
        return None
    return _repeat_hint(raw_replies[-1], f"repeated {count}x in the last {len(window)} turns")


def detect_action_loop(turns: Sequence[HistoryTurn], frame_changed: bool) -> str | None:
    """Detect no-effect repeats, noop streaks, periodic cycles (1..8), or action saturation."""
    task_turns = _current_task_turns(turns)
    if not task_turns or task_turns[-1].reply.strip().startswith(_TERMINAL_PREFIXES):
        return None
    no_eff = _detect_no_effect_repeat(task_turns, frame_changed)
    if no_eff is not None:
        return no_eff
    raws = [t.reply for t in task_turns]
    canons = [canonicalize_action(r) for r in raws]
    return (
        _detect_noop_streak(canons)
        or _detect_periodic_cycle(canons, raws)
        or _detect_action_saturation(canons, raws)
    )
