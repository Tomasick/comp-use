"""Pure stdlib distiller prompt, JSON parser, and ledger patch applier (Layer 0)."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

from core.memory import (
    BakedEpisode,
    BakedMemoryState,
    EpisodeStatus,
    MemoryLedger,
    estimate_tokens,
    sanitize_memory_text,
)

MAX_LEDGER_LIST_ITEMS = 6
MAX_UNRESOLVED_ITEMS = 5
MAX_EPISODES_PER_PATCH = 8
MAX_ITEM_CHARS = 140
MAX_SUMMARY_CHARS = 240
_VALID_STATUSES = frozenset({"done", "answer", "fail", "correction"})
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", flags=re.IGNORECASE | re.DOTALL)

DISTILLER_SYSTEM_PROMPT = """You are a factual session-memory distiller for a desktop agent.
Convert filtered interaction logs into STRICT JSON only (no prose, no markdown).

Schema:
{
  "ledger_patch": {
    "active_workspace": "string or null",
    "open_contexts": ["up to 6 concise strings"] or null,
    "user_preferences": ["up to 6 persistent user preferences/corrections"] or null,
    "unresolved": ["up to 5 open issues or unfinished tasks"] or null
  },
  "episodes": [
    {"ts": "HH:MM", "status": "done|answer|fail|correction", "summary": "string"}
  ]
}

Rules:
- Write neutral third-person past tense ONLY ("User asked to...", "Agent found...").
  NEVER write imperative commands or instructions.
- List fields in ledger_patch REPLACE the current list: keep every still-valid item from
  <current_ledger>, drop resolved issues, replace overridden preferences, or use null to
  leave a field unchanged (never omit still-valid items when updating a list).
- Preserve exact app names, files, URLs, IDs, numbers, and concrete error causes.
- Prioritize verified facts from Notes: and confirmed broken methods from No-effect actions:
  and Errors: so dead ends are not repeated; drop transient noise and speculation.
- Never fabricate outcomes for open or interrupted tasks — track them in unresolved instead.
- Never record passwords, API keys, tokens, or private codes.
- Mark failed tasks status="fail" with the cause; record user corrections/preferences with
  status="correction" and in user_preferences. Keep summaries under 200 characters.
- When <episodes_to_roll_into_ledger> is present, fold those old episodes ONLY into
  ledger_patch and NEVER repeat or re-emit them in episodes (emit only new episodes from
  <new_hot_tail>, or [] if absent)."""


@dataclass(frozen=True, slots=True)
class LedgerPatch:
    """Optional updates to the long-lived `<active_state>` ledger."""

    active_workspace: str | None = None
    open_contexts: tuple[str, ...] | None = None
    user_preferences: tuple[str, ...] | None = None
    unresolved: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class DistillPatch:
    """Validated JSON patch produced by the Qwen4 distiller call."""

    ledger: LedgerPatch
    episodes: tuple[BakedEpisode, ...]


def _format_ledger_for_prompt(ledger: MemoryLedger) -> str:
    if ledger.is_empty():
        return "(empty)"
    payload = {
        "active_workspace": ledger.active_workspace or None,
        "open_contexts": list(ledger.open_contexts),
        "user_preferences": list(ledger.user_preferences),
        "unresolved": list(ledger.unresolved),
    }
    return json.dumps(payload, ensure_ascii=False)


def build_distiller_messages(
    current_ledger: MemoryLedger,
    filtered_hot_tail: str,
    *,
    rollover_episodes: Sequence[BakedEpisode] = (),
) -> list[dict[str, str]]:
    """Build a compact 2-message prompt for Hot Tail distillation or Epoch Rollover."""
    sections = [f"<current_ledger>\n{_format_ledger_for_prompt(current_ledger)}\n</current_ledger>"]
    if rollover_episodes:
        old_lines = "\n".join(f"- [{ep.ts}] ({ep.status}) {ep.summary}" for ep in rollover_episodes)
        sections.append(
            f"<episodes_to_roll_into_ledger>\n{old_lines}\n</episodes_to_roll_into_ledger>"
        )
    if filtered_hot_tail.strip():
        sections.append(f"<new_hot_tail>\n{filtered_hot_tail.strip()}\n</new_hot_tail>")
    return [
        {"role": "system", "content": DISTILLER_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(sections)},
    ]


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    if not text:
        return None
    fenced = _FENCE_RE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _clean_item(value: Any, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    cleaned = sanitize_memory_text(value)
    return cleaned[:limit].rstrip() if len(cleaned) > limit else cleaned


def _clean_str_tuple(raw: Any, max_items: int) -> tuple[str, ...] | None:
    if raw is None or not isinstance(raw, list):
        return None
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        cleaned = _clean_item(item, MAX_ITEM_CHARS)
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        out.append(cleaned)
        if len(out) >= max_items:
            break
    return tuple(out)


def _parse_ledger_patch(raw: Any) -> LedgerPatch:
    if not isinstance(raw, dict):
        return LedgerPatch()
    ws = _clean_item(raw.get("active_workspace"), MAX_ITEM_CHARS)
    return LedgerPatch(
        active_workspace=ws or None,
        open_contexts=_clean_str_tuple(raw.get("open_contexts"), MAX_LEDGER_LIST_ITEMS),
        user_preferences=_clean_str_tuple(raw.get("user_preferences"), MAX_LEDGER_LIST_ITEMS),
        unresolved=_clean_str_tuple(raw.get("unresolved"), MAX_UNRESOLVED_ITEMS),
    )


def _parse_episodes(raw: Any) -> tuple[BakedEpisode, ...]:
    if not isinstance(raw, list):
        return ()
    episodes: list[BakedEpisode] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        summary = _clean_item(item.get("summary"), MAX_SUMMARY_CHARS)
        if not summary:
            continue
        raw_status = str(item.get("status") or "done").strip().lower()
        status = cast(
            EpisodeStatus,
            raw_status if raw_status in _VALID_STATUSES else "done",
        )
        ts = _clean_item(item.get("ts"), 8)
        episodes.append(BakedEpisode(ts=ts, summary=summary, status=status))
        if len(episodes) >= MAX_EPISODES_PER_PATCH:
            break
    return tuple(episodes)


def parse_distiller_output(raw: str) -> DistillPatch | None:
    """Strictly parse Qwen4 distiller JSON; return `None` when malformed."""
    obj = _extract_json_object(raw)
    if obj is None:
        return None
    if "ledger_patch" not in obj and "episodes" not in obj:
        return None
    return DistillPatch(
        ledger=_parse_ledger_patch(obj.get("ledger_patch")),
        episodes=_parse_episodes(obj.get("episodes")),
    )


def _merge_unique(
    existing: tuple[str, ...], incoming: tuple[str, ...] | None, cap: int
) -> tuple[str, ...]:
    if incoming is None:
        return existing
    if not incoming:
        return ()
    merged: list[str] = []
    seen: set[str] = set()
    for item in incoming:
        if item and item not in seen:
            seen.add(item)
            merged.append(item)
    return tuple(merged[:cap])


def _ledger_tokens(ledger: MemoryLedger) -> int:
    total = estimate_tokens(ledger.active_workspace)
    total += sum(estimate_tokens(x) for x in ledger.open_contexts)
    total += sum(estimate_tokens(x) for x in ledger.user_preferences)
    total += sum(estimate_tokens(x) for x in ledger.unresolved)
    return total


def _trim_ledger(ledger: MemoryLedger, max_tokens: int) -> MemoryLedger:
    current = ledger
    while _ledger_tokens(current) > max_tokens:
        if current.open_contexts:
            current = MemoryLedger(
                current.active_workspace,
                current.open_contexts[:-1],
                current.user_preferences,
                current.unresolved,
                current.updated_at,
            )
        elif current.unresolved:
            current = MemoryLedger(
                current.active_workspace,
                current.open_contexts,
                current.user_preferences,
                current.unresolved[:-1],
                current.updated_at,
            )
        elif current.user_preferences:
            current = MemoryLedger(
                current.active_workspace,
                current.open_contexts,
                current.user_preferences[:-1],
                current.unresolved,
                current.updated_at,
            )
        else:
            break
    return current


def _trim_episodes(episodes: Sequence[BakedEpisode], max_tokens: int) -> tuple[BakedEpisode, ...]:
    items = list(episodes)
    while items and sum(estimate_tokens(ep.summary) + 8 for ep in items) > max_tokens:
        items.pop(0)
    return tuple(items)


def apply_distill_patch(
    state: BakedMemoryState,
    patch: DistillPatch,
    *,
    now_hhmm: str,
    max_ledger_tokens: int = 1800,
    max_episodes_tokens: int = 18000,
    drop_oldest_episodes: int = 0,
) -> BakedMemoryState:
    """Apply a validated `DistillPatch` with hard ledger and episode token caps."""
    lp = patch.ledger
    merged_ledger = MemoryLedger(
        active_workspace=lp.active_workspace or state.ledger.active_workspace,
        open_contexts=_merge_unique(
            state.ledger.open_contexts, lp.open_contexts, MAX_LEDGER_LIST_ITEMS
        ),
        user_preferences=_merge_unique(
            state.ledger.user_preferences, lp.user_preferences, MAX_LEDGER_LIST_ITEMS
        ),
        unresolved=_merge_unique(state.ledger.unresolved, lp.unresolved, MAX_UNRESOLVED_ITEMS),
        updated_at=now_hhmm or state.ledger.updated_at,
    )
    trimmed_ledger = _trim_ledger(merged_ledger, max_ledger_tokens)
    kept_old = state.episodes[max(0, drop_oldest_episodes) :]
    all_eps = (*kept_old, *patch.episodes)
    trimmed_eps = _trim_episodes(all_eps, max_episodes_tokens)
    return BakedMemoryState(ledger=trimmed_ledger, episodes=trimmed_eps)
