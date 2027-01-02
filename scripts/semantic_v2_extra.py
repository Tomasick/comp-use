"""Dataset v2 extensions: hard-negative families, multi-turn goals, and curated split."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from scripts.semantic_vocab import (
    OOV_ROUTES,
    OOV_SPLIT_NEG,
    OOV_SPLIT_POS,
    TRAIN_APPS_EN,
    TRAIN_APPS_RU,
    TRAIN_VERBS_EN,
    TRAIN_VERBS_RU,
)

_FRAMING_RU = (
    "так учитывая что ты прочитал всю эту темку",
    "но я понял я тебя спросил",
    "давай я тебе дам задачу",
    "ещё раз я тебе говорю",
    "я тебя прошу показать как",
    "слушай короче смотри",
    "значит смотри твоя задача",
)
_FRAMING_EN = (
    "so given that you read the post",
    "okay listen let me give you a task",
    "i already told you before",
    "yeah i understand what you mean",
)
_ACK_RU = (
    "да я вижу давайте",
    "отлично всё готово",
    "понятно прочитал",
    "всё установилось",
    "да я понял",
)
_ACK_EN = (
    "yeah i see scroll",
    "great it is done",
    "okay got it",
)
_TITLES_RU = (
    "«Обзор оптимизация агента»",
    "«Настройки профиля»",
    "«Последние обновления»",
    "«История запросов»",
    "«Поиск моделей»",
)
_TITLES_EN = (
    "«Agent Optimization»",
    "«Profile Settings»",
    "«Recent Updates»",
    "«Model Search»",
)
_HANGING_RU = (
    "то есть стабильнее в цепочках то есть когда нужно нам",
    "ты что не видишь что у тебя есть внизу",
    "мне нужно чтобы ты показал который используется в",
    "там он мне предлагает использовать",
    "вот сейчас у меня на",
)
_HANGING_EN = (
    "what do you see down there in",
    "i need you to show the one used in",
    "so when we actually need to",
)
_PROFANITY_RU = (
    "ты тупой блядь идиот",
    "ты тупорылый блядь эта вкладка называется",
    "ой блядь в",
    "какая блять ерунда я тебе говорю",
    "нет ты блядь идиот",
)
_PROFANITY_EN = (
    "you idiot that tab is called",
    "fuck wrong tab i told you",
    "no wait what the hell",
)
_SHORT_ANSWERS_RU = (
    "Открыл страницу",
    "Прокрутил вверх",
    "Показал ответ",
    "Привет! Чем могу помочь?",
    "Готово",
)
_SHORT_ANSWERS_EN = (
    "Opened the page",
    "Scrolled up",
    "Showed the answer",
    "Hi! How can I help?",
    "Done",
)


def make_v2_hard_neg_words(rng: random.Random, lang: str) -> Sequence[str]:
    """Generate compositional RU/EN hard negatives matching real streaming failure modes."""
    is_en = lang == "en"
    verbs = TRAIN_VERBS_EN if is_en else TRAIN_VERBS_RU
    apps = TRAIN_APPS_EN if is_en else TRAIN_APPS_RU
    bucket = rng.randrange(5)
    if bucket == 0:
        lead = rng.choice(_FRAMING_EN if is_en else _FRAMING_RU)
        return f"{lead} {rng.choice(verbs)} {rng.choice(apps)}".split()
    if bucket == 1:
        ack = rng.choice(_ACK_EN if is_en else _ACK_RU)
        return f"{ack} {rng.choice(verbs)} {rng.choice(apps)}".split()
    if bucket == 2:
        title = rng.choice(_TITLES_EN if is_en else _TITLES_RU)
        prefix = "in the tab" if is_en else "во вкладке"
        return f"{prefix} {title} {rng.choice(verbs)}".split()
    if bucket == 3:
        hang = rng.choice(_HANGING_EN if is_en else _HANGING_RU)
        return f"{hang} {rng.choice(apps)}".split()
    prof = rng.choice(_PROFANITY_EN if is_en else _PROFANITY_RU)
    return f"{prof} {rng.choice(apps)}".split()


def format_multiturn_goal(
    rng: random.Random,
    base_goal: str,
    followups: Sequence[str],
    lang: str,
    *,
    force_answer: bool = False,
) -> str:
    """Format realistic `VoiceGoalTracker` multi-turn `goal_text` strings with `|` and `->`."""
    ans_pool = _SHORT_ANSWERS_EN if lang == "en" else _SHORT_ANSWERS_RU
    if force_answer:
        return f"{base_goal} -> {rng.choice(ans_pool)}"
    roll = rng.random()
    if roll < 0.45:
        return base_goal
    if roll < 0.65 and followups:
        return f"{base_goal} | {rng.choice(followups)}"
    if roll < 0.85:
        return f"{base_goal} -> {rng.choice(ans_pool)}"
    if followups:
        return f"{base_goal} | {rng.choice(followups)} -> {rng.choice(ans_pool)}"
    return f"{base_goal} -> {rng.choice(ans_pool)}"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _stratified_split(
    rows: list[dict[str, Any]], key_fn: Any, seed: int, eval_ratio: float = 0.2
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    groups: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[key_fn(row)].append(row)
    rng = random.Random(seed)  # noqa: S311 - deterministic stratified split
    train_out: list[dict[str, Any]] = []
    eval_out: list[dict[str, Any]] = []
    for key in sorted(groups.keys(), key=str):
        items = list(groups[key])
        rng.shuffle(items)
        n_eval = max(1, round(len(items) * eval_ratio)) if len(items) >= 3 else 0
        eval_out.extend(items[:n_eval])
        train_out.extend(items[n_eval:])
    return train_out, eval_out


def load_and_split_curated(
    curated_dir: Path, seed: int
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Load curated real-log v3/v2 sets and split deterministically into 80/20 train/eval."""
    split_rows = _read_jsonl(curated_dir / "real_v2_split.jsonl")
    route_v3 = curated_dir / "real_v3_route.jsonl"
    route_path = route_v3 if route_v3.is_file() else (curated_dir / "real_v2_route.jsonl")
    route_rows = _read_jsonl(route_path)
    s_train, s_eval = _stratified_split(
        split_rows, lambda r: r.get("split_word_idx") is not None, seed
    )
    r_train, r_eval = _stratified_split(route_rows, lambda r: str(r.get("label")), seed + 1)
    return s_train, s_eval, r_train, r_eval


def merge_curated(
    rng: random.Random,
    base_rows: list[dict[str, Any]],
    curated_train: list[dict[str, Any]],
    repeat: int,
) -> list[dict[str, Any]]:
    """Upsample curated train examples and shuffle into the synthetic pool."""
    merged = [*base_rows, *(dict(r) for r in curated_train for _ in range(repeat))]
    rng.shuffle(merged)
    return merged


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a list of dicts as UTF-8 JSONL, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
    path.write_text(text + ("\n" if text else ""), encoding="utf-8")


def build_oov_suite(
    route_cases: Sequence[tuple[str, str, str, str]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Build strictly disjoint zero-shot OOV eval suite for split and route heads."""
    split_pos = [
        {
            "open_words": o.split(),
            "tail_words": t.split(),
            "split_word_idx": i,
            "lang": "oov",
            "is_hard_neg": False,
        }
        for o, t, i in OOV_SPLIT_POS
    ]
    split_neg = [
        {
            "open_words": o.split(),
            "tail_words": t.split(),
            "split_word_idx": None,
            "lang": "oov",
            "is_hard_neg": True,
        }
        for o, t in OOV_SPLIT_NEG
    ]
    cases = route_cases if route_cases is not None else OOV_ROUTES
    route = [
        {
            "status": s,
            "goal_text": "" if s == "NONE" else g,
            "chunk_text": c,
            "label": lbl,
            "lang": "oov",
        }
        for s, g, c, lbl in cases
    ]
    return {"split_pos": split_pos, "split_neg": split_neg, "route": route}


def write_v2_outputs(
    out_dir: Path,
    split_pair: tuple[list[dict[str, Any]], list[dict[str, Any]]],
    route_pair: tuple[list[dict[str, Any]], list[dict[str, Any]]],
    oov: dict[str, list[dict[str, Any]]],
    real_eval: list[dict[str, Any]],
) -> None:
    """Write train/val/OOV/real-eval JSONL files for a generated dataset."""
    write_jsonl(out_dir / "split_train.jsonl", split_pair[0])
    write_jsonl(out_dir / "split_val.jsonl", split_pair[1])
    write_jsonl(out_dir / "route_train.jsonl", route_pair[0])
    write_jsonl(out_dir / "route_val.jsonl", route_pair[1])
    write_jsonl(out_dir / "hard_negatives.jsonl", oov["split_neg"])
    if real_eval:
        write_jsonl(out_dir / "real_eval.jsonl", real_eval)
    write_jsonl(
        out_dir / "oov_eval.jsonl",
        [
            *({"task": "split", **r} for r in oov["split_pos"]),
            *({"task": "split", **r} for r in oov["split_neg"]),
            *({"task": "route", **r} for r in oov["route"]),
        ],
    )
