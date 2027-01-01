"""High-diversity compositional RU+EN dataset builder with strict zero-shot OOV holdout."""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from scripts.semantic_v2_extra import (
    build_oov_suite,
    format_multiturn_goal,
    load_and_split_curated,
    make_v2_hard_neg_words,
    merge_curated,
    write_jsonl,
    write_v2_outputs,
)
from scripts.semantic_vocab import (
    CORRECTIONS_EN,
    CORRECTIONS_RU,
    DOMAINS_EN,
    DOMAINS_RU,
    GREETINGS_EN,
    GREETINGS_RU,
    NOISE_SHARDS,
    OOV_APPS_LOWER,
    PRAISE_EN,
    PRAISE_RU,
    TRAIN_APPS_EN,
    TRAIN_APPS_RU,
    TRAIN_COMPOUNDS_EN,
    TRAIN_COMPOUNDS_RU,
    TRAIN_LEADINS_EN,
    TRAIN_LEADINS_RU,
    TRAIN_MODS_EN,
    TRAIN_MODS_RU,
    TRAIN_MSG_BODIES_EN,
    TRAIN_MSG_BODIES_RU,
    TRAIN_NAMES_EN,
    TRAIN_NAMES_RU,
    TRAIN_VERBS_EN,
    TRAIN_VERBS_RU,
)

DOMAIN_KEYS = tuple(DOMAINS_RU.keys())
CONNS_RU = ("", "", "и", "потом", "дальше", "затем", "а потом")
CONNS_EN = ("", "", "and", "then", "next", "after that")


def _style(rng: random.Random, text: str) -> str:
    if not text or rng.random() < 0.45:
        return text
    s = text[0].upper() + text[1:]
    return s + rng.choice(("", ".", ".", "?", "!"))


def _svo(rng: random.Random, lang: str) -> str:
    if lang == "en":
        v, a = rng.choice(TRAIN_VERBS_EN), rng.choice(TRAIN_APPS_EN)
        return f"{v} {a} {rng.choice(TRAIN_MODS_EN)}" if rng.random() < 0.35 else f"{v} {a}"
    v, a = rng.choice(TRAIN_VERBS_RU), rng.choice(TRAIN_APPS_RU)
    return f"{v} {a} {rng.choice(TRAIN_MODS_RU)}" if rng.random() < 0.35 else f"{v} {a}"


def _sov_complete(rng: random.Random, lang: str) -> str:
    if lang == "en":
        return f"{rng.choice(TRAIN_APPS_EN)} {rng.choice(('close', 'open', 'check'))}"
    obj = rng.choice(("эту вкладку", "окно", "поп-ап справа", "выше", "пониже", "звук", "видео"))
    verb = rng.choice(("закрой", "выключи", "сделай", "поставь", "убери", "открой", "переведи"))
    return f"{obj} {verb}"


def _split_row(
    open_w: Sequence[str],
    tail_w: Sequence[str],
    idx: int | None,
    lang: str,
    *,
    hard: bool = False,
) -> dict[str, Any]:
    return {
        "open_words": list(open_w),
        "tail_words": list(tail_w),
        "split_word_idx": idx,
        "lang": lang,
        "is_hard_neg": hard,
    }


def _make_split_pos(rng: random.Random, lang: str) -> dict[str, Any]:
    pat = rng.random()
    c1 = _sov_complete(rng, lang) if pat < 0.15 else _svo(rng, lang)
    if pat >= 0.15 and pat < 0.35:
        lead = rng.choice(TRAIN_LEADINS_EN if lang == "en" else TRAIN_LEADINS_RU)
        c1 = f"{lead} {c1}"
    elif 0.35 <= pat < 0.48:
        c1 = rng.choice(
            ("what did he write", "do you see it", "why did you pause")
            if lang == "en"
            else ("видишь что он пишет", "чё ты тупишь блядь", "где эта кнопка", "что там пишут")
        )
    c2 = _svo(rng, lang)
    conn = rng.choice(CONNS_EN if lang == "en" else CONNS_RU)
    w1 = c1.split()
    rest = [*conn.split(), *c2.split()] if conn else c2.split()
    if rng.random() < 0.35:
        c3 = _svo(rng, lang)
        rest = [*rest, *rng.choice(CONNS_EN if lang == "en" else CONNS_RU).split(), *c3.split()]
    # Mirror real TinyASR distribution: ~65% empty tail (all words in open), ~35% non-empty tail.
    if rng.random() < 0.65:
        extra = rng.randint(1, min(4, len(rest)))
        return _split_row([*w1, *rest[:extra]], [], len(w1) - 1, lang)
    extra = rng.randint(0, min(3, max(0, len(rest) - 1)))
    return _split_row(
        [*w1, *rest[:extra]], rest[extra : extra + rng.randint(1, 3)], len(w1) - 1, lang
    )


def _neg_words(rng: random.Random, lang: str, r: float) -> tuple[Sequence[str], bool]:
    is_en = lang == "en"
    if r < 0.25:
        return _svo(rng, lang).split(), False
    if r < 0.45:
        comp = rng.choice(TRAIN_COMPOUNDS_EN if is_en else TRAIN_COMPOUNDS_RU)
        v = rng.choice(("search", "find", "open") if is_en else ("найди", "открой", "покажи"))
        return f"{v} {comp}".split(), True
    if r < 0.62:
        names = TRAIN_NAMES_EN if is_en else TRAIN_NAMES_RU
        bodies = TRAIN_MSG_BODIES_EN if is_en else TRAIN_MSG_BODIES_RU
        verb = "tell" if is_en else "напиши"
        return f"{verb} {rng.choice(names)} {rng.choice(bodies)}".split(), True
    prefs = (
        (TRAIN_MODS_EN if is_en else TRAIN_MODS_RU)
        if r < 0.80
        else (TRAIN_LEADINS_EN if is_en else TRAIN_LEADINS_RU)
    )
    verbs = TRAIN_VERBS_EN if is_en else TRAIN_VERBS_RU
    apps = TRAIN_APPS_EN if is_en else TRAIN_APPS_RU
    return f"{rng.choice(prefs)} {rng.choice(verbs)} {rng.choice(apps)}".split(), True


def _make_split_neg(rng: random.Random, lang: str) -> dict[str, Any]:
    if rng.random() < 0.38:
        words, hard = make_v2_hard_neg_words(rng, lang), True
    else:
        words, hard = _neg_words(rng, lang, rng.random())
    if rng.random() < 0.65:
        return _split_row(words, [], None, lang, hard=hard)
    cut = rng.randint(1, len(words)) if len(words) > 1 else 1
    return _split_row(words[:cut], words[cut:], None, lang, hard=hard)


def _route_row(status: str, goal: str, chunk: str, label: str, lang: str) -> dict[str, Any]:
    return {
        "status": status,
        "goal_text": "" if status == "NONE" else goal,
        "chunk_text": chunk,
        "label": label,
        "lang": lang,
    }


def _make_route_new(
    rng: random.Random, doms: Any, greets: tuple[str, ...], lang: str
) -> dict[str, Any]:
    r = rng.random()
    if r < 0.22:
        return _route_row("NONE", "", _style(rng, rng.choice(greets)), "NEW_GOAL", lang)
    if r < 0.48:
        d1 = rng.choice(DOMAIN_KEYS)
        st = rng.choice(("ANSWER", "ANSWER", "DONE"))
        base = rng.choice(greets)
        g = format_multiturn_goal(rng, base, (), lang, force_answer=(st == "ANSWER"))
        return _route_row(st, g, _style(rng, rng.choice(doms[d1][0])), "NEW_GOAL", lang)
    if r < 0.65:
        return _route_row("NONE", "", _style(rng, _svo(rng, lang)), "NEW_GOAL", lang)
    d1, d2 = rng.sample(DOMAIN_KEYS, 2)
    st = rng.choice(("DONE", "ANSWER", "ACTIVE"))
    g = format_multiturn_goal(rng, rng.choice(doms[d1][0]), doms[d1][1], lang)
    return _route_row(st, g, _style(rng, rng.choice(doms[d2][0])), "NEW_GOAL", lang)


def _make_route(rng: random.Random, lang: str) -> dict[str, Any]:
    doms = DOMAINS_EN if lang == "en" else DOMAINS_RU
    greets = GREETINGS_EN if lang == "en" else GREETINGS_RU
    corrs = CORRECTIONS_EN if lang == "en" else CORRECTIONS_RU
    praise = PRAISE_EN if lang == "en" else PRAISE_RU
    label = rng.choices(
        ("CONTINUE_GOAL", "CORRECT_GOAL", "NEW_GOAL", "NOISE"), weights=(0.33, 0.24, 0.33, 0.10)
    )[0]
    if label == "NOISE":
        st = rng.choice(("NONE", "DONE", "ACTIVE", "ANSWER"))
        d1 = rng.choice(DOMAIN_KEYS)
        base_g = rng.choice(doms[d1][0])
        g = "" if st == "NONE" else format_multiturn_goal(rng, base_g, doms[d1][1], lang)
        return _route_row(st, g, _style(rng, rng.choice(NOISE_SHARDS)), label, lang)
    if label == "CORRECT_GOAL":
        d1 = rng.choice(DOMAIN_KEYS)
        g = format_multiturn_goal(rng, rng.choice(doms[d1][0]), doms[d1][1], lang)
        return _route_row(
            rng.choice(("ACTIVE", "DONE", "ANSWER")), g, _style(rng, rng.choice(corrs)), label, lang
        )
    if label == "NEW_GOAL":
        return _make_route_new(rng, doms, greets, lang)
    d1 = rng.choice(DOMAIN_KEYS)
    g = format_multiturn_goal(rng, rng.choice(doms[d1][0]), doms[d1][1], lang)
    c = rng.choice(praise) if rng.random() < 0.25 else rng.choice(doms[d1][1])
    return _route_row(rng.choice(("ACTIVE", "DONE", "ANSWER")), g, _style(rng, c), label, lang)


def _assert_no_oov_leak(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        blob = " ".join(
            [*row.get("open_words", []), *row.get("tail_words", []), row.get("chunk_text", "")]
        ).lower()
        for tok in blob.replace(",", " ").replace(".", " ").split():
            if tok in OOV_APPS_LOWER:
                raise ValueError(f"OOV leakage detected in train data: {tok!r}")


def generate_dataset(
    out_dir: Path,
    *,
    seed: int = 42,
    n_split: int = 16000,
    n_route: int = 14000,
    curated_dir: Path | None = None,
    curated_repeat: int = 10,
) -> dict[str, int]:
    """Generate high-diversity unique RU/EN datasets + strictly disjoint OOV eval suite."""
    rng = random.Random(seed)  # noqa: S311 - deterministic synthetic seed
    splits: list[dict[str, Any]] = []
    seen_s: set[tuple[str, ...]] = set()
    while len(splits) < n_split:
        lang = "ru" if rng.random() < 0.65 else "en"
        row = _make_split_pos(rng, lang) if rng.random() < 0.50 else _make_split_neg(rng, lang)
        key = (*row["open_words"], "|", *row["tail_words"])
        if key not in seen_s or len(seen_s) > n_split // 2:
            seen_s.add(key)
            splits.append(row)
    routes = [_make_route(rng, "ru" if rng.random() < 0.65 else "en") for _ in range(n_route)]
    cut_s, cut_r = int(len(splits) * 0.9), int(len(routes) * 0.9)
    split_train, split_val = splits[:cut_s], splits[cut_s:]
    route_train, route_val = routes[:cut_r], routes[cut_r:]
    real_eval: list[dict[str, Any]] = []
    if curated_dir is not None:
        s_tr, s_ev, r_tr, r_ev = load_and_split_curated(curated_dir, seed)
        _assert_no_oov_leak([*s_tr, *s_ev, *r_tr, *r_ev])
        split_train = merge_curated(rng, split_train, s_tr, curated_repeat)
        route_train = merge_curated(rng, route_train, r_tr, curated_repeat)
        s_eval = [{"task": "split", **r} for r in s_ev]
        r_eval = [{"task": "route", **r} for r in r_ev]
        real_eval = [*s_eval, *r_eval]
    _assert_no_oov_leak(split_train)
    _assert_no_oov_leak(route_train)

    oov = build_oov_suite()
    write_v2_outputs(out_dir, (split_train, split_val), (route_train, route_val), oov, real_eval)
    counts = {
        "split_train": len(split_train),
        "split_val": len(split_val),
        "unique_splits": len(seen_s),
        "route_train": len(route_train),
        "route_val": len(route_val),
        "real_eval": len(real_eval),
        "oov_eval": len(oov["split_pos"]) + len(oov["split_neg"]) + len(oov["route"]),
    }
    meta = {"version": "v2" if curated_dir else "v1", "seed": seed, **counts}
    (out_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return counts


def extract_personal_runs(runs_dir: Path, out_path: Path) -> int:
    """Extract reviewable draft examples from legacy and unified `runs/` folders."""
    rows: list[dict[str, Any]] = []
    if not runs_dir.is_dir():
        write_jsonl(out_path, rows)
        return 0
    for goal_json in sorted(runs_dir.glob("*/goals/*/goal.json")):
        data = json.loads(goal_json.read_text(encoding="utf-8"))
        utts = [str(u).strip() for u in data.get("utterances", []) if str(u).strip()]
        if not utts:
            continue
        rows.append({"status": "NONE", "goal_text": "", "chunk_text": utts[0], "label": "NEW_GOAL"})
        rows.extend(
            {"status": "DONE", "goal_text": utts[0], "chunk_text": nxt, "label": "CONTINUE_GOAL"}
            for nxt in utts[1:]
        )
    for run_json in sorted(runs_dir.glob("*/run.json")):
        data = json.loads(run_json.read_text(encoding="utf-8"))
        task = str(data.get("task", "")).strip()
        if task:
            rows.append(
                {"status": "NONE", "goal_text": "", "chunk_text": task, "label": "NEW_GOAL"}
            )
    write_jsonl(out_path, rows)
    return len(rows)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for dataset generation and personal run extraction."""
    parser = argparse.ArgumentParser(description="Semantic STT router dataset tools")
    sub = parser.add_subparsers(dest="cmd", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--out-dir", type=Path, default=Path("stt/train/data"))
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--n-split", type=int, default=16000)
    gen.add_argument("--n-route", type=int, default=14000)
    gen.add_argument("--curated-dir", type=Path, default=None)
    gen.add_argument("--curated-repeat", type=int, default=10)
    ext = sub.add_parser("extract-runs")
    ext.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ext.add_argument("--out", type=Path, default=Path("stt/train/data/personal.jsonl"))
    args = parser.parse_args(argv)
    if args.cmd == "generate":
        print(
            json.dumps(
                generate_dataset(
                    args.out_dir,
                    seed=args.seed,
                    n_split=args.n_split,
                    n_route=args.n_route,
                    curated_dir=args.curated_dir,
                    curated_repeat=args.curated_repeat,
                ),
                indent=2,
            )
        )
        return 0
    count = extract_personal_runs(args.runs_dir, args.out)
    print(f"extracted {count} personal examples to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
