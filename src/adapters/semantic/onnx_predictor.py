"""CPU-only INT8 ONNX Runtime predictor for the dual-head semantic STT router."""

from __future__ import annotations

import importlib
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from adapters.semantic.config import SemanticRouterConfig
from core.semantic_types import (
    ROUTE_LABELS,
    GoalStatus,
    RouteDecision,
    RouteGateConfig,
    RouteResult,
    SplitResult,
    format_route_input,
    format_route_pair,
    normalize_split_words,
)

ROUTE_SEG_A_MAX_TOKENS = 88
ROUTE_SEG_B_MAX_TOKENS = 37


class SemanticModelUnavailable(RuntimeError):
    """Raised when semantic ONNX runtime packages or model files are unavailable."""


def _softmax_pair(logit0: float, logit1: float) -> float:
    m = max(logit0, logit1)
    e0 = math.exp(logit0 - m)
    e1 = math.exp(logit1 - m)
    return e1 / (e0 + e1)


def _softmax_row(row: Sequence[float]) -> list[float]:
    m = max(row)
    exps = [math.exp(v - m) for v in row]
    total = sum(exps)
    return [e / total for e in exps]


def decode_split_logits(
    logits: Sequence[Sequence[float]],
    word_ids: Sequence[int | None],
    open_len: int,
    *,
    min_open_words: int,
    threshold: float,
) -> tuple[int | None, float]:
    """Decode Head 1 logits strictly on the final subword of each `open_words` index.

    Positions belonging to `[TAIL]`, `tail_words` (`word_id >= open_len`), or special tokens
    (`word_id is None`) are always ignored so volatile tail words can never trigger a split.
    """
    if open_len < min_open_words:
        return None, 0.0
    last_pos_by_word: dict[int, int] = {}
    for tok_idx, word_id in enumerate(word_ids):
        if word_id is None or word_id >= open_len or tok_idx >= len(logits):
            continue
        last_pos_by_word[word_id] = tok_idx

    best_prob = 0.0
    for w_idx in range(open_len):
        tok_pos = last_pos_by_word.get(w_idx)
        if tok_pos is None:
            continue
        pair = logits[tok_pos]
        prob = _softmax_pair(float(pair[0]), float(pair[1]))
        best_prob = max(best_prob, prob)
        if w_idx + 1 >= min_open_words and prob >= threshold:
            return w_idx, prob
    return None, best_prob


def _apply_status_mask(probs: list[float], status: GoalStatus) -> list[float]:
    if status != "NONE":
        return probs
    masked = [0.0, 0.0, probs[2], probs[3]]
    total = masked[2] + masked[3]
    if total <= 0.0:
        return [0.0, 0.0, 0.5, 0.5]
    return [0.0, 0.0, masked[2] / total, masked[3] / total]


def decode_route_logits(
    logits: Sequence[float],
    *,
    min_noise_conf: float = 0.55,
    status: GoalStatus = "ACTIVE",
    gates: RouteGateConfig | None = None,
) -> tuple[RouteDecision, float]:
    """Decode Head 2 `[CONTINUE, CORRECT, NEW, NOISE]` logits with risk-aware gates."""
    temp = gates.temperature if gates is not None else 1.0
    inv_t = 1.0 / max(temp, 1e-3)
    probs = _apply_status_mask(_softmax_row([float(v) * inv_t for v in logits]), status)
    best_idx = max(range(len(ROUTE_LABELS)), key=lambda i: probs[i])
    decision = ROUTE_LABELS[best_idx]
    conf = probs[best_idx]

    noise_min = gates.noise_min_conf if gates is not None else min_noise_conf
    correct_min = gates.correct_min_conf if gates is not None else 0.72
    new_min = gates.new_goal_min_conf if gates is not None else 0.68

    if decision == "NOISE" and conf < noise_min:
        if status == "NONE":
            return "NEW_GOAL", probs[2]
        non_noise = [i for i, lbl in enumerate(ROUTE_LABELS) if lbl != "NOISE"]
        fallback_idx = max(non_noise, key=lambda i: probs[i])
        decision, conf = ROUTE_LABELS[fallback_idx], probs[fallback_idx]

    if status != "NONE" and decision == "CORRECT_GOAL" and conf < correct_min:
        return "CONTINUE_GOAL", probs[0]
    if status != "NONE" and decision == "NEW_GOAL" and conf < new_min:
        return "CONTINUE_GOAL", probs[0]
    return decision, conf


def _load_model_meta(model_dir: Path, tokenizer: Any) -> tuple[str, float, int, int]:
    meta_path = model_dir / "meta.json"
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    route_format = str(meta.get("route_format", "single"))
    route_temp = float(meta.get("route_temperature", 1.0))
    bos_default = tokenizer.token_to_id("<bos>")
    eos_default = tokenizer.token_to_id("<eos>")
    bos_id = int(meta.get("bos_token_id", bos_default if bos_default is not None else 2))
    eos_id = int(meta.get("eos_token_id", eos_default if eos_default is not None else 1))
    return route_format, route_temp, bos_id, eos_id


def _resolve_model_files(model_dir: Path) -> tuple[Path, Path]:
    if not model_dir.is_dir():
        raise SemanticModelUnavailable(f"model dir not found: {model_dir}")
    int8_path = model_dir / "model_int8.onnx"
    fp32_path = model_dir / "model.onnx"
    model_path = int8_path if int8_path.is_file() else fp32_path
    if not model_path.is_file():
        raise SemanticModelUnavailable(f"model_int8.onnx not found in {model_dir}")
    tok_path = model_dir / "tokenizer.json"
    if not tok_path.is_file():
        raise SemanticModelUnavailable(f"tokenizer.json not found in {model_dir}")
    return model_path, tok_path


def _import_runtime() -> tuple[Any, Any, Any]:
    try:
        np_mod = importlib.import_module("numpy")
        ort_mod = importlib.import_module("onnxruntime")
        tok_mod = importlib.import_module("tokenizers")
    except ImportError as exc:
        raise SemanticModelUnavailable(f"missing runtime package: {exc.name}") from exc
    return np_mod, ort_mod, tok_mod


class OnnxSemanticPredictor:
    """Thread-affine CPU ONNX Runtime predictor for dual-head `mmBERT-small` router."""

    def __init__(self, cfg: SemanticRouterConfig) -> None:
        self._cfg = cfg
        model_path, tok_path = _resolve_model_files(cfg.model_dir)
        np_mod, ort_mod, tok_mod = _import_runtime()
        self._np = np_mod
        self._tokenizer = tok_mod.Tokenizer.from_file(str(tok_path))
        opts = ort_mod.SessionOptions()
        opts.intra_op_num_threads = max(1, cfg.threads)
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort_mod.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort_mod.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort_mod.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._input_names = {inp.name for inp in self._session.get_inputs()}
        (
            self._route_format,
            self._route_temperature,
            self._bos_id,
            self._eos_id,
        ) = _load_model_meta(cfg.model_dir, self._tokenizer)
        self._route_gates = RouteGateConfig(
            noise_min_conf=cfg.route_min_conf,
            correct_min_conf=cfg.correct_min_conf,
            new_goal_min_conf=cfg.new_goal_min_conf,
            temperature=self._route_temperature,
        )

    def _run_outputs(
        self, ids: list[int], mask: list[int], type_ids: list[int] | None = None
    ) -> list[Any]:
        if self._session is None:
            raise RuntimeError("semantic ONNX predictor is closed")
        np = self._np
        feed: dict[str, Any] = {
            "input_ids": np.asarray([ids], dtype=np.int64),
            "attention_mask": np.asarray([mask], dtype=np.int64),
        }
        if "token_type_ids" in self._input_names:
            tids = type_ids if type_ids is not None else [0] * len(ids)
            feed["token_type_ids"] = np.asarray([tids], dtype=np.int64)
        return list(self._session.run(None, feed))

    def _encode_route_pair(
        self, status: GoalStatus, goal_text: str, chunk_text: str
    ) -> tuple[list[int], list[int], list[int]]:
        seg_a, seg_b = format_route_pair(status, goal_text, chunk_text)
        a_ids = self._tokenizer.encode(seg_a, add_special_tokens=False).ids[:ROUTE_SEG_A_MAX_TOKENS]
        b_ids = self._tokenizer.encode(seg_b, add_special_tokens=False).ids[:ROUTE_SEG_B_MAX_TOKENS]
        ids = [self._bos_id, *a_ids, self._eos_id, *b_ids, self._eos_id]
        mask = [1] * len(ids)
        type_ids = [0] * (len(a_ids) + 2) + [1] * (len(b_ids) + 1)
        return ids, mask, type_ids

    def predict_split(self, open_words: Sequence[str], tail_words: Sequence[str]) -> SplitResult:
        """Predict whether to dispatch a prefix inside `open_words` using `tail_words`."""
        t0 = time.perf_counter()
        if len(open_words) < self._cfg.min_open_words:
            return SplitResult(None, 0.0, 0.0)
        open_norm = normalize_split_words(open_words)
        tail_norm = normalize_split_words(tail_words)
        tokens = [*open_norm, *tail_norm] if tail_norm else open_norm
        allowed_open_len = len(open_norm) if tail_norm else max(0, len(open_norm) - 1)
        enc = self._tokenizer.encode(tokens, is_pretokenized=True)
        outputs = self._run_outputs(enc.ids, enc.attention_mask)
        split_batch = outputs[0][0].tolist()
        word_idx, conf = decode_split_logits(
            split_batch,
            enc.word_ids,
            allowed_open_len,
            min_open_words=self._cfg.min_open_words,
            threshold=self._cfg.split_threshold,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return SplitResult(word_idx, round(conf, 4), round(latency_ms, 2))

    def predict_route(self, status: GoalStatus, goal_text: str, chunk_text: str) -> RouteResult:
        """Predict goal lifecycle decision for `chunk_text` given current `status`/`goal_text`."""
        t0 = time.perf_counter()
        if self._route_format == "pair_v3":
            ids, mask, type_ids = self._encode_route_pair(status, goal_text, chunk_text)
            outputs = self._run_outputs(ids, mask, type_ids)
        else:
            text = format_route_input(status, goal_text, chunk_text)
            enc = self._tokenizer.encode(text, is_pretokenized=False)
            outputs = self._run_outputs(enc.ids, enc.attention_mask)
        route_row = outputs[1][0].tolist()
        decision, conf = decode_route_logits(
            route_row,
            min_noise_conf=self._cfg.route_min_conf,
            status=status,
            gates=self._route_gates,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return RouteResult(decision, round(conf, 4), round(latency_ms, 2))

    def close(self) -> None:
        """Release ONNX session reference."""
        self._session = None
