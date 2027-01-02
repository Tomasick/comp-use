"""Calibration, evaluation, and INT8 ONNX export helpers for dual-head semantic router v3."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as f_nn
from onnxruntime.quantization import QuantType, quantize_dynamic

ROUTE_LABELS = ("CONTINUE_GOAL", "CORRECT_GOAL", "NEW_GOAL", "NOISE")
ROUTE_SEG_A_MAX_TOKENS = 88
ROUTE_SEG_B_MAX_TOKENS = 37


def format_route_pair(status: str, goal_text: str, chunk_text: str) -> tuple[str, str]:
    """Format `(seg_a, seg_b)` matching `core.semantic_types.format_route_pair`."""
    goal_clean = " ".join(goal_text.split())
    chunk_clean = " ".join(chunk_text.split())
    if status == "NONE" or not goal_clean:
        return (f"[{status}]", chunk_clean)
    return (f"[{status}] {goal_clean}", chunk_clean)


def encode_route_pair_ids(
    tokenizer: Any,
    status: str,
    goal_text: str,
    chunk_text: str,
    *,
    bos_id: int,
    eos_id: int,
) -> tuple[list[int], list[int], list[int]]:
    """Encode a Head 2 `(goal, chunk)` pair bit-for-bit identical to ONNX runtime."""
    seg_a, seg_b = format_route_pair(status, goal_text, chunk_text)
    a_ids = tokenizer.encode(seg_a, add_special_tokens=False)[:ROUTE_SEG_A_MAX_TOKENS]
    b_ids = tokenizer.encode(seg_b, add_special_tokens=False)[:ROUTE_SEG_B_MAX_TOKENS]
    ids = [bos_id, *a_ids, eos_id, *b_ids, eos_id]
    mask = [1] * len(ids)
    type_ids = [0] * (len(a_ids) + 2) + [1] * (len(b_ids) + 1)
    return ids, mask, type_ids


@torch.no_grad()
def fit_route_temperature(
    model: Any,
    route_val_dl: Any,
    device: torch.device,
) -> float:
    """Fit scalar temperature `T` in `[0.8, 3.0]` minimizing NLL on validation logits."""
    model.eval()
    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    for batch in route_val_dl:
        _, r_log = model(
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
            batch["token_type_ids"].to(device),
        )
        all_logits.append(r_log.detach().cpu())
        all_labels.append(batch["labels"].detach().cpu())
    if not all_logits:
        return 1.0
    logits = torch.cat(all_logits, dim=0)
    labels = torch.cat(all_labels, dim=0)
    best_t, best_nll = 1.0, float("inf")
    for step in range(8, 31):
        t = step / 10.0
        nll = float(f_nn.cross_entropy(logits / t, labels).item())
        if nll < best_nll:
            best_t, best_nll = t, nll
    print(f"calibrated route_temperature={best_t:.2f} (val_nll={best_nll:.4f})")
    return best_t


def export_onnx_int8_v3(
    model: Any,
    tokenizer: Any,
    out_dir: Path,
    backbone: str,
    *,
    route_temperature: float,
    bos_id: int,
    eos_id: int,
) -> None:
    """Export 3-input FP32 ONNX graph and dynamic INT8 quantized model + v3 `meta.json`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval().cpu()
    dummy_ids = torch.ones((1, 16), dtype=torch.long)
    dummy_mask = torch.ones((1, 16), dtype=torch.long)
    dummy_types = torch.cat(
        [torch.zeros((1, 10), dtype=torch.long), torch.ones((1, 6), dtype=torch.long)], dim=1
    )
    fp32_path = out_dir / "model.onnx"
    int8_path = out_dir / "model_int8.onnx"
    torch.onnx.export(
        model,
        (dummy_ids, dummy_mask, dummy_types),
        str(fp32_path),
        input_names=["input_ids", "attention_mask", "token_type_ids"],
        output_names=["split_logits", "route_logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "token_type_ids": {0: "batch", 1: "seq"},
            "split_logits": {0: "batch", 1: "seq"},
            "route_logits": {0: "batch"},
        },
        opset_version=18,
        dynamo=False,
    )
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)
    tokenizer.backend_tokenizer.save(str(out_dir / "tokenizer.json"))
    meta = {
        "backbone": backbone,
        "route_labels": list(ROUTE_LABELS),
        "route_format": "pair_v3",
        "route_temperature": round(route_temperature, 3),
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"exported {int8_path} ({int8_path.stat().st_size / 1e6:.1f} MB)")
