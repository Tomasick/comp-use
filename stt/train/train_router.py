"""Dual-head fresh `jhu-clsp/mmBERT-small` trainer with differential LR & OOV validation."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

ROUTE_LABELS = ("CONTINUE_GOAL", "CORRECT_GOAL", "NEW_GOAL", "NOISE")
LABEL_TO_ID = {lbl: idx for idx, lbl in enumerate(ROUTE_LABELS)}
_SPLIT_PUNCT_STRIP = ".,!?;:\"'()[]{}«»—-…"
DEFAULT_BACKBONE = "jhu-clsp/mmBERT-small"


def _normalize_split_words(words: list[str]) -> list[str]:
    return [w.lower().strip(_SPLIT_PUNCT_STRIP) or w.lower() for w in words]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _format_route_input(status: str, goal_text: str, chunk_text: str) -> str:
    goal_clean = " ".join(goal_text.split())
    chunk_clean = " ".join(chunk_text.split())
    if status == "NONE" or not goal_clean:
        return f"[{status}] [SEP] {chunk_clean}"
    return f"[{status}] {goal_clean} [SEP] {chunk_clean}"


class DualHeadRouter(nn.Module):
    """Shared encoder with Head 1 (token split) and Head 2 (CLS goal route)."""

    def __init__(
        self, backbone_name: str, attn_impl: str | None = None, use_kernels: bool = False
    ) -> None:
        super().__init__()
        kwargs: dict[str, Any] = {}
        if attn_impl:
            kwargs["attn_implementation"] = attn_impl
        if not use_kernels:
            kwargs["use_kernels"] = False
        self.encoder = AutoModel.from_pretrained(backbone_name, **kwargs)
        hidden = self.encoder.config.hidden_size
        self.drop = nn.Dropout(0.15)
        self.split_head = nn.Linear(hidden, 2)
        self.route_head = nn.Linear(hidden, len(ROUTE_LABELS))

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = self.drop(out.last_hidden_state)
        return self.split_head(hidden), self.route_head(hidden[:, 0, :])


class SplitDataset(Dataset[dict[str, Any]]):
    """Natural concatenated `[open, tail]` dataset WITHOUT artificial `[TAIL]` marker."""

    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_len: int = 96) -> None:
        self.rows = rows
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        open_words = _normalize_split_words(list(row["open_words"]))
        tail_words = _normalize_split_words(list(row.get("tail_words") or []))
        tokens = [*open_words, *tail_words] if tail_words else open_words
        allowed_len = len(open_words) if tail_words else max(0, len(open_words) - 1)
        enc = self.tok(
            tokens, is_split_into_words=True, truncation=True, max_length=self.max_len
        )
        word_ids = enc.word_ids()
        labels = [-100] * len(enc["input_ids"])
        last_pos: dict[int, int] = {}
        for ti, wi in enumerate(word_ids):
            if wi is not None and wi < allowed_len:
                last_pos[wi] = ti
        split_idx = row.get("split_word_idx")
        for wi, ti in last_pos.items():
            labels[ti] = 1 if (split_idx is not None and wi == split_idx) else 0
        weight = 1.5 if row.get("is_hard_neg") else 1.0
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": labels,
            "weight": weight,
        }


class RouteDataset(Dataset[dict[str, Any]]):
    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_len: int = 128) -> None:
        self.rows = rows
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        text = _format_route_input(
            str(row["status"]), str(row.get("goal_text", "")), str(row["chunk_text"])
        )
        enc = self.tok(text, truncation=True, max_length=self.max_len)
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "label": LABEL_TO_ID[str(row["label"])],
        }


def _collate_split(batch: list[dict[str, Any]], pad_id: int) -> dict[str, torch.Tensor]:
    max_len = max(len(b["input_ids"]) for b in batch)
    ids, masks, labels, weights = [], [], [], []
    for b in batch:
        pad = max_len - len(b["input_ids"])
        ids.append(b["input_ids"] + [pad_id] * pad)
        masks.append(b["attention_mask"] + [0] * pad)
        labels.append(b["labels"] + [-100] * pad)
        weights.append(b["weight"])
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "attention_mask": torch.tensor(masks, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "weights": torch.tensor(weights, dtype=torch.float),
    }


def _collate_route(batch: list[dict[str, Any]], pad_id: int) -> dict[str, torch.Tensor]:
    max_len = max(len(b["input_ids"]) for b in batch)
    ids, masks, labels = [], [], []
    for b in batch:
        pad = max_len - len(b["input_ids"])
        ids.append(b["input_ids"] + [pad_id] * pad)
        masks.append(b["attention_mask"] + [0] * pad)
        labels.append(b["label"])
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "attention_mask": torch.tensor(masks, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


@torch.no_grad()
def _eval_oov(
    model: DualHeadRouter,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    device: torch.device,
    tag: str = "OOV",
) -> tuple[float, float, float]:
    model.eval()
    pos_hit = pos_tot = neg_fp = neg_tot = r_hit = r_tot = 0
    for row in rows:
        if row["task"] == "split":
            open_w = _normalize_split_words(list(row["open_words"]))
            tail_w = _normalize_split_words(list(row.get("tail_words") or []))
            toks = [*open_w, *tail_w] if tail_w else open_w
            allowed = len(open_w) if tail_w else max(0, len(open_w) - 1)
            enc = tokenizer(toks, is_split_into_words=True, return_tensors="pt")
            s_log, _ = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
            probs = torch.softmax(s_log[0], dim=-1)[:, 1].cpu().tolist()
            last_pos: dict[int, int] = {}
            for ti, wi in enumerate(enc.word_ids()):
                if wi is not None and wi < allowed:
                    last_pos[wi] = ti
            pred_idx = next((wi for wi in sorted(last_pos) if probs[last_pos[wi]] >= 0.5), None)
            if row["split_word_idx"] is not None:
                pos_tot += 1
                pos_hit += int(pred_idx == row["split_word_idx"])
            else:
                neg_tot += 1
                neg_fp += int(pred_idx is not None)
        else:
            txt = _format_route_input(row["status"], row.get("goal_text", ""), row["chunk_text"])
            enc = tokenizer(txt, return_tensors="pt")
            _, r_log = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
            pred_lbl = ROUTE_LABELS[int(torch.argmax(r_log[0]).item())]
            r_tot += 1
            r_hit += int(pred_lbl == row["label"])
    rec = pos_hit / max(1, pos_tot)
    fpr = neg_fp / max(1, neg_tot)
    racc = r_hit / max(1, r_tot)
    print(f"  [{tag}] split_recall={rec:.2%} ({pos_hit}/{pos_tot}) neg_fpr={fpr:.2%} ({neg_fp}/{neg_tot}) route_acc={racc:.2%} ({r_hit}/{r_tot})")
    return rec, fpr, racc


def export_onnx_int8(model: DualHeadRouter, tokenizer: Any, out_dir: Path, backbone: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval().cpu()
    dummy_ids = torch.ones((1, 16), dtype=torch.long)
    dummy_mask = torch.ones((1, 16), dtype=torch.long)
    fp32_path = out_dir / "model.onnx"
    int8_path = out_dir / "model_int8.onnx"
    torch.onnx.export(
        model,
        (dummy_ids, dummy_mask),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["split_logits", "route_logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "split_logits": {0: "batch", 1: "seq"},
            "route_logits": {0: "batch"},
        },
        opset_version=18,
        dynamo=False,
    )
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)
    tokenizer.backend_tokenizer.save(str(out_dir / "tokenizer.json"))
    (out_dir / "meta.json").write_text(
        json.dumps({"backbone": backbone, "route_labels": list(ROUTE_LABELS)}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"exported {int8_path} ({int8_path.stat().st_size / 1e6:.1f} MB)")


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"training FRESH device={device} backbone={args.backbone}")
    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    model = DualHeadRouter(args.backbone, attn_impl="eager", use_kernels=False)
    if args.adapt_from is not None:
        model.load_state_dict(torch.load(args.adapt_from / "model.pt", map_location="cpu", weights_only=True))
    model.to(device)

    split_rows = _read_jsonl(args.data_dir / "split_train.jsonl")
    route_rows = _read_jsonl(args.data_dir / "route_train.jsonl")
    oov_path = args.data_dir / "oov_eval.jsonl"
    oov_rows = _read_jsonl(oov_path) if oov_path.is_file() else []
    real_path = args.data_dir / "real_eval.jsonl"
    real_rows = _read_jsonl(real_path) if real_path.is_file() else []
    if args.personal_data is not None and args.personal_data.is_file():
        personal = _read_jsonl(args.personal_data)
        route_rows = [*personal, *random.sample(route_rows, min(len(route_rows), len(personal) * 4))]

    split_dl = DataLoader(SplitDataset(split_rows, tokenizer), batch_size=args.batch_size, shuffle=True, collate_fn=lambda b: _collate_split(b, pad_id))
    route_dl = DataLoader(RouteDataset(route_rows, tokenizer), batch_size=args.batch_size, shuffle=True, collate_fn=lambda b: _collate_route(b, pad_id))

    opt = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": args.encoder_lr, "weight_decay": 0.05},
            {"params": [*model.split_head.parameters(), *model.route_head.parameters()], "lr": args.head_lr, "weight_decay": 0.01},
        ]
    )
    total_steps = max(1, len(split_dl) * args.epochs)
    warmup = max(1, int(total_steps * 0.1))

    def _lr_scale(step: int) -> float:
        if step < warmup:
            return float(step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_scale)
    split_ce = nn.CrossEntropyLoss(reduction="none", ignore_index=-100, label_smoothing=0.05)
    route_ce = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_score = -1.0
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, steps = 0.0, 0
        route_iter = iter(route_dl)
        for s_batch in split_dl:
            opt.zero_grad()
            s_log, _ = model(s_batch["input_ids"].to(device), s_batch["attention_mask"].to(device))
            s_lbl = s_batch["labels"].to(device)
            tok_loss = split_ce(s_log.view(-1, 2), s_lbl.view(-1)).view(s_lbl.shape)
            valid = (s_lbl != -100).float()
            loss_s = ((tok_loss * s_batch["weights"].to(device).unsqueeze(1)) * valid).sum() / valid.sum().clamp(min=1.0)
            try:
                r_batch = next(route_iter)
            except StopIteration:
                route_iter = iter(route_dl)
                r_batch = next(route_iter)
            _, r_log = model(r_batch["input_ids"].to(device), r_batch["attention_mask"].to(device))
            loss = loss_s + route_ce(r_log, r_batch["labels"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total_loss += float(loss.item())
            steps += 1
        print(f"epoch {epoch}/{args.epochs} avg_loss={total_loss / max(1, steps):.4f}")
        if oov_rows or real_rows:
            score = 0.0
            if oov_rows:
                rec, fpr, racc = _eval_oov(model, tokenizer, oov_rows, device, tag="OOV")
                score += rec - 2.0 * fpr + racc
            if real_rows:
                rrec, rfpr, rracc = _eval_oov(model, tokenizer, real_rows, device, tag="REAL")
                score += rrec - 2.0 * rfpr + rracc
            if score > best_score:
                best_score = score
                torch.save(model.state_dict(), args.ckpt_dir / "model.pt")
        else:
            torch.save(model.state_dict(), args.ckpt_dir / "model.pt")

    model.load_state_dict(torch.load(args.ckpt_dir / "model.pt", map_location="cpu", weights_only=True))
    export_onnx_int8(model, tokenizer, args.out_dir, args.backbone)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train fresh dual-head mmBERT-small router")
    parser.add_argument("--backbone", default=DEFAULT_BACKBONE)
    parser.add_argument("--data-dir", type=Path, default=Path("stt/train/data"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("stt/train/checkpoints/base"))
    parser.add_argument("--out-dir", type=Path, default=Path("stt/models/semantic-router"))
    parser.add_argument("--adapt-from", type=Path, default=None)
    parser.add_argument("--personal-data", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--encoder-lr", type=float, default=2.5e-5)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
