"""Dual-head v3 `jhu-clsp/mmBERT-small` trainer with segment-aware Head 2 pooling."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from router_export import (
    ROUTE_LABELS,
    encode_route_pair_ids,
    export_onnx_int8_v3,
    fit_route_temperature,
)
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

LABEL_TO_ID = {lbl: idx for idx, lbl in enumerate(ROUTE_LABELS)}
_SPLIT_PUNCT_STRIP = ".,!?;:\"'()[]{}«»—-…"
DEFAULT_BACKBONE = "jhu-clsp/mmBERT-small"


def _normalize_split_words(words: list[str]) -> list[str]:
    return [w.lower().strip(_SPLIT_PUNCT_STRIP) or w.lower() for w in words]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _resolve_bos_eos(tokenizer: Any) -> tuple[int, int]:
    bos = tokenizer.bos_token_id
    eos = tokenizer.eos_token_id
    if bos is None:
        bos = tokenizer.convert_tokens_to_ids("<bos>")
    if eos is None:
        eos = tokenizer.convert_tokens_to_ids("<eos>")
    return int(bos if bos is not None else 2), int(eos if eos is not None else 1)


class DualHeadRouter(nn.Module):
    """Shared encoder with Head 1 (token split) and Head 2 (segment-aware pair MLP)."""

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
        self.route_head = nn.Sequential(
            nn.LayerNorm(hidden * 5),
            nn.Linear(hidden * 5, hidden),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, len(ROUTE_LABELS)),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = self.drop(out.last_hidden_state)
        split_logits = self.split_head(hidden)
        m_f = attention_mask.unsqueeze(-1).to(hidden.dtype)
        t_f = token_type_ids.unsqueeze(-1).to(hidden.dtype)
        g_m = m_f * (1.0 - t_f)
        c_m = m_f * t_f
        h_goal = (hidden * g_m).sum(dim=1) / g_m.sum(dim=1).clamp(min=1.0)
        h_chunk = (hidden * c_m).sum(dim=1) / c_m.sum(dim=1).clamp(min=1.0)
        feat = torch.cat(
            [hidden[:, 0, :], h_goal, h_chunk, (h_goal - h_chunk).abs(), h_goal * h_chunk],
            dim=-1,
        )
        return split_logits, self.route_head(feat)


class SplitDataset(Dataset[dict[str, Any]]):
    """Natural concatenated `[open, tail]` dataset for Head 1."""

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
        enc = self.tok(tokens, is_split_into_words=True, truncation=True, max_length=self.max_len)
        word_ids = enc.word_ids()
        labels = [-100] * len(enc["input_ids"])
        last_pos: dict[int, int] = {}
        for ti, wi in enumerate(word_ids):
            if wi is not None and wi < allowed_len:
                last_pos[wi] = ti
        split_idx = row.get("split_word_idx")
        for wi, ti in last_pos.items():
            labels[ti] = 1 if (split_idx is not None and wi == split_idx) else 0
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": labels,
            "weight": 1.5 if row.get("is_hard_neg") else 1.0,
        }


class RouteDataset(Dataset[dict[str, Any]]):
    """Native `(goal_side, chunk_side)` pair dataset matching ONNX runtime."""

    def __init__(
        self, rows: list[dict[str, Any]], tokenizer: Any, bos_id: int, eos_id: int
    ) -> None:
        self.rows = rows
        self.tok = tokenizer
        self.bos_id = bos_id
        self.eos_id = eos_id

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        ids, mask, type_ids = encode_route_pair_ids(
            self.tok, str(row["status"]), str(row.get("goal_text", "")),
            str(row["chunk_text"]), bos_id=self.bos_id, eos_id=self.eos_id,
        )
        return {
            "input_ids": ids, "attention_mask": mask, "token_type_ids": type_ids,
            "label": LABEL_TO_ID[str(row["label"])],
            "weight": 2.0 if row.get("is_hard_neg") else 1.0,
        }


def _collate_split(batch: list[dict[str, Any]], pad_id: int) -> dict[str, torch.Tensor]:
    max_len = max(len(b["input_ids"]) for b in batch)
    ids, masks, types, labels, weights = [], [], [], [], []
    for b in batch:
        pad = max_len - len(b["input_ids"])
        ids.append(b["input_ids"] + [pad_id] * pad)
        masks.append(b["attention_mask"] + [0] * pad)
        types.append([0] * max_len)
        labels.append(b["labels"] + [-100] * pad)
        weights.append(b["weight"])
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "attention_mask": torch.tensor(masks, dtype=torch.long),
        "token_type_ids": torch.tensor(types, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "weights": torch.tensor(weights, dtype=torch.float),
    }


def _collate_route(batch: list[dict[str, Any]], pad_id: int) -> dict[str, torch.Tensor]:
    max_len = max(len(b["input_ids"]) for b in batch)
    ids, masks, types, labels, weights = [], [], [], [], []
    for b in batch:
        pad = max_len - len(b["input_ids"])
        ids.append(b["input_ids"] + [pad_id] * pad)
        masks.append(b["attention_mask"] + [0] * pad)
        types.append(b["token_type_ids"] + [0] * pad)
        labels.append(b["label"])
        weights.append(b["weight"])
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "attention_mask": torch.tensor(masks, dtype=torch.long),
        "token_type_ids": torch.tensor(types, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "weights": torch.tensor(weights, dtype=torch.float),
    }


@torch.no_grad()
def _eval_oov(
    model: DualHeadRouter, tokenizer: Any, rows: list[dict[str, Any]], device: torch.device,
    *, bos_id: int, eos_id: int, tag: str = "OOV",
) -> tuple[float, float, float, float, float]:
    model.eval()
    pos_hit = pos_tot = neg_fp = neg_tot = 0
    r_hit = r_tot = false_corr = non_corr = false_new = non_new = 0
    for row in rows:
        if row["task"] == "split":
            open_w = _normalize_split_words(list(row["open_words"]))
            tail_w = _normalize_split_words(list(row.get("tail_words") or []))
            toks = [*open_w, *tail_w] if tail_w else open_w
            allowed = len(open_w) if tail_w else max(0, len(open_w) - 1)
            enc = tokenizer(toks, is_split_into_words=True, return_tensors="pt")
            t_zeros = torch.zeros_like(enc["input_ids"])
            s_log, _ = model(enc["input_ids"].to(device), enc["attention_mask"].to(device), t_zeros.to(device))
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
            ids, mask, tids = encode_route_pair_ids(
                tokenizer, str(row["status"]), str(row.get("goal_text", "")),
                str(row["chunk_text"]), bos_id=bos_id, eos_id=eos_id,
            )
            _, r_log = model(torch.tensor([ids], device=device), torch.tensor([mask], device=device), torch.tensor([tids], device=device))
            pred_lbl = ROUTE_LABELS[int(torch.argmax(r_log[0]).item())]
            true_lbl = str(row["label"])
            r_tot += 1
            r_hit += int(pred_lbl == true_lbl)
            if true_lbl != "CORRECT_GOAL":
                non_corr += 1
                false_corr += int(pred_lbl == "CORRECT_GOAL")
            if true_lbl != "NEW_GOAL":
                non_new += 1
                false_new += int(pred_lbl == "NEW_GOAL")
    rec, fpr = pos_hit / max(1, pos_tot), neg_fp / max(1, neg_tot)
    racc = r_hit / max(1, r_tot)
    fcr = false_corr / max(1, non_corr)
    fnr = false_new / max(1, non_new)
    print(
        f"  [{tag}] split_rec={rec:.1%} ({pos_hit}/{pos_tot}) neg_fpr={fpr:.1%} ({neg_fp}/{neg_tot}) "
        f"route_acc={racc:.1%} ({r_hit}/{r_tot}) false_corr={fcr:.1%} false_new={fnr:.1%}"
    )
    return rec, fpr, racc, fcr, fnr


def _load_training_rows(args: argparse.Namespace) -> tuple[list[Any], list[Any], list[Any], list[Any], list[Any]]:
    split_rows = _read_jsonl(args.data_dir / "split_train.jsonl")
    route_rows = _read_jsonl(args.data_dir / "route_train.jsonl")
    val_p = args.data_dir / "route_val.jsonl"
    route_val = _read_jsonl(val_p) if val_p.is_file() else []
    oov_p = args.data_dir / "oov_eval.jsonl"
    oov_rows = _read_jsonl(oov_p) if oov_p.is_file() else []
    real_p = args.data_dir / "real_eval.jsonl"
    real_rows = _read_jsonl(real_p) if real_p.is_file() else []
    if args.personal_data is not None and args.personal_data.is_file():
        personal = _read_jsonl(args.personal_data)
        route_rows = [*personal, *random.sample(route_rows, min(len(route_rows), len(personal) * 4))]
    return split_rows, route_rows, route_val, oov_rows, real_rows


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"training v3 device={device} backbone={args.backbone}")
    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    bos_id, eos_id = _resolve_bos_eos(tokenizer)
    model = DualHeadRouter(args.backbone, attn_impl="eager", use_kernels=False).to(device)
    split_rows, route_rows, route_val, oov_rows, real_rows = _load_training_rows(args)
    split_dl = DataLoader(SplitDataset(split_rows, tokenizer), batch_size=args.batch_size, shuffle=True, collate_fn=lambda b: _collate_split(b, pad_id))
    route_dl = DataLoader(RouteDataset(route_rows, tokenizer, bos_id, eos_id), batch_size=args.batch_size, shuffle=True, collate_fn=lambda b: _collate_route(b, pad_id))
    rval_dl = DataLoader(RouteDataset(route_val, tokenizer, bos_id, eos_id), batch_size=args.batch_size, shuffle=False, collate_fn=lambda b: _collate_route(b, pad_id))
    opt = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": args.encoder_lr, "weight_decay": 0.05},
        {"params": [*model.split_head.parameters(), *model.route_head.parameters()], "lr": args.head_lr, "weight_decay": 0.01},
    ])
    total_steps = max(1, len(split_dl) * args.epochs)
    warmup = max(1, int(total_steps * 0.1))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: float(s + 1) / warmup if s < warmup else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup)))))
    split_ce = nn.CrossEntropyLoss(reduction="none", ignore_index=-100, label_smoothing=0.05)
    route_ce = nn.CrossEntropyLoss(reduction="none", label_smoothing=0.05)
    best_score = -1e9
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, steps, route_iter = 0.0, 0, iter(route_dl)
        for s_batch in split_dl:
            opt.zero_grad()
            s_log, _ = model(s_batch["input_ids"].to(device), s_batch["attention_mask"].to(device), s_batch["token_type_ids"].to(device))
            s_lbl = s_batch["labels"].to(device)
            tok_loss = split_ce(s_log.view(-1, 2), s_lbl.view(-1)).view(s_lbl.shape)
            valid = (s_lbl != -100).float()
            loss_s = ((tok_loss * s_batch["weights"].to(device).unsqueeze(1)) * valid).sum() / valid.sum().clamp(min=1.0)
            try:
                r_batch = next(route_iter)
            except StopIteration:
                route_iter = iter(route_dl)
                r_batch = next(route_iter)
            _, r_log = model(r_batch["input_ids"].to(device), r_batch["attention_mask"].to(device), r_batch["token_type_ids"].to(device))
            r_w = r_batch["weights"].to(device)
            loss_r = (route_ce(r_log, r_batch["labels"].to(device)) * r_w).sum() / r_w.sum().clamp(min=1.0)
            loss = loss_s + loss_r
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total_loss += float(loss.item())
            steps += 1
        print(f"epoch {epoch}/{args.epochs} avg_loss={total_loss / max(1, steps):.4f}")
        score = 0.0
        for tag, ev_rows in (("OOV", oov_rows), ("REAL", real_rows)):
            if ev_rows:
                rec, fpr, racc, fcr, fnr = _eval_oov(model, tokenizer, ev_rows, device, bos_id=bos_id, eos_id=eos_id, tag=tag)
                score += rec - 2.0 * fpr + racc - 1.5 * fcr - 1.0 * fnr
        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), args.ckpt_dir / "model.pt")
    model.load_state_dict(torch.load(args.ckpt_dir / "model.pt", map_location="cpu", weights_only=True))
    model.to(device)
    temp = fit_route_temperature(model, rval_dl, device)
    export_onnx_int8_v3(model, tokenizer, args.out_dir, args.backbone, route_temperature=temp, bos_id=bos_id, eos_id=eos_id)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train v3 dual-head mmBERT-small router")
    parser.add_argument("--backbone", default=DEFAULT_BACKBONE)
    parser.add_argument("--data-dir", type=Path, default=Path("stt/train/data/v3"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("stt/train/checkpoints/v3"))
    parser.add_argument("--out-dir", type=Path, default=Path("stt/models/semantic-router"))
    parser.add_argument("--personal-data", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--encoder-lr", type=float, default=2.5e-5)
    parser.add_argument("--head-lr", type=float, default=4e-4)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
