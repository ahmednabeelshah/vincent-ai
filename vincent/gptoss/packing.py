"""Architecture-aware sequence packing for GPT-OSS with strict document isolation.

GPT-OSS alternates sliding-window (128) and full causal attention. A packed row must
behave exactly like its documents run separately, so for every row we build both
attention masks explicitly and pass them as the mask mapping the model accepts:

  full_attention[i, j]    = same_doc(i, j) and j <= i
  sliding_attention[i, j] = full_attention[i, j] and i - j < sliding_window

Position ids restart at 0 for each document (RoPE/YaRN positions are per document).
Attention sinks are per-head constants and need no change. Padding positions attend
to themselves only (prevents all -inf rows) and carry label -100.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import torch


@dataclass
class PackedBatch:
    input_ids: torch.Tensor      # [B, T]
    labels: torch.Tensor         # [B, T] (-100 = ignored)
    position_ids: torch.Tensor   # [B, T]
    doc_ids: torch.Tensor        # [B, T] (-1 = padding)
    n_docs: int

    def masks(self, sliding_window: int, dtype=torch.float32) -> Dict[str, torch.Tensor]:
        return build_masks(self.doc_ids, sliding_window, dtype)

    def model_inputs(self, sliding_window: int, dtype=torch.float32) -> Dict[str, torch.Tensor]:
        return {"input_ids": self.input_ids, "position_ids": self.position_ids,
                "attention_mask": self.masks(sliding_window, dtype)}


def pack(examples: Sequence[Dict[str, List[int]]], max_len: int, pad_id: int) -> PackedBatch:
    """First-fit-decreasing packing of {input_ids, labels} examples into rows of max_len.
    Examples longer than max_len are refused (truncation would silently drop supervision)."""
    order = sorted(range(len(examples)), key=lambda i: -len(examples[i]["input_ids"]))
    rows: List[List[int]] = []
    space: List[int] = []
    for i in order:
        n = len(examples[i]["input_ids"])
        if n > max_len:
            raise ValueError(f"example {i} has {n} tokens > max_len {max_len}")
        if len(examples[i]["labels"]) != n:
            raise ValueError(f"example {i}: labels/input length mismatch")
        for r, s in enumerate(space):
            if s >= n:
                rows[r].append(i)
                space[r] -= n
                break
        else:
            rows.append([i])
            space.append(max_len - n)
    B = len(rows)
    ids = torch.full((B, max_len), pad_id, dtype=torch.long)
    lab = torch.full((B, max_len), -100, dtype=torch.long)
    pos = torch.zeros((B, max_len), dtype=torch.long)
    doc = torch.full((B, max_len), -1, dtype=torch.long)
    d = 0
    for r, members in enumerate(rows):
        t = 0
        for i in members:
            ex = examples[i]
            n = len(ex["input_ids"])
            ids[r, t:t + n] = torch.tensor(ex["input_ids"])
            lab[r, t:t + n] = torch.tensor(ex["labels"])
            pos[r, t:t + n] = torch.arange(n)
            doc[r, t:t + n] = d
            d += 1
            t += n
    return PackedBatch(ids, lab, pos, doc, d)


def build_masks(doc_ids: torch.Tensor, sliding_window: int, dtype=torch.float32) -> Dict[str, torch.Tensor]:
    B, T = doc_ids.shape
    i = torch.arange(T).view(T, 1)
    j = torch.arange(T).view(1, T)
    causal = j <= i
    same = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)          # [B, T, T]
    pad = doc_ids < 0
    full = same & causal & ~pad.unsqueeze(2) & ~pad.unsqueeze(1)
    eye = torch.eye(T, dtype=torch.bool).unsqueeze(0)
    full = full | (pad.unsqueeze(2) & eye)                        # padding attends to itself only
    sliding = full & ((i - j) < sliding_window)
    neg = torch.finfo(dtype).min

    def additive(m):
        return torch.where(m, torch.zeros((), dtype=dtype), torch.full((), neg, dtype=dtype)).unsqueeze(1)

    return {"full_attention": additive(full), "sliding_attention": additive(sliding)}


def isolation_violations(masks: Dict[str, torch.Tensor], doc_ids: torch.Tensor) -> int:
    """Count allowed (query, key) pairs that cross documents or look ahead. Must be 0."""
    bad = 0
    T = doc_ids.shape[1]
    i = torch.arange(T).view(T, 1)
    j = torch.arange(T).view(1, T)
    for m in masks.values():
        allowed = m[:, 0] == 0
        cross = doc_ids.unsqueeze(2) != doc_ids.unsqueeze(1)
        bad += int((allowed & (cross | (j > i))).sum())
    return bad


def packing_stats(batch: PackedBatch) -> Dict[str, float]:
    real = int((batch.doc_ids >= 0).sum())
    sup = int((batch.labels != -100).sum())
    return {"rows": batch.input_ids.shape[0], "docs": batch.n_docs, "tokens": real,
            "fill": real / batch.input_ids.numel(), "supervised_tokens": sup}


def pack_optimized(examples, max_len, pad_id, *, backend="auto", use_arrow=False):
    from vincent.gptoss.cpu_accel import pack_arrays
    ids, labels, positions, docs, n = pack_arrays(examples, max_len, pad_id, backend=backend, use_arrow=use_arrow)
    return PackedBatch(*(torch.from_numpy(x) for x in (ids, labels, positions, docs)), n)
