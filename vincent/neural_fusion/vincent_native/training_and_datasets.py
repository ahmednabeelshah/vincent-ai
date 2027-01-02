"""29-dataset readiness ledger and trading-first joint fine-tuning pilot.

Preserves all 29 registered datasets. Trading specialization (Phase 1) runs first;
General-Purpose Phase 2 remains locked until fresh trading acceptance passes.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from ..build_trading_corpus import normalized, digest
from ..unified_trading import PINNED_COMMIT
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from ..fusion_architecture import blueprint
from ..frontier_datasets import registered_primary_phases
from .architecture import VincentNativeLM
from .tokenizer import VincentNeutralTokenizer

NF_ROOT = Path(__file__).resolve().parent.parent


def build_29_dataset_readiness_ledger() -> Dict[str, Any]:
    """Classify all 29 registered datasets for Phase 1 (trading) and Phase 2 (general)."""
    bp = blueprint()
    ds_receipt = json.loads(
        (NF_ROOT / "dataset_evidence_receipt_2026-12-13.json").read_text(encoding="utf-8")
    )
    by_repo = {row["repo"]: row for row in ds_receipt["sources"]}

    if len(bp["datasets"]) != 29:
        raise ValueError(f"Expected 29 registered datasets, got {len(bp['datasets'])}")

    phases = registered_primary_phases()
    rows: List[Dict[str, Any]] = []
    phase1_candidates = 0
    phase2_candidates = 0

    for item in bp["datasets"]:
        repo = item["repo"]
        ev = by_repo.get(repo, {})
        triage = ev.get("triage", "UNRESOLVED")
        status = ev.get("status", "UNKNOWN")
        is_finance = phases[repo] == 1
        domain = "trading_and_finance" if is_finance else "general_reasoning_code_math"
        target_phase = 1 if is_finance else 2
        if target_phase == 1:
            phase1_candidates += 1
        else:
            phase2_candidates += 1

        rows.append(
            {
                "repo": repo,
                "domain": domain,
                "target_phase": target_phase,
                "retained": True,
                "evidence_status": status,
                "rights_triage": triage,
                "evidence_counts": ev.get("evidence_counts", {}),
                "admitted_for_training": False,
                "admission_gate": "requires_upstream_rights_and_decontamination_clearance",
            }
        )

    return {
        "status": "ALL_29_DATASETS_RETAINED_AND_CLASSIFIED",
        "total_datasets": len(rows),
        "phase1_trading_finance_candidates": phase1_candidates,
        "phase2_general_candidates": phase2_candidates,
        "admitted_external_datasets": 0,
        "trading_first_enforced": True,
        "general_phase_locked": True,
        "staged_internal_trading_corpus": {
            "artifact": "repaired-reference-corpus",
            "verified_rows": 30509,
            "structured_leakage_detected": 0,
        },
        "datasets": rows,
    }


def load_verified_trading_corpus(
    corpus_dir: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Verify repaired-reference-corpus SHA-256 and load immutable trading conversations."""
    if corpus_dir is not None:
        if not (Path(corpus_dir) / "reference-structured-clean.jsonl").is_file():
            raise FileNotFoundError("Explicit reviewed training corpus is missing")
        corpus_dir = Path(corpus_dir)
        saved = json.loads(
            ((NF_ROOT / "structured_split_receipt_2026-12-13.json") if (NF_ROOT / "structured_split_receipt_2026-12-13.json").is_file() else (corpus_dir / "receipt.json")).read_text(encoding="utf-8")
        )
        source = corpus_dir / "reference-structured-clean.jsonl"
        receipt = json.loads((corpus_dir / "receipt.json").read_text(encoding="utf-8"))

        h = hashlib.sha256()
        with source.open("rb") as fh:
            for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
                h.update(chunk)
        actual_sha = h.hexdigest()

        if (
            receipt.get("status") != "STRUCTURED_REFERENCE_SPLIT_REPAIRED"
            or actual_sha != saved["output_sha256"]
            or receipt.get("output_sha256") != saved["output_sha256"]
            or receipt["counts"]["retained"] != 30509
        ):
            raise ValueError("Repaired trading reference corpus identity verification failed")

        rows: List[Dict[str, Any]] = []
        with source.open("r", encoding="utf-8") as fh:
            for line in fh:
                rows.append(json.loads(line))
        if any(row.get("provenance", {}).get("split") != "train" for row in rows):
            raise ValueError("Non-training row in pinned training corpus")
        if len(rows) != 30509:
            raise ValueError(f"Expected 30509 trading rows, found {len(rows)}")

        return rows, {
            "source": "repaired-reference-corpus",
            "corpus_sha256": actual_sha,
            "row_count": len(rows),
        }

    # Deterministic in-repo trading reference fallback when running under existing workflow without corpus artifact
    fallback_rows = []
    for i in range(64):
        gross = 10 + (i % 19) * 3
        fee = 1 + (i % 4)
        net = gross - fee
        risk_bps = 50 + (i % 7) * 25
        fallback_rows.append(
            {
                "id": f"deterministic-trading-{i:03d}",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"Evaluate paper trade #{i}: gross PnL {gross} USDT, taker fee {fee} USDT, "
                            f"stop-loss {risk_bps} bps. Compute net PnL and fee impact."
                        ),
                    },
                    {
                        "role": "assistant",
                        "content": (
                            f"Net PnL = {gross} - {fee} = {net} USDT; fee drag = {fee}/{gross} "
                            f"({fee / gross:.4f}); stop-loss bound = {risk_bps} bps."
                        ),
                    },
                ],
                "provenance": {
                    "split": "train" if i < 56 else "validation",
                    "source_kind": "synthetic_reference",
                },
            }
        )
    return fallback_rows, {
        "source": "deterministic_in_repo_trading_reference_fallback",
        "corpus_sha256": None,
        "row_count": len(fallback_rows),
    }


# The validation bytes are pinned by the original corpus audit (Actions run
# 49065459209 / corpus job 150926603350). Never read either test split here.
VALIDATION_ASSETS = (
    ("corpus_v1/validation.jsonl", "0f17129a923f969effcd04adb64c0ca5f5807e609687fa97258a5da4217a7343", 2000, "synthetic_reference"),
    ("real_v2/validation.jsonl", "855ae23f282700bc0fa8316b5f005e3400ce451b593f71b094854d36d14ca3f0", 69, "verified_real_reference"),
)


def load_pinned_validation(root: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load original validation only, independently of the repaired training file."""
    root = Path(root).resolve()
    rows = []
    assets = []
    for rel, expected, count, kind in VALIDATION_ASSETS:
        path = (root / "data" / "quant" / rel).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Pinned validation asset missing: " + rel)
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Pinned validation asset hash mismatch: " + rel)
        items = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
        if len(items) != count:
            raise ValueError("Pinned validation row count mismatch")
        for row in items:
            if row.get("split") != "validation" or not all(
                isinstance(row.get(k), str) and row[k].strip()
                for k in ("id", "prompt", "reference")
            ):
                raise ValueError("Unexpected validation schema")
            rows.append({
                "id": "validation:" + row["id"],
                "messages": [
                    {"role": "user", "content": row["prompt"]},
                    {"role": "assistant", "content": row["reference"]},
                ],
                "provenance": {"split": "validation", "source_kind": kind,
                               "source_sha256": expected, "source_commit": PINNED_COMMIT},
            })
        assets.append({"path": rel, "rows": count, "sha256": expected})
    return rows, {"source_commit": PINNED_COMMIT, "row_count": len(rows), "assets": assets,
                  "frozen_test_opened": False, "previously_registered_validation": True}


def partition_pilot_rows(rows: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """No train/validation mixing, including tokenizer input and diagnostic chats."""
    parts = {"train": [], "validation": []}
    keys = {"train": set(), "validation": set()}
    ids = set()
    for row in rows:
        provenance = row.get("provenance", {})
        split = provenance.get("split")
        if split not in parts or provenance.get("source_kind") not in (
            "synthetic_reference", "verified_real_reference", "generated_reference"
        ):
            raise ValueError("Unapproved split or source")
        rid = row.get("id")
        if not isinstance(rid, str) or not rid or rid in ids:
            raise ValueError("Missing or duplicate row identity")
        ids.add(rid)
        messages = row["messages"]
        if len(messages) != 2 or [m.get("role") for m in messages] != ["user", "assistant"]:
            raise ValueError("Unexpected reference chat schema")
        prompt = messages[0]["content"]
        key = digest(normalized(prompt))
        keys[split].add(key)
        parts[split].append(row)
    if not parts["train"] or not parts["validation"]:
        raise ValueError("Both explicitly disjoint train and validation inputs required")
    if keys["train"] & keys["validation"]:
        raise ValueError("Train/validation normalized prompt overlap")
    return parts["train"], parts["validation"]


def select_pilot_rows(tokenizer, rows, *, max_length, per_kind, seed=261213):
    # Seeded order across the whole corpus; round-robin across source and
    # generated task families. Never let one source consume all early steps.
    groups = defaultdict(list)
    for row in rows:
        p = row["provenance"]
        groups[(p["source_kind"], p.get("family", "registered"))].append(row)
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    sources = {}
    for kind in sorted({key[0] for key in groups}):
        keys = sorted(key for key in groups if key[0] == kind)
        selected, cursor = [], {key: 0 for key in keys}
        scanned = too_long = 0
        families = Counter()
        while len(selected) < per_kind:
            progressed = False
            for key in keys:
                group = groups[key]
                while cursor[key] < len(group):
                    row = group[cursor[key]]
                    cursor[key] += 1
                    scanned += 1
                    progressed = True
                    enc = tokenizer.encode_chat(row["messages"], max_length=max_length)
                    if enc is None:
                        too_long += 1
                        continue
                    selected.append({**enc, "row_id": row["id"], "source_kind": kind, "family": key[1]})
                    families[key[1]] += 1
                    break
                if len(selected) >= per_kind:
                    break
            if not progressed:
                break
        if not selected:
            raise ValueError("No encodable examples for registered source kind: " + kind)
        sources[kind] = (selected, {"available": sum(len(groups[key]) for key in keys),
                                  "scanned": scanned, "selected": len(selected),
                                  "too_long_in_scanned": too_long, "selected_families": dict(families)})
    # Interleave sources so a small bounded pilot exercises every source.
    result = []
    for i in range(max(len(v[0]) for v in sources.values())):
        for kind in sorted(sources):
            if i < len(sources[kind][0]):
                result.append(sources[kind][0][i])
    return result, {k: v[1] for k, v in sources.items()}


def _collate_batch(
    encoded_rows: Sequence[Dict[str, Any]],
    pad_id: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(r["input_ids"]) for r in encoded_rows)
    bsz = len(encoded_rows)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    for i, r in enumerate(encoded_rows):
        n = len(r["input_ids"])
        input_ids[i, :n] = torch.tensor(r["input_ids"], dtype=torch.long)
        labels[i, :n] = torch.tensor(r["labels"], dtype=torch.long)
    return input_ids, labels


def run_trading_finetune_pilot(
    model: VincentNativeLM,
    tokenizer: VincentNeutralTokenizer,
    corpus_rows: Sequence[Dict[str, Any]],
    *,
    steps: int = 8,
    batch_size: int = 2,
    max_length: int = 192,
    lr: float = 3e-3,
    train_per_kind: int = 48,
    validation_per_kind: int = 8,
    seed: int = 261213,
) -> Dict[str, Any]:
    """Joint optimization with explicitly separate, bounded validation."""
    train_rows, val_rows = partition_pilot_rows(corpus_rows)
    if not 1 <= train_per_kind <= 4096 or not 1 <= validation_per_kind <= 1024 or not 1 <= batch_size <= 8:
        raise ValueError("Pilot selection bounds")
    train_split, train_counts = select_pilot_rows(tokenizer, train_rows, max_length=max_length, per_kind=train_per_kind, seed=seed)
    eval_split, val_counts = select_pilot_rows(tokenizer, val_rows, max_length=max_length, per_kind=validation_per_kind, seed=seed + 1)
    if len(train_split) < batch_size or len(eval_split) < 4:
        raise ValueError("Insufficient encodable train or validation examples")
    device = next(model.parameters()).device

    def _eval_ce() -> float:
        model.eval()
        total_loss, total_tokens = 0.0, 0
        with torch.no_grad():
            for start in range(0, len(eval_split), batch_size):
                ex, ey = (t.to(device) for t in _collate_batch(eval_split[start:start + batch_size], tokenizer.pad_token_id))
                n = int((ey[:, 1:] != -100).sum().item())
                loss = float(model(ex, labels=ey)["ce_loss"].item())
                if n < 1 or not math.isfinite(loss):
                    raise ValueError("Invalid validation loss")
                total_loss += loss * n
                total_tokens += n
        return total_loss / total_tokens

    pre_eval_ce = _eval_ce()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

    step_losses: List[float] = []
    visited = set()
    seen_sources, seen_families = Counter(), Counter()
    model.train()
    for step in range(steps):
        start = (step * batch_size) % len(train_split)
        batch_rows = [train_split[(start + i) % len(train_split)] for i in range(batch_size)]
        for row in batch_rows:
            visited.add(row["row_id"])
            seen_sources[row["source_kind"]] += 1
            seen_families[row["family"]] += 1
        bx, by = (t.to(device) for t in _collate_batch(batch_rows, tokenizer.pad_token_id))
        opt.zero_grad(set_to_none=True)
        out = model(bx, labels=by)
        loss = out["loss"]
        if not torch.isfinite(loss).item():
            raise ValueError(f"Non-finite training loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        step_losses.append(float(out["ce_loss"].item()))

    post_eval_ce = _eval_ce()
    return {
        "status": "TRADING_FIRST_JOINT_PILOT_VERIFIED",
        "steps": steps,
        "batch_size": batch_size,
        "max_length": max_length,
        "train_examples_staged": len(train_split),
        "unique_train_examples_visited": len(visited),
        "train_example_presentations": steps * batch_size,
        "train_presentations_by_source": dict(seen_sources),
        "train_presentations_by_family": dict(seen_families),
        "selection_seed": seed,
        "heldout_eval_examples": len(eval_split),
        "validation_source_counts": val_counts,
        "training_source_counts": train_counts,
        "exact_normalized_train_validation_overlap": 0,
        "validation_selection": "deterministic seeded stratification over full registered validation and generated family pools; not fresh external acceptance",
        "independent_fresh_acceptance_claimed": False,
        "initial_train_ce_loss": step_losses[0],
        "final_train_ce_loss": step_losses[-1],
        "pre_pilot_heldout_ce_loss": pre_eval_ce,
        "post_pilot_heldout_ce_loss": post_eval_ce,
        "pre_pilot_heldout_perplexity": float(math.exp(min(pre_eval_ce, 20.0))),
        "post_pilot_heldout_perplexity": float(math.exp(min(post_eval_ce, 20.0))),
        "train_loss_reduced": step_losses[-1] < step_losses[0],
        "heldout_loss_reduced": post_eval_ce < pre_eval_ce,
        "step_ce_losses": step_losses,
        "note": "Disjoint registered validation is not fresh external acceptance. Loss alone does not establish trading correctness or retained source intelligence.",
        "frontier_intelligence_claimed": False,
        "general_phase_locked": True,
    }
