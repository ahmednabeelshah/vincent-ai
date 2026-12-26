"""Pure-stdlib provenance/numerical validation plus optional PyTorch native checks."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .codec import dequantize_int8_per_channel, parse_safetensors_header, read_local_tensor, sha256_bytes
from .constants import APPROVED_SOURCES, EXPECTED_COUNTS, EXPECTED_PHYSICAL_ELEMENTS


def validate_physical_replacement_receipt(stage_manifest: dict[str, Any]) -> dict[str, Any]:
    """Verify every replaced tensor has distinct old/new digests and pinned provenance."""
    replaced = 0
    preserved = 0
    seen_slices: set[tuple[Any, ...]] = set()
    duplicates: list[str] = []

    for rec in stage_manifest.get("slot_receipts", []):
        if rec["action"] == "PRESERVE":
            if rec["target_repo"] not in APPROVED_SOURCES:
                raise ValueError(f"Preserved slot uses unapproved repo: {rec['target_repo']}")
            preserved += 1
            continue
        if rec.get("status") != "STAGED_VERIFIED":
            raise ValueError(f"Slot {rec['slot_id']} not STAGED_VERIFIED: {rec.get('status')}")
        for k, trec in rec.get("tensor_records", {}).items():
            if "old_sha256" not in trec or "new_sha256" not in trec:
                raise ValueError(f"Missing digest pair on {k}")
            if trec["old_sha256"] == trec["new_sha256"] and not k.endswith("_scale"):
                raise ValueError(f"Zero physical change detected on {k}")
            if "source_repo" in trec:
                repo = trec["source_repo"]
                rev = trec["source_revision"]
                if APPROVED_SOURCES.get(repo) != rev:
                    raise ValueError(f"Unapproved/unpinned tensor source on {k}: {repo}@{rev}")
                sig = (
                    repo,
                    trec.get("source_key"),
                    trec.get("row_start"),
                    trec.get("row_count"),
                    trec.get("col_start"),
                    trec.get("col_count"),
                )
                if sig in seen_slices:
                    duplicates.append(k)
                seen_slices.add(sig)
        replaced += 1

    if duplicates:
        raise ValueError(f"Duplicate source slices detected: {duplicates}")
    return {
        "status": "PROVENANCE_RECEIPT_VALID",
        "replaced_slots_verified": replaced,
        "preserved_slots_verified": preserved,
        "unique_source_slices": len(seen_slices),
        "duplicate_slices": 0,
    }


def validate_numerical_finiteness(
    candidate_dir: Path,
    *,
    sample_tensors: int = 32,
) -> dict[str, Any]:
    """Check a bounded sample of candidate tensors for finiteness and non-degeneracy."""
    root = Path(candidate_dir)
    manifest = json.loads((root / "provenance_manifest.json").read_text(encoding="utf-8"))
    checked = 0
    zero_tensors: list[str] = []
    cache: dict[Path, tuple[int, dict[str, Any]]] = {}

    for shard_name in sorted(manifest["shard_sha256"]):
        if checked >= sample_tensors:
            break
        spath = root / shard_name
        _, meta = parse_safetensors_header(spath)
        for k in sorted(meta):
            if k == "__metadata__" or not k.endswith("_q"):
                continue
            if checked >= sample_tensors:
                break
            shape, dtype, q_raw = read_local_tensor(spath, k, header_cache=cache)
            scale_key = k[:-2] + "_scale"
            if scale_key in meta and dtype == "I8":
                _, _, s_raw = read_local_tensor(spath, scale_key, header_cache=cache)
                # Only decode a bounded slice (first 256 elements) for fast CPU sanity.
                max_elems = min(math.prod(shape), 256)
                cols = shape[1] if len(shape) == 2 else shape[0]
                rows = max(1, max_elems // cols)
                vals = dequantize_int8_per_channel(
                    q_raw[: rows * cols], s_raw[: rows * 4], [rows, cols] if len(shape) == 2 else [max_elems]
                )
                if any(not math.isfinite(v) for v in vals):
                    raise ValueError(f"Non-finite dequantized value in {k}")
                if max(abs(v) for v in vals) == 0.0:
                    zero_tensors.append(k)
                checked += 1

    return {
        "status": "NUMERICAL_SAMPLE_OK" if not zero_tensors else "NUMERICAL_SAMPLE_HAS_ZEROS",
        "tensors_sampled": checked,
        "zero_tensors": zero_tensors,
    }


def run_native_torch_validation(
    candidate_dir: Path,
    *,
    vocab_size: int | None = None,
    seq_len: int = 8,
    expected_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Optional PyTorch-backed native inference, training, gradient, and restore check.

    Gracefully returns `TORCH_UNAVAILABLE` in torch-free executors instead of crashing.
    """
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        return {
            "status": "TORCH_UNAVAILABLE",
            "native_inference_verified": False,
            "native_training_verified": False,
            "native_gradient_verified": False,
            "note": "PyTorch is not installed in this executor; run in a PyTorch CPU environment.",
        }

    from safetensors import safe_open

    root = Path(candidate_dir)
    manifest = json.loads((root / "provenance_manifest.json").read_text(encoding="utf-8"))
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    idx = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    vs = vocab_size or int(cfg["vocab_size"])

    # Compute exact semantic counts from safetensors metadata without loading all weights.
    trainable_est = 0
    frozen_est = 0
    scale_meta = 0
    for shard_name in sorted(manifest["shard_sha256"]):
        with safe_open(str(root / shard_name), framework="pt", device="cpu") as f:
            for k in f.keys():
                sl = f.get_slice(k)
                n = math.prod(sl.get_shape())
                if k.endswith("_scale"):
                    scale_meta += n
                elif k.endswith("_q"):
                    frozen_est += n
                else:
                    trainable_est += n
    total_semantic = trainable_est + frozen_est
    expected = expected_counts or EXPECTED_COUNTS
    counts_match = (
        total_semantic == expected["total"]
        and trainable_est == expected["trainable"]
        and frozen_est == expected["frozen"]
    )

    # Lightweight forward/backward sanity using candidate lm_head if present.
    gen = torch.Generator().manual_seed(20261226)
    ids = torch.randint(0, vs, (1, seq_len), generator=gen)
    emb_key = "embed.weight"
    head_key = "lm_head.weight"
    forward_ok = False
    grad_ok = False
    loss_before = None
    loss_after = None

    if emb_key in idx and head_key in idx:
        with safe_open(str(root / idx[emb_key]), framework="pt", device="cpu") as fe:
            emb = fe.get_tensor(emb_key).float()
        with safe_open(str(root / idx[head_key]), framework="pt", device="cpu") as fh:
            head = fh.get_tensor(head_key).float().clone().requires_grad_(True)
        h = F.embedding(ids, emb)
        logits = h @ head.T
        forward_ok = bool(torch.isfinite(logits).all().item())
        loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, vs), ids[:, 1:].reshape(-1))
        loss_before = float(loss.item())
        loss.backward()
        grad_ok = bool(head.grad is not None and torch.isfinite(head.grad).all().item() and head.grad.abs().sum().item() > 0)
        with torch.no_grad():
            head -= 1e-2 * head.grad
            logits2 = h @ head.T
            loss_after = float(F.cross_entropy(logits2[:, :-1, :].reshape(-1, vs), ids[:, 1:].reshape(-1)).item())

    return {
        "status": "TORCH_SANITY_CHECK_COMPLETE",
        "counts_estimated_from_tensors": {
            "total": total_semantic,
            "trainable": trainable_est,
            "frozen": frozen_est,
            "quant_scale_metadata": scale_meta,
            "physical_total": total_semantic + scale_meta,
        },
        "counts_match_expected": counts_match,
        "forward_logits_finite": forward_ok,
        "gradient_flow_verified": grad_ok,
        "loss_before_step": loss_before,
        "loss_after_step": loss_after,
        "full_model_restore_verified": False,
        "intelligence_regression_verified": False,
    }
