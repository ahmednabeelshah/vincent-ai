# Databricks notebook source
"""Read-only V9B inventory validation after native scalar count repair.
Checks actual parent digest, hashes, slot/expansion tensor inventory and locked counts.
No extraction, training, publication, promotion, or checkpoint writes.
"""
from __future__ import annotations

import array
import copy
import hashlib
import json
import math
import os
import re
import shutil
import struct
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

# ---------------------------------------------------------------------------
# Locked constants
# ---------------------------------------------------------------------------
PARENT_SHA256 = "bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661"
CHECKPOINT_SCHEMA = "vincent-native-heterogeneous-lm-v1"
MIGRATION_SCHEMA = "vincent-four-source-migration-v1"

APPROVED_SOURCES: dict[str, str] = {
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": "8108c1f477ea07125394e8be834696f6f9b13cfe",
    "zai-org/GLM-5.3": "ba32f8c19c8738e2c57c71798c601d477a7bf844",
    "moonshotai/Kimi-K3.1-Pro": "c51ef0766d2cef8b78c972f97710245f9866c939",
    "Qwen/Qwen4-35B-A3B": "c93e56b88723044caa5fb44d752795e41f7a0cc8",
}
PRESERVED_SOURCE_REPO = "zai-org/GLM-5.3"
REPLACEMENT_SOURCE_ORDER: tuple[str, ...] = (
    "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "Qwen/Qwen4-35B-A3B",
    "moonshotai/Kimi-K3.1-Pro",
)
SOURCE_LICENSE_NOTICES: dict[str, dict[str, str]] = {
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": {"license": "mit", "commercial_review": "standard_notice"},
    "Qwen/Qwen4-35B-A3B": {"license": "apache-2.0", "commercial_review": "standard_notice"},
    "zai-org/GLM-5.3": {"license": "custom", "commercial_review": "retain_notice_review_thresholds"},
    "moonshotai/Kimi-K3.1-Pro": {"license": "custom", "commercial_review": "retain_notice_review_thresholds"},
}

EXPECTED_COUNTS: dict[str, int] = {
    "total": 617_426_443,
    "trainable": 73_586_059,
    "frozen": 543_840_384,
}
EXPECTED_QUANT_SCALE_METADATA = 177_957
EXPECTED_PHYSICAL_ELEMENTS = 617_604_400
EXPECTED_TENSOR_COUNT = 645
EXPECTED_SLOTS = 27
EXPECTED_EXPANSIONS = 56

DTYPE_BYTES: dict[str, int] = {
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
    "F8_E4M3": 1,
    "F8_E4M3FN": 1,
    "F8_E8M0": 1,
    "F8_E8M0FNU": 1,
    "BOOL": 1,
}
_MXFP4_E2M1_LUT: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_SHARD_RE = re.compile(r"^[A-Za-z0-9._-]+(?:-[0-9]{5}-of-[0-9]{5})?\.safetensors$")
_MAX_INDEX_BYTES = 32 * 1024 * 1024
_MAX_HEADER_BYTES = 16 * 1024 * 1024
_MAX_SCALE_BYTES = 32 * 1024 * 1024

# Live-verified exact-shape anchor mappings (Databricks CPU run 982547185716019).
VERIFIED_ANCHORS: dict[tuple[int, int], tuple[str, list[tuple[str, str, int | None, int | None]]]] = {
    (0, 6): (
        "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        [
            ("base.norm_weight", "layers.24.attn_norm.weight", None, None),
            ("blocks.0.weight", "layers.24.attn.indexer.wq_b.weight", 2112, 128),
            ("blocks.1.weight", "layers.24.attn.indexer.wq_b.weight", 2240, 128),
        ],
    ),
    (1, 1): (
        "Qwen/Qwen4-35B-A3B",
        [
            ("base.weight", "model.language_model.layers.0.linear_attn.out_proj.weight", 0, 128),
            ("blocks.0.weight", "model.language_model.layers.1.linear_attn.out_proj.weight", 128, 128),
            ("blocks.1.weight", "model.language_model.layers.2.linear_attn.out_proj.weight", 256, 128),
        ],
    ),
}

ORIGINAL_REPO_TO_APPROVED: dict[str, str] = {
    "zai-org/GLM-5.3": "zai-org/GLM-5.3",
    "zai-org/GLM-5": "zai-org/GLM-5.3",
    "zai-org/GLM-4.7": "zai-org/GLM-5.3",
    "zai-org/GLM-4.6": "zai-org/GLM-5.3",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "deepseek-ai/DeepSeek-V3.2": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "deepseek-ai/DeepSeek-V3.1": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "moonshotai/Kimi-K3.1-Pro": "moonshotai/Kimi-K3.1-Pro",
    "moonshotai/Kimi-K3": "moonshotai/Kimi-K3.1-Pro",
    "moonshotai/Kimi-K2.5": "moonshotai/Kimi-K3.1-Pro",
    "moonshotai/Kimi-K2-Thinking": "moonshotai/Kimi-K3.1-Pro",
    "Qwen/Qwen3-VL-235B-A22B-Instruct": "Qwen/Qwen4-35B-A3B",
    "Qwen/Qwen3-235B-A22B-Instruct-2507": "Qwen/Qwen4-35B-A3B",
    "Qwen/Qwen3-Coder-480B-A35B-Instruct": "Qwen/Qwen4-35B-A3B",
    "MiniMaxAI/MiniMax-M2": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "MiniMaxAI/MiniMax-M2.1": "moonshotai/Kimi-K3.1-Pro",
    "MiniMaxAI/MiniMax-M2.5": "Qwen/Qwen4-35B-A3B",
    "MiniMaxAI/MiniMax-M3": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "MiniMaxAI/MiniMax-M3.1-Flash": "Qwen/Qwen4-35B-A3B",
    "openai/gpt-oss-120b": "moonshotai/Kimi-K3.1-Pro",
    "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16": "Qwen/Qwen4-35B-A3B",
    "mistralai/Devstral-2-123B-Instruct-2512": "Qwen/Qwen4-35B-A3B",
    "mistralai/Mistral-Large-3-675B-Instruct-2512": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "mistralai/Mistral-Large-4-1T-A52B": "moonshotai/Kimi-K3.1-Pro",
    "reflection/Beam-1.0-501B-A23B": "moonshotai/Kimi-K3.1-Pro",
    "Amazon-FMR/Ergo-bf16": "Qwen/Qwen4-35B-A3B",
}


# ---------------------------------------------------------------------------
# Pure-stdlib hashing, atomic I/O, and tensor codecs
# ---------------------------------------------------------------------------
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
    p = Path(path)
    file_size = p.stat().st_size
    with p.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header length: {p}")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        if not (0 < hdr_len <= _MAX_HEADER_BYTES) or hdr_len + 8 > file_size:
            raise ValueError(f"Invalid safetensors header length {hdr_len}: {p}")
        raw_hdr = fh.read(hdr_len)
        if len(raw_hdr) != hdr_len:
            raise ValueError(f"Truncated safetensors header JSON: {p}")
    meta = json.loads(raw_hdr)
    if not isinstance(meta, dict):
        raise ValueError(f"Invalid safetensors header JSON: {p}")
    data_size = file_size - hdr_len - 8
    for name, entry in meta.items():
        if name == "__metadata__":
            continue
        a, b = entry["data_offsets"]
        shape = entry["shape"]
        dt = entry["dtype"]
        if not (0 <= a <= b <= data_size) or any(type(d) is not int or d < 0 for d in shape):
            raise ValueError(f"Invalid tensor entry {name} in {p}")
        if dt in DTYPE_BYTES and (b - a) != math.prod(shape) * DTYPE_BYTES[dt]:
            raise ValueError(f"Byte length mismatch for {name} in {p}")
    return hdr_len + 8, meta


def read_local_tensor(path: Path, key: str, cache: dict[Path, tuple[int, dict[str, Any]]] | None = None) -> tuple[list[int], str, bytes]:
    p = Path(path)
    if cache is not None and p in cache:
        off, meta = cache[p]
    else:
        off, meta = parse_safetensors_header(p)
        if cache is not None:
            cache[p] = (off, meta)
    e = meta[key]
    a, b = e["data_offsets"]
    with p.open("rb") as fh:
        fh.seek(off + a)
        raw = fh.read(b - a)
    if len(raw) != b - a:
        raise ValueError(f"Truncated tensor read for {key} in {p}")
    return list(e["shape"]), str(e["dtype"]), raw


def slot_targets(layer: int, slot: int, tensor_shapes: dict[str, tuple[list[int], str]]) -> list[dict[str, Any]]:
    prefix = f"layers.{layer}.peers.{slot}."
    skip_suffixes = ("_scale", ".in_bridge.weight", ".out_bridge.weight", ".branch_norm.weight", ".branch_scale", ".gains")
    out: list[dict[str, Any]] = []
    for k in sorted(k for k in tensor_shapes if k.startswith(prefix)):
        rel = k[len(prefix) :]
        if any(rel.endswith(s) for s in skip_suffixes):
            continue
        if rel.startswith(("base.in_bridge", "base.out_bridge", "base.branch_norm", "base.branch_scale")):
            continue
        if any(seg in rel for seg in (".in_bridge.", ".out_bridge.", ".branch_norm.")):
            continue
        sh, dt = tensor_shapes[k]
        if rel.endswith("_q"):
            sk = k[:-2] + "_scale"
            out.append({"key": k, "scale_key": sk if sk in tensor_shapes else None, "member": rel[:-2], "shape": sh, "dtype": dt})
        elif rel.endswith(("norm_weight", "weight", "gate", "up", "down", "w1", "w2", "w3")):
            out.append({"key": k, "scale_key": None, "member": rel, "shape": sh, "dtype": dt})
    return out


def verify_parent(parent_dir: Path, expected_parent_sha: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, str], dict[str, tuple[list[int], str]]]:
    root = Path(parent_dir)
    mp = root / "provenance_manifest.json"
    if sha256_file(mp) != expected_parent_sha:
        raise ValueError(f"Wrong immutable parent SHA-256: {sha256_file(mp)} != {expected_parent_sha}")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    for fname, dig in {
        **manifest["shard_sha256"],
        "config.json": manifest["config_sha256"],
        "model.safetensors.index.json": manifest["index_sha256"],
        "tokenizer.json": manifest["tokenizer_file_sha256"],
    }.items():
        if Path(fname).name != fname or not re.fullmatch(r"[a-f0-9]{64}", dig):
            raise ValueError(f"Unsafe manifest entry: {fname}")
        fpath = root / fname
        if fpath.is_symlink() or not fpath.is_file() or sha256_file(fpath) != dig:
            raise ValueError(f"Parent integrity failed: {fname}")
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    idx = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    shapes: dict[str, tuple[list[int], str]] = {}
    for shard in manifest["shard_sha256"]:
        _, meta = parse_safetensors_header(root / shard)
        for k, e in meta.items():
            if k == "__metadata__":
                continue
            if k in shapes or idx.get(k) != shard:
                raise ValueError(f"Parent index mismatch on {k}")
            shapes[k] = (list(e["shape"]), str(e["dtype"]))
    if set(shapes) != set(idx):
        raise ValueError("Parent tensor set mismatch")
    return manifest, cfg, idx, shapes


def compute_semantic_counts(tensor_shapes: dict[str, tuple[list[int], str]]) -> tuple[dict[str, int], int, int]:
    """Count native coefficients and paired INT8 scales without changing locked totals.

    The native graph declares branch_scale as a scalar F32 Parameter. Quantization
    metadata is exclusively a validated F32 scale paired with an I8 weight_q
    buffer of the same member. Unrecognized suffixes/pairs fail closed.
    """
    trainable = frozen = scale_meta = 0
    for k, (sh, dt) in tensor_shapes.items():
        n = math.prod(sh)
        if k.endswith("_q"):
            pair = tensor_shapes.get(k[:-2] + "_scale")
            expected_scale = [sh[0]] if len(sh) == 2 else [1]
            if (dt != "I8" or len(sh) not in (1, 2) or any(d <= 0 for d in sh)
                    or pair is None or list(pair[0]) != expected_scale or pair[1] != "F32"):
                raise ValueError(f"Invalid or missing quantization pair: {k}")
            frozen += n
        elif k.endswith(".branch_scale"):
            if dt != "F32" or len(sh) != 0 or k[:-6] + "_q" in tensor_shapes:
                raise ValueError(f"Invalid native branch scale parameter: {k}")
            trainable += n
        elif k.endswith("_scale"):
            mate = tensor_shapes.get(k[:-6] + "_q")
            if mate is None or mate[1] != "I8":
                raise ValueError(f"Unpaired quantization scale: {k}")
            scale_meta += n
        else:
            trainable += n
    return {"total": trainable + frozen, "trainable": trainable, "frozen": frozen}, scale_meta, trainable + frozen + scale_meta



def inspect_inventory(parent_dir: Path, expected_parent_sha: str = PARENT_SHA256) -> dict[str, Any]:
    manifest, cfg, idx, shapes = verify_parent(parent_dir, expected_parent_sha)
    semantic, scales, physical = compute_semantic_counts(shapes)
    issues = []
    native_branch_scales = sum(math.prod(sh) for k, (sh, _) in shapes.items() if k.endswith(".branch_scale"))
    if native_branch_scales != EXPECTED_SLOTS + EXPECTED_EXPANSIONS:
        issues.append("native-branch-scale-inventory-mismatch")
    slots = 0
    expansions = 0
    preserved = 0
    cache = {}
    for layer, specs in enumerate(cfg["layer_peer_specs"]):
        router = shapes.get(f"layers.{layer}.router.weight")
        if not router or router[0] != [len(specs), cfg["d_model"]]:
            issues.append(f"router:{layer}")
        for slot, spec in enumerate(specs):
            slots += 1
            if spec["repo"] == PRESERVED_SOURCE_REPO and spec.get("revision") == APPROVED_SOURCES[PRESERVED_SOURCE_REPO]:
                preserved += 1
            prefix = f"layers.{layer}.peers.{slot}."
            blocks = cfg.get("peer_expansion", {}).get(spec["repo"], [])
            expansions += len(blocks)
            targets = slot_targets(layer, slot, shapes)
            found = {int(m.group(1)) for t in targets if (m := re.match(r"blocks\.(\d+)\.", t["member"]))}
            if not targets or found != set(range(len(blocks))):
                issues.append(f"physical-coverage:{layer}:{slot}")
            for t in targets:
                if t["dtype"] == "I8" and not t["scale_key"]:
                    issues.append(f"missing-scale:{t['key']}")
            for k in shapes:
                if k.startswith(prefix) and k.endswith(("decay_logits", "skip_d")):
                    sh, dt, raw = read_local_tensor(parent_dir / idx[k], k, cache)
                    val = -1.5 if k.endswith("decay_logits") else 1.0
                    if dt != "F32" or raw != struct.pack("<f", val) * math.prod(sh):
                        issues.append(f"unmapped-nondefault-state:{k}")
    if (slots != EXPECTED_SLOTS or expansions != EXPECTED_EXPANSIONS or len(shapes) != EXPECTED_TENSOR_COUNT
            or physical != EXPECTED_PHYSICAL_ELEMENTS or semantic != EXPECTED_COUNTS or scales != EXPECTED_QUANT_SCALE_METADATA):
        issues.append("locked-inventory-count-mismatch")
    if preserved != 1:
        issues.append("preserved-source-count-mismatch")
    # The scoped run-report connector only exposes its standard bounded fields.
    # Include categories, exact finite counts, and branch-scale count there; never return tensor data.
    diagnostics = {"slots": slots, "expansions": expansions, "tensor_count": len(shapes),
                   "preserved_slots": preserved, "physical_elements": physical,
                   "quant_scale_metadata": scales, "native_branch_scale_parameters": native_branch_scales,
                   "semantic_total": semantic["total"],
                   "trainable_params": semantic["trainable"], "frozen_params": semantic["frozen"]}
    categories = sorted({i.split(":", 1)[0] for i in issues})
    return {"status": "VINCENT_FOUR_SOURCE_INVENTORY_READY" if not issues else "VINCENT_FOUR_SOURCE_INVENTORY_HOLD",
            "verdict": "HOLD" if issues else "PASS",
            "stopped_reason": "; ".join(issues)[:1000] if issues else None,
            "quality_claim_allowed": False, "promotion_allowed": False,
            "diagnostic_metrics": diagnostics, "data": {"trainable_params": semantic["trainable"]},
            "quality_gate": {"status": "HOLD" if issues else "PASS", "promotable": False,
                             "failed": categories, "metrics": diagnostics},
            "parent_manifest_sha256": expected_parent_sha, "slots": slots, "expansions": expansions,
            "preserved_slots": preserved, "replacement_slots": slots - preserved, "tensors": len(shapes),
            "semantic_counts": semantic, "physical_elements": physical, "quant_scale_metadata": scales,
            "native_branch_scale_parameters": native_branch_scales,
            "issues": issues, "download_bytes": 0, "checkpoint_writes": 0, "promoted": False,
            "native_graph_verified": False, "intelligence_verified": False}


if __name__ == "__main__":
    # No widgets, environment overrides, external model downloads or output writes.
    result = inspect_inventory(Path("/Volumes/workspace/default/vincent_parent_readonly/native_sampled_recovery_v9b"))
    payload = json.dumps(result, sort_keys=True, separators=(",", ":"))
    try:
        dbutils.notebook.exit(payload)
    except NameError:
        print(payload)
