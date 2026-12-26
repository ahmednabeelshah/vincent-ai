# Databricks notebook source
"""Read-only private physical-checkpoint inventory for four-source migration.

No model imports, training, checkpoint writes, external upload, or promotion.
The private Notebook result carries only bounded tensor metadata, not payloads.
"""
import hashlib
import json
import math
import re
import struct
from pathlib import Path

PARENT = Path("/Volumes/workspace/default/vincent_parent_readonly/native_sampled_recovery_v9b")
PARENT_SHA = "bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661"
APPROVED = {
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": "8108c1f477ea07125394e8be834696f6f9b13cfe",
    "zai-org/GLM-5.3": "ba32f8c19c8738e2c57c71798c601d477a7bf844",
    "moonshotai/Kimi-K3.1-Pro": "c51ef0766d2cef8b78c972f97710245f9866c939",
    "Qwen/Qwen4-35B-A3B": "c93e56b88723044caa5fb44d752795e41f7a0cc8",
}
KEYS = {"repo", "revision", "kind", "block_id", "in_dim", "out_dim", "mid_dim",
        "source_key", "tensor_key", "weight_key", "row_start", "row_count",
        "col_start", "col_count", "layer", "expert"}

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read_json(path, limit):
    if path.stat().st_size > limit:
        raise ValueError("metadata limit")
    return json.loads(path.read_bytes())

def summarize_spec(spec):
    return {k: v for k, v in spec.items() if k in KEYS and isinstance(v, (str, int))}

def tensor_headers(path):
    size = path.stat().st_size
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if not 0 < n <= 4 * 1024 * 1024 or n + 8 > size:
            raise ValueError("invalid tensor header")
        meta = json.loads(f.read(n))
    records = {}
    for name, row in meta.items():
        if name == "__metadata__":
            continue
        a, b = row["data_offsets"]
        shape = row["shape"]
        if not (0 <= a <= b <= size - n - 8) or any(type(x) is not int or x < 0 for x in shape):
            raise ValueError("invalid tensor metadata")
        records[name] = (shape, row["dtype"], math.prod(shape))
    return records

def inventory(root):
    parent_path = root / "provenance_manifest.json"
    if digest(parent_path) != PARENT_SHA:
        raise ValueError("wrong immutable parent")
    manifest = read_json(parent_path, 32768)
    expected = {**manifest["shard_sha256"], "config.json": manifest["config_sha256"],
                "model.safetensors.index.json": manifest["index_sha256"],
                "tokenizer.json": manifest["tokenizer_file_sha256"]}
    for name, sha in expected.items():
        if Path(name).name != name or not re.fullmatch("[a-f0-9]{64}", sha):
            raise ValueError("unsafe manifest")
        path = root / name
        if path.is_symlink() or not path.is_file() or digest(path) != sha:
            raise ValueError("checkpoint integrity failure")
    cfg = read_json(root / "config.json", 1024 * 1024)
    index = read_json(root / "model.safetensors.index.json", 1024 * 1024)["weight_map"]
    primary = []
    for layer, specs in enumerate(cfg["layer_peer_specs"]):
        for slot, spec in enumerate(specs):
            primary.append({"layer": layer, "slot": slot, **summarize_spec(spec)})
    expansions = []
    for repo, specs in cfg["peer_expansion"].items():
        for spec in specs:
            if spec["repo"] != repo:
                raise ValueError("expansion provenance mismatch")
            expansions.append(summarize_spec(spec))
    if len(primary) != 27 or len(expansions) != 56:
        raise ValueError("unexpected original topology")
    if len({p["repo"] for p in primary}) != 27:
        raise ValueError("duplicate peer identity")
    tensors = {}
    for shard in manifest["shard_sha256"]:
        for key, record in tensor_headers(root / shard).items():
            if key in tensors or index.get(key) != shard:
                raise ValueError("tensor index mismatch")
            tensors[key] = record
    if set(index) != set(tensors) or len(tensors) != 645:
        raise ValueError("tensor inventory mismatch")
    total_physical = sum(x[2] for x in tensors.values())
    if total_physical != 617604400:
        raise ValueError("physical element count mismatch")
    for p in primary:
        prefix = f"layers.{p['layer']}.peers.{p['slot']}."
        members = {k[len(prefix):]: [v[0], v[1]] for k, v in tensors.items() if k.startswith(prefix)}
        if not members:
            raise ValueError("missing physical peer tensors")
        p["members"] = members
    if digest(parent_path) != PARENT_SHA:
        raise ValueError("parent manifest changed")
    result = {"status": "PHYSICAL_INVENTORY_VERIFIED", "parent_sha256": PARENT_SHA,
              "actual_model": True, "physical_elements": total_physical,
              "tensor_count": len(tensors), "primary": primary, "expansions": expansions,
              "approved": APPROVED, "replacement_required": sum(
                  APPROVED.get(p["repo"]) != p.get("revision") for p in primary),
              "weights_replaced": 0, "weights_removed": 0, "checkpoint_writes": 0,
              "promoted": False}
    return result

if __name__ == "__main__":
    receipt = json.dumps(inventory(PARENT), separators=(",", ":"))
    if len(receipt.encode()) > 64 * 1024:
        raise ValueError("bounded report exceeds limit")
    dbutils.notebook.exit(receipt)
