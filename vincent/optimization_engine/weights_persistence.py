"""Full 1.02B weights save/resume via Databricks Volume (sharded FP32).

Immutable parent checkpoint is never touched; cycle weights live under
_native_frontier_v9_1b/weights/<version_id>/ with a manifest, and
latest-weights.json pointer is uploaded LAST (atomicity: a crashed upload
leaves the previous pointer intact). promotion_allowed stays False.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from safetensors.torch import load_file, save_file

SHARD_BYTES = 256 * 1024 * 1024


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_weights_sharded(model: torch.nn.Module, out_dir: Path) -> Dict[str, Any]:
    """Write state_dict as <=256MB safetensors shards; return manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    shards: List[Dict[str, Any]] = []
    cur: Dict[str, torch.Tensor] = {}
    cur_bytes = 0

    def flush(idx: int) -> None:
        if not cur:
            return
        name = f"weights-{idx:05d}.safetensors"
        save_file(dict(cur), str(out_dir / name), metadata={"format": "pt"})
        shards.append({"file": name, "sha256": _sha256(out_dir / name),
                       "bytes": (out_dir / name).stat().st_size,
                       "tensors": sorted(cur.keys())})
        cur.clear()

    idx = 0
    for k in sorted(sd.keys()):
        nbytes = sd[k].numel() * sd[k].element_size()
        if cur and cur_bytes + nbytes > SHARD_BYTES:
            flush(idx); idx += 1; cur_bytes = 0
        cur[k] = sd[k]; cur_bytes += nbytes
    flush(idx)
    manifest = {
        "schema": "vincent-v9-weights-v1",
        "promotion_allowed": False,
        "tensor_count": len(sd),
        "total_params": int(sum(v.numel() for v in sd.values())),
        "total_bytes": int(sum(s["bytes"] for s in shards)),
        "shards": shards,
        "created_at": time.time(),
    }
    (out_dir / "weights_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest["manifest_sha256"] = _sha256(out_dir / "weights_manifest.json")
    return manifest


def upload_weights(storage, model, *, volume_dir: str, version_id: str,
                   work_dir: Path, extra: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    local = work_dir / "weights_out"
    manifest = save_weights_sharded(model, local)
    remote = f"{volume_dir}/weights/{version_id}"
    for shard in manifest["shards"]:
        storage.upload_file(local / shard["file"], f"{remote}/{shard['file']}", overwrite=True)
    storage.upload_file(local / "weights_manifest.json",
                        f"{remote}/weights_manifest.json", overwrite=True)
    pointer = {"version_id": version_id, "remote_dir": remote,
               "manifest_sha256": manifest["manifest_sha256"],
               "promotion_allowed": False, **extra}
    storage.upload_json_atomic(pointer, f"{volume_dir}/latest-weights.json")
    return {"saved": True, "version_id": version_id, "remote_dir": remote,
            "shards": len(manifest["shards"]), "total_bytes": manifest["total_bytes"],
            "tensor_count": manifest["tensor_count"],
            "total_params": manifest["total_params"],
            "manifest_sha256": manifest["manifest_sha256"],
            "promotion_allowed": False,
            "save_upload_seconds": round(time.perf_counter() - t0, 3)}


def resume_weights_if_present(storage, model, *, volume_dir: str,
                              work_dir: Path) -> Dict[str, Any]:
    """Download latest-weights pointer + shards, strict-load. Fail-open with report."""
    ptr_path = work_dir / "latest-weights.json"
    if not storage.download_file_if_exists(f"{volume_dir}/latest-weights.json", ptr_path):
        return {"resumed": False, "reason": "no_saved_weights_yet"}
    try:
        ptr = json.loads(ptr_path.read_text(encoding="utf-8"))
        remote = ptr["remote_dir"]
        man_path = work_dir / "weights_manifest.json"
        storage.download_file(f"{remote}/weights_manifest.json", man_path,
                              expected_sha256=ptr.get("manifest_sha256"))
        manifest = json.loads(man_path.read_text(encoding="utf-8"))
        sd: Dict[str, torch.Tensor] = {}
        for shard in manifest["shards"]:
            dest = work_dir / shard["file"]
            storage.download_file(f"{remote}/{shard['file']}", dest,
                                  expected_sha256=shard["sha256"])
            sd.update(load_file(str(dest)))
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"weights key mismatch missing={missing[:5]} unexpected={unexpected[:5]}")
        return {"resumed": True, "version_id": ptr.get("version_id"),
                "tensor_count": manifest["tensor_count"],
                "total_params": manifest["total_params"]}
    except Exception as exc:  # never brick the cycle on a bad weights save
        return {"resumed": False, "reason": f"{type(exc).__name__}: {exc}"}
