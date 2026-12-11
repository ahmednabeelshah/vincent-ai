"""Unified fused checkpoint: one safetensors state dict plus a self-hashing manifest.

Layout of a checkpoint directory::

    fused.safetensors   every tensor of the fused network (receiver, resident donors,
                        transplanted/interleaved blocks, projections, gates, router rows)
    manifest.json       format, fusion spec, member families/configs/tokenizers, source
                        fingerprints, per-tensor shape/dtype/sha256, file sha256,
                        projection tensor names, parameter counts, and manifest_sha256
                        (hash of the manifest itself minus that field)

``load_fused`` refuses (``CorruptCheckpointError``) on: unparsable JSON, missing fields,
unknown format, manifest hash mismatch, file hash mismatch, missing/extra tensors,
shape/dtype mismatch, or any per-tensor hash mismatch.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from vincent.fusion.adapters import FusionMember, get_adapter, state_dict_fingerprint
from vincent.fusion.modules import FusedModel, FusionSpec, FusionSpecError
from vincent.fusion.tokenization import tokenizer_from_dict

FORMAT = "vincent-fusion/1"
WEIGHTS = "fused.safetensors"
MANIFEST = "manifest.json"
REQUIRED = ("format", "spec", "members", "tensors", "weights_file_sha256", "state_dict_sha256", "manifest_sha256",
            "source_fingerprints")


class CorruptCheckpointError(ValueError):
    """The checkpoint or its manifest failed validation."""


def _tensor_sha(t: torch.Tensor) -> str:
    t = t.detach().contiguous().cpu()
    return hashlib.sha256(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"").hexdigest()


def _file_sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _manifest_digest(m: Dict[str, Any]) -> str:
    body = {k: v for k, v in m.items() if k != "manifest_sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def projection_tensor_names(sd: Dict[str, torch.Tensor]) -> list:
    keys = ("bridges.", "router_ext", "in_proj", "out_proj", ".p_in", ".p_out", ".gate")
    return sorted(k for k in sd if any(s in k for s in keys))


def save_fused(fused: FusedModel, path: str | Path, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    from safetensors.torch import save_file
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().contiguous().cpu() for k, v in fused.state_dict().items()}
    save_file(sd, str(path / WEIGHTS), metadata={"format": FORMAT})
    members = {}
    for n, info in fused.member_info.items():
        tok = fused.tokenizers[n]
        members[n] = {"family": info["family"], "config": info["config"], "hidden_size": info["hidden_size"],
                      "num_layers": info["num_layers"],
                      "tokenizer": tok.to_dict() if hasattr(tok, "to_dict") else None,
                      "tokenizer_fingerprint": tok.fingerprint() if hasattr(tok, "fingerprint") else None}
    manifest = {
        "format": FORMAT,
        "spec": fused.spec.to_dict(),
        "members": members,
        "source_fingerprints": fused.source_fingerprints,
        "tensors": {k: {"shape": list(v.shape), "dtype": str(v.dtype), "sha256": _tensor_sha(v)} for k, v in sd.items()},
        "projection_tensors": projection_tensor_names(sd),
        "num_parameters": int(sum(v.numel() for v in sd.values())),
        "state_dict_sha256": state_dict_fingerprint(sd),
        "weights_file_sha256": _file_sha(path / WEIGHTS),
        "extra": extra or {},
    }
    manifest["manifest_sha256"] = _manifest_digest(manifest)
    (path / MANIFEST).write_text(json.dumps(manifest, indent=1, sort_keys=True, default=str))
    return manifest


def read_manifest(path: str | Path) -> Dict[str, Any]:
    p = Path(path) / MANIFEST
    try:
        m = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise CorruptCheckpointError(f"cannot read manifest: {e}") from e
    if not isinstance(m, dict):
        raise CorruptCheckpointError("manifest is not a JSON object")
    missing = [k for k in REQUIRED if k not in m]
    if missing:
        raise CorruptCheckpointError(f"manifest missing fields: {missing}")
    if m["format"] != FORMAT:
        raise CorruptCheckpointError(f"unknown checkpoint format {m['format']!r}")
    if _manifest_digest(m) != m["manifest_sha256"]:
        raise CorruptCheckpointError("manifest hash mismatch (manifest edited or corrupted)")
    return m


def load_fused(path: str | Path, tokenizers: Optional[Dict[str, Any]] = None) -> FusedModel:
    from safetensors.torch import load_file
    path = Path(path)
    m = read_manifest(path)
    wf = path / WEIGHTS
    if not wf.exists():
        raise CorruptCheckpointError("weights file missing")
    if _file_sha(wf) != m["weights_file_sha256"]:
        raise CorruptCheckpointError("weights file hash mismatch")
    try:
        spec = FusionSpec.from_dict(m["spec"])
    except FusionSpecError as e:
        raise CorruptCheckpointError(str(e)) from e
    members = {}
    for n, info in m["members"].items():
        tok = (tokenizers or {}).get(n)
        if tok is None:
            if not info.get("tokenizer"):
                raise CorruptCheckpointError(f"member {n!r} has no serialised tokenizer; pass tokenizers=")
            tok = tokenizer_from_dict(info["tokenizer"])
        adapter = get_adapter(info["family"])
        model = adapter.build(info["config"])
        members[n] = FusionMember(n, model, tok, adapter)
    fused = FusedModel(members, spec, copy_sources=False)
    sd = load_file(str(wf))
    want = m["tensors"]
    have = fused.state_dict()
    if set(sd) != set(want) or set(have) != set(want):
        raise CorruptCheckpointError(f"tensor set mismatch: file-vs-manifest {sorted(set(sd) ^ set(want))[:5]}, "
                                     f"model-vs-manifest {sorted(set(have) ^ set(want))[:5]}")
    for k, meta in want.items():
        t = sd[k]
        if list(t.shape) != meta["shape"] or str(t.dtype) != meta["dtype"] or list(have[k].shape) != meta["shape"]:
            raise CorruptCheckpointError(f"tensor {k}: shape/dtype mismatch")
        if _tensor_sha(t) != meta["sha256"]:
            raise CorruptCheckpointError(f"tensor {k}: content hash mismatch")
    fused.load_state_dict(sd, strict=True)
    if state_dict_fingerprint(fused.state_dict()) != m["state_dict_sha256"]:
        raise CorruptCheckpointError("state dict fingerprint mismatch after load")
    fused.source_fingerprints = m["source_fingerprints"]
    fused.eval()
    return fused


def verify_sources(fused: FusedModel, members: Dict[str, FusionMember]) -> Dict[str, bool]:
    """True per member when the given source model matches the fingerprint recorded at fusion time."""
    return {n: get_adapter(mb.model).fingerprint(mb.model)["state_dict_sha256"]
            == fused.source_fingerprints.get(n, {}).get("state_dict_sha256") for n, mb in members.items()}
