"""Secure loading policy for Vincent's own fine-tuned weights (applied by the registry before any backend is built).

A served local checkpoint directory must:
  * be pinned by ``manifest_sha256`` (vincent/training/checkpoint.py); every listed file is re-hashed before loading
  * contain safetensors weights only: any pickle-capable file (.pt .pth .bin .pkl .pickle .ckpt .joblib) is refused,
    even if listed in the manifest (torch.load(weights_only=True) still parses pickle opcodes)
  * contain no symlink that leaves the directory
  * lie under one of ``VINCENT_WEIGHTS_ROOTS`` (os.pathsep-separated) when that is set
  * with ``VINCENT_WEIGHTS_READONLY=1``: be read-only (no write permission bit on any file or directory), so a
    compromised request handler cannot swap weights between verification and a later reload
HF loads additionally force ``use_safetensors=True``, ``local_files_only=True`` and ``trust_remote_code=False``.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional

from ..training.checkpoint import CheckpointError

PICKLE_SUFFIXES = (".pt", ".pth", ".bin", ".pkl", ".pickle", ".ckpt", ".joblib", ".npy", ".npz")
_HEX64 = re.compile(r"[0-9a-f]{64}")


class WeightsPolicyError(CheckpointError):
    pass


def _writable(p: Path) -> bool:
    """Any write permission bit set, or writable for this (non-root) process. Mode bits matter even for root."""
    return bool(p.lstat().st_mode & 0o222) or (os.geteuid() != 0 and os.access(p, os.W_OK))


def _env_true(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def check_weights_dir(path, manifest_sha256: Optional[str], fmt: Optional[str] = None) -> Path:
    """Validate a local checkpoint directory against the policy above; returns the resolved path."""
    from ..training.checkpoint import verify
    if not manifest_sha256 or not _HEX64.fullmatch(str(manifest_sha256)):
        raise WeightsPolicyError("local weights must be pinned by manifest_sha256 (64 hex chars)")
    d = Path(path)
    if not d.is_dir():
        raise WeightsPolicyError("weights path is not a directory")
    root = d.resolve()
    roots = [Path(r).resolve() for r in os.environ.get("VINCENT_WEIGHTS_ROOTS", "").split(os.pathsep) if r.strip()]
    if roots and not any(root == r or r in root.parents for r in roots):
        raise WeightsPolicyError("weights path is outside VINCENT_WEIGHTS_ROOTS")
    has_safetensors = False
    readonly = _env_true("VINCENT_WEIGHTS_READONLY")
    for p in d.rglob("*"):
        if p.is_symlink():
            tgt = p.resolve()
            if root not in tgt.parents:
                raise WeightsPolicyError(f"symlink {p.name} leaves the weights directory")
        if p.is_file():
            if p.suffix.lower() in PICKLE_SUFFIXES:
                raise WeightsPolicyError(f"pickle-capable weight file refused: {p.name} (serve safetensors only)")
            has_safetensors |= p.suffix == ".safetensors"
        if readonly and not p.is_symlink() and _writable(p):
            raise WeightsPolicyError(f"{p.name} is writable by the serving process (VINCENT_WEIGHTS_READONLY=1)")
    if readonly and _writable(d):
        raise WeightsPolicyError("weights directory is writable by the serving process (VINCENT_WEIGHTS_READONLY=1)")
    if not has_safetensors:
        raise WeightsPolicyError("no .safetensors weights found")
    try:
        verify(d, manifest_sha256, fmt)
    except CheckpointError as e:
        raise WeightsPolicyError(f"checkpoint integrity check failed: {e}") from None
    return root
