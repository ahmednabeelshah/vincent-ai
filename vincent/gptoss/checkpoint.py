"""Deterministic checkpoint/recovery for GPT-OSS adapter training (G12).

A checkpoint directory ``step_{N:07d}/`` holds:
  adapters.pt      trainable tensors + expert slot maps (adapters.adapter_state_dict)
  optimizer.pt     AdamW state (moments, step counts) + param-group hyper-parameters
  trainer.pt       early-stopping state (best val/step/state, bad evaluations)
  rng.pt           torch CPU (+ CUDA when present), python and numpy RNG states
  manifest.json    step, next_step, sha256 of every file, config digest, schema

Writes go to a temporary directory and are renamed into place, so a crash leaves either
the previous checkpoint or a complete new one. ``latest`` picks the newest directory
whose manifest verifies; corrupted or partial checkpoints are skipped, and a checkpoint
whose config digest differs from the run's is refused (resuming a different run).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from vincent.gptoss.adapters import adapter_state_dict, load_adapter_state_dict

SCHEMA = "vincent.gptoss.checkpoint/v1"
FILES = ("adapters.pt", "optimizer.pt", "trainer.pt", "rng.pt")


class CheckpointError(RuntimeError):
    pass


def config_digest(cfg: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _rng_state() -> Dict[str, Any]:
    st = {"torch": torch.get_rng_state(), "python": random.getstate()}
    try:
        import numpy as np
        st["numpy"] = np.random.get_state()
    except ImportError:  # pragma: no cover
        pass
    if torch.cuda.is_available():  # pragma: no cover - GPU host only
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _set_rng(st: Dict[str, Any]) -> None:
    torch.set_rng_state(st["torch"])
    random.setstate(st["python"])
    if "numpy" in st:
        import numpy as np
        np.random.set_state(st["numpy"])
    if "cuda" in st and torch.cuda.is_available():  # pragma: no cover
        torch.cuda.set_rng_state_all(st["cuda"])


class CheckpointStore:
    def __init__(self, root, run_config: Dict[str, Any], keep: int = 3):
        self.root = Path(root)
        self.cfg_digest = config_digest(run_config)
        self.keep = keep

    def save(self, step: int, model, optimizer, trainer_state: Dict[str, Any]) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        final = self.root / f"step_{step:07d}"
        tmp = self.root / f".tmp_step_{step:07d}"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir()
        torch.save(adapter_state_dict(model), tmp / "adapters.pt")
        torch.save(optimizer.state_dict(), tmp / "optimizer.pt")
        torch.save(trainer_state, tmp / "trainer.pt")
        torch.save(_rng_state(), tmp / "rng.pt")
        man = {"schema": SCHEMA, "step": step, "next_step": step + 1, "config_digest": self.cfg_digest,
               "files": {f: _sha(tmp / f) for f in FILES}}
        (tmp / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True))
        for f in tmp.iterdir():
            with open(f, "rb") as fh:
                os.fsync(fh.fileno())
        if final.exists():
            shutil.rmtree(final)
        os.replace(tmp, final)
        self._prune()
        return final

    def _prune(self):
        cks = sorted(p for p in self.root.glob("step_*") if p.is_dir())
        for p in cks[:-self.keep]:
            shutil.rmtree(p, ignore_errors=True)

    def verify(self, d: Path) -> Dict[str, Any]:
        mp = d / "manifest.json"
        if not mp.exists():
            raise CheckpointError(f"{d.name}: no manifest (partial write)")
        man = json.loads(mp.read_text())
        if man.get("schema") != SCHEMA:
            raise CheckpointError(f"{d.name}: schema {man.get('schema')!r}")
        for f, want in man["files"].items():
            if not (d / f).exists() or _sha(d / f) != want:
                raise CheckpointError(f"{d.name}: {f} missing or corrupted")
        if man["config_digest"] != self.cfg_digest:
            raise CheckpointError(f"{d.name}: checkpoint belongs to a different run configuration")
        return man

    def latest(self) -> Optional[Dict[str, Any]]:
        skipped = []
        for d in sorted((p for p in self.root.glob("step_*") if p.is_dir()), reverse=True):
            try:
                man = self.verify(d)
                return {"dir": d, "manifest": man, "skipped": skipped}
            except CheckpointError as e:
                if "different run configuration" in str(e):
                    raise
                skipped.append(str(e))
        return None

    def restore(self, model, optimizer, ck: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        ck = ck or self.latest()
        if ck is None:
            raise CheckpointError("no valid checkpoint")
        d = ck["dir"]
        load_adapter_state_dict(model, torch.load(d / "adapters.pt", weights_only=True))
        optimizer.load_state_dict(torch.load(d / "optimizer.pt", weights_only=True))
        trainer_state = torch.load(d / "trainer.pt", weights_only=False)
        _set_rng(torch.load(d / "rng.pt", weights_only=False))
        return {"next_step": ck["manifest"]["next_step"], "trainer_state": trainer_state, "dir": str(d),
                "skipped": ck.get("skipped", [])}
