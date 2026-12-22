"""Resumable training state: trainable tensors, AdamW moments, every random generator the trainer consumes, and campaign progress.

A state directory is valid only when its manifest (written last) matches both data files, so an interrupted write is ignored rather than loaded.
States live under <root>/resume/seq_NNNNNN. They are never candidates: they are excluded from the trained inventory. Nothing outside <root> is touched,
and only the three files this module writes are ever removed, from states older than the newest `keep` valid ones."""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

KIND = "resume_state"
FILES = ("state.safetensors", "progress.json")
MANIFEST = "manifest.json"


def file_sha256(path: Path) -> str:
    with Path(path).open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


@torch.no_grad()
def params_sha256(model) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        t = p.detach().cpu().contiguous()
        h.update(f"{name}|{tuple(t.shape)}|{t.dtype}|".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def outside(path: Path, protected: Optional[Path]) -> None:
    """Refuse any write target inside the protected (parent) location, whatever the permissions say."""
    if protected is not None and Path(path).resolve().is_relative_to(Path(protected).resolve()):
        raise PermissionError("write target is inside the protected parent location")


def _durable(path: Path, writer) -> None:
    tmp = path.with_name(path.name + ".tmp")
    writer(tmp)
    with tmp.open("rb") as fh:
        os.fsync(fh.fileno())
    tmp.replace(path)


def _rng_out(rng: random.Random) -> List[Any]:
    version, internal, gauss = rng.getstate()
    return [version, list(internal), gauss]


def _rng_in(rng: random.Random, state: List[Any]) -> None:
    rng.setstate((state[0], tuple(state[1]), state[2]))


def _generators(tr) -> Dict[str, random.Random]:
    out = {"batch": tr.rng, "pcgrad": tr.pc_rng}
    if getattr(tr, "aux_rng", None) is not None:
        out["rehearsal"] = tr.aux_rng
    enc_rng = getattr(tr.enc, "rng", None)          # the null arm's weight shuffle lives in the encoder
    if enc_rng is not None:
        out["encoder"] = enc_rng
    return out


@torch.no_grad()
def capture(model, tr) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    tensors: Dict[str, torch.Tensor] = {}
    names = {id(p): n for n, p in model.named_parameters()}
    for n, p in model.named_parameters():
        tensors["model." + n] = p.detach().cpu().contiguous().clone()
    opt_steps: Dict[str, float] = {}
    for p in tr.params:
        st = tr.opt.state.get(p)
        if st:
            n = names[id(p)]
            tensors["avg." + n] = st["exp_avg"].detach().cpu().contiguous().clone()
            tensors["sq." + n] = st["exp_avg_sq"].detach().cpu().contiguous().clone()
            opt_steps[n] = float(st["step"])
    tensors["rng.torch"] = torch.get_rng_state().clone()
    device = next(model.parameters()).device
    if device.type == "cuda":
        tensors["rng.cuda"] = torch.cuda.get_rng_state(device).clone()
    trainer = {"step_count": tr.step_count, "extra_examples": getattr(tr, "extra_examples", 0), "opt_steps": opt_steps,
               "rng": {k: _rng_out(v) for k, v in _generators(tr).items()}}
    return tensors, trainer


@torch.no_grad()
def apply(model, tr, tensors: Dict[str, torch.Tensor], trainer: Dict[str, Any]) -> None:
    params = dict(model.named_parameters())
    saved = {k[len("model."):] for k in tensors if k.startswith("model.")}
    if saved != set(params) or any(tensors["model." + n].shape != p.shape or tensors["model." + n].dtype != p.dtype for n, p in params.items()):
        raise ValueError("resume tensor inventory")
    generators = _generators(tr)
    if set(generators) != set(trainer["rng"]):
        raise ValueError("resume generator set")
    for n, p in params.items():
        p.copy_(tensors["model." + n])
    names = {id(p): n for n, p in model.named_parameters()}
    state = {}
    for i, p in enumerate(tr.params):
        n = names[id(p)]
        if n in trainer["opt_steps"]:
            state[i] = {"step": torch.tensor(trainer["opt_steps"][n], dtype=torch.float32), "exp_avg": tensors["avg." + n].clone(),
                        "exp_avg_sq": tensors["sq." + n].clone()}
    if len(state) != len(trainer["opt_steps"]):
        raise ValueError("resume optimizer inventory")
    doc = tr.opt.state_dict()
    doc["state"] = state
    tr.opt.load_state_dict(doc)
    tr.step_count = int(trainer["step_count"])
    if hasattr(tr, "extra_examples"):
        tr.extra_examples = int(trainer["extra_examples"])
    for k, g in generators.items():
        _rng_in(g, trainer["rng"][k])
    torch.set_rng_state(tensors["rng.torch"])
    device = next(model.parameters()).device
    if device.type == "cuda" and "rng.cuda" in tensors:
        torch.cuda.set_rng_state(tensors["rng.cuda"], device)


def _sequences(root: Path) -> List[Tuple[int, Path]]:
    base = Path(root) / "resume"
    if not base.is_dir() or base.is_symlink():
        return []
    out = []
    for d in base.iterdir():
        if d.name.startswith("seq_") and d.name[4:].isdigit() and d.is_dir() and not d.is_symlink():
            out.append((int(d.name[4:]), d))
    return sorted(out)


def manifest_of(d: Path) -> Optional[Dict[str, Any]]:
    """The manifest if the state is complete and intact, else None."""
    m = d / MANIFEST
    try:
        if m.is_symlink() or not m.is_file() or m.stat().st_size > 65536:
            return None
        man = json.loads(m.read_text())
        if man.get("kind") != KIND:
            return None
        for name in FILES:
            f, want = d / name, man["files"][name]
            if f.is_symlink() or f.stat().st_size != want["bytes"] or file_sha256(f) != want["sha256"]:
                return None
        return man
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save_state(root: Path, model, tr, progress: Dict[str, Any], identity: Dict[str, str], *, protected: Optional[Path] = None,
               keep: int = 2) -> Dict[str, Any]:
    """identity: campaign_id, config_sha256, parent_params_sha256. Returns the manifest plus the sequence number."""
    from safetensors.torch import save_file
    root = Path(root)
    outside(root, protected)
    if not root.is_dir() or root.is_symlink():
        raise PermissionError("state root does not exist")
    seqs = _sequences(root)
    seq = (seqs[-1][0] + 1) if seqs else 1
    d = root / "resume" / f"seq_{seq:06d}"
    d.mkdir(parents=True, exist_ok=False)
    tensors, trainer = capture(model, tr)
    _durable(d / FILES[0], lambda t: save_file(tensors, str(t)))
    doc = {"progress": progress, "trainer": trainer}
    _durable(d / FILES[1], lambda t: t.write_text(json.dumps(doc, sort_keys=True, allow_nan=False)))
    man = {"kind": KIND, "sequence": seq, **identity, "arm": progress.get("arm"), "step": progress.get("step"),
           "files": {n: {"sha256": file_sha256(d / n), "bytes": (d / n).stat().st_size} for n in FILES}}
    _durable(d / MANIFEST, lambda t: t.write_text(json.dumps(man, sort_keys=True)))
    if manifest_of(d) != man:
        raise OSError("resume state readback mismatch")
    prune(root, identity["campaign_id"], keep=keep)
    return man


def prune(root: Path, campaign_id: str, *, keep: int = 2) -> int:
    """Remove this campaign's states older than the newest `keep` valid ones. Never touches anything outside resume/seq_* or unknown files."""
    seqs = _sequences(root)
    valid = [(s, d) for s, d in seqs if (manifest_of(d) or {}).get("campaign_id") == campaign_id]
    if len(valid) <= keep:
        return 0
    removed = 0
    for _, d in valid[:-max(keep, 1)]:
        for name in (MANIFEST,) + FILES:                 # manifest first: a partially removed state can never load
            (d / name).unlink(missing_ok=True)
        if not any(d.iterdir()):
            d.rmdir()
        removed += 1
    return removed


def latest_state(root: Path, identity: Dict[str, str]) -> Optional[Tuple[Dict[str, Any], Path]]:
    """Newest intact state of this campaign. A state of the same campaign with another configuration or parent is an error, never a silent restart."""
    for _, d in reversed(_sequences(root)):
        man = manifest_of(d)
        if man is None or man.get("campaign_id") != identity["campaign_id"]:
            continue
        if any(man.get(k) != identity[k] for k in ("config_sha256", "parent_params_sha256")):
            raise ValueError("resume state belongs to another configuration or parent")
        return man, d
    return None


def load_state(d: Path) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    from safetensors.torch import load_file
    if manifest_of(d) is None:
        raise ValueError("resume state is not intact")
    return load_file(str(Path(d) / FILES[0])), json.loads((Path(d) / FILES[1]).read_text())
