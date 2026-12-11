"""Cryptographically fingerprinted readiness receipts for GPT-OSS training (G11).

The Qwen optimized run failed because readiness measured one configuration and training
used another. A GPT-OSS receipt therefore binds the COMPLETE training configuration:

  model        repo, revision, architecture spec fingerprint
  code         git commit and sha256 of every runtime source file
  deps         python, torch (+ CUDA build), transformers versions
  hardware     card class, capability, memory, driver major, torch build (gpu_readiness.hardware)
  config       the exact training config: precision, placement (experts/attention/embed/head,
               optimizer, activation offload, checkpointing), adapters, train hyper-parameters,
               thresholds, dataset (sha256 of train/validation files)
  inputs       characteristics of both evidence inputs: a synthetic stress batch at the
               training sequence length and real samples drawn from the training dataset

and carries the evidence (per-tensor sums, so the verifier recomputes the aggregate). The
receipt digest is sha256 over the canonical JSON; with a host key it is also HMAC-SHA256
signed. ``verify`` rejects receipts that are incompatible (any bound field differs, with the
exact differing paths), incomplete, expired, from the future, simulated, unsigned when a
signature is required, or internally inconsistent (fabricated numbers). Thresholds are
compared to the canonical values; any change is rejected, never accepted as "stricter".
"""
from __future__ import annotations

import hashlib
import hmac
import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from vincent.gptoss.equivalence import recompute
from vincent.gptoss.profiles import CANONICAL_THRESHOLDS
from vincent.gptoss.spec import pinned_spec

SCHEMA = "vincent.gptoss.receipt/v1"
ROOT = Path(__file__).resolve().parents[2]
RUNTIME_FILES = tuple(f"vincent/gptoss/{n}.py" for n in (
    "spec", "mxfp4", "adapters", "routing", "harmony", "packing", "trainer", "memory", "profiles",
    "equivalence", "receipts", "checkpoint", "pipeline", "memsave"))
KINDS = ("equivalence", "stress")
MAX_AGE_DAYS = 14.0
REQUIRED_EVIDENCE = ("synthetic_stress", "real_samples")


def canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()


def source_digests(files: Iterable[str] = RUNTIME_FILES, root: Path = ROOT) -> Dict[str, str]:
    out = {}
    for rel in sorted(files):
        p = root / rel
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "<missing>"
    return out


def git_commit(root: Path = ROOT) -> Optional[str]:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                              timeout=10, check=True).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def dependency_versions() -> Dict[str, Optional[str]]:
    import torch
    import transformers
    return {"python": platform.python_version(), "torch": torch.__version__,
            "torch_cuda": getattr(torch.version, "cuda", None), "transformers": transformers.__version__}


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def binding(training_config: Dict[str, Any], hardware: Dict[str, Any], inputs: Dict[str, Any], *,
            commit: Optional[str] = None, sources: Optional[Dict[str, str]] = None,
            deps: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    spec = pinned_spec()
    return {"model": {"repo": training_config["model"]["repo"], "revision": training_config["model"]["revision"],
                      "spec_fingerprint": spec.fingerprint()},
            "code": {"commit": commit if commit is not None else git_commit(),
                     "sources": sources if sources is not None else source_digests()},
            "deps": deps if deps is not None else dependency_versions(),
            "hardware": hardware, "config": training_config, "inputs": inputs}


def _sign(body: Dict[str, Any], key: Optional[bytes]) -> Optional[str]:
    return hmac.new(key, canonical(body), hashlib.sha256).hexdigest() if key else None


def make(kind: str, bind: Dict[str, Any], evidence: Dict[str, Dict[str, Any]], *, now: Optional[float] = None,
         key: Optional[bytes] = None, simulation: bool = False) -> Dict[str, Any]:
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    passed = all(e.get("passed") for e in evidence.values()) and all(k in evidence for k in REQUIRED_EVIDENCE)
    body = {"schema": SCHEMA, "kind": kind, "binding": bind, "binding_digest": hashlib.sha256(canonical(bind)).hexdigest(),
            "evidence": evidence, "passed": passed, "simulation": bool(simulation),
            "created_unix": float(now if now is not None else time.time())}
    body["digest"] = hashlib.sha256(canonical(body)).hexdigest()
    sig = _sign(body, key)
    if sig:
        body["signature"] = sig
    return body


def _diff(a: Any, b: Any, path: str = "") -> List[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}.{k}" if path else k)
            else:
                out += _diff(a[k], b[k], f"{path}.{k}" if path else k)
        return out
    return [] if a == b else [path or "<root>"]


def verify(r: Dict[str, Any], expected: Dict[str, Any], *, kind: str = "equivalence", now: Optional[float] = None,
           key: Optional[bytes] = None, require_signature: bool = False, max_age_days: float = MAX_AGE_DAYS,
           accept_simulated: bool = False) -> List[str]:
    """Problems with using ``r`` as readiness evidence for the ``expected`` binding; [] = valid."""
    p: List[str] = []
    if r.get("schema") != SCHEMA:
        return [f"schema {r.get('schema')!r} != {SCHEMA}"]
    sig = r.get("signature")
    body = {k: v for k, v in r.items() if k not in ("digest", "signature")}
    if hashlib.sha256(canonical(body)).hexdigest() != r.get("digest"):
        p.append("digest mismatch (edited, truncated or fabricated receipt)")
    signed_body = {k: v for k, v in r.items() if k != "signature"}
    if key is not None and sig is not None and not hmac.compare_digest(sig, _sign(signed_body, key)):
        p.append("signature invalid for this host key")
    if require_signature and (key is None or sig is None):
        p.append("signature required but missing")
    if r.get("simulation") and not accept_simulated:
        p.append("simulation receipt (CPU stand-in, not a GPU measurement)")
    if r.get("kind") != kind:
        p.append(f"kind {r.get('kind')!r} != {kind!r}")
    bind = r.get("binding") or {}
    if hashlib.sha256(canonical(bind)).hexdigest() != r.get("binding_digest"):
        p.append("binding digest mismatch")
    d = _diff(bind, expected)
    if d:
        p.append("incompatible: binding differs at " + ", ".join(d[:12]) + (" ..." if len(d) > 12 else ""))
    # completeness
    for path in (("code", "commit"), ("model", "revision"), ("hardware", "class"), ("deps", "torch"),
                 ("config", "dataset", "train_sha256"), ("inputs", "real_samples"), ("inputs", "synthetic_stress")):
        cur: Any = bind
        for k in path:
            cur = cur.get(k) if isinstance(cur, dict) else None
        if cur in (None, "", {}, []):
            p.append(f"incomplete: binding.{'.'.join(path)} missing")
    if any(v == "<missing>" for v in (bind.get("code", {}).get("sources") or {}).values()):
        p.append("incomplete: a runtime source file was missing when the receipt was made")
    th = (bind.get("config") or {}).get("thresholds")
    if th != CANONICAL_THRESHOLDS:
        p.append(f"thresholds {th} are not the canonical {CANONICAL_THRESHOLDS}")
    ev = r.get("evidence") or {}
    for k in REQUIRED_EVIDENCE:
        if k not in ev:
            p.append(f"incomplete: evidence.{k} missing")
    for k, e in ev.items():
        if r.get("kind") == "stress":
            p += [f"evidence.{k}: {x}" for x in stress_problems(e, (bind.get("config") or {}).get("limits"))]
            inp = (bind.get("inputs") or {}).get(k) or {}
            if inp.get("batch_sha256") and e.get("batch", {}).get("sha256") != inp.get("batch_sha256"):
                p.append(f"evidence.{k}: measured batch is not the bound input")
            continue
        try:
            rc = recompute(e)
        except (KeyError, TypeError, ZeroDivisionError) as exc:
            p.append(f"evidence.{k} malformed: {exc!r}")
            continue
        if abs(rc["rel_l2"] - e.get("rel_l2", -1)) > 1e-12 * max(1.0, rc["rel_l2"]):
            p.append(f"evidence.{k}: reported rel_l2 {e.get('rel_l2')} != recomputed {rc['rel_l2']}")
        if rc["bound"] != e.get("bound") or rc["bound_source"] != e.get("bound_source"):
            p.append(f"evidence.{k}: bound {e.get('bound')} ({e.get('bound_source')}) != rule {rc['bound']} ({rc['bound_source']})")
        if rc["bound_source"] == "control_multiplier" and not (e.get("noise_floor") is not None and e["noise_floor"] >= e["control_rel_l2"]):
            p.append(f"evidence.{k}: widened bound without a noise floor covering the control")
        if e.get("thresholds") != CANONICAL_THRESHOLDS:
            p.append(f"evidence.{k}: thresholds differ from canonical")
        if bool(e.get("passed")) != rc["passes"]:
            p.append(f"evidence.{k}: 'passed' flag inconsistent with its own numbers")
        if not rc["passes"]:
            p.append(f"evidence.{k}: did not pass (rel_l2 {rc['rel_l2']:.3e} vs bound {rc['bound']:.3e})")
        inp = (bind.get("inputs") or {}).get(k) or {}
        if inp.get("batch_sha256") and e.get("batch", {}).get("sha256") != inp.get("batch_sha256"):
            p.append(f"evidence.{k}: measured batch is not the bound input")
    cfg = bind.get("config") or {}
    seq = (cfg.get("train") or {}).get("seq_len")
    ss = (bind.get("inputs") or {}).get("synthetic_stress") or {}
    rs = (bind.get("inputs") or {}).get("real_samples") or {}
    if seq and ss.get("seq_len") != seq:
        p.append(f"synthetic stress seq_len {ss.get('seq_len')} != training seq_len {seq}")
    if rs and rs.get("dataset_sha256") != (cfg.get("dataset") or {}).get("train_sha256"):
        p.append("real samples were not drawn from the bound training dataset")
    if not r.get("passed"):
        p.append("receipt records a failed gate")
    t = now if now is not None else time.time()
    age = (t - float(r.get("created_unix", 0))) / 86400.0
    if age > max_age_days:
        p.append(f"expired: {age:.1f} days > {max_age_days}")
    if age < -1 / 24:
        p.append("created in the future")
    return p


MIN_STRESS_STEPS = 3


def stress_problems(e: Dict[str, Any], limits: Optional[Dict[str, Any]]) -> List[str]:
    """Recompute a stress measurement's verdict from its own numbers."""
    out = []
    try:
        steps, nonfinite = int(e["steps"]), int(e["nonfinite_steps"])
        peak, card = float(e["peak_reserved_gib"]), float(e["card_gib"])
        frac, stop = float(e["peak_reserved_fraction"]), float(e["stop_fraction"])
    except (KeyError, TypeError, ValueError) as exc:
        return [f"malformed stress evidence: {exc!r}"]
    if limits and stop != float(limits.get("vram_stop_fraction", -1)):
        out.append(f"stop fraction {stop} != profile limit {limits.get('vram_stop_fraction')}")
    if card <= 0 or abs(frac - peak / card) > 1e-9:
        out.append("peak_reserved_fraction inconsistent with peak/card")
    ok = steps >= MIN_STRESS_STEPS and nonfinite == 0 and frac <= stop
    if bool(e.get("passed")) != ok:
        out.append("'passed' flag inconsistent with its own numbers")
    if not ok:
        out.append(f"did not pass (steps {steps}, non-finite {nonfinite}, peak fraction {frac:.3f} vs stop {stop})")
    return out


def input_characteristics(batch: Dict[str, Any], *, source: str, dataset_sha256: Optional[str] = None,
                          sliding_window: int = 128) -> Dict[str, Any]:
    import torch
    ids = batch["input_ids"]
    lens = (batch["doc_lengths"] if "doc_lengths" in batch else [ids.shape[1]] * ids.shape[0])
    return {"source": source, "seq_len": int(ids.shape[1]), "rows": int(ids.shape[0]),
            "max_doc_len": int(max(lens)), "min_doc_len": int(min(lens)),
            "crosses_sliding_window": bool(max(lens) > sliding_window),
            "supervised_tokens": int((batch["labels"] != -100).sum()) if "labels" in batch else None,
            "batch_sha256": hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),
            **({"dataset_sha256": dataset_sha256} if dataset_sha256 else {})}


class ReceiptStore:
    def __init__(self, root):
        self.root = Path(root)

    def add(self, r: Dict[str, Any]) -> Path:
        import os
        self.root.mkdir(parents=True, exist_ok=True)
        p = self.root / f"{r['kind']}_{r['binding_digest'][:12]}_{r['digest'][:12]}.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(r, indent=1, sort_keys=True))
        os.replace(tmp, p)
        return p

    def find(self, expected: Dict[str, Any], **kw) -> Dict[str, Any]:
        """Newest valid receipt, or the problems of every candidate."""
        best, why = None, {}
        for f in sorted(self.root.glob("*.json")) if self.root.is_dir() else []:
            try:
                r = json.loads(f.read_text())
            except (OSError, json.JSONDecodeError) as e:
                why[f.name] = [f"unreadable: {e}"]
                continue
            probs = verify(r, expected, **kw)
            if probs:
                why[f.name] = probs
            elif best is None or r["created_unix"] > best["created_unix"]:
                best = r
        return {"receipt": best, "rejected": why}
