# Vendored actual implementation. Source: vincent/unified/promotion.py @ research/vincent-unified-intelligence-20261219 (a9b35c24dec679c173beb16079258aed43ee855c).
# Original SHA-256: 21b5181dfdc51557ca05922fab512b608c3dd6737fc0d649cd8e889a98de5f0e. Import rewrites: ['from vincent.learning_core.cycle import -> from vincent.cross_system.vendor.learning_core.cycle import'].
"""Checkpoint lineage and the promotion gate. Research candidates are separate from production.

* Originals are registered by sha256 and are write-protected (reuses learning_core.cycle.CheckpointGuard).
* A candidate records its parent (lineage), config hash and evaluation receipts.
* `PromotionGate.decide` accepts a candidate only if, on independent hidden evaluation, it beats BOTH the
  incumbent and a compute-matched control on every paired seed, retention does not regress, correction
  reliability does not regress, and the evaluation set is disjoint from every training source.
* Promotion here means promotion to the *research* incumbent. The production pointer is never writable from
  this module; moving it needs an owner-gated release, outside autonomous operation.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import statistics

from vincent.cross_system.vendor.learning_core.cycle import CheckpointGuard, sha256_file


@dataclass
class EvalReceipt:
    """One evaluation of one model on one independent suite. `train_sids` lets the gate prove disjointness."""
    suite: str
    seeds: Sequence[int]
    primary: Dict[int, float]                 # seed -> metric (higher is better)
    retention: Dict[int, float] = field(default_factory=dict)       # seed -> retained-skill metric
    correction: Dict[int, float] = field(default_factory=dict)      # seed -> verifier-assisted accuracy
    eval_sids: Sequence[str] = ()
    train_sids: Sequence[str] = ()
    independent: bool = True                  # evaluator is not the proposer / trainer
    run_id: Optional[str] = None              # GitHub or Databricks run id when one exists, never invented


class CheckpointRegistry:
    def __init__(self, root: str | Path, guard: CheckpointGuard):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.guard = guard
        self.path = self.root / "lineage.jsonl"

    def _rows(self) -> List[dict]:
        return [json.loads(l) for l in self.path.read_text().splitlines()] if self.path.exists() else []

    def _append(self, row: dict) -> None:
        with open(self.path, "a") as f:
            f.write(json.dumps(dict(row, ts=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), sort_keys=True) + "\n")

    def register_original(self, ckpt: str | Path) -> str:
        digest = self.guard.register_original(ckpt)
        if not any(r["sha"] == digest for r in self._rows()):
            self._append({"event": "original", "sha": digest, "parent": None, "status": "original"})
        return digest

    def register_candidate(self, ckpt: str | Path, parent_sha: str, config_hash: str) -> str:
        target = self.guard.safe_write_path(ckpt)
        digest = sha256_file(target)
        known = {r["sha"] for r in self._rows()}
        if parent_sha not in known:
            raise ValueError("unknown parent checkpoint: lineage must be unbroken")
        if digest == parent_sha:
            raise ValueError("candidate is byte-identical to its parent")
        self._append({"event": "candidate", "sha": digest, "parent": parent_sha, "config": config_hash, "status": "candidate"})
        return digest

    def mark(self, sha: str, status: str, reasons: Sequence[str] = ()) -> None:
        if status not in ("promoted_research", "rejected"):
            raise ValueError("status must be promoted_research or rejected")
        if not any(r["sha"] == sha and r["event"] == "candidate" for r in self._rows()):
            raise ValueError("only registered candidates can be marked")
        self._append({"event": status, "sha": sha, "reasons": list(reasons)})

    def lineage(self, sha: str) -> List[str]:
        parents = {r["sha"]: r.get("parent") for r in self._rows() if r["event"] in ("original", "candidate")}
        chain, cur = [], sha
        while cur is not None:
            if cur not in parents:
                raise ValueError("broken lineage")
            chain.append(cur)
            cur = parents[cur]
        return chain

    def research_incumbent(self, original_sha: str) -> str:
        promoted = [r["sha"] for r in self._rows() if r["event"] == "promoted_research"]
        return promoted[-1] if promoted else original_sha


class PromotionGate:
    MIN_GAIN = 0.02
    RETENTION_TOL = 0.02
    CORRECTION_TOL = 0.02

    def _paired(self, base: Sequence[float], cand: Sequence[float]) -> dict:
        deltas = [c - b for b, c in zip(base, cand)]
        mean = statistics.fmean(deltas)
        reasons = []
        if not all(d > 0 for d in deltas):
            reasons.append("not every paired seed improved")
        if mean < self.MIN_GAIN:
            reasons.append(f"mean gain {mean:.4f} below minimum {self.MIN_GAIN}")
        return {"paired_deltas": deltas, "mean_delta": mean, "reasons": reasons,
                "decision": "accepted" if not reasons else "rejected"}

    def decide(self, candidate: EvalReceipt, incumbent: EvalReceipt, control: Optional[EvalReceipt]) -> dict:
        reasons: List[str] = []
        if not candidate.independent:
            reasons.append("evaluation was not independent of the proposer/trainer")
        if len(candidate.seeds) < 2:
            reasons.append("fewer than two seeds")
        if set(candidate.seeds) != set(incumbent.seeds) or (control and set(control.seeds) != set(candidate.seeds)):
            reasons.append("seeds are not paired across candidate, incumbent and control")
        overlap = set(candidate.eval_sids) & set(candidate.train_sids)
        if overlap:
            reasons.append(f"{len(overlap)} evaluation items also appear in training data")
        if not candidate.eval_sids:
            reasons.append("no evaluation item identities recorded, disjointness unprovable")
        if control is None:
            reasons.append("no compute-matched control")
        if reasons:
            return {"decision": "rejected", "reasons": reasons}
        seeds = list(candidate.seeds)
        base = self._paired([incumbent.primary[x] for x in seeds], [candidate.primary[x] for x in seeds])
        reasons += base["reasons"]
        if candidate.retention and incumbent.retention:
            rdrop = statistics.fmean(incumbent.retention[x] - candidate.retention[x] for x in seeds)
            base["retention_drop"] = rdrop
            if rdrop > self.RETENTION_TOL:
                reasons.append(f"retention dropped {rdrop:.4f} beyond tolerance {self.RETENTION_TOL}")
        else:
            reasons.append("retention not measured")
        ctl = self._paired([control.primary[x] for x in seeds], [candidate.primary[x] for x in seeds])
        if ctl["decision"] != "accepted":
            reasons.append("does not beat the compute-matched control: " + "; ".join(ctl["reasons"]))
        if candidate.correction and incumbent.correction:
            drop = sum(incumbent.correction[s] - candidate.correction[s] for s in seeds) / len(seeds)
            if drop > self.CORRECTION_TOL:
                reasons.append(f"correction reliability dropped by {drop:.4f}")
        return {"decision": "accepted" if not reasons else "rejected", "reasons": reasons,
                "evidence": {"vs_incumbent": base, "vs_control": ctl}}


class ProductionPointer:
    """Read-only view of the production pointer. There is deliberately no setter."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def read(self) -> Optional[str]:
        return self.path.read_text().strip() if self.path.exists() else None

    def set(self, *_a, **_k):
        raise PermissionError("production promotion requires an owner-gated release; not available to autonomous operation")
