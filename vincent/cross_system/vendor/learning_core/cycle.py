# Vendored actual implementation. Source: vincent/learning_core/cycle.py @ research/vincent-unified-intelligence-20261219 (a9b35c24dec679c173beb16079258aed43ee855c).
# Original SHA-256: 91fdd3cc021c6fe09aba500da868f15b16428deb30461d683a8bb5cf10a5dac5. Import rewrites: none.
"""Autonomous research and training cycle: diagnose, propose, train matched arms, decide, record.

Design rules (enforced in code, covered by tests):
  * Original checkpoints are registered with a sha256 manifest and can never be a write target.
  * Candidates are written to a separate directory and promoted only through `decide`.
  * A candidate is accepted only when every paired seed improves the primary metric, the mean gain
    clears a minimum, and retention does not regress beyond a tolerance. Anything else is rejected and
    its config hash enters negative memory, so the cycle never repeats a rejected experiment.
  * All verification is programmatic (tasks.verify re-solves from operands). No external model is used.
"""
from __future__ import annotations

import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence


# ---------------------------------------------------------------- checkpoint safety
def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class CheckpointGuard:
    """Registers original checkpoints (sha256) and refuses any write that would touch them."""

    def __init__(self, manifest_path: str | Path):
        self.manifest_path = Path(manifest_path)
        self.manifest: Dict[str, str] = json.loads(self.manifest_path.read_text()) if self.manifest_path.exists() else {}

    def register_original(self, path: str | Path) -> str:
        p = str(Path(path).resolve())
        digest = sha256_file(p)
        if p in self.manifest and self.manifest[p] != digest:
            raise RuntimeError(f"Original checkpoint changed since registration: {p}")
        self.manifest[p] = digest
        self.manifest_path.write_text(json.dumps(self.manifest, indent=2, sort_keys=True) + "\n")
        return digest

    def verify_originals(self) -> None:
        for p, digest in self.manifest.items():
            if sha256_file(p) != digest:
                raise RuntimeError(f"Original checkpoint modified: {p}")

    def safe_write_path(self, target: str | Path) -> Path:
        t = Path(target).resolve()
        if str(t) in self.manifest:
            raise RuntimeError(f"Refusing to overwrite an original checkpoint: {t}")
        for orig in self.manifest:
            if Path(orig).parent == t.parent and Path(orig).name == t.name:
                raise RuntimeError(f"Refusing to overwrite an original checkpoint: {t}")
        return t


# ---------------------------------------------------------------- ledger and negative memory
def config_hash(cfg: dict, ignore: Sequence[str] = ("name", "seed")) -> str:
    core = {k: v for k, v in cfg.items() if k not in ignore}
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()[:16]


class Ledger:
    """Append-only JSONL record of every hypothesis, its evidence and the decision. Rejections are kept."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, entry: dict) -> None:
        entry = dict(entry, ts=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        with open(self.path, "a") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")

    def entries(self) -> List[dict]:
        if not self.path.exists():
            return []
        return [json.loads(l) for l in self.path.read_text().splitlines() if l.strip()]

    def rejected_hashes(self) -> set:
        return {e["config_hash"] for e in self.entries() if e.get("decision") == "rejected"}

    def accepted(self) -> List[dict]:
        return [e for e in self.entries() if e.get("decision") == "accepted"]


# ---------------------------------------------------------------- diagnosis
def diagnose_result(res: dict, weak_em: float = 0.3) -> dict:
    """Turn one run result into a weakness report: where exactness fails and how far CE misleads."""
    test = res["test"]
    fam = test.get("by_family", {})
    lvl = test.get("by_level", {})
    weak = sorted((f for f, v in fam.items() if v < weak_em), key=lambda f: fam[f])
    tf = res.get("dev_tf", {})
    gap = tf.get("response_token_acc", 0.0) - test["em"]
    ood = res.get("ood_len5", {}).get("em")
    return {
        "test_em": test["em"],
        "weak_families": weak,
        "family_em": fam,
        "level_em": lvl,
        "token_acc": tf.get("response_token_acc"),
        "exactness_gap": gap,  # high token accuracy but low exact match means local errors dominate
        "length_generalization": None if ood is None else ood / max(1e-9, test["em"]),
        "notes": [
            "token accuracy far above exact match: errors are sparse and per-digit, favour step verification"
            if gap > 0.4 else "token accuracy close to exact match",
            "length generalization collapses" if ood is not None and ood < 0.3 * test["em"] else "length generalization partially holds",
        ],
    }


# ---------------------------------------------------------------- decision rule
def decide(baseline: Sequence[dict], candidate: Sequence[dict], *, metric: str = "test", min_gain: float = 0.02,
           retention_key: Optional[str] = None, retention_tol: float = 0.02) -> dict:
    """Paired-by-seed acceptance. `baseline` and `candidate` are lists of run results with the same seeds, in order.

    Accept only if: all paired seed deltas > 0, mean delta >= min_gain, and (when given) retention does not
    drop by more than retention_tol on average. Returns the evidence either way.
    """
    if len(baseline) != len(candidate) or not baseline:
        raise ValueError("baseline and candidate must be non-empty and paired by seed")
    deltas = [c[metric]["em"] - b[metric]["em"] for b, c in zip(baseline, candidate)]
    mean_delta = statistics.fmean(deltas)
    out = {"metric": metric, "paired_deltas": deltas, "mean_delta": mean_delta,
           "baseline_mean": statistics.fmean(b[metric]["em"] for b in baseline),
           "candidate_mean": statistics.fmean(c[metric]["em"] for c in candidate)}
    reasons = []
    if not all(d > 0 for d in deltas):
        reasons.append("not every paired seed improved")
    if mean_delta < min_gain:
        reasons.append(f"mean gain {mean_delta:.4f} below minimum {min_gain}")
    if retention_key:
        rb = [b[retention_key] for b in baseline]
        rc = [c[retention_key] for c in candidate]
        drop = statistics.fmean(rb) - statistics.fmean(rc)
        out["retention_drop"] = drop
        if drop > retention_tol:
            reasons.append(f"retention dropped {drop:.4f} beyond tolerance {retention_tol}")
    out["decision"] = "accepted" if not reasons else "rejected"
    out["reasons"] = reasons
    return out


# ---------------------------------------------------------------- the cycle
class Cycle:
    """One research cycle. `runner(cfgs) -> list of result dicts` is injected so tests need no training."""

    def __init__(self, workdir: str | Path, guard: CheckpointGuard, ledger: Ledger, runner, base_cfg: dict, seeds=(0, 1)):
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.guard, self.ledger, self.runner, self.base_cfg, self.seeds = guard, ledger, runner, dict(base_cfg), tuple(seeds)

    def _cfgs(self, name: str, mutation: dict) -> List[dict]:
        return [dict(self.base_cfg, **mutation, name=f"{name}_s{s}", seed=s) for s in self.seeds]

    def propose(self, hypotheses: Sequence[dict]) -> List[dict]:
        """Drop hypotheses already rejected (negative memory) or already accepted into the base."""
        rej = self.ledger.rejected_hashes()
        todo = []
        for h in hypotheses:
            cfg = dict(self.base_cfg, **h["mutation"])
            if config_hash(cfg) in rej:
                continue
            if all(self.base_cfg.get(k) == v for k, v in h["mutation"].items()):
                continue
            todo.append(h)
        return todo

    def evaluate_hypothesis(self, h: dict, baseline: List[dict], **decide_kw) -> dict:
        self.guard.verify_originals()
        cand = self.runner(self._cfgs(h["name"], h["mutation"]))
        verdict = decide(baseline, cand, **decide_kw)
        entry = {"hypothesis": h["name"], "rationale": h.get("rationale", ""), "mutation": h["mutation"],
                 "config_hash": config_hash(dict(self.base_cfg, **h["mutation"])), "evidence": verdict,
                 "decision": verdict["decision"]}
        self.ledger.append(entry)
        if verdict["decision"] == "accepted":
            out = self.guard.safe_write_path(self.workdir / "candidates" / f"{h['name']}.json")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"base_cfg": self.base_cfg, "mutation": h["mutation"], "evidence": verdict}, indent=2, sort_keys=True) + "\n")
            self.base_cfg.update(h["mutation"])
            self.guard.verify_originals()
            return {"entry": entry, "results": cand, "promoted": True}
        return {"entry": entry, "results": cand, "promoted": False}

    def run(self, hypotheses: Sequence[dict], baseline: List[dict], max_hypotheses: int = 8, **decide_kw) -> List[dict]:
        log = []
        for h in self.propose(hypotheses)[:max_hypotheses]:
            r = self.evaluate_hypothesis(h, baseline, **decide_kw)
            log.append(r["entry"])
            if r["promoted"]:
                baseline = r["results"]  # greedy hill-climb: later hypotheses compete against the new incumbent
        return log
