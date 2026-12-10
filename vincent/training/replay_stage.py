"""Verified-learning stage boundary: build the next stage's SFT data and decide promotion (training lifecycle glue).

What the CPU experiments support (docs/CLAUDE_FRONTIER_HANDOFF.md, docs/results/frontier_verified_learning.json),
and therefore what this module enables BY DEFAULT:
  * verified self-replay: the model's own checker-verified replies on prior-skill prompts are mixed into the new
    stage (about 75-94% of gold replay's retention without stored labels);
  * verified rejection sampling (RFT): keep only checker-passing samples, shortest distinct trajectory per prompt
    (RFT beat DPO+NLL on the preference stage);
  * reward-hacking screening of every kept reply (static scan; high-severity findings are dropped);
  * protected-evaluation guard: a kept prompt that equals, or shares an 8-gram with, any protected eval prompt is
    refused (frozen test/validation sets never enter training or selection data);
  * a retention promotion gate (exact McNemar): a candidate that significantly regresses prior skills is refused.

Disabled unless new evidence is recorded (each was NEGATIVE in the matched-budget experiment): Thompson
learning-band sampling for gold-label SFT, the failure-driven curriculum, hard-negative DPO, and DPO without an
NLL anchor. Asking for one raises :class:`MethodNotSupported` unless `evidence=` names a result file.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .verified_learning import VerifiedRecord, retention_report, select_efficient_trajectories

NEGATIVE_METHODS = {
    "thompson_band_sft": "collapsed new-skill learning under gold-label SFT (-0.48 vs verified replay)",
    "failure_curriculum": "worse than uniform sampling (-0.092 [-0.123, -0.062])",
    "hard_negative_dpo": "did not beat random negatives in DPO+NLL (-0.020 [-0.049, +0.010]); below plain RFT",
    "dpo_without_nll": "likelihood displacement: -0.40 on the preference skill",
}

Generate = Callable[[str, int], Tuple[str, int]]          # (prompt, seed) -> (reply, tokens)
Check = Callable[[str, str], Optional[bool]]              # (prompt, reply) -> pass / fail / unverifiable


class MethodNotSupported(ValueError):
    pass


def require_supported(method: str, evidence: Optional[str] = None) -> None:
    if method in NEGATIVE_METHODS and not (evidence and Path(evidence).exists()):
        raise MethodNotSupported(f"{method} is disabled: {NEGATIVE_METHODS[method]}. Record new matched-budget "
                                 "evidence and pass evidence=<result file> to enable it.")


def _words(t: str) -> List[str]:
    return re.findall(r"\w+", t.lower())


class EvalGuard:
    """Refuses any prompt equal to (whitespace/case-normalised) or sharing an n-gram with a protected eval prompt."""

    def __init__(self, protected: Iterable[str], n: int = 8):
        self.n = n
        self.exact: Set[str] = set()
        self.grams: Set[Tuple[str, ...]] = set()
        for p in protected:
            w = _words(p)
            self.exact.add(" ".join(w))
            self.grams |= {tuple(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}

    def blocked(self, prompt: str) -> bool:
        w = _words(prompt)
        if " ".join(w) in self.exact:
            return True
        return any(tuple(w[i:i + self.n]) in self.grams for i in range(max(0, len(w) - self.n + 1)))


@dataclass
class StageData:
    rows: List[Dict[str, Any]]
    report: Dict[str, Any] = field(default_factory=dict)


def verified_samples(generate: Generate, check: Check, prompts: Sequence[str], *, samples: int, seed: int,
                     guard: Optional[EvalGuard] = None, scan: Optional[Callable[[str], list]] = None,
                     bucket: str = "replay") -> Tuple[List[VerifiedRecord], Dict[str, int]]:
    recs, stats = [], {"prompts": 0, "blocked_eval_overlap": 0, "samples": 0, "passed": 0, "hack_dropped": 0,
                       "unverifiable": 0}
    for i, p in enumerate(prompts):
        if guard is not None and guard.blocked(p):
            stats["blocked_eval_overlap"] += 1
            continue
        stats["prompts"] += 1
        for j in range(samples):
            reply, ntok = generate(p, seed * 100003 + i * 101 + j)
            stats["samples"] += 1
            ok = check(p, reply)
            if ok is None:
                stats["unverifiable"] += 1
                continue
            if ok and scan is not None and any(getattr(f, "severity", "") == "high" for f in scan(reply)):
                stats["hack_dropped"] += 1
                ok = False
            stats["passed"] += bool(ok)
            recs.append(VerifiedRecord(p, reply, bool(ok), bucket=bucket, tokens=ntok))
    return recs, stats


def build_stage(new_rows: Sequence[Dict[str, Any]], prior_prompts: Sequence[str], generate: Generate, check: Check,
                *, replay_fraction: float = 0.25, samples: int = 4, seed: int = 0,
                protected_eval: Iterable[str] = (), scan: Optional[Callable[[str], list]] = None,
                methods: Sequence[str] = (), evidence: Optional[str] = None) -> StageData:
    """Next-stage SFT rows = new-skill rows + verified self-replay of prior skills (RFT-selected).

    `new_rows` are chat rows ({"prompt", "response"} or {"messages": [...]}) for the new skill. Replay rows are the
    model's own shortest verified-correct reply per prior prompt. `replay_fraction` is the replay share of the final
    mix (0.25 matches the validated V7 curriculum's replay_fraction)."""
    for m in methods:
        require_supported(m, evidence)
    if not 0 <= replay_fraction < 1:
        raise ValueError("replay_fraction must be in [0, 1)")
    guard = EvalGuard(protected_eval)
    leaked = [r for r in new_rows if guard.blocked(_prompt(r))]
    if leaked:
        raise ValueError(f"{len(leaked)} new-skill rows overlap protected evaluation prompts: refusing the stage")
    recs, stats = verified_samples(generate, check, prior_prompts, samples=samples, seed=seed, guard=guard, scan=scan)
    chosen, eff = select_efficient_trajectories(recs, k=1, seed=seed)
    want = int(round(len(new_rows) * replay_fraction / (1 - replay_fraction))) if replay_fraction else 0
    rng = random.Random(seed)
    replay = rng.sample(chosen, min(want, len(chosen)))
    rows = [dict(r, source=r.get("source", "new_skill")) for r in new_rows]
    rows += [{"prompt": r.prompt, "messages": [{"role": "user", "content": r.prompt},
                                               {"role": "assistant", "content": r.response}],
              "loss": "assistant_only", "source": "verified_self_replay"} for r in replay]
    rng.shuffle(rows)
    digest = hashlib.sha256(json.dumps([[_prompt(r), r.get("source")] for r in rows]).encode()).hexdigest()
    return StageData(rows, {"new_rows": len(new_rows), "replay_wanted": want, "replay_rows": len(replay),
                            "replay_fraction_actual": len(replay) / len(rows) if rows else 0.0,
                            "verification": stats, "trajectory_selection": eff, "methods": list(methods) or ["sft",
                            "verified_self_replay", "verified_rejection_sampling"], "rows_sha256": digest,
                            "replay_shortfall": max(0, want - len(replay))})


def _prompt(r: Dict[str, Any]) -> str:
    if r.get("prompt"):
        return r["prompt"]
    return next((m["content"] for m in r.get("messages", []) if m.get("role") == "user"), "")


def promotion_decision(before: Dict[str, bool], after: Dict[str, bool], new_skill_before: Dict[str, bool],
                       new_skill_after: Dict[str, bool], *, alpha: float = 0.05, tolerance: float = 0.01,
                       min_new_gain: float = 0.0) -> Dict[str, Any]:
    """Promote a candidate only if it learned the new skill on held-out DEV items AND did not significantly
    regress prior skills. Lower training loss alone never promotes. Uses development items only: frozen test sets
    are scored once, after this decision."""
    keep = retention_report(before, after, alpha=alpha, tolerance=tolerance)
    gain = retention_report(new_skill_before, new_skill_after, alpha=alpha, tolerance=tolerance)
    reasons = []
    if keep["regression"]:
        reasons.append(f"prior-skill regression (McNemar p={keep['mcnemar_p']:.3g}, delta={keep['delta']:+.3f})")
    if gain["delta"] <= min_new_gain:
        reasons.append(f"no new-skill gain on dev ({gain['delta']:+.3f})")
    return {"promote": not reasons, "reasons": reasons, "retention": keep, "new_skill": gain}
