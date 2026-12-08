"""Verified learning loop for the coding agent: experience -> export -> gated evaluation -> promotion.

Pieces it composes (nothing here re-implements them):

1. ``agents.experience.ExperienceStore`` (sandbox-verified, re-verified, hidden-data-screened);
2. ``ExperienceStore.retrieve`` -> the editors' ``verified_experience`` prompt field (planner);
3. ``ExperienceStore.export_training_rows`` (verified-only SFT/RFT rows with provenance and
   ``train_guard`` decontamination against the adversarial and reasoning benchmarks);
4. ``evaluate_candidate``: the frozen regression set (``improve.regression``) run through the
   candidate pipeline HERE (the report is produced, not accepted from the caller), the
   seed-level cross-seed gate (``crossseed.seed_level_gate``) and the contamination check;
5. ``build_evidence`` -> signed ``promotion.PromotionEvidence``; ``promote_experience`` applies
   it only through ``promotion.verify_evidence`` + ``verify_approval`` + single-use
   ``PromotionPolicy.consume`` (a HUMAN-minted approval token), and records the new stable store
   digest. Evidence for a store whose entries overlap the evaluation tasks fails the leak proof.

No step promotes automatically; an approval token is minted only by the operator CLI.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional

from . import promotion as P
from .crossseed import sha256_json
from .regression import accept_improvement, run_regression

STATE_SCHEMA = "vincent.experience_stable/v1"


def store_name(store) -> str:
    return f"experience@{store.digest()}"


def evaluate_candidate(*, suite, regset: dict, run: Callable[[dict, str], str], base_by_seed: Dict[int, float],
                       cand_by_seed: Dict[int, float], train_fingerprints: Iterable[str],
                       eval_fingerprints: Iterable[str], expected_regset_sha256: Optional[str] = None,
                       min_effect: float = 0.0, alpha: float = 0.05, min_seeds: int = 5) -> dict:
    """Run the frozen regression set through ``run`` and apply the cross-seed + contamination gates."""
    regression = run_regression(regset, suite, run, expected_sha256=expected_regset_sha256 or regset["sha256"])
    decision = accept_improvement(base_by_seed, cand_by_seed, regression, regset=regset,
                                  train_fingerprints=list(train_fingerprints),
                                  eval_fingerprints=list(eval_fingerprints),
                                  min_effect=min_effect, alpha=alpha, min_seeds=min_seeds)
    decision["regression"] = {k: regression[k] for k in ("items", "regressions", "skipped", "pass")}
    return decision


def verifier_pass_rate(store) -> float:
    """Fraction of store entries that re-verify NOW (fresh sandbox run against trusted tasks)."""
    entries = list(store.entries.values())
    if not entries or store.reverify is None:
        return 0.0
    from ..agents.experience import FIELDS
    return sum(bool(store.reverify({k: e[k] for k in FIELDS})) for e in entries) / len(entries)


def build_evidence(*, store, base: Optional[str], decision: dict, base_by_seed: Dict[int, float],
                   cand_by_seed: Dict[int, float], eval_fingerprints: Iterable[str], suite, regset: dict,
                   export_path: Path, gate: Optional[dict] = None,
                   signing_key: Optional[bytes] = None) -> P.PromotionEvidence:
    """Signed evidence for promoting ``store`` (recomputable parts are recomputed by the verifier)."""
    from ..datafactory.train_guard import sha256_file

    gate = dict(gate or {"min_effect": 0.0, "alpha": 0.05, "min_seeds": 5})
    train = sorted({e["fingerprint"] for e in store.entries.values()})
    leak = P.holdout_leak_proof(train, list(eval_fingerprints))
    rate = verifier_pass_rate(store)
    prereg = sha256_json({"metric": "pass_rate", "gate": gate, "seeds": sorted(base_by_seed),
                          "regression_set_sha256": regset["sha256"], "suite_sha256": suite.digest})
    verdicts = {"seed_level_gate": bool(decision.get("gate", {}).get("pass")),
                "no_regression": bool(decision.get("regression", {}).get("pass"))
                and not decision.get("regression", {}).get("skipped"),
                "verifier": rate == 1.0,
                "no_holdout_leak": leak["overlap"] == 0 and leak["n_holdout"] > 0}
    ev = P.PromotionEvidence(
        candidate=store_name(store), base=base or "",
        data_manifest_sha256={"train": sha256_file(Path(export_path)), "holdout": leak["holdout_digest"],
                              "regression_set": regset["sha256"]},
        contract_digest=suite.digest, suite_digest=sha256_json([suite.digest, regset["sha256"]]),
        prereg_digest=prereg,
        per_seed={"base": {str(s): float(v) for s, v in base_by_seed.items()},
                  "candidate": {str(s): float(v) for s, v in cand_by_seed.items()}},
        gate=gate, gate_verdicts=verdicts, verifier_pass_rate=rate, leak_proof=leak,
        ci=list(decision.get("gate", {}).get("ci", [])))
    return P.sign_evidence(ev, signing_key)


def read_stable(state_path: Path) -> Optional[str]:
    try:
        state = json.loads(Path(state_path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if state.get("schema") != STATE_SCHEMA:
        raise P.PromotionError("unrecognised experience stable-state file")
    return state.get("stable")


def promote_experience(store, evidence, approval: Optional[P.ApprovalToken], policy: P.PromotionPolicy,
                       state_path: Path) -> dict:
    """Make ``store`` the stable experience store, only with valid evidence + a human approval token."""
    if isinstance(evidence, dict):
        evidence = P.PromotionEvidence.from_json(evidence)
    candidate, base = store_name(store), read_stable(state_path)
    P.verify_evidence(evidence, candidate, base, policy)
    P.verify_approval(approval, evidence, policy)
    if verifier_pass_rate(store) < max(policy.min_verifier_pass_rate, evidence.verifier_pass_rate):
        raise P.PromotionError("store no longer re-verifies")
    policy.consume(approval)
    state = {"schema": STATE_SCHEMA, "stable": candidate, "previous": base,
             "evidence_digest": evidence.digest(), "approver": approval.approver}
    path = Path(state_path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".stable-")
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(state, stream, sort_keys=True)
    os.replace(tmp, path)
    return state
