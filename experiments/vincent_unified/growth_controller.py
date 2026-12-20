"""Development-only adaptive rank growth for the existing NativeResearch controller.

No execution, promotion, external calls or implicit trust. A protected driver
must supply an independent verifier of the signed, time-bound native evidence.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time

from .growth_architecture import architecture, spec, increasing, parameter_count, estimate

SCHEMA = "native-growth-evidence-1"
HEX = re.compile(r"[0-9a-f]{64}\Z")
BASE_PARAMETERS = 73_586_059
BASE_PERSISTENT = 543_840_384
FIELDS = {"schema", "campaign", "parent", "source", "tokenizer", "data",
          "issued_at", "expires_at", "width", "base_parameters",
          "base_persistent", "control_rank", "candidate_rank", "lr",
          "next_seed", "limits", "admission", "replicates", "signature"}
FIELDS_V2 = (FIELDS - {"width", "control_rank", "candidate_rank"}) | {"architecture", "control", "candidate"}
ADMISSION = {"actual_native", "development_only", "dataset_admitted",
             "custody_admitted", "free_cpu", "lease_idle", "source_reviewed",
             "owner_authorized", "private_execution"}
LIMITS = {"max_added_parameters", "max_rss_bytes", "max_snapshot_bytes",
          "max_cpu_ms", "compute_tolerance_bp", "min_gain_bp", "plateau_bp"}
REPLICATE = {"seed", "run_id", "coding_panel", "reasoning_panel",
             "retention_panel", "coding_n", "prior_correct", "control_correct",
             "pilot_correct", "gains", "losses", "reasoning_n",
             "reasoning_lost", "retention_n", "retention_lost",
             "control", "pilot"}
ACCOUNT = {"examples", "tokens", "updates", "cpu_ms", "rss_bytes",
           "snapshot_bytes"}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _integer(value, low, high):
    return type(value) is int and low <= value <= high


def _hex(value):
    return isinstance(value, str) and bool(HEX.fullmatch(value))


def _keys(value, keys):
    return type(value) is dict and set(value) == keys


def _hold(reason):
    return {"status": "HOLD", "reason": reason, "next_arms": [],
            "execution_allowed": False, "promotion_allowed": False}


def _paired_p(gains, losses):
    # Exact two-sided McNemar/sign test on discordant paired coding cases.
    n = gains + losses
    if not n:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i)
                            for i in range(min(gains, losses) + 1)) / 2**n)


def evaluate_growth(plan, evidence=None, *, verify_evidence=None, now=None):
    """Return a new *proposal* only from authenticated native development evidence.

    A successful signature is defined by the trusted caller, not a key provided
    by the receipt. That verifier must enforce independent evaluator/owner scope,
    exact run receipts, preregistration, paired panels, data and resource claims.
    No acceptance outcomes may enter this development selector.
    """
    if not callable(verify_evidence):
        return _hold("INDEPENDENT_VERIFIER_UNAVAILABLE")
    try:
        version2 = type(evidence) is dict and evidence.get("schema") == "native-growth-evidence-2"
        _require(_keys(evidence, FIELDS_V2 if version2 else FIELDS) and
                 evidence["schema"] == ("native-growth-evidence-2" if version2 else SCHEMA) and
                 version2 == ("architecture" in plan),
                 "INVALID_EVIDENCE_SCHEMA")
        now = int(time.time()) if now is None else now
        _require(_integer(now, 1, 2**53) and
                 _integer(evidence["issued_at"], 1, now) and
                 _integer(evidence["expires_at"], now + 1, now + 86400) and
                 evidence["expires_at"] - evidence["issued_at"] <= 86400,
                 "STALE_OR_INVALID_EVIDENCE")
        _require(evidence["campaign"] == digest(plan) and
                 all(_hex(evidence[k]) and evidence[k] == plan[k]
                     for k in ("parent", "source", "tokenizer", "data")),
                 "CAMPAIGN_BINDING_MISMATCH")
        signature = evidence["signature"]
        _require(isinstance(signature, str) and 1 <= len(signature) <= 512,
                 "INVALID_SIGNATURE")
        payload = canonical({k: v for k, v in evidence.items() if k != "signature"})
        _require(len(payload) <= 512_000, "OVERSIZED_EVIDENCE")
        try:
            verified = verify_evidence(payload, signature) is True
        except Exception:
            verified = False
        _require(verified, "INDEPENDENT_VERIFICATION_FAILED")
        # Work only on the exact verified payload, not mutable caller objects.
        e = json.loads(payload)
        a, limits = e["admission"], e["limits"]
        _require(_keys(a, ADMISSION) and all(v is True for v in a.values()),
                 "ADMISSION_HOLD")
        _require(_keys(limits, LIMITS) and
                 all(_integer(limits[k], 1, 2**53) for k in
                     ("max_added_parameters", "max_rss_bytes", "max_snapshot_bytes", "max_cpu_ms")) and
                 _integer(limits["compute_tolerance_bp"], 0, 2000) and
                 _integer(limits["min_gain_bp"], 1, 10000) and
                 _integer(limits["plateau_bp"], 0, limits["min_gain_bp"] - 1),
                 "INVALID_REVIEWED_LIMITS")
        lr=e["lr"]
        _require(type(lr) in (int,float) and math.isfinite(lr) and 0<lr<=.01,
                 "UNREVIEWED_PILOT_MENU")
        if version2:
            arch=architecture(e["architecture"])
            _require(arch==plan["architecture"] and
                     e["base_parameters"]==arch["parameter_coefficients"] and
                     e["base_persistent"]==arch["persistent_coefficients"],
                     "NATIVE_PARENT_INVENTORY_MISMATCH")
            control,candidate=spec(e["control"],arch),spec(e["candidate"],arch)
            _require(increasing(control,candidate,arch),"UNSUPPORTED_ARCHITECTURE_GROWTH")
            old_arm,new_arm={"growth":control,"lr":lr},{"growth":candidate,"lr":lr}
            added=parameter_count(candidate,arch)
            incremental=added-parameter_count(control,arch)
            _require(estimate(candidate,arch)["snapshot_tensor_bytes"]<=plan["max_bytes"],
                     "MEASURED_RESOURCE_HOLD")
            base_parameters,base_persistent=arch["parameter_coefficients"],arch["persistent_coefficients"]
            details={"control_growth":control,"candidate_growth":candidate,
                     "resource_estimate":estimate(candidate,arch)}
        else:
            _require(e["base_parameters"] == BASE_PARAMETERS and
                     e["base_persistent"] == BASE_PERSISTENT,
                     "NATIVE_PARENT_INVENTORY_MISMATCH")
            width,old,new=e["width"],e["control_rank"],e["candidate_rank"]
            _require(_integer(width,1,2**20) and _integer(old,1,min(width,64)) and
                     _integer(new,old+1,min(width,64)),"UNSUPPORTED_RESIDUAL_GROWTH")
            old_arm,new_arm={"rank":old,"lr":lr},{"rank":new,"lr":lr}
            added=2*width*new
            incremental=2*width*(new-old)
            base_parameters,base_persistent=BASE_PARAMETERS,BASE_PERSISTENT
            details={"control_rank":old,"candidate_rank":new}
        _require(old_arm in plan["arms"] and new_arm in plan["arms"],
                 "UNREVIEWED_PILOT_MENU")
        _require(added<=limits["max_added_parameters"],"PARAMETER_BUDGET_HOLD")
        reps = e["replicates"]
        _require(type(reps) is list and 3 <= len(reps) <= 16 and
                 _integer(e["next_seed"], 0, 2**32 - 1), "REPLICATION_HOLD")
        seeds, runs = set(), set()
        panel_identity = None
        progress = []
        for r in reps:
            _require(_keys(r, REPLICATE) and
                     _integer(r["seed"], 0, 2**32 - 1) and _hex(r["run_id"]) and
                     r["seed"] not in seeds and r["run_id"] not in runs,
                     "DUPLICATE_OR_INVALID_REPLICATE")
            seeds.add(r["seed"]); runs.add(r["run_id"])
            panels = tuple(r[k] for k in ("coding_panel", "reasoning_panel", "retention_panel"))
            _require(all(_hex(x) for x in panels) and len(set(panels)) == 3 and
                     (panel_identity is None or panel_identity == panels),
                     "PANEL_IDENTITY_MISMATCH")
            panel_identity = panels
            n = r["coding_n"]
            _require(_integer(n, 25, 4096) and
                     all(_integer(r[k], 0, n) for k in
                         ("prior_correct", "control_correct", "pilot_correct", "gains", "losses")) and
                     r["gains"] <= n - r["control_correct"] and
                     r["losses"] <= r["control_correct"] and
                     r["pilot_correct"] == r["control_correct"] + r["gains"] - r["losses"],
                     "INVALID_PAIRED_CODING_COUNTS")
            _require(_integer(r["reasoning_n"], 25, 4096) and
                     _integer(r["retention_n"], 25, 4096) and
                     type(r["reasoning_lost"]) is int and r["reasoning_lost"] == 0 and
                     type(r["retention_lost"]) is int and r["retention_lost"] == 0,
                     "REASONING_OR_RETENTION_REGRESSION")
            improvement = 10000 * (r["control_correct"] - r["prior_correct"])
            _require(improvement >= -limits["plateau_bp"] * n,
                     "LEARNING_REGRESSION")
            progress.append(improvement >= limits["min_gain_bp"] * n)
            _require(10000 * (r["gains"] - r["losses"]) >= limits["min_gain_bp"] * n and
                     _paired_p(r["gains"], r["losses"]) <= .05 / len(reps),
                     "CAPACITY_GAIN_NOT_REPLICATED")
            c, p = r["control"], r["pilot"]
            for b in (c, p):
                _require(_keys(b, ACCOUNT) and all(_integer(v, 1, 2**53) for v in b.values()) and
                         b["cpu_ms"] <= limits["max_cpu_ms"] and
                         b["rss_bytes"] <= limits["max_rss_bytes"] and
                         b["snapshot_bytes"] <= limits["max_snapshot_bytes"] and
                         b["snapshot_bytes"] <= plan["max_bytes"],
                         "MEASURED_RESOURCE_HOLD")
            _require(all(c[k] == p[k] for k in ("examples", "tokens", "updates")) and
                     c["updates"] == plan["steps"] and
                     abs(c["cpu_ms"] - p["cpu_ms"]) * 10000 <=
                     c["cpu_ms"] * limits["compute_tolerance_bp"],
                     "UNMATCHED_TRAINING_CONTROL")
        _require(plan["seed"] in seeds and e["next_seed"] not in seeds,
                 "CAMPAIGN_OR_CONFIRMATION_SEED_MISMATCH")
        return {"status": "PROPOSE_GROWTH", "reason":
                "REPLICATED_PROGRESS_AND_CAPACITY_GAIN" if all(progress)
                else "REPLICATED_CAPACITY_GAIN_WITHOUT_LEARNING_REGRESSION",
                "evidence_sha256": hashlib.sha256(payload).hexdigest(),
                **details, "next_seed": e["next_seed"],
                "parent_parameter_coefficients": base_parameters,
                "parent_persistent_coefficients": base_persistent,
                "candidate_added_trainable_parameters": added,
                "incremental_trainable_parameters_vs_control": incremental,
                "candidate_parameter_coefficients": base_parameters + added,
                "candidate_semantic_coefficients": base_parameters + base_persistent + added,
                "next_arms": [old_arm,new_arm],
                "replicates": len(reps), "execution_allowed": False,
                "promotion_allowed": False}
    except ValueError as exc:
        # No arbitrary verifier exception text or private data in status.
        return _hold(str(exc) if re.fullmatch(r"[A-Z_]+", str(exc)) else "INVALID_EVIDENCE")
    except Exception:
        return _hold("INVALID_OR_UNAVAILABLE_EVIDENCE")
