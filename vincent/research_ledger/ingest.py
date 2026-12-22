"""Turn a run status document (the dictionary the run status tool returns) into ledger records, deterministically and conservatively. Stdlib only.

Rules:
* a run that never executed (failed with zero task execution time) is an infrastructure outcome, never a scientific result;
* a gate hold, a missing report or a parent that was not verified unchanged is also infrastructure: no claim either way;
* a verdict comes only from the pre registered decision inside the report (never recomputed here with other thresholds);
* bottleneck values are taken from the PARENT measurement (step0), because no trained candidate has been promoted."""
from __future__ import annotations

from typing import Any, Dict, List

from . import ledger

CAMPAIGN_MECHANISM = "copy_derive_weight_plus_rehearsal"
METRICS = (("copy_acc", "copy_number_acc"), ("derive_acc", "derived_number_acc"), ("full_exact", "generated_exact"), ("letter_gold", "letter_acc_given_gold"))
CHANCE = {"letter_acc_given_gold": 0.25}
TARGETS = ("copy_acc", "derive_acc")


def _num(d: Dict[str, Any], key: str):
    v = d.get(key)
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _base(run_id: int, suffix: str, bottleneck: str, verdict: str, mechanism: str, **kw) -> Dict[str, Any]:
    rec = {"id": f"run_{run_id}_{suffix}", "scope": "native", "mechanism": mechanism, "bottleneck": bottleneck, "verdict": verdict, "source": f"run {run_id}"}
    rec.update(kw)
    return rec


def _infrastructure(run_id: int, mechanism: str, note: str) -> List[Dict[str, Any]]:
    return [_base(run_id, "infrastructure", "derived_number_acc", "FAILED_GATE", mechanism, infrastructure=True, note=note)]


def records_from_run(doc: Dict[str, Any], mechanism: str = CAMPAIGN_MECHANISM) -> List[Dict[str, Any]]:
    """Empty list while the run is not terminal."""
    run_id = int(doc["run_id"])
    state, settings = doc.get("state") or {}, doc.get("settings") or {}
    life, result = state.get("life_cycle_state"), state.get("result_state")
    if life not in ("TERMINATED", "INTERNAL_ERROR", "SKIPPED"):
        return []
    if result != "SUCCESS":
        if settings.get("task_execution_ms") == 0:
            why = "provider quota denied" if settings.get("provider_quota_denied") else "failed before execution"
            return _infrastructure(run_id, mechanism, why + ", no training, no measurement")
        return _infrastructure(run_id, mechanism, "run failed after execution started, no report claimed")
    reports = doc.get("reports") or []
    gate = ((reports[0].get("report") or {}).get("quality_gate") or {}) if reports else {}
    res = gate.get("metrics") or {}            # the run report shows the notebook result under this name
    flat = res.get("report") or {}
    if not flat:
        return _infrastructure(run_id, mechanism, "no bounded report")
    if res.get("parent_unchanged") not in (1, True):
        return _infrastructure(run_id, mechanism, "parent not verified unchanged, results not used")
    out: List[Dict[str, Any]] = []
    for key, bottleneck in METRICS:
        v = _num(flat, "step0_" + key)
        if v is not None:
            out.append(_base(run_id, "parent_" + key, bottleneck, "INCONCLUSIVE", "parent_step0", baseline=True, value=v, chance=CHANCE.get(bottleneck, 0.0)))
    h = _num(flat, "horizon")
    evaluated = _num(flat, "decision_evaluated") == 1
    if not evaluated:
        if _num(flat, "cdr_futile") == 1:
            out.append(_base(run_id, "decision", "derived_number_acc", "NOT_SUPPORTED", mechanism, note="stopped by the pre registered futility rule"))
            return out
        return out + _infrastructure(run_id, mechanism, "no complete matched decision (horizon %s)" % h)
    verdict = "SUPPORTED" if _num(flat, "decision_qualified") == 1 else "NOT_SUPPORTED"
    gains = []
    for key in TARGETS:
        t, c = _num(flat, f"cdr_s{int(h)}_{key}"), _num(flat, f"control_s{int(h)}_{key}")
        if t is None or c is None:
            return out + _infrastructure(run_id, mechanism, "decision present but a matched metric is missing")
        gains.append(t - c)
    for (key, bottleneck), gain in zip(METRICS[:2], gains):
        out.append(_base(run_id, "decision_" + key, bottleneck, verdict, mechanism, gain=round(gain, 6),
                         note="single seed pre registered decision at horizon %d, not a significance claim" % int(h)))
    return out


def append_records(path, records: List[Dict[str, Any]]) -> int:
    """Append only the records whose id is not in the ledger yet; returns how many were added."""
    have = {r["id"] for r in ledger.load(path)}
    added = 0
    for rec in records:
        if rec["id"] not in have:
            ledger.append(path, rec)
            have.add(rec["id"])
            added += 1
    return added
