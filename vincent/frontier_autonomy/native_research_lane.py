"""Offline-testable 15-minute native research orchestration.

This module coordinates existing DeepSeek/quota/CPU/checkpoint adapters. It does
not create a scheduler, provider client, token allowance, or live compute path.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional


MIN_INTERVAL_SECONDS = 900


@dataclass(frozen=True)
class LaneAdapters:
    shared_quota_snapshot: Callable[[], Dict[str, Any]]
    shared_cpu_lease_snapshot: Callable[[], Dict[str, Any]]
    deepseek_research: Callable[[Dict[str, Any]], Dict[str, Any]]
    prepare_experiment: Callable[[Dict[str, Any]], Dict[str, Any]]
    execute_fixture_or_authorized_cpu: Callable[[Dict[str, Any]], Dict[str, Any]]
    independent_evaluate: Callable[[Dict[str, Any]], Dict[str, Any]]
    persist_candidate: Callable[[Dict[str, Any]], Dict[str, Any]]
    telegram_report: Callable[[Dict[str, Any]], None]
    active_campaigns: Callable[[], Dict[str, Any]]
    recover_interrupted: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None


def _fingerprint(hypothesis: Dict[str, Any]) -> str:
    canonical = json.dumps(hypothesis, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode()).hexdigest()


def run_native_research_cycle(
    state: Dict[str, Any],
    adapters: LaneAdapters,
    *,
    now: Optional[float] = None,
    offline_fixture: bool = True,
) -> Dict[str, Any]:
    """Run one bounded orchestration pass; every live boundary is adapter-gated."""
    current = float(time.time() if now is None else now)
    journal = dict(state or {})
    last = float(journal.get("last_deepseek_claim_at", journal.get("last_native_research_at", 0.0)))
    if current - last < MIN_INTERVAL_SECONDS:
        return {"status": "COOLDOWN", "retry_after_seconds": max(0, int(MIN_INTERVAL_SECONDS - (current - last)))}
    campaigns = adapters.active_campaigns()
    if campaigns.get("claude_active") or campaigns.get("antigravity_native_owned") or campaigns.get("deepseek_active"):
        return {"status": "HOLD_ACTIVE_EXTERNAL_CAMPAIGN"}
    quota = adapters.shared_quota_snapshot()
    if (quota.get("healthy") is not True or quota.get("shared_ledger") is not True
            or quota.get("daily_cap", 5_000_000) != 5_000_000
            or quota.get("rolling_5h_cap", 2_000_000) != 2_000_000
            or quota.get("remaining_rolling_5h", 0) <= 0 or quota.get("remaining_daily", 1) <= 0):
        return {"status": "HOLD_SHARED_QUOTA_UNAVAILABLE"}
    lease = adapters.shared_cpu_lease_snapshot()
    if (lease.get("healthy") is not True or lease.get("busy") is True
            or lease.get("available_cpu_cores", 1) <= 0 or lease.get("available_memory_bytes", 1) <= 0):
        return {"status": "HOLD_CPU_LEASE"}
    if not offline_fixture and lease.get("owner_authorized_cpu") is not True:
        return {"status": "HOLD_CPU_AUTHORIZATION"}

    pending = journal.get("pending_experiment")
    if isinstance(pending, dict):
        if adapters.recover_interrupted is None:
            return {"status": "HOLD_RECOVERY_ADAPTER_MISSING", "state": journal}
        recovered = adapters.recover_interrupted(pending)
        if recovered.get("status") != "COMPLETED":
            report = {"status": "HOLD_RECOVERY", "fingerprint": pending.get("fingerprint"), "recovery": recovered, "state": journal}
            adapters.telegram_report({"status": report["status"], "recovery": recovered})
            return report
        evaluation = adapters.independent_evaluate({"hypothesis": pending["hypothesis"], "execution": recovered})
        if evaluation.get("independent") is not True or evaluation.get("decision") not in {"ACCEPT", "REJECT", "INCONCLUSIVE", "REJECT_INVALID_EVIDENCE"}:
            evaluation = {"decision": "REJECT_INVALID_EVIDENCE", "independent": False}
        candidate = adapters.persist_candidate({"hypothesis": pending["hypothesis"], "execution": recovered, "evaluation": evaluation, "scientific_acceptance": evaluation["decision"] == "ACCEPT", "promotion_allowed": False}) if evaluation["decision"] != "REJECT_INVALID_EVIDENCE" else None
        memory = list(journal.get("research_memory", []))
        memory.append({"fingerprint": pending["fingerprint"], "hypothesis": pending["hypothesis"], "evaluation": evaluation, "candidate": candidate, "recovered": True})
        seen = set(journal.get("experiment_fingerprints", []))
        seen.add(pending["fingerprint"])
        journal.update({"pending_experiment": None, "experiment_fingerprints": sorted(seen), "research_memory": memory[-200:], "last_status": evaluation["decision"]})
        report = {"status": "COMPLETED_RECOVERED", "fingerprint": pending["fingerprint"], "evaluation": evaluation, "candidate": candidate, "state": journal}
        adapters.telegram_report({k: v for k, v in report.items() if k != "state"})
        return report

    # Claim cadence before calling the provider; persist this state even on failure.
    journal["last_deepseek_claim_at"] = current
    journal["last_native_research_at"] = current
    # DeepSeek is invoked only through the existing quota-aware route supplied by the caller.
    research = adapters.deepseek_research({"shared_quota": quota, "recent_memory": journal.get("research_memory", []), "quota_ledger": "shared"})
    if research.get("quota_ledger") != "shared" or research.get("provider") != "inferaft":
        adapters.telegram_report({"status": "HOLD_UNVERIFIED_RESEARCH_ROUTE"})
        return {"status": "HOLD_UNVERIFIED_RESEARCH_ROUTE", "state": journal}
    hypothesis = research.get("hypothesis")
    if not isinstance(hypothesis, dict) or not hypothesis:
        adapters.telegram_report({"status": "HOLD_NO_VALID_HYPOTHESIS"})
        return {"status": "HOLD_NO_VALID_HYPOTHESIS", "state": journal}
    fingerprint = _fingerprint(hypothesis)
    seen = set(journal.get("experiment_fingerprints", []))
    if fingerprint in seen:
        adapters.telegram_report({"status": "DUPLICATE_PREVENTED", "fingerprint": fingerprint})
        return {"status": "DUPLICATE_PREVENTED", "fingerprint": fingerprint, "state": journal}

    prepared = adapters.prepare_experiment({"hypothesis": hypothesis, "fingerprint": fingerprint, "offline_fixture": offline_fixture})
    if prepared.get("status") != "READY":
        report = {"status": "HOLD_PREPARATION", "detail": prepared, "state": journal}
        adapters.telegram_report({"status": report["status"], "detail": prepared})
        return report
    execution = adapters.execute_fixture_or_authorized_cpu({"prepared": prepared, "offline_fixture": offline_fixture})
    if execution.get("status") != "COMPLETED":
        journal["pending_experiment"] = {"fingerprint": fingerprint, "hypothesis": hypothesis, "prepared": prepared, "last_execution": execution, "created_at": current}
        report = {"status": "RECOVERY_REQUIRED", "fingerprint": fingerprint, "execution": execution, "state": journal}
        adapters.telegram_report({"status": report["status"], "fingerprint": fingerprint, "execution": execution})
        return report
    evaluation = adapters.independent_evaluate({"hypothesis": hypothesis, "execution": execution})
    if evaluation.get("independent") is not True or evaluation.get("decision") not in {"ACCEPT", "REJECT", "INCONCLUSIVE", "REJECT_INVALID_EVIDENCE"}:
        evaluation = {"decision": "REJECT_INVALID_EVIDENCE", "independent": False}
    candidate = None
    if evaluation["decision"] != "REJECT_INVALID_EVIDENCE":
        candidate = adapters.persist_candidate({"hypothesis": hypothesis, "execution": execution, "evaluation": evaluation, "scientific_acceptance": evaluation["decision"] == "ACCEPT", "promotion_allowed": False})
    memory = list(journal.get("research_memory", []))
    memory.append({"fingerprint": fingerprint, "hypothesis": hypothesis, "evaluation": evaluation, "candidate": candidate})
    journal.update({
        "last_native_research_at": current,
        "last_deepseek_claim_at": current,
        "experiment_fingerprints": sorted(seen | {fingerprint}),
        "research_memory": memory[-200:],
        "last_status": evaluation["decision"],
    })
    report = {"status": "COMPLETED", "fingerprint": fingerprint, "evaluation": evaluation, "candidate": candidate, "state": journal, "execution_mode": "synthetic_fixture" if offline_fixture else "authorized_cpu"}
    adapters.telegram_report({k: v for k, v in report.items() if k != "state"})
    return report
