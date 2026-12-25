"""Offline-testable 15-minute native research orchestration.

This module coordinates existing DeepSeek/quota/CPU/checkpoint adapters. It does
not create a scheduler, provider client, token allowance, or live compute path.
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.request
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








def snapshot_existing_inferaft_quota(ledger, *, shared_ledger_verified: bool) -> Dict[str, Any]:
    """Adapt the existing DailyTokenLedger snapshot without creating allowance."""
    if shared_ledger_verified is not True or getattr(ledger, "provider", None) != "inferaft":
        raise RuntimeError("Existing shared Inferaft ledger identity is not verified")
    snapshot = ledger.snapshot()
    daily_cap = int(snapshot.get("vincent_cap", 0))
    rolling_cap = int(snapshot.get("rolling_5h_cap", 0))
    rolling_used = int(snapshot.get("rolling_5h_used_tokens", 0))
    reserved = int(snapshot.get("active_reserved_tokens", 0))
    remaining = int(snapshot.get("safe_remaining_tokens", 0))
    healthy = (
        snapshot.get("billing_blocked") is not True
        and snapshot.get("quota_basis") in {"LOCAL_ACCOUNTING", "PROVIDER_TELEMETRY"}
        and daily_cap == 5_000_000
        and rolling_cap == 2_000_000
    )
    return {
        "healthy": healthy,
        "shared_ledger": True,
        "daily_cap": daily_cap,
        "rolling_5h_cap": rolling_cap,
        "remaining_daily": max(0, remaining),
        "remaining_rolling_5h": max(0, min(remaining, rolling_cap - rolling_used)),
        "quota_basis": snapshot.get("quota_basis"),
        "telemetry_present": bool(snapshot.get("telemetry_present")),
    }


def make_telegram_report_adapter(bot_token: str, chat_id: str, *, urlopen=None):
    """Create a Telegram reporter that sends sanitized lifecycle receipts only."""
    if not bot_token or not chat_id:
        raise ValueError("Telegram bot token and chat ID are required")
    opener = urlopen or urllib.request.urlopen

    def report(receipt: Dict[str, Any]) -> None:
        evaluation = receipt.get("evaluation") if isinstance(receipt.get("evaluation"), dict) else {}
        candidate = receipt.get("candidate") if isinstance(receipt.get("candidate"), dict) else {}
        payload = {
            "chat_id": chat_id,
            "text": (
                "Vincent native research: " + str(receipt.get("status", "UNKNOWN"))
                + "\nFingerprint: " + str(receipt.get("fingerprint", "n/a"))[:16]
                + "\nDecision: " + str(evaluation.get("decision", "n/a"))
                + "\nCandidate: " + str(candidate.get("version", candidate.get("status", "none")))
            ),
            "disable_web_page_preview": True,
        }
        request = urllib.request.Request(
            "https://api.telegram.org/bot" + bot_token + "/sendMessage",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with opener(request, timeout=10) as response:
                status = int(getattr(response, "status", 200))
                if status != 200:
                    raise RuntimeError("Telegram reporting failed with HTTP " + str(status))
        except Exception:
            raise RuntimeError("Telegram reporting transport failed") from None

    return report


def make_existing_inferaft_research_adapter(client, *, shared_ledger_verified: bool):
    """Bind the existing Inferaft DeepSeek client; never create a client or quota.

    The caller must pass the same DailyTokenLedger used by the existing controller
    and attest that it is the shared ledger. Token reservations and usage accounting
    remain inside InferaftClient.complete().
    """
    if getattr(client, "provider_name", None) != "inferaft" or getattr(client, "ledger", None) is None:
        raise RuntimeError("Existing Inferaft client with its shared DailyTokenLedger is required")
    if shared_ledger_verified is not True:
        raise RuntimeError("Shared Inferaft quota ledger identity is not verified")

    def research(context: Dict[str, Any]) -> Dict[str, Any]:
        quota = context.get("shared_quota", {})
        if (quota.get("healthy") is not True or quota.get("shared_ledger") is not True
                or quota.get("daily_cap", 5_000_000) != 5_000_000
                or quota.get("rolling_5h_cap", 2_000_000) != 2_000_000):
            raise RuntimeError("Shared Inferaft quota snapshot is not admissible")
        if getattr(client, "cycle_token_budget", None) is None:
            client.cycle_token_budget = int(client.ledger.adaptive_cycle_budget(complexity=0.5))
        response = client.complete(
            client.model,
            [
                {"role": "system", "content": (
                    "You are Vincent's scientific research hypothesis generator. "
                    "Return one falsifiable, CPU-feasible native learning hypothesis as JSON. "
                    "Do not propose checkpoint access, live execution, promotion, external paid services, or code changes."
                )},
                {"role": "user", "content": json.dumps({
                    "recent_research_memory": context.get("recent_memory", [])[-20:],
                    "required_output": {
                        "hypothesis": {
                            "track": "short identifier",
                            "mechanism": "one mechanism",
                            "params": {},
                            "rationale": "evidence-based rationale",
                            "falsifiable_prediction": "measurable prediction",
                            "evaluation_protocol": "matched control/treatment, held-out and retention plan",
                        }
                    },
                }, sort_keys=True)},
            ],
            response_format={"type": "json_object"},
            reasoning_effort="high",
            temperature=0.2,
            max_output_tokens=768,
        )
        parsed = json.loads(response.text)
        hypothesis = parsed.get("hypothesis") if isinstance(parsed, dict) else None
        if not isinstance(hypothesis, dict) or not hypothesis.get("track") or not hypothesis.get("mechanism"):
            raise ValueError("DeepSeek response did not contain a valid native hypothesis")
        return {
            "provider": "inferaft",
            "quota_ledger": "shared",
            "hypothesis": hypothesis,
            "usage": {
                "prompt_tokens": int(getattr(response, "prompt_tokens", 0)),
                "completion_tokens": int(getattr(response, "completion_tokens", 0)),
            },
        }

    return research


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
    if campaigns.get("global_visibility_attested") is not True:
        journal["last_status"] = "HOLD_CAMPAIGN_VISIBILITY_UNVERIFIED"
        journal["last_native_research_at"] = current
        return {"status": "HOLD_CAMPAIGN_VISIBILITY_UNVERIFIED", "state": journal}
    if campaigns.get("claude_active") or campaigns.get("antigravity_native_owned") or campaigns.get("deepseek_active"):
        journal["last_status"] = "HOLD_ACTIVE_EXTERNAL_CAMPAIGN"
        journal["last_native_research_at"] = current
        return {"status": "HOLD_ACTIVE_EXTERNAL_CAMPAIGN", "state": journal}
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
        journal.update({"pending_experiment": None, "experiment_fingerprints": sorted(seen), "research_memory": memory[-200:], "last_status": evaluation["decision"], "last_deepseek_claim_at": current, "last_native_research_at": current})
        report = {"status": "COMPLETED_RECOVERED", "fingerprint": pending["fingerprint"], "evaluation": evaluation, "candidate": candidate, "state": journal}
        adapters.telegram_report({k: v for k, v in report.items() if k != "state"})
        return report

    # Claim cadence before calling the provider; persist this state even on failure.
    journal["last_deepseek_claim_at"] = current
    journal["last_native_research_at"] = current
    # DeepSeek is invoked only through the existing quota-aware route supplied by the caller.
    try:
        research = adapters.deepseek_research({"shared_quota": quota, "recent_memory": journal.get("research_memory", [])[-20:], "quota_ledger": "shared"})
    except Exception as exc:
        report = {"status": "HOLD_RESEARCH_PROVIDER", "error_type": type(exc).__name__, "state": journal}
        adapters.telegram_report({"status": report["status"], "error_type": report["error_type"]})
        return report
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

    try:
        prepared = adapters.prepare_experiment({"hypothesis": hypothesis, "fingerprint": fingerprint, "offline_fixture": offline_fixture})
    except Exception as exc:
        prepared = {"status": "HOLD", "error_type": type(exc).__name__}
    if prepared.get("status") != "READY":
        seen.add(fingerprint)
        memory = list(journal.get("research_memory", []))
        memory.append({"fingerprint": fingerprint, "hypothesis": hypothesis, "status": "PREPARED_HOLD", "detail": prepared})
        journal.update({"experiment_fingerprints": sorted(seen), "research_memory": memory[-200:], "last_status": "PREPARED_HOLD"})
        report = {"status": "HOLD_PREPARATION", "detail": prepared, "fingerprint": fingerprint, "state": journal}
        adapters.telegram_report({"status": report["status"], "detail": prepared, "fingerprint": fingerprint})
        return report
    try:
        execution = adapters.execute_fixture_or_authorized_cpu({"prepared": prepared, "offline_fixture": offline_fixture})
    except Exception as exc:
        execution = {"status": "INTERRUPTED", "error_type": type(exc).__name__}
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
