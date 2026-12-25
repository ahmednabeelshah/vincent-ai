"""CLI entrypoint for Vincent's continuous 15-minute GitHub CPU frontier autonomy system.

Commands:
  bootstrap  Seed historical dedup registry and initial 14-track frontier hypotheses.
  plan       Inspect hardware, reclaim expired leases, and print next eligible hypothesis.
  cycle      Run one bounded autonomous research cycle (execute, verify, follow-up, persist).
  status     Print persistent dashboard JSON.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from . import STATE_BRANCH, STATE_PREFIX
from . import cpu_engine as CE
from . import dashboard as D
from . import dedup
from . import experiments as EX
from . import hypotheses as H
from . import literature
from . import safety
from . import self_repair as SR
from . import native_coordinator as NC
from .native_research_lane import LaneAdapters, run_native_research_cycle
from .store import GitHubStateStore, LocalStateStore


def _load_or_init(store) -> tuple[Dict[str, Any], Dict[str, Any]]:
    registry = store.read_json("registry.json") or dedup.new_registry()
    memory = store.read_json("memory.json") or H.new_memory()
    dedup.seed_historical_entries(registry)
    if not memory.get("hypotheses"):
        for hyp in H.seed_frontier_hypotheses():
            H.enqueue_if_unique(memory, registry, hyp)
    H.diagnose_weaknesses(memory)
    return registry, memory


def _persist_all(store, registry: Dict[str, Any], memory: Dict[str, Any], hw: Dict[str, Any], *, run_id: str, commit_sha: str, status: str) -> Dict[str, Any]:
    dash, md = D.build_dashboard(memory, registry, hw=hw, run_id=run_id, commit_sha=commit_sha, status=status)
    store.write_json("registry.json", registry, message=f"Frontier dedup registry: run {run_id}")
    store.write_json("memory.json", memory, message=f"Frontier memory: run {run_id}")
    store.write_json("dashboard.json", dash, message=f"Frontier dashboard: run {run_id}")
    store.write_bytes("DASHBOARD.md", md.encode("utf-8"), message=f"Frontier dashboard markdown: run {run_id}")
    return dash


def _unconfigured_native_lane_adapters() -> LaneAdapters:
    """Fail-closed default: no provider, quota, campaign or compute adapter is guessed."""
    def unavailable(*_args, **_kwargs):
        raise RuntimeError("native_lane_adapter_unconfigured")

    return LaneAdapters(
        shared_quota_snapshot=lambda: {"healthy": False, "shared_ledger": False},
        shared_cpu_lease_snapshot=lambda: {"healthy": False, "busy": True, "available_cpu_cores": 0,
                                           "available_memory_bytes": 0, "owner_authorized_cpu": False},
        deepseek_research=unavailable,
        prepare_experiment=unavailable,
        execute_fixture_or_authorized_cpu=unavailable,
        independent_evaluate=unavailable,
        persist_candidate=unavailable,
        telegram_report=lambda _receipt: None,
        active_campaigns=lambda: {"global_visibility_attested": False},
    )


def run_native_lane_cycle(
    store,
    adapters: LaneAdapters | None = None,
    *,
    now: float | None = None,
    offline_fixture: bool = False,
) -> Dict[str, Any]:
    """Run/persist one 15-minute native lane pass from the existing controller.

    The caller supplies existing DeepSeek, quota, lease, execution and reporting
    adapters. State is stored in the same durable frontier store, not a new
    scheduler or quota ledger. The lane enforces its own 900-second claim gate.
    """
    state = store.read_json("native_research_lane.json") or {}
    result = run_native_research_cycle(
        state, adapters or _unconfigured_native_lane_adapters(), now=now, offline_fixture=offline_fixture
    )
    next_state = result.get("state")
    if isinstance(next_state, dict):
        store.write_json(
            "native_research_lane.json",
            next_state,
            message=f"Native research lane state: {result.get('status', 'UNKNOWN')}",
        )
    return result


def run_cycle(
    store,
    *,
    ckpt_dir: Path,
    budget_seconds: float,
    max_experiments: int = 3,
    run_id: str = "local",
    commit_sha: str = "local",
    repo_root: Path = Path("."),
    allow_arxiv: bool = False,
    post_issue_receipt: bool = False,
) -> Dict[str, Any]:
    safety.assert_deployment_isolated(repo_root)
    safety.assert_cpu_only_public_env()

    t_start = time.monotonic()
    deadline = t_start + float(budget_seconds)
    hw = CE.probe_hardware()
    registry, memory = _load_or_init(store)

    # 1. Reclaim any expired reservations from crashed/interrupted runs.
    reclaimed = dedup.reclaim_expired_reservations(registry)

    # 2. Optional polite arXiv metadata refresh (once per 4 cycles, fail-soft, public only).
    if allow_arxiv and memory.get("cycles_completed", 0) % 4 == 0:
        for trk in ("adaptive_fusion", "efficiency_cpu", "nonstandard_training"):
            papers = literature.fetch_arxiv_recent(trk, max_results=1, timeout_s=4.0)
            if papers:
                existing = {p["id"] for p in memory["literature_cache"].get(trk, [])}
                merged = list(memory["literature_cache"].get(trk, []))
                for p in papers:
                    if p["id"] not in existing:
                        merged.append(p)
                memory["literature_cache"][trk] = merged[-6:]

    # 3. Never permanently stall: replenish queue if drained.
    replenished = H.replenish_frontier_queue(memory, registry)
    from vincent.checkpoint_sync import IncrementalCheckpointSync, create_configured_storage_adapter

    _sync = IncrementalCheckpointSync(
        create_configured_storage_adapter(ckpt_dir / "checkpoint_sync_store"),
        live_promotion_enabled=False,
    )
    _lease = _sync.acquire_writer_lease(f"frontier-runner-{run_id}", ttl_sec=max(300.0, float(budget_seconds)))
    try:
        memory["native_coordination"] = {
            "protocol_version": "1.1.0",
            "fencing_generation": _lease["fencing_generation"],
            "active_checkpoint_version": _sync.get_active_version().get("active_version"),
            "discovered_hypotheses": NC.discover_native_hypotheses(
                int(memory.get("cycles_completed", 0))
            ),
        }
    finally:
        _sync.release_writer_lease(f"frontier-runner-{run_id}", lease_token=_lease["lease_token"])

    executed: List[Dict[str, Any]] = []
    followups_added: List[str] = []
    interrupted_id: str | None = None

    while len(executed) < int(max_experiments) and time.monotonic() + 18.0 < deadline:
        hyp = H.next_hypothesis(memory)
        if hyp is None:
            more = H.replenish_frontier_queue(memory, registry)
            replenished.extend(more)
            hyp = H.next_hypothesis(memory)
            if hyp is None:
                break

        # Atomic reservation before execution (skip if another writer holds it).
        res = dedup.reserve_atomic(
            registry,
            hyp,
            run_id=run_id,
            ttl_s=max(300.0, float(budget_seconds) + 300.0),
        )
        if not res["allowed"]:
            hyp["status"] = "SKIPPED_DUPLICATE"
            memory["queue"] = [q for q in memory["queue"] if q != hyp["id"]]
            continue
        hyp["status"] = "RUNNING"
        hyp["fingerprint"] = res["fingerprint"]

        result = None
        try:
            result = EX.execute_hypothesis(hyp, hw=hw, ckpt_dir=ckpt_dir, deadline=deadline - 12.0)
        except Exception as exc:
            patched, corr = SR.attempt_self_repair(
                hyp, type(exc).__name__, str(exc), cwd=repo_root, memory=memory
            )
            if patched is not None and corr.get("verified") and time.monotonic() + 20.0 < deadline:
                try:
                    result = EX.execute_hypothesis(patched, hw=hw, ckpt_dir=ckpt_dir, deadline=deadline - 12.0)
                    if result is not None:
                        result["self_repaired"] = True
                except Exception as exc2:
                    result = {
                        "id": hyp["id"], "track": hyp["track"], "tier": hyp["tier"], "mechanism": hyp["mechanism"],
                        "status": "FAILED_AFTER_REPAIR", "error": type(exc2).__name__, "error_detail": str(exc2)[:200], "cpu_s": 0.0, "peak_rss_bytes": CE.peak_rss_bytes(),
                    }
            else:
                result = {
                    "id": hyp["id"], "track": hyp["track"], "tier": hyp["tier"], "mechanism": hyp["mechanism"],
                    "status": "FAILED", "error": type(exc).__name__, "error_detail": str(exc)[:200], "cpu_s": 0.0, "peak_rss_bytes": CE.peak_rss_bytes(),
                }

        if result is None:
            # Clean interruption: checkpoint saved on disk/cache; leave QUEUED and release reservation for next cycle.
            hyp["status"] = "QUEUED"
            registry.get("reservations", {}).pop(res["fingerprint"], None)
            interrupted_id = hyp["id"]
            break

        # Validate zero private references before durable write.
        safety.assert_no_private_references(result)
        result["run_id"] = str(run_id)
        result["commit_sha"] = str(commit_sha)
        result["fingerprint"] = res["fingerprint"]
        store.write_json(f"results/{hyp['id']}.json", result, message=f"Frontier result {hyp['id']}: {result['status']}")

        hyp["status"] = result["status"]
        memory["queue"] = [q for q in memory["queue"] if q != hyp["id"]]
        memory["verdicts"][hyp["id"]] = result
        memory["cpu_hours_total"] = round(float(memory.get("cpu_hours_total", 0.0)) + float(result.get("cpu_s", 0.0)) / 3600.0, 8)
        memory["peak_rss_bytes"] = max(int(memory.get("peak_rss_bytes", 0)), int(result.get("peak_rss_bytes", 0)))

        dedup.complete_reservation(
            registry,
            hyp,
            status=result["status"],
            run_id=run_id,
            do_not_repeat=(result["status"] == "REJECTED" and result.get("mean_delta_pp", 0.0) < 0.0),
        )
        new_fups = H.generate_followups(memory, registry, hyp, result)
        followups_added.extend(new_fups)
        executed.append(result)

    H.diagnose_weaknesses(memory)
    memory["cycles_completed"] = int(memory.get("cycles_completed", 0)) + 1
    memory["last_cycle_at"] = time.time()
    memory["last_cycle_run_id"] = str(run_id)
    if executed:
        memory["consecutive_meaningful_cycles"] = int(memory.get("consecutive_meaningful_cycles", 0)) + 1
    cycle_status = "COMPLETED_MEANINGFUL" if executed else ("INTERRUPTED_CHECKPOINTED" if interrupted_id else "IDLE")

    dash = _persist_all(store, registry, memory, hw, run_id=run_id, commit_sha=commit_sha, status=cycle_status)
    summary = {
        "status": cycle_status,
        "run_id": str(run_id),
        "commit_sha": str(commit_sha),
        "executed_count": len(executed),
        "executed": [{"id": r["id"], "status": r["status"], "mean_delta_pp": r.get("mean_delta_pp", 0.0), "cpu_s": r.get("cpu_s", 0.0)} for r in executed],
        "followups_added": followups_added,
        "replenished": replenished,
        "reclaimed_interrupted": reclaimed,
        "interrupted_checkpointed": interrupted_id,
        "duplicates_prevented": dash["deduplication"]["duplicates_prevented"],
        "semantic_duplicates_prevented": dash["deduplication"]["semantic_duplicates_prevented"],
        "queued_remaining": dash["experiments_queued"],
        "consecutive_meaningful_cycles": dash["resources"]["consecutive_meaningful_cycles"],
        "dashboard_branch": STATE_BRANCH,
        "dashboard_path": f"{STATE_PREFIX}/DASHBOARD.md",
        "elapsed_s": round(time.monotonic() - t_start, 2),
    }

    if post_issue_receipt and isinstance(store, GitHubStateStore):
        comment = (
            f"workflow: Vincent frontier autonomous research (GitHub CPU only)\n"
            f"run_id: {run_id}\n"
            f"commit: {commit_sha}\n"
            f"status: {cycle_status}\n"
            f"state_branch: {STATE_BRANCH}\n"
            f"scope: PUBLIC_SYNTHETIC_CPU_ONLY; actual_model: false; databricks: 0; gpu: false; cost_inr: 0\n"
            f"```json\n{json.dumps(summary, indent=2, sort_keys=True)}\n```\n"
        )
        summary["receipt_url"] = store.post_receipt_comment(comment)
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("bootstrap", "plan", "cycle", "status"))
    ap.add_argument("--state-dir", default="", help="Use local directory instead of GitHub Contents API CAS")
    ap.add_argument("--ckpt-dir", default="ckpt_frontier")
    ap.add_argument("--budget-seconds", type=float, default=540.0)
    ap.add_argument("--max-experiments", type=int, default=3)
    ap.add_argument("--allow-arxiv", action="store_true")
    ap.add_argument("--post-receipt", action="store_true")
    args = ap.parse_args(argv)

    run_id = os.environ.get("GITHUB_RUN_ID", "local")
    commit_sha = os.environ.get("GITHUB_SHA", "local")

    if args.state_dir:
        store = LocalStateStore(Path(args.state_dir))
    else:
        token = os.environ.get("GITHUB_TOKEN", "")
        if not token:
            raise SystemExit("GITHUB_TOKEN required when --state-dir is not specified")
        store = GitHubStateStore(token)

    if args.command == "bootstrap":
        hw = CE.probe_hardware()
        registry, memory = _load_or_init(store)
        dash = _persist_all(store, registry, memory, hw, run_id=run_id, commit_sha=commit_sha, status="BOOTSTRAPPED")
        print(json.dumps({"status": "BOOTSTRAPPED", "hypotheses": len(memory["hypotheses"]), "historical_fingerprints": len(registry["entries"]), "queued": dash["experiments_queued"]}, sort_keys=True))
        return 0

    if args.command == "plan":
        hw = CE.probe_hardware()
        registry, memory = _load_or_init(store)
        reclaimed = dedup.reclaim_expired_reservations(registry)
        replenished = H.replenish_frontier_queue(memory, registry)
        nxt = H.next_hypothesis(memory)
        print(json.dumps({"next": nxt["id"] if nxt else None, "queued": len(memory["queue"]), "reclaimed": reclaimed, "replenished": replenished, "hw": hw}, sort_keys=True))
        return 0

    if args.command == "status":
        dash = store.read_json("dashboard.json") or {}
        print(json.dumps(dash, indent=2, sort_keys=True))
        return 0

    out = run_cycle(
        store,
        ckpt_dir=Path(args.ckpt_dir),
        budget_seconds=args.budget_seconds,
        max_experiments=args.max_experiments,
        run_id=run_id,
        commit_sha=commit_sha,
        repo_root=Path("."),
        allow_arxiv=args.allow_arxiv,
        post_issue_receipt=args.post_receipt,
    )
    native_lane = run_native_lane_cycle(store, offline_fixture=False)
    out["native_lane"] = {
        "status": native_lane.get("status", "UNKNOWN"),
        "retry_after_seconds": native_lane.get("retry_after_seconds"),
        "reason": native_lane.get("reason"),
    }
    print(json.dumps(out, sort_keys=True))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as fh:
            fh.write("## Vincent Frontier Autonomous Research Cycle\n\n```json\n" + json.dumps(out, indent=2, sort_keys=True) + "\n```\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
