"""Persistent machine-readable JSON + Markdown research dashboard builder."""
from __future__ import annotations

import datetime as dt
from typing import Any, Dict, List, Tuple


def build_dashboard(
    memory: Dict[str, Any],
    registry: Dict[str, Any],
    *,
    hw: Dict[str, Any],
    run_id: str,
    commit_sha: str,
    status: str,
) -> Tuple[Dict[str, Any], str]:
    hyps = memory.get("hypotheses", {})
    verdicts = memory.get("verdicts", {})
    queued = [hid for hid in memory.get("queue", []) if hyps.get(hid, {}).get("status") == "QUEUED"]
    running = [
        {"exp_id": info.get("exp_id"), "run_id": info.get("run_id"), "lease_expires_at": info.get("lease_expires_at")}
        for info in registry.get("reservations", {}).values()
    ]
    accepted = [v for v in verdicts.values() if v.get("status") == "ACCEPTED"]
    rejected = [v for v in verdicts.values() if v.get("status") == "REJECTED"]
    inconclusive = [v for v in verdicts.values() if v.get("status") == "INCONCLUSIVE"]
    frontier_candidates = [
        {"id": v["id"], "track": v["track"], "tier": v["tier"], "mean_delta_pp": v.get("mean_delta_pp", 0.0), "retention_ratio": v.get("retention_ratio")}
        for v in sorted(accepted, key=lambda x: x.get("mean_delta_pp", 0.0), reverse=True)
    ]
    bench_results = [
        {
            "id": v["id"],
            "track": v["track"],
            "tier": v["tier"],
            "status": v["status"],
            "cand_reasoning_mean": v.get("cand_reasoning_mean"),
            "ctrl_reasoning_mean": v.get("ctrl_reasoning_mean"),
            "mean_delta_pp": v.get("mean_delta_pp"),
            "t_ci95_pp": v.get("t_ci95_pp"),
            "retention_ratio": v.get("retention_ratio"),
            "cpu_s": v.get("cpu_s"),
            "benchmark_617m": v.get("benchmark_617m"),
        }
        for v in verdicts.values()
    ]
    counters = registry.get("counters", {})
    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
    total_cpu_s = sum(float(v.get("cpu_s") or 0.0) for v in verdicts.values())
    throughput = (
        round(sum(int(v.get("completed_seeds") or 0) for v in verdicts.values()) / max(total_cpu_s / 60.0, 1e-6), 2)
        if total_cpu_s > 0
        else 0.0
    )

    dash: Dict[str, Any] = {
        "schema": "vincent-frontier-dashboard-v1",
        "updated_at_utc": now_iso,
        "status": status,
        "scope": "PUBLIC_SYNTHETIC_CPU_ONLY",
        "actual_model_modified": False,
        "separation": {
            "github_cpu_system": "Vincent Unified continuous research (15-min dispatch) -> vincent.frontier_autonomy",
            "databricks_system": "Claude research controller (isolated, untouched)",
            "databricks_calls_made": 0,
            "gpu_used": False,
            "paid_compute": False,
            "extra_expenditure_inr": 0,
        },
        "autonomy_classification": {
            "hypothesis_generation": "deterministic_evidence_driven_orchestration",
            "experiment_execution": "autonomous_pytorch_cpu_engine",
            "error_correction": "sandboxed_deterministic_rule",
            "external_ai_dependency": "none",
            "vincent_native_617m_intelligence_gain_claimed": False,
        },
        "hypotheses_generated": int(memory.get("generated_counter", len(hyps))),
        "experiments_queued": len(queued),
        "experiments_running": len(running),
        "experiments_completed": len(verdicts),
        "hypotheses_accepted": len(accepted),
        "hypotheses_rejected": len(rejected),
        "hypotheses_inconclusive": len(inconclusive),
        "frontier_candidates": frontier_candidates,
        "actual_benchmark_results": bench_results,
        "native_intelligence_improvements": {
            "actual_617m_latest_verified_run": 554421616622376,
            "actual_617m_latest_state": "REJECT_SCALE (0 exact generation, preserved from issue #8)",
            "public_proxy_accepted_count": len(accepted),
            "note": "Public synthetic wins do NOT imply actual 617M promotion without separate protected validation.",
        },
        "resources": {
            "cycles_completed": int(memory.get("cycles_completed", 0)),
            "consecutive_meaningful_cycles": int(memory.get("consecutive_meaningful_cycles", 0)),
            "cpu_hours_consumed": round(float(memory.get("cpu_hours_total", 0.0)), 6),
            "peak_ram_bytes": int(memory.get("peak_rss_bytes", 0)),
            "peak_ram_mib": round(int(memory.get("peak_rss_bytes", 0)) / (1024 ** 2), 2),
            "throughput_seeds_per_cpu_min": throughput,
            "runner_cpu_model": hw.get("cpu_model"),
            "runner_visible_cpus": hw.get("visible_cpus"),
            "runner_simd_flags": hw.get("simd_flags", []),
            "runner_mem_available_mib": round(hw.get("mem_available_bytes", 0) / (1024 ** 2), 1),
        },
        "deduplication": {
            "permanent_fingerprints": len(registry.get("entries", {})),
            "historical_campaigns_imported": len(registry.get("historical_imports", [])),
            "active_reservations": len(running),
            "duplicates_prevented": int(counters.get("duplicates_prevented", 0)),
            "semantic_duplicates_prevented": int(counters.get("semantic_duplicates_prevented", 0)),
            "replications_allowed": int(counters.get("replications_allowed", 0)),
            "followups_allowed": int(counters.get("followups_allowed", 0)),
            "reclaimed_interrupted": int(counters.get("reclaimed_interrupted", 0)),
        },
        "autonomous_error_corrections": len(memory.get("error_corrections", [])),
        "recent_error_corrections": memory.get("error_corrections", [])[-5:],
        "workflow_run_id": str(run_id),
        "commit_sha": str(commit_sha),
        "current_blockers": [
            "Private 617M Databricks execution remains strictly separated on Claude's controller (zero Databricks usage here).",
            "543.84M persistent coefficients are frozen INT8 buffers; reversible trainable conversion requires separate reviewed experiment.",
            "Public GitHub Actions runs synthetic/random-weight fixtures only (no private weights/data allowed in public CI).",
        ],
        "next_research_directions": [
            {"id": hid, "track": hyps[hid]["track"], "tier": hyps[hid]["tier"], "priority": hyps[hid].get("priority")}
            for hid in queued[:8]
        ],
    }

    lines: List[str] = [
        "# Vincent AI Autonomous Frontier Research Dashboard",
        "",
        f"- **Updated (UTC):** `{now_iso}`",
        f"- **Status:** `{status}` | **Scope:** `PUBLIC_SYNTHETIC_CPU_ONLY` (`actual_model: false`)",
        f"- **Workflow Run ID:** `{run_id}` | **Commit:** `{commit_sha}`",
        f"- **Cost:** INR 0 | **Databricks calls:** `0` | **GPU used:** `false` | **External AI dependency:** `none`",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Hypotheses generated | {dash['hypotheses_generated']} |",
        f"| Queued / Running / Completed | {dash['experiments_queued']} / {dash['experiments_running']} / {dash['experiments_completed']} |",
        f"| Accepted / Inconclusive / Rejected | {dash['hypotheses_accepted']} / {dash['hypotheses_inconclusive']} / {dash['hypotheses_rejected']} |",
        f"| Cycles completed (consecutive meaningful) | {dash['resources']['cycles_completed']} ({dash['resources']['consecutive_meaningful_cycles']}) |",
        f"| CPU hours consumed | {dash['resources']['cpu_hours_consumed']:.6f} |",
        f"| Peak RAM (MiB) | {dash['resources']['peak_ram_mib']} |",
        f"| Throughput (seeds/CPU-min) | {dash['resources']['throughput_seeds_per_cpu_min']} |",
        f"| Permanent fingerprints (historical imports) | {dash['deduplication']['permanent_fingerprints']} ({dash['deduplication']['historical_campaigns_imported']}) |",
        f"| Duplicates prevented (exact / semantic) | {dash['deduplication']['duplicates_prevented']} / {dash['deduplication']['semantic_duplicates_prevented']} |",
        f"| Interrupted leases reclaimed | {dash['deduplication']['reclaimed_interrupted']} |",
        f"| Autonomous error corrections (deterministic rules) | {dash['autonomous_error_corrections']} |",
        "",
        "## Hardware Admission",
        f"- CPU: `{hw.get('cpu_model')}` ({hw.get('visible_cpus')} vCPU), SIMD: `{','.join(hw.get('simd_flags', []))}`",
        f"- Available RAM: `{dash['resources']['runner_mem_available_mib']} MiB`, PyTorch: `{hw.get('torch_version')}`",
        "",
        "## Completed Benchmark Results",
        "",
        "| Experiment ID | Track | Tier | Status | Delta (pp) | 95% CI (pp) | Retention Ratio | CPU (s) |",
        "|---|---|---|---|---:|---|---:|---:|",
    ]
    for r in bench_results:
        ci = f"[{r['t_ci95_pp'][0]:+.2f}, {r['t_ci95_pp'][1]:+.2f}]" if r.get("t_ci95_pp") else "-"
        delta_v = 0.0 if r.get("mean_delta_pp") is None else float(r["mean_delta_pp"])
        ret_v = 1.0 if r.get("retention_ratio") is None else float(r["retention_ratio"])
        cpu_v = 0.0 if r.get("cpu_s") is None else float(r["cpu_s"])
        lines.append(
            f"| `{r['id']}` | `{r['track']}` | `{r['tier']}` | **{r['status']}** | {delta_v:+.2f} | {ci} | {ret_v:.3f} | {cpu_v:.2f} |"
        )
    lines += [
        "",
        "## Next Queued Research Directions",
        "",
    ]
    for item in dash["next_research_directions"]:
        lines.append(f"- `{item['id']}` (`{item['track']}` / `{item['tier']}`, priority {item['priority']:.2f})")
    lines += [
        "",
        "## Blockers & Separation",
        "",
    ]
    for b in dash["current_blockers"]:
        lines.append(f"- {b}")
    md = "\n".join(lines) + "\n"
    return dash, md
