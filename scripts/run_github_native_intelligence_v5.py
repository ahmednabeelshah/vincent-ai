"""Vincent AI V5: Verified 73.59M trainability, 3-tier progressive unfreezing, and PCGrad zero-forgetting.

Runs strictly on GitHub Actions CPU with Databricks Unity Catalog Volumes as
private read/write storage ONLY (ZERO Databricks compute, ZERO GPU, INR 0).
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_github_native_intelligence_v4 import (
    CANDIDATE_OUT_VOLUME_DIR,
    STATE_VOLUME_DIR,
    build_stratified_mit_panels,
)
from vincent.optimization_engine.databricks_storage import (
    DEFAULT_CANDIDATE_VOLUME,
    EXPECTED_FROZEN_COEFFICIENTS,
    EXPECTED_TOTAL_COEFFICIENTS,
    EXPECTED_TRAINABLE_COEFFICIENTS,
    PINNED_CANDIDATE_MANIFEST_SHA256,
    DatabricksVolumeStorageClient,
)
from vincent.optimization_engine.native_frontier import NativeQueue, digest
from vincent.optimization_engine.resident_native import ResidentNativeSession


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--volume-path", default=DEFAULT_CANDIDATE_VOLUME)
    p.add_argument("--manifest-sha", default=PINNED_CANDIDATE_MANIFEST_SHA256)
    p.add_argument("--cpu-threads", type=int, default=os.cpu_count() or 4)
    p.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID", "local"))
    p.add_argument("--receipt-out", type=Path, default=None)
    a = p.parse_args()

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="vincent_v5_") as td:
        work = Path(td)
        ckpt_dir = work / "candidate"
        state_db = work / "native_frontier_v5.db"
        cand_out = work / "isolated_candidate"

        storage = DatabricksVolumeStorageClient.from_env()
        dl_receipt = storage.download_candidate_checkpoint(
            ckpt_dir,
            volume_path=a.volume_path,
            expected_manifest_sha256=a.manifest_sha,
        )

        from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer

        tokenizer = VincentNeutralTokenizer.load(ckpt_dir / "tokenizer.json")
        cfg_meta = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
        vocab_size = int(cfg_meta["vocab_size"])
        max_seq_len = int(cfg_meta["max_seq_len"])
        panels, panel_meta = build_stratified_mit_panels(tokenizer, vocab_size, max_seq_len)

        session = ResidentNativeSession(
            ckpt_dir,
            a.manifest_sha,
            panels,
            cpu_threads=a.cpu_threads,
            max_nullspace_rank=16,
        )

        trainability_audit = {
            "manifest_total_coefficients": EXPECTED_TOTAL_COEFFICIENTS,
            "manifest_trainable_expected": EXPECTED_TRAINABLE_COEFFICIENTS,
            "manifest_frozen_expected": EXPECTED_FROZEN_COEFFICIENTS,
            "model_trainable_at_load": session.model_trainable_count,
            "model_total_param_elements": session.model_total_param_elements,
            "trainable_manifest_match": session.trainable_manifest_match,
            "parity_max_abs_err": session.parity_max_abs_err,
        }

        # --- 1) Progressive unfreezing 3-tier benchmark (BEFORE any candidate save!) ---
        t_head = session.run_trial(
            {"lr": 0.0005, "steps": 64, "scope": "head", "seed": 42, "method": "pcgrad_replay", "track": "adaptive_fusion"}
        )
        t_fusion = session.run_trial(
            {"lr": 0.0005, "steps": 2, "scope": "fusion_blocks", "seed": 42, "method": "replay_l2", "track": "adaptive_fusion"}
        )
        t_full = session.run_trial(
            {"lr": 0.0005, "steps": 2, "scope": "all_trainable", "seed": 42, "method": "baseline", "track": "neural_interference"}
        )

        tier_benchmarks = {
            "tier1_head_cached": {
                "scope": "head",
                "steps": 64,
                "parameter_count_trained": t_head["parameter_count_trained"],
                "param_l2_delta": round(float(t_head["param_l2_delta"]), 6),
                "conflicts_resolved": int(t_head.get("conflicts_resolved", 0)),
                "elapsed_seconds": round(t_head["elapsed_seconds"], 4),
                "projected_per_15m_exec": round(900.0 / max(t_head["elapsed_seconds"], 1e-6), 1),
                "dev_ce_before": round(t_head["dev_ce_before"], 6),
                "dev_ce_after": round(t_head["dev_ce_after"], 6),
                "forgetting_count": t_head["forgetting_count"],
                "parity_max_abs_err": session.parity_max_abs_err,
            },
            "tier2_fusion_blocks": {
                "scope": "fusion_blocks",
                "steps": 2,
                "parameter_count_trained": t_fusion["parameter_count_trained"],
                "tensor_count_selected": t_fusion["tensor_count_selected"],
                "tensors_with_nonzero_grad": t_fusion["tensors_with_nonzero_grad"],
                "tensors_changed": t_fusion["tensors_changed"],
                "param_l2_delta": t_fusion["param_l2_delta"],
                "elapsed_seconds": round(t_fusion["elapsed_seconds"], 4),
                "projected_per_15m_exec": round(900.0 / max(t_fusion["elapsed_seconds"], 1e-6), 1),
                "dev_ce_before": round(t_fusion["dev_ce_before"], 6),
                "dev_ce_after": round(t_fusion["dev_ce_after"], 6),
                "forgetting_count": t_fusion["forgetting_count"],
            },
            "tier3_all_trainable": {
                "scope": "all_trainable",
                "steps": 2,
                "parameter_count_trained": t_full["parameter_count_trained"],
                "tensor_count_selected": t_full["tensor_count_selected"],
                "tensors_with_nonzero_grad": t_full["tensors_with_nonzero_grad"],
                "tensors_changed": t_full["tensors_changed"],
                "param_l2_delta": t_full["param_l2_delta"],
                "elapsed_seconds": round(t_full["elapsed_seconds"], 4),
                "projected_per_15m_exec": round(900.0 / max(t_full["elapsed_seconds"], 1e-6), 1),
                "dev_ce_before": round(t_full["dev_ce_before"], 6),
                "dev_ce_after": round(t_full["dev_ce_after"], 6),
                "forgetting_count": t_full["forgetting_count"],
            },
        }

        # --- 2) 5-seed zero-forgetting PCGrad & replay sweep on MIT 8-domain panels ---
        identity = digest(["github-native-frontier-v5-mit", a.manifest_sha, panel_meta["panel_sha256"]])
        q = NativeQueue(state_db, identity)
        methods = ("baseline", "replay_l2", "replay_nullspace", "pcgrad_replay")
        lrs = (1e-4, 2e-4, 5e-4)
        seeds = (0, 1, 2, 3, 4)

        sweep_summary: Dict[str, Any] = {}
        best_cfg = None
        best_rank = (-1, -1, -1.0)  # (zero_forget_all5, passes, mean_dev_acc_delta)

        for method in methods:
            for lr in lrs:
                label = f"{method}_lr{lr:g}"
                rows: List[Dict[str, Any]] = []
                for seed in seeds:
                    cfg = {
                        "lr": lr,
                        "steps": 64,
                        "scope": "head",
                        "seed": seed,
                        "method": method,
                        "track": "neural_interference" if method != "baseline" else "reasoning",
                    }
                    k = q.submit(cfg, f"v5-sweep-{method}")
                    q.claim(worker_id=f"gh-{a.run_id}")
                    rec = session.run_head_trial(cfg)
                    q.finish(k, rec)
                    rows.append(rec)

                base_cfg = {
                    "lr": lr,
                    "steps": 64,
                    "scope": "head",
                    "seed": 0,
                    "method": method,
                    "track": "neural_interference" if method != "baseline" else "reasoning",
                }
                rd = q.readiness(base_cfg, min_replicates=5, min_effect_size=0.0, free_cpu_available=True)
                total_forget = sum(int(r["forgetting_count"]) for r in rows)
                passes = sum(1 for r in rows if r["status"] == "PASS")
                avg_ce_drop = sum(r["dev_ce_before"] - r["dev_ce_after"] for r in rows) / len(rows)
                avg_ret_drop = sum(r["retention_ce_before"] - r["retention_ce_after"] for r in rows) / len(rows)
                avg_conflicts = sum(int(r.get("conflicts_resolved", 0)) for r in rows) / len(rows)
                sweep_summary[label] = {
                    "method": method,
                    "lr": lr,
                    "passes": passes,
                    "total_seeds": len(seeds),
                    "total_forgetting": total_forget,
                    "mean_dev_acc_delta": rd["mean_dev_acc_delta"],
                    "ci95_low": rd["ci95_low"],
                    "ci95_high": rd["ci95_high"],
                    "cohens_d": rd["cohens_d"],
                    "mean_dev_ce_drop": round(avg_ce_drop, 6),
                    "mean_ret_ce_drop": round(avg_ret_drop, 6),
                    "avg_conflicts_resolved": round(avg_conflicts, 2),
                    "readiness_status": rd["status"],
                }
                rank = (1 if total_forget == 0 else 0, passes, float(rd["mean_dev_acc_delta"]))
                if rank > best_rank:
                    best_rank = rank
                    best_cfg = base_cfg

        # --- 3) Independent unseen validation + isolated candidate save ---
        saved_remote_candidate = None
        ind_receipt: Any = "NOT_OPENED"
        if best_cfg is not None:
            final_rec = session.run_head_trial(
                best_cfg,
                candidate_out_dir=cand_out,
                open_independent=True,
                verify_manifest_integrity=True,
            )
            ind_receipt = {
                "method": best_cfg["method"],
                "lr": best_cfg["lr"],
                "status": final_rec["status"],
                "dev_accuracy_delta": round(final_rec["dev_accuracy_delta"], 6),
                "dev_ce_before": round(final_rec["dev_ce_before"], 6),
                "dev_ce_after": round(final_rec["dev_ce_after"], 6),
                "retention_ce_before": round(final_rec["retention_ce_before"], 6),
                "retention_ce_after": round(final_rec["retention_ce_after"], 6),
                "forgetting_count": final_rec["forgetting_count"],
                "independent_validation": final_rec["independent_validation"],
                "model_trainable_after_save": sum(
                    int(p.numel()) for p in session.model.parameters() if p.requires_grad
                ),
            }
            if (cand_out / "trainable_delta.pt").is_file():
                remote_dir = f"{CANDIDATE_OUT_VOLUME_DIR}/gh_v5_{a.run_id}"
                storage.upload_file(cand_out / "trainable_delta.pt", f"{remote_dir}/trainable_delta.pt")
                storage.upload_file(cand_out / "candidate_manifest.json", f"{remote_dir}/candidate_manifest.json")
                saved_remote_candidate = remote_dir
                q.record_training_run(best_cfg, a.manifest_sha, final_rec, candidate_dir=remote_dir)

        storage.upload_file(state_db, f"{STATE_VOLUME_DIR}/native_frontier_v5.db", overwrite=True)

        receipt = {
            "schema": "vincent-native-intelligence-v5",
            "run_id": a.run_id,
            "actual_model": True,
            "databricks_compute_used": False,
            "gpu_used": False,
            "cost_inr": 0,
            "promotion_allowed": False,
            "manifest_sha256": dl_receipt["manifest_sha256"],
            "trainability_audit": trainability_audit,
            "panel_meta": panel_meta,
            "session_timings": session.timings,
            "three_tier_native_benchmarks": tier_benchmarks,
            "pcgrad_replay_5seed_sweep": sweep_summary,
            "winning_candidate_validation": ind_receipt,
            "isolated_candidate_volume_dir": saved_remote_candidate,
            "queue_summary": q.summary(),
            "memory_summary": q.memory_summary(),
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
            "total_elapsed_seconds": round(time.perf_counter() - t0, 3),
        }
        text = json.dumps(receipt, indent=2, sort_keys=True)
        if a.receipt_out:
            a.receipt_out.parent.mkdir(parents=True, exist_ok=True)
            a.receipt_out.write_text(text + "\n", encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
