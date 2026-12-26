"""GitHub-only native intelligence validation: 3-tier throughput + 5-seed replication.

Uses:
  - Vincent's actual 617,426,443-coefficient four-source candidate (storage-only
    Databricks Unity Catalog Volume read; ZERO Databricks compute).
  - Rights-cleared MIT-licensed dataset ``data/samples/ws_data_sample.jsonl``
    split cleanly into disjoint, domain-stratified ``train``, ``development``,
    ``retention``, and ``independent`` held-out panels (zero overlap).

Measures separately:
  - Tier 1 (``head``): exact frozen-prefix cached LM-head training.
  - Tier 2 (``fusion_blocks``): all 27 peers' branch_scale/router + final_norm + lm_head.
  - Tier 3 (``all_trainable``): all 73,586,059 trainable native parameters.

Evaluates 5-seed replication of ``baseline`` vs ``replay_l2`` vs
``replay_nullspace`` vs ``nullspace`` at ``lr=0.001, steps=64`` (directly
testing the root-cause repair of trial ``7a6b5f1e797251e6``), runs the
statistical ``readiness()`` gate, evaluates the winning zero-forgetting
candidate on the unseen ``independent`` panel, and persists the isolated
trained delta privately to Databricks Volume storage only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vincent.optimization_engine.databricks_storage import (
    DEFAULT_CANDIDATE_VOLUME,
    EXPECTED_TOTAL_COEFFICIENTS,
    PINNED_CANDIDATE_MANIFEST_SHA256,
    DatabricksVolumeStorageClient,
)
from vincent.optimization_engine.native_frontier import NativeQueue, digest
from vincent.optimization_engine.resident_native import ResidentNativeSession

REPO_ROOT = Path(__file__).resolve().parents[1]
WS_DATA_PATH = REPO_ROOT / "data" / "samples" / "ws_data_sample.jsonl"
STATE_VOLUME_DIR = "/Volumes/workspace/default/vincent_checkpoint_sync/_native_frontier_state"
CANDIDATE_OUT_VOLUME_DIR = "/Volumes/workspace/default/vincent_checkpoint_sync/_native_frontier_candidates"


def build_stratified_mit_panels(
    tokenizer: Any,
    vocab_size: int,
    max_seq_len: int,
    *,
    per_domain_train: int = 4,
    per_domain_eval: int = 2,
) -> tuple[Dict[str, List[List[int]]], Dict[str, Any]]:
    """Build disjoint, domain-stratified 4 panels from MIT-licensed ws_data_sample.jsonl."""
    by_domain: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with WS_DATA_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            if obj.get("provenance", {}).get("source_license") != "MIT":
                continue
            by_domain[obj.get("domain", "other")].append(obj)

    panels: Dict[str, List[List[int]]] = {
        "train": [],
        "development": [],
        "retention": [],
        "independent": [],
    }
    seen_seqs = set()
    domain_counts: Dict[str, Dict[str, int]] = {}
    cap_len = min(max_seq_len, 128)

    for dom in sorted(by_domain.keys()):
        items = by_domain[dom]
        # Deterministic ordering by content_hash.
        items.sort(key=lambda o: str(o.get("provenance", {}).get("content_hash", o.get("id", ""))))
        encoded: List[List[int]] = []
        for o in items:
            text = f"{o.get('prompt', '').strip()}\n{o.get('response', '').strip()}"
            ids = [int(i) for i in tokenizer.encode(text) if 0 <= int(i) < vocab_size][:cap_len]
            if len(ids) < 4:
                continue
            key = tuple(ids)
            if key in seen_seqs:
                continue
            seen_seqs.add(key)
            encoded.append(ids)

        n_tr = per_domain_train
        n_ev = per_domain_eval
        need = n_tr + 3 * n_ev
        if len(encoded) < need:
            continue
        panels["train"].extend(encoded[:n_tr])
        panels["development"].extend(encoded[n_tr : n_tr + n_ev])
        panels["retention"].extend(encoded[n_tr + n_ev : n_tr + 2 * n_ev])
        panels["independent"].extend(encoded[n_tr + 2 * n_ev : n_tr + 3 * n_ev])
        domain_counts[dom] = {"train": n_tr, "development": n_ev, "retention": n_ev, "independent": n_ev}

    if any(not v for v in panels.values()):
        raise ValueError("One or more stratified MIT panels are empty")

    panel_sha = hashlib.sha256(
        json.dumps(panels, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return panels, {"panel_sha256": panel_sha, "domains": domain_counts, "license": "MIT", "source": "data/samples/ws_data_sample.jsonl"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--volume-path", default=DEFAULT_CANDIDATE_VOLUME)
    p.add_argument("--manifest-sha", default=PINNED_CANDIDATE_MANIFEST_SHA256)
    p.add_argument("--cpu-threads", type=int, default=os.cpu_count() or 4)
    p.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID", "local"))
    p.add_argument("--receipt-out", type=Path, default=None)
    a = p.parse_args()

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="vincent_v4_") as td:
        work = Path(td)
        ckpt_dir = work / "candidate"
        state_db = work / "native_frontier_v4.db"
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

        # --- 1) 5-seed replication & retention repair study (fixes trial 7a6b5f1e797251e6) ---
        identity = digest(["github-native-frontier-v4-mit", a.manifest_sha, panel_meta["panel_sha256"]])
        q = NativeQueue(state_db, identity)
        methods_to_compare = ("baseline", "nullspace", "replay_l2", "replay_nullspace", "combo")
        seeds = (0, 1, 2, 3, 4)
        replication_summary: Dict[str, Any] = {}
        best_method_cfg = None
        best_method_score = (-1, -1.0)  # (retention_ok, mean_dev_acc_delta)

        for method in methods_to_compare:
            trial_rows = []
            for seed in seeds:
                cfg = {
                    "lr": 0.001,
                    "steps": 64,
                    "scope": "head",
                    "seed": seed,
                    "method": method,
                    "track": "reasoning",
                }
                k = q.submit(cfg, f"v4-mit-replication-{method}")
                q.claim(worker_id=f"gh-{a.run_id}")
                rec = session.run_head_trial(cfg)
                q.finish(k, rec)
                trial_rows.append(rec)

            base_cfg = {"lr": 0.001, "steps": 64, "scope": "head", "seed": 0, "method": method, "track": "reasoning"}
            rd = q.readiness(base_cfg, min_replicates=5, min_effect_size=0.0, require_positive_ci=False, free_cpu_available=True)
            avg_ce_drop = sum(r["dev_ce_before"] - r["dev_ce_after"] for r in trial_rows) / len(trial_rows)
            avg_ret_drop = sum(r["retention_ce_before"] - r["retention_ce_after"] for r in trial_rows) / len(trial_rows)
            total_forget = sum(int(r["forgetting_count"]) for r in trial_rows)
            avg_ms = sum(float(r["elapsed_seconds"]) for r in trial_rows) / len(trial_rows) * 1000.0
            passes = sum(1 for r in trial_rows if r["status"] == "PASS")
            replication_summary[method] = {
                "passes": passes,
                "total_seeds": len(seeds),
                "total_forgetting": total_forget,
                "mean_dev_acc_delta": rd["mean_dev_acc_delta"],
                "ci95_low": rd["ci95_low"],
                "ci95_high": rd["ci95_high"],
                "cohens_d": rd["cohens_d"],
                "mean_dev_ce_drop": round(avg_ce_drop, 6),
                "mean_ret_ce_drop": round(avg_ret_drop, 6),
                "avg_ms": round(avg_ms, 3),
                "readiness_status": rd["status"],
                "retention_ok": rd["retention_ok"],
            }
            score = (1 if rd["retention_ok"] else 0, float(rd["mean_dev_acc_delta"]))
            if score > best_method_score:
                best_method_score = score
                best_method_cfg = base_cfg

        # --- 2) Independent unseen validation + isolated candidate persistence ---
        ind_receipt: Any = "NOT_OPENED"
        saved_remote_candidate = None
        if best_method_cfg is not None:
            final_rec = session.run_head_trial(
                best_method_cfg,
                candidate_out_dir=cand_out,
                open_independent=True,
                verify_manifest_integrity=True,
            )
            ind_receipt = {
                "method": best_method_cfg["method"],
                "dev_accuracy_delta": round(final_rec["dev_accuracy_delta"], 6),
                "dev_ce_before": round(final_rec["dev_ce_before"], 6),
                "dev_ce_after": round(final_rec["dev_ce_after"], 6),
                "retention_ce_before": round(final_rec["retention_ce_before"], 6),
                "retention_ce_after": round(final_rec["retention_ce_after"], 6),
                "forgetting_count": final_rec["forgetting_count"],
                "independent_validation": final_rec["independent_validation"],
            }
            if (cand_out / "trainable_delta.pt").is_file():
                remote_dir = f"{CANDIDATE_OUT_VOLUME_DIR}/gh_v4_{a.run_id}"
                storage.upload_file(cand_out / "trainable_delta.pt", f"{remote_dir}/trainable_delta.pt")
                storage.upload_file(cand_out / "candidate_manifest.json", f"{remote_dir}/candidate_manifest.json")
                saved_remote_candidate = remote_dir
                q.record_training_run(best_method_cfg, a.manifest_sha, final_rec, candidate_dir=remote_dir)

        # --- 3) Separate 3-tier native throughput measurement ---
        # Tier 1: head (exact frozen-prefix cache, 64 steps)
        t_head = session.run_trial({"lr": 0.0005, "steps": 64, "scope": "head", "seed": 42, "method": "replay_l2", "track": "adaptive_fusion"})
        # Tier 2: fusion_blocks (27 peers' branch_scale + router + final_norm + lm_head, 2 steps)
        t_fusion = session.run_trial({"lr": 0.0005, "steps": 2, "scope": "fusion_blocks", "seed": 42, "method": "replay_l2", "track": "adaptive_fusion"})
        # Tier 3: all_trainable (all 73,586,059 trainable params, 2 steps)
        t_full = session.run_trial({"lr": 0.0005, "steps": 2, "scope": "all_trainable", "seed": 42, "method": "baseline", "track": "neural_interference"})

        tier_benchmarks = {
            "tier1_head_cached": {
                "scope": "head",
                "steps": 64,
                "parameter_count_trained": t_head["parameter_count_trained"],
                "elapsed_seconds": round(t_head["elapsed_seconds"], 4),
                "projected_per_15m_exec": round(900.0 / max(t_head["elapsed_seconds"], 1e-6), 1),
                "parity_max_abs_err": session.parity_max_abs_err,
            },
            "tier2_fusion_blocks": {
                "scope": "fusion_blocks",
                "steps": 2,
                "parameter_count_trained": t_fusion["parameter_count_trained"],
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
                "elapsed_seconds": round(t_full["elapsed_seconds"], 4),
                "projected_per_15m_exec": round(900.0 / max(t_full["elapsed_seconds"], 1e-6), 1),
                "dev_ce_before": round(t_full["dev_ce_before"], 6),
                "dev_ce_after": round(t_full["dev_ce_after"], 6),
                "forgetting_count": t_full["forgetting_count"],
            },
        }

        storage.upload_file(state_db, f"{STATE_VOLUME_DIR}/native_frontier_v4.db", overwrite=True)

        receipt = {
            "schema": "vincent-native-intelligence-v4",
            "run_id": a.run_id,
            "actual_model": True,
            "databricks_compute_used": False,
            "gpu_used": False,
            "cost_inr": 0,
            "promotion_allowed": False,
            "coefficient_total": EXPECTED_TOTAL_COEFFICIENTS,
            "manifest_sha256": dl_receipt["manifest_sha256"],
            "parity_max_abs_err": session.parity_max_abs_err,
            "panel_meta": panel_meta,
            "session_timings": session.timings,
            "replication_5seed_study": replication_summary,
            "winning_candidate_validation": ind_receipt,
            "isolated_candidate_volume_dir": saved_remote_candidate,
            "three_tier_native_benchmarks": tier_benchmarks,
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
