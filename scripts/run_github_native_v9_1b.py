"""Vincent AI V9: Permanent Zero-Forgetting Autonomous 1.02B Runner.

Resumes persistent research memory & cursor from Databricks Unity Catalog Volumes
(`_native_frontier_v8_1b` -> `_native_frontier_v9_1b`), runs full-network joint
updates (`590/590` tensors, `1,020,640,923` params, `0` frozen) with V9
margin-aware adaptive trust-region protection, evaluates native vs static/random
hypothesis generators on actual experimental outcomes, and saves atomic state.
Adaptive utilization repeats recorded cycles until the deadline reserve so
the full 15-minute slot is productively used.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_github_native_intelligence_v4 import build_stratified_mit_panels
from vincent.optimization_engine.databricks_storage import (
    DEFAULT_CANDIDATE_VOLUME,
    PINNED_CANDIDATE_MANIFEST_SHA256,
    DatabricksVolumeStorageClient,
)
from vincent.optimization_engine.v7_one_billion import (
    V7_DEFAULT_D_FF,
    V7_DEFAULT_D_REASON,
    V7_DEFAULT_NUM_BLOCKS,
    V7_V6_RUN_ID,
    AdafactorFactoredOptimizer,
    SingleWriterLease,
    V7CheckpointManager,
    V7RetentionProtector,
    build_v7_one_billion_model,
    current_rss_mb,
    detect_cpu_profile,
    evaluate_model_panel,
)
from vincent.optimization_engine.v8_self_improving import ResearchExperienceMemory
from vincent.optimization_engine.v9_autonomous_intelligence import (
    V9_SCHEMA,
    plan_adaptive_utilization,
    run_v9_autonomous_cycle,
)

V6_VOLUME_DIR = "/Volumes/workspace/default/vincent_checkpoint_sync/_native_frontier_candidates/gh_v6_52003454702"
V8_STATE_VOLUME_DIR = "/Volumes/workspace/default/vincent_checkpoint_sync/_native_frontier_v8_1b"
V9_STATE_VOLUME_DIR = "/Volumes/workspace/default/vincent_checkpoint_sync/_native_frontier_v9_1b"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--volume-path", default=DEFAULT_CANDIDATE_VOLUME)
    p.add_argument("--manifest-sha", default=PINNED_CANDIDATE_MANIFEST_SHA256)
    p.add_argument("--local-ckpt-dir", type=Path, default=None)
    p.add_argument("--local-v6-delta", type=Path, default=None)
    p.add_argument("--cycles", type=int, default=1, help="Minimum cycles; adaptive mode adds more to fill the slot")
    p.add_argument("--adaptive-utilization", action="store_true", default=True)
    p.add_argument("--no-adaptive-utilization", dest="adaptive_utilization", action="store_false")
    p.add_argument("--max-cycles", type=int, default=16)
    p.add_argument("--reserve-seconds", type=int, default=60, help="Time kept for checkpoint save/upload")
    p.add_argument("--steps-per-cycle", type=int, default=2)
    p.add_argument("--base-lr", type=float, default=1e-6)
    p.add_argument("--max-candidates-score", type=int, default=6)
    p.add_argument("--d-reason", type=int, default=V7_DEFAULT_D_REASON)
    p.add_argument("--d-ff", type=int, default=V7_DEFAULT_D_FF)
    p.add_argument("--num-blocks", type=int, default=V7_DEFAULT_NUM_BLOCKS)
    p.add_argument("--cpu-threads", type=int, default=os.cpu_count() or 4)
    p.add_argument("--deadline-seconds", type=int, default=780)
    p.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID", "local"))
    p.add_argument("--save-state-to-volume", action="store_true")
    p.add_argument("--receipt-out", type=Path, default=None)
    a = p.parse_args()

    import torch
    from vincent.neural_fusion.vincent_native.architecture import load_vincent_checkpoint

    t0 = time.perf_counter()
    deadline_ts = time.time() + max(60, int(a.deadline_seconds))
    torch.set_num_threads(max(1, min(int(a.cpu_threads), os.cpu_count() or 1)))
    torch.manual_seed(261227)
    random.seed(261227)

    cpu_profile = detect_cpu_profile()
    storage = None
    with tempfile.TemporaryDirectory(prefix="vincent_v9_") as td:
        work = Path(td)
        state_dir = work / "v9_state"
        state_dir.mkdir(parents=True, exist_ok=True)
        mem_path = state_dir / "research_memory.json"
        lease = SingleWriterLease(state_dir / "writer_lease.json", owner_id=f"v9-{a.run_id}")
        lease.acquire()
        try:
            if a.local_ckpt_dir is not None:
                ckpt_dir = a.local_ckpt_dir
                dl_receipt: Dict[str, Any] = {"source": "local_verified", "manifest_sha256": a.manifest_sha}
            else:
                storage = DatabricksVolumeStorageClient.from_env()
                ckpt_dir = work / "candidate"
                dl_receipt = storage.download_candidate_checkpoint(
                    ckpt_dir,
                    volume_path=a.volume_path,
                    expected_manifest_sha256=a.manifest_sha,
                )

            v6_delta_path = a.local_v6_delta
            if v6_delta_path is None:
                if storage is None:
                    storage = DatabricksVolumeStorageClient.from_env()
                v6_dir = work / "v6_delta"
                v6_dir.mkdir(parents=True, exist_ok=True)
                storage.download_file(f"{V6_VOLUME_DIR}/candidate_manifest.json", v6_dir / "candidate_manifest.json")
                v6_man = json.loads((v6_dir / "candidate_manifest.json").read_text(encoding="utf-8"))
                storage.download_file(
                    f"{V6_VOLUME_DIR}/trainable_delta.pt",
                    v6_dir / "trainable_delta.pt",
                    expected_sha256=v6_man["weights_sha256"],
                )
                v6_delta_path = v6_dir / "trainable_delta.pt"

            resumed_from = None
            cursor = 0
            if a.save_state_to_volume:
                if storage is None:
                    storage = DatabricksVolumeStorageClient.from_env()
                # Prefer V9 state; seamlessly inherit V8 memory on first V9 run.
                for label, vdir in (("v9", V9_STATE_VOLUME_DIR), ("v8", V8_STATE_VOLUME_DIR)):
                    if storage.download_file_if_exists(f"{vdir}/research_memory.json", mem_path):
                        resumed_from = label
                        ptr_path = state_dir / "remote_latest.json"
                        if storage.download_file_if_exists(f"{vdir}/latest-research.json", ptr_path):
                            try:
                                cursor = int(json.loads(ptr_path.read_text(encoding="utf-8")).get("training_cursor", 0))
                            except (json.JSONDecodeError, ValueError):
                                cursor = 0
                        break

            memory = ResearchExperienceMemory.load(mem_path)

            t_load = time.perf_counter()
            base_model, tokenizer, _ = load_vincent_checkpoint(ckpt_dir)
            load_seconds = round(time.perf_counter() - t_load, 4)

            cfg_meta = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
            panels, panel_meta = build_stratified_mit_panels(
                tokenizer,
                int(cfg_meta["vocab_size"]),
                int(cfg_meta["max_seq_len"]),
                per_domain_train=4,
                per_domain_eval=2,
            )
            sample_ids = torch.tensor([panels["development"][0]], dtype=torch.long)

            t_build = time.perf_counter()
            v7_model, build_report = build_v7_one_billion_model(
                base_model,
                parent_manifest_sha=a.manifest_sha,
                v6_delta_path=v6_delta_path,
                d_reason=a.d_reason,
                d_ff=a.d_ff,
                num_blocks=a.num_blocks,
                use_activation_checkpointing=True,
                seed=261226,
                sample_ids=sample_ids,
            )
            build_seconds = round(time.perf_counter() - t_build, 4)
            audit = build_report["parameter_audit"]

            protector = V7RetentionProtector(kl_weight=8.0, margin_weight=16.0, margin_ratio=0.95)
            ret_ref = protector.capture_references(v7_model, panels["retention"])
            dev_before = evaluate_model_panel(v7_model, panels["development"])
            dev_before.pop("bits", None)

            opt = AdafactorFactoredOptimizer(v7_model.parameters(), lr=a.base_lr)
            est_opt_mb = round(opt.estimate_state_bytes() / (1024 * 1024), 2)

            # Adaptive utilization: keep running recorded experiment cycles
            # until the deadline reserve, sized by measured cycle duration,
            # so an early-finishing cycle never wastes the 15-minute slot.
            cycles: List[Dict[str, Any]] = []
            utilization_plans: List[Dict[str, Any]] = []
            min_cycles = max(1, int(a.cycles))
            max_cycles = max(min_cycles, int(a.max_cycles)) if a.adaptive_utilization else min_cycles
            measured_cycle_seconds = None
            ci = 0
            while ci < max_cycles:
                if ci < min_cycles:
                    plan = {
                        "run": True,
                        "steps_per_cycle": a.steps_per_cycle,
                        "max_candidates_score": a.max_candidates_score,
                        "reason": "minimum_cycle",
                    }
                else:
                    plan = plan_adaptive_utilization(
                        remaining_seconds=deadline_ts - time.time(),
                        measured_cycle_seconds=measured_cycle_seconds,
                        reserve_seconds=float(a.reserve_seconds),
                        base_steps=a.steps_per_cycle,
                        base_candidates=a.max_candidates_score,
                    )
                utilization_plans.append(plan)
                if not plan.get("run"):
                    break
                cycle_deadline = deadline_ts - float(a.reserve_seconds) if ci >= min_cycles else deadline_ts
                t_cycle = time.perf_counter()
                crec = run_v9_autonomous_cycle(
                    v7_model,
                    opt,
                    tokenizer,
                    panels,
                    protector,
                    memory,
                    run_id=f"{a.run_id}-c{ci + 1}",
                    cursor=cursor,
                    base_lr=a.base_lr,
                    max_candidates_score=int(plan["max_candidates_score"]),
                    deadline_ts=cycle_deadline,
                    steps_per_cycle=int(plan["steps_per_cycle"]),
                )
                measured_cycle_seconds = time.perf_counter() - t_cycle
                crec["utilization_plan"] = plan
                cycles.append(crec)
                cursor = int(crec["cursor_after"])
                ci += 1

            dev_after = evaluate_model_panel(v7_model, panels["development"])
            dev_after.pop("bits", None)

            mem_sha = memory.save_atomic(mem_path)
            ckpt_mgr = V7CheckpointManager(state_dir)
            version_id = f"v9_{a.run_id}_step{opt.step_count}"
            snap_meta = ckpt_mgr.save_state_snapshot(
                version_id,
                optimizer_state=opt.state_dict(),
                training_cursor=cursor,
                step_count=opt.step_count,
                model_version=v7_model.model_version,
                parameter_audit=audit,
                metrics={
                    "dev_before": dev_before,
                    "dev_after": dev_after,
                    "last_outcome": cycles[-1]["outcome"] if cycles else "NONE",
                    "last_forgetting_count": cycles[-1]["retention_after"]["forgetting_count"] if cycles else None,
                },
                mark_good=any(c.get("outcome") == "PASS" for c in cycles),
            )
            recovered = ckpt_mgr.load_with_rollback()
            restore_verified = recovered["version_id"] == version_id

            uploaded: List[str] = []
            if a.save_state_to_volume:
                if storage is None:
                    storage = DatabricksVolumeStorageClient.from_env()
                storage.upload_file(mem_path, f"{V9_STATE_VOLUME_DIR}/research_memory.json", overwrite=True)
                man_vol = f"{V9_STATE_VOLUME_DIR}/versions/{version_id}/v7_checkpoint_manifest.json"
                storage.upload_json_atomic(snap_meta, man_vol)
                storage.upload_json_atomic(
                    {
                        "version_id": version_id,
                        "manifest_sha256": snap_meta["manifest_sha256"],
                        "research_memory_sha256": mem_sha,
                        "step_count": opt.step_count,
                        "training_cursor": cursor,
                        "run_id": a.run_id,
                    },
                    f"{V9_STATE_VOLUME_DIR}/latest-research.json",
                )
                uploaded.extend([f"{V9_STATE_VOLUME_DIR}/research_memory.json", man_vol])

            receipt = {
                "schema": V9_SCHEMA,
                "run_id": a.run_id,
                "actual_model": True,
                "external_ai_used": False,
                "gpu_used": False,
                "databricks_compute_used": False,
                "cost_inr": 0,
                "promotion_allowed": False,
                "resumed_from_volume": resumed_from,
                "cpu_profile": cpu_profile,
                "download_receipt": dl_receipt,
                "model_load_seconds": load_seconds,
                "v7_build_seconds": build_seconds,
                "parameter_audit": audit,
                "v6_delta": build_report["v6_delta"],
                "v6_run_id": V7_V6_RUN_ID,
                "retention_reference": ret_ref,
                "optimizer": {
                    "name": "AdafactorFactoredOptimizer",
                    "registry_id": "OPT-029",
                    "estimated_state_mb": est_opt_mb,
                    "steps_completed": opt.step_count,
                    "final_lr": opt.lr,
                },
                "panel_meta": panel_meta,
                "evaluation": {"dev_before": dev_before, "dev_after": dev_after},
                "cycles": cycles,
                "adaptive_utilization": {
                    "enabled": bool(a.adaptive_utilization),
                    "cycles_executed": len(cycles),
                    "experiments_executed": len(cycles),
                    "deadline_seconds": int(a.deadline_seconds),
                    "reserve_seconds": int(a.reserve_seconds),
                    "elapsed_before_save_seconds": round(time.perf_counter() - t0, 3),
                    "utilization_ratio": round(
                        min(1.0, (time.perf_counter() - t0) / max(1, int(a.deadline_seconds))), 4
                    ),
                    "plans": utilization_plans,
                },
                "checkpoint_recovery": {
                    "version_id": version_id,
                    "manifest_sha256": snap_meta["manifest_sha256"],
                    "research_memory_sha256": mem_sha,
                    "restore_verified": restore_verified,
                    "uploaded_to_volume": uploaded,
                },
                "peak_rss_mb": current_rss_mb(),
                "total_elapsed_seconds": round(time.perf_counter() - t0, 3),
            }
            text = json.dumps(receipt, indent=2, sort_keys=True)
            if a.receipt_out:
                a.receipt_out.parent.mkdir(parents=True, exist_ok=True)
                a.receipt_out.write_text(text + "\n", encoding="utf-8")
            print(text)
        finally:
            lease.release()


if __name__ == "__main__":
    main()
