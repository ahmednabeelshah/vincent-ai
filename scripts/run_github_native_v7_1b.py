"""Vincent AI V7: One-Billion-Parameter Full-Network Training Runner.

Expands the verified four-source 617,426,443-parameter model (+ compatible V6
delta from run 52003454702) to 1,020,640,923 genuinely trainable FP32 neural
parameters, verifies zero-gate parent parity, and runs actual full-network
forward passes, backward passes, and factored Adafactor optimizer updates with
V6 token_margin_kl retention protection.

Runs strictly on CPU (INR 0, zero GPU, zero Databricks compute). Databricks
Unity Catalog Volumes are used strictly as private checkpoint storage.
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
    V7_SCHEMA,
    V7_V6_RUN_ID,
    AdafactorFactoredOptimizer,
    SingleWriterLease,
    V7CheckpointManager,
    V7RetentionProtector,
    build_v7_one_billion_model,
    current_rss_mb,
    detect_cpu_profile,
    evaluate_model_panel,
    run_v7_full_network_step,
)

V6_VOLUME_DIR = "/Volumes/workspace/default/vincent_checkpoint_sync/_native_frontier_candidates/gh_v6_52003454702"
V7_STATE_VOLUME_DIR = "/Volumes/workspace/default/vincent_checkpoint_sync/_native_frontier_v7_1b"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--volume-path", default=DEFAULT_CANDIDATE_VOLUME)
    p.add_argument("--manifest-sha", default=PINNED_CANDIDATE_MANIFEST_SHA256)
    p.add_argument("--local-ckpt-dir", type=Path, default=None, help="Optional pre-downloaded verified checkpoint dir")
    p.add_argument("--local-v6-delta", type=Path, default=None, help="Optional pre-downloaded verified V6 delta .pt")
    p.add_argument("--steps", type=int, default=2, help="Number of full-network joint optimizer steps")
    p.add_argument("--micro-steps", type=int, default=1, help="Gradient accumulation micro-steps per optimizer step")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--d-reason", type=int, default=V7_DEFAULT_D_REASON)
    p.add_argument("--d-ff", type=int, default=V7_DEFAULT_D_FF)
    p.add_argument("--num-blocks", type=int, default=V7_DEFAULT_NUM_BLOCKS)
    p.add_argument("--cpu-threads", type=int, default=os.cpu_count() or 4)
    p.add_argument("--deadline-seconds", type=int, default=780, help="Graceful checkpoint deadline (default 13m)")
    p.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID", "local"))
    p.add_argument("--save-state-to-volume", action="store_true")
    p.add_argument("--skip-v6-delta", action="store_true")
    p.add_argument("--receipt-out", type=Path, default=None)
    a = p.parse_args()

    import torch
    from vincent.neural_fusion.vincent_native.architecture import load_vincent_checkpoint
    from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer

    t0 = time.perf_counter()
    deadline_ts = time.time() + max(60, int(a.deadline_seconds))
    torch.set_num_threads(max(1, min(int(a.cpu_threads), os.cpu_count() or 1)))
    torch.manual_seed(261226)
    random.seed(261226)

    cpu_profile = detect_cpu_profile()
    storage = None
    with tempfile.TemporaryDirectory(prefix="vincent_v7_") as td:
        work = Path(td)
        state_dir = work / "v7_state"
        lease = SingleWriterLease(state_dir / "writer_lease.json", owner_id=f"v7-{a.run_id}")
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
            if not a.skip_v6_delta and v6_delta_path is None:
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
                v6_delta_path=None if a.skip_v6_delta else v6_delta_path,
                d_reason=a.d_reason,
                d_ff=a.d_ff,
                num_blocks=a.num_blocks,
                use_activation_checkpointing=True,
                seed=261226,
                sample_ids=sample_ids,
            )
            build_seconds = round(time.perf_counter() - t_build, 4)
            audit = build_report["parameter_audit"]

            # Capture baseline dev & retention references (for V6 token_margin_kl).
            protector = V7RetentionProtector(kl_weight=2.0, margin_weight=2.0, margin_ratio=0.85)
            ret_ref = protector.capture_references(v7_model, panels["retention"])
            dev_before = evaluate_model_panel(v7_model, panels["development"])
            ret_before = evaluate_model_panel(v7_model, panels["retention"])
            ref_ret_bits = ret_before.pop("bits")
            dev_before.pop("bits", None)

            # Initialize factored Adafactor optimizer over ALL parameters (1.02B+).
            opt = AdafactorFactoredOptimizer(v7_model.parameters(), lr=a.lr)
            est_opt_mb = round(opt.estimate_state_bytes() / (1024 * 1024), 2)

            # Run full-network joint training steps.
            # Step 1 updates residual_scale (from 0.0 -> nonzero via genuine gradient) + all base params;
            # Step 2+ updates EVERY SINGLE ONE of the 1,020,640,923 parameters (base + all 16 V7 blocks).
            step_records: List[Dict[str, Any]] = []
            cursor = 0
            for _ in range(max(1, int(a.steps))):
                if time.time() >= deadline_ts:
                    break
                rec = run_v7_full_network_step(
                    v7_model,
                    opt,
                    panels["train"],
                    ret_rows=panels["retention"],
                    protector=protector,
                    cursor=cursor,
                    micro_steps=max(1, int(a.micro_steps)),
                    max_grad_norm=1.0,
                    deadline_ts=deadline_ts,
                    verify_coverage=True,
                )
                step_records.append(rec)
                if rec.get("step_completed"):
                    cursor = int(rec["cursor_after"])
                elif rec.get("status", "").startswith("RECOVERED_NONFINITE"):
                    opt.lr *= 0.5
                else:
                    break

            dev_after = evaluate_model_panel(v7_model, panels["development"])
            ret_after = evaluate_model_panel(v7_model, panels["retention"], ref_bits=ref_ret_bits)
            dev_after.pop("bits", None)
            ret_after.pop("bits", None)

            # Save atomic versioned optimizer/state snapshot + verify restoration.
            ckpt_mgr = V7CheckpointManager(state_dir)
            version_id = f"v7_{a.run_id}_step{opt.step_count}"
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
                    "ret_before": ret_before,
                    "ret_after": ret_after,
                },
                mark_good=all(r.get("step_completed", False) for r in step_records),
            )
            recovered = ckpt_mgr.load_with_rollback()
            restore_verified = (
                recovered["version_id"] == version_id
                and int(recovered["manifest"]["step_count"]) == opt.step_count
            )

            uploaded_state: List[str] = []
            if a.save_state_to_volume:
                if storage is None:
                    storage = DatabricksVolumeStorageClient.from_env()
                manifest_vol = f"{V7_STATE_VOLUME_DIR}/versions/{version_id}/v7_checkpoint_manifest.json"
                storage.upload_json_atomic(snap_meta, manifest_vol)
                storage.upload_json_atomic(
                    {
                        "version_id": version_id,
                        "manifest_sha256": snap_meta["manifest_sha256"],
                        "step_count": opt.step_count,
                        "run_id": a.run_id,
                    },
                    f"{V7_STATE_VOLUME_DIR}/latest-research.json",
                )
                uploaded_state.append(manifest_vol)

            receipt = {
                "schema": V7_SCHEMA,
                "run_id": a.run_id,
                "actual_model": True,
                "gpu_used": False,
                "databricks_compute_used": False,
                "cost_inr": 0,
                "promotion_allowed": False,
                "cpu_profile": cpu_profile,
                "download_receipt": dl_receipt,
                "model_load_seconds": load_seconds,
                "v7_build_seconds": build_seconds,
                "build_report": build_report,
                "optimizer": {
                    "name": "AdafactorFactoredOptimizer",
                    "registry_id": "OPT-029",
                    "lr": opt.lr,
                    "estimated_state_mb": est_opt_mb,
                    "steps_completed": opt.step_count,
                },
                "retention_protection": {
                    "method": "token_margin_kl",
                    "v6_run_id": V7_V6_RUN_ID,
                    **ret_ref,
                },
                "panel_meta": panel_meta,
                "step_records": step_records,
                "evaluation": {
                    "dev_before": dev_before,
                    "dev_after": dev_after,
                    "ret_before": ret_before,
                    "ret_after": ret_after,
                },
                "checkpoint_recovery": {
                    "version_id": version_id,
                    "manifest_sha256": snap_meta["manifest_sha256"],
                    "restore_verified": restore_verified,
                    "uploaded_to_volume": uploaded_state,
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
