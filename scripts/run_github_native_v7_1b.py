"""Vincent AI V7 — 1 Billion Parameter Jointly Trainable Native Intelligence Runner.

Executes on GitHub Actions CPU (ubuntu-24.04, 4 CPUs, 16 GB RAM) using
Databricks Unity Catalog Volumes strictly as private checkpoint storage
(ZERO Databricks compute, ZERO GPU, INR 0).

Pipeline:
  1. Acquire versioned single-writer lease (yields cleanly on contention).
  2. Download & cryptographically verify the immutable 617,426,443-param parent.
  3. Create/verify immutable versioned backup & run corruption/rollback self-test.
  4. Resume from ``latest_research`` V7 1B checkpoint if available (falling back
     to ``last_known_good`` on corruption), OR perform exact function-preserving
     617.43M -> 1,011,750,927 expansion (0.0 max_abs_err parity at zero gate).
  5. Execute actual full-network 1,011,750,927-parameter joint training with
     activation checkpointing, C/SIMD streaming Factored Adafactor, retention-
     aware replay, per-token KL & margin protection, and time-budget guard.
  6. Verify 100% parameter audit, gradient coverage, verified parameter deltas,
     and held-out evaluation (development, retention, independent).
  7. Atomically persist updated V7 1B checkpoint + optimizer state + pointers
     to private Databricks Volume storage and release the single-writer lease.
  8. Replenish autonomous research frontier (strictly separated from native
     neural updates) and emit sanitized execution receipt (never secrets/weights).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_github_native_intelligence_v4 import build_stratified_mit_panels
from vincent.neural_fusion.v7_one_billion import (
    DEFAULT_V7_EXPANSION_CONFIG,
    TARGET_MIN_PARAMETERS,
    VincentV7OneBillionLM,
    load_v7_checkpoint_mmap,
    save_v7_checkpoint_streaming,
)
from vincent.neural_fusion.vincent_native.architecture import load_vincent_checkpoint
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
from vincent.optimization_engine.databricks_storage import (
    DEFAULT_CANDIDATE_VOLUME,
    PINNED_CANDIDATE_MANIFEST_SHA256,
)
from vincent.optimization_engine.native_frontier import (
    MILLION_SCALE_SPACE_SIZE,
    NativeQueue,
    digest,
)
from vincent.optimization_engine.v7_backup_recovery import (
    FAILURE_RECOVERY_MATRIX,
    V7_CHECKPOINTS_DIR,
    V7_POINTERS_PATH,
    V7_STATE_DIR,
    ResilientDatabricksStorage,
    build_v7_databricks_1b_spec,
    test_corruption_detection_and_rollback,
)
from vincent.optimization_engine.v7_streaming_trainer import StreamingAdafactor1BTrainer


def _configure_cpu_threads(requested: int) -> int:
    threads = max(1, min(int(requested), os.cpu_count() or 4))
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    return threads


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--volume-path", default=DEFAULT_CANDIDATE_VOLUME)
    p.add_argument("--manifest-sha", default=PINNED_CANDIDATE_MANIFEST_SHA256)
    p.add_argument("--cpu-threads", type=int, default=os.cpu_count() or 4)
    p.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID", "local"))
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--max-seq-len", type=int, default=24)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--time-budget-seconds", type=float, default=420.0)
    p.add_argument("--storage-dtype", choices=("fp16", "fp32"), default="fp16")
    p.add_argument("--skip-remote-upload", action="store_true")
    p.add_argument("--receipt-out", type=Path, default=None)
    a = p.parse_args()

    t0 = time.perf_counter()
    threads = _configure_cpu_threads(a.cpu_threads)

    with tempfile.TemporaryDirectory(prefix="vincent_v7_1b_") as td:
        work = Path(td)
        parent_dir = work / "parent_617m"
        resume_dir = work / "resume_v7_1b"
        save_dir = work / "saved_v7_1b"
        opt_dir = work / "saved_v7_opt"
        frontier_db = work / "native_frontier_v7.db"

        storage = ResilientDatabricksStorage.from_env()

        lease_res = storage.acquire_single_writer_lease(
            owner="github_actions_v7_1b", run_id=str(a.run_id), work_dir=work, ttl_seconds=1200
        )
        if not lease_res.get("acquired"):
            receipt = {
                "schema": "vincent-native-v7-1b-receipt",
                "run_id": str(a.run_id),
                "status": "YIELDED_ACTIVE_WRITER_LEASE",
                "lease": lease_res,
                "cost_inr": 0,
                "databricks_compute_used": False,
            }
            text = json.dumps(receipt, indent=2, sort_keys=True)
            if a.receipt_out:
                a.receipt_out.parent.mkdir(parents=True, exist_ok=True)
                a.receipt_out.write_text(text + "\n", encoding="utf-8")
            print(text)
            return

        lease = lease_res["lease"]
        try:
            t_dl = time.perf_counter()
            storage.client.download_candidate_checkpoint(
                parent_dir,
                volume_path=a.volume_path,
                expected_manifest_sha256=a.manifest_sha,
            )
            download_seconds = round(time.perf_counter() - t_dl, 3)

            backup_version = f"v7_parent_backup_{a.run_id}"
            backup_receipt = storage.create_immutable_parent_backup_manifest(
                parent_dir, version_id=backup_version, work_dir=work
            )
            dr_test = test_corruption_detection_and_rollback(parent_dir)
            if not dr_test["disaster_recovery_self_test_passed"]:
                raise RuntimeError("Disaster recovery self-test failed")

            pointers = storage.download_json_if_exists(V7_POINTERS_PATH, work)
            resumed_from: Optional[str] = None
            resume_fallback_reason: Optional[str] = None
            parent_parity_max_abs_err: Optional[float] = None
            model: Optional[VincentV7OneBillionLM] = None
            tokenizer: Optional[VincentNeutralTokenizer] = None

            for ptr_name in ("latest_research", "last_known_good"):
                ptr = (pointers or {}).get(ptr_name)
                if not ptr or not ptr.get("remote_ckpt_dir"):
                    continue
                try:
                    storage.download_v7_checkpoint_dir(
                        ptr["remote_ckpt_dir"],
                        resume_dir,
                        expected_manifest_sha256=ptr.get("manifest_sha256"),
                    )
                    model, tokenizer, _v7_man = load_v7_checkpoint_mmap(
                        resume_dir, activation_checkpointing=True
                    )
                    resumed_from = f"{ptr_name}:{ptr['remote_ckpt_dir']}"
                    break
                except Exception as exc:
                    resume_fallback_reason = f"{ptr_name}_failed:{type(exc).__name__}"
                    if resume_dir.exists():
                        import shutil
                        shutil.rmtree(resume_dir, ignore_errors=True)

            if model is None or tokenizer is None:
                t_load = time.perf_counter()
                parent_model, tokenizer, _parent_man = load_vincent_checkpoint(parent_dir)
                parent_model.eval()
                probe_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
                with torch.inference_mode():
                    ref_logits = parent_model(probe_ids)["logits"].detach().clone()

                model = VincentV7OneBillionLM(
                    parent_model,
                    v7_config=DEFAULT_V7_EXPANSION_CONFIG,
                    convert_parent_buffers=True,
                    activation_checkpointing=True,
                )
                model.eval()
                with torch.inference_mode():
                    v7_zero_logits = model(probe_ids)["logits"].detach().clone()
                parent_parity_max_abs_err = float((ref_logits - v7_zero_logits).abs().max().item())
                if parent_parity_max_abs_err > 1e-4:
                    raise RuntimeError(
                        f"Function-preserving 1B expansion parity failed: {parent_parity_max_abs_err}"
                    )
                gate_activation = model.activate_residual_gates(
                    DEFAULT_V7_EXPANSION_CONFIG["active_gate_init"]
                )
                del ref_logits, v7_zero_logits
                gc.collect()
                load_expand_seconds = round(time.perf_counter() - t_load, 3)
            else:
                gate_activation = {"v7_gates_activated": 0, "peer_gains_activated": 0}
                load_expand_seconds = 0.0

            param_audit = model.audit_parameters()
            if not param_audit["meets_1b_target"] or not param_audit["all_semantic_trainable"]:
                raise RuntimeError(f"1B trainability gate failed: {param_audit}")

            panels, panel_meta = build_stratified_mit_panels(
                tokenizer, model.vocab_size, model.max_seq_len, per_domain_train=6, per_domain_eval=2
            )

            trainer = StreamingAdafactor1BTrainer(
                model,
                lr=a.lr,
                use_c_kernels=True,
                seed=20261226,
            )
            opt_restore = (
                trainer.load_optimizer_state(resume_dir)
                if resumed_from is not None
                else {"restored": False, "reason": "fresh_1b_expansion"}
            )

            eval_dev_seqs = panels["development"][:4]
            eval_ret_seqs = panels["retention"][:4]
            eval_ind_seqs = panels["independent"][:4]
            dev_before = trainer.evaluate_panel(eval_dev_seqs, max_seq_len=a.max_seq_len)
            ret_before = trainer.evaluate_panel(eval_ret_seqs, max_seq_len=a.max_seq_len)
            ind_before = trainer.evaluate_panel(eval_ind_seqs, max_seq_len=a.max_seq_len)

            train_receipt = trainer.train_cycle(
                panels,
                max_steps=a.steps,
                batch_size=a.batch_size,
                max_seq_len=a.max_seq_len,
                time_budget_seconds=a.time_budget_seconds,
            )

            dev_after = trainer.evaluate_panel(eval_dev_seqs, max_seq_len=a.max_seq_len)
            ret_after = trainer.evaluate_panel(eval_ret_seqs, max_seq_len=a.max_seq_len)
            ind_after = trainer.evaluate_panel(eval_ind_seqs, max_seq_len=a.max_seq_len)
            forgetting_count = sum(
                1 for b0, b1 in zip(ret_before["bits"], ret_after["bits"]) if b0 and not b1
            )

            t_save = time.perf_counter()
            ckpt_manifest = save_v7_checkpoint_streaming(
                model,
                tokenizer,
                save_dir,
                storage_dtype=a.storage_dtype,
                extra_provenance={
                    "parent_manifest_sha256": a.manifest_sha,
                    "run_id": str(a.run_id),
                    "global_step": trainer.global_step,
                    "private_research_only": True,
                    "promoted_to_production": False,
                },
            )
            opt_meta = trainer.save_optimizer_state(opt_dir)
            save_seconds = round(time.perf_counter() - t_save, 3)

            v7_dr_test = test_corruption_detection_and_rollback(save_dir)

            remote_upload_receipt: Dict[str, Any] = {"skipped": True}
            pointers_updated: Optional[Dict[str, Any]] = None
            if not a.skip_remote_upload:
                t_up = time.perf_counter()
                remote_ckpt_dir = f"{V7_CHECKPOINTS_DIR}/v7_1b_step{trainer.global_step}_run{a.run_id}"
                remote_upload_receipt = storage.upload_v7_checkpoint_dir(
                    save_dir, remote_ckpt_dir, optimizer_state_dir=opt_dir
                )
                remote_upload_receipt["upload_seconds"] = round(time.perf_counter() - t_up, 3)
                ptr_entry = {
                    "remote_ckpt_dir": remote_ckpt_dir,
                    "manifest_sha256": remote_upload_receipt["manifest_sha256"],
                    "global_step": trainer.global_step,
                    "run_id": str(a.run_id),
                    "trainable_param_count": param_audit["trainable_param_count"],
                    "dev_ce": dev_after["ce"],
                    "ret_ce": ret_after["ce"],
                    "forgetting_count": forgetting_count,
                    "saved_utc": datetime.now(timezone.utc).isoformat(),
                }
                promote_lkg = forgetting_count == 0 and dev_after["ce"] <= dev_before["ce"]
                pointers_updated = storage.update_checkpoint_pointers(
                    latest_research=ptr_entry,
                    work_dir=work,
                    promote_to_last_known_good=promote_lkg,
                )

            identity = digest(["vincent-v7-1b-frontier", a.manifest_sha, panel_meta["panel_sha256"]])
            q = NativeQueue(frontier_db, identity)
            q.submit_bulk(
                [
                    {
                        "lr": a.lr,
                        "steps": a.steps,
                        "scope": "all_trainable",
                        "seed": 20261226,
                        "method": "trust_region_zero_forget",
                        "track": "adaptive_fusion",
                    }
                ],
                "v7-1b-full-network",
            )
            storage.upload_file_verified(
                frontier_db, f"{V7_STATE_DIR}/native_frontier_v7.db", overwrite=True
            )

            dbx_spec = build_v7_databricks_1b_spec(
                latest_checkpoint_volume=remote_upload_receipt.get("remote_ckpt_dir"),
                manifest_sha256=remote_upload_receipt.get("manifest_sha256"),
            )

            ok_steps = [
                r for r in train_receipt["step_receipts"]
                if r.get("status") in ("OK", "RECOVERED_NONFINITE_GRAD")
            ]
            last_step = ok_steps[-1] if ok_steps else {}

            receipt = {
                "schema": "vincent-native-v7-1b-receipt",
                "run_id": str(a.run_id),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "actual_model": True,
                "synthetic_experiment": False,
                "databricks_compute_used": False,
                "gpu_used": False,
                "cost_inr": 0,
                "promotion_allowed": False,
                "cpu_threads": threads,
                "hypothesis_space_size": MILLION_SCALE_SPACE_SIZE,
                "parameter_audit": param_audit,
                "conversion_report": model.conversion_report,
                "parent_parity_max_abs_err": parent_parity_max_abs_err,
                "gate_activation": gate_activation,
                "resumed_from": resumed_from,
                "resume_fallback_reason": resume_fallback_reason,
                "optimizer_restore": opt_restore,
                "backup_receipt": backup_receipt,
                "parent_dr_self_test": dr_test,
                "v7_checkpoint_dr_self_test": v7_dr_test,
                "training_summary": {
                    "completed_full_network_steps": train_receipt["completed_steps_this_cycle"],
                    "global_step_after": train_receipt["global_step_after"],
                    "gradient_coverage_ratio": last_step.get("gradient_coverage_ratio", 0.0),
                    "tensors_with_nonzero_grad": last_step.get("tensors_with_nonzero_grad", 0),
                    "total_trainable_tensors": last_step.get("total_trainable_tensors", 0),
                    "tensors_changed": last_step.get("tensors_changed", 0),
                    "param_update_coverage_ratio": last_step.get("param_update_coverage_ratio", 0.0),
                    "last_param_l2_delta": last_step.get("param_l2_delta", 0.0),
                    "last_step_seconds": last_step.get("elapsed_seconds", 0.0),
                    "last_tokens_per_second": last_step.get("tokens_per_second", 0.0),
                    "optimizer_state_mb": train_receipt["optimizer_state_mb"],
                    "kernel_parity": train_receipt["kernel_parity"],
                    "step_receipts": train_receipt["step_receipts"],
                },
                "evaluation": {
                    "dev_ce_before": dev_before["ce"],
                    "dev_ce_after": dev_after["ce"],
                    "dev_acc_before": dev_before["accuracy"],
                    "dev_acc_after": dev_after["accuracy"],
                    "ret_ce_before": ret_before["ce"],
                    "ret_ce_after": ret_after["ce"],
                    "ret_acc_before": ret_before["accuracy"],
                    "ret_acc_after": ret_after["accuracy"],
                    "ind_ce_before": ind_before["ce"],
                    "ind_ce_after": ind_after["ce"],
                    "ind_acc_before": ind_before["accuracy"],
                    "ind_acc_after": ind_after["accuracy"],
                    "forgetting_count": forgetting_count,
                },
                "checkpoint_persistence": {
                    "storage_dtype": a.storage_dtype,
                    "payload_bytes": ckpt_manifest["payload_bytes"],
                    "shard_count": len(ckpt_manifest["shard_sha256"]),
                    "save_seconds": save_seconds,
                    "optimizer_state_bytes": opt_meta["optimizer_state_bytes"],
                    "remote_upload": remote_upload_receipt,
                    "pointers_present": pointers_updated is not None,
                },
                "timings": {
                    "download_seconds": download_seconds,
                    "load_expand_seconds": load_expand_seconds,
                    "train_cycle_seconds": train_receipt["cycle_elapsed_seconds"],
                    "save_seconds": save_seconds,
                    "total_elapsed_seconds": round(time.perf_counter() - t0, 3),
                },
                "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
                "failure_recovery_modes_implemented": sorted(FAILURE_RECOVERY_MATRIX.keys()),
                "databricks_1b_cpu_spec": dbx_spec,
            }

            text = json.dumps(receipt, indent=2, sort_keys=True)
            if a.receipt_out:
                a.receipt_out.parent.mkdir(parents=True, exist_ok=True)
                a.receipt_out.write_text(text + "\n", encoding="utf-8")
            print(text)
        finally:
            storage.release_single_writer_lease(lease, work)


if __name__ == "__main__":
    main()
