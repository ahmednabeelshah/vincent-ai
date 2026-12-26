"""GitHub Actions CPU-only native research runner (Databricks as storage ONLY).

Modes:
  verify: Download and verify four-source candidate manifest SHA-256, all 7
          safetensors shards, 645 tensors, 27 peers, 617,426,443 neural
          coefficients, PyTorch CPU load, and runner CPU/RAM/disk headroom.
  cycle:  Run a bounded autonomous native frontier cycle on GitHub Actions CPU
          using Vincent's actual 617,426,443 weights, persistent SQLite queue
          stored in private Databricks Volume storage, real gradient updates,
          retention checks, isolated candidate delta persistence (private Volume
          only, never public GitHub), and sanitized JSON receipt output.

Zero Databricks compute, zero GPU, zero paid APIs, zero credential logging.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vincent.optimization_engine.databricks_storage import (
    DEFAULT_CANDIDATE_VOLUME,
    EXPECTED_TOTAL_COEFFICIENTS,
    PINNED_CANDIDATE_MANIFEST_SHA256,
    DatabricksVolumeStorageClient,
)
from vincent.optimization_engine.native_frontier import (
    NativeQueue,
    digest,
    native_trial,
)

STATE_VOLUME_DIR = "/Volumes/workspace/default/vincent_checkpoint_sync/_native_frontier_state"
CANDIDATE_OUT_VOLUME_DIR = "/Volumes/workspace/default/vincent_checkpoint_sync/_native_frontier_candidates"


def _system_profile(work_dir: Path) -> Dict[str, Any]:
    mem_total_mb = 0.0
    mem_avail_mb = 0.0
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                mem_total_mb = round(int(line.split()[1]) / 1024.0, 1)
            elif line.startswith("MemAvailable:"):
                mem_avail_mb = round(int(line.split()[1]) / 1024.0, 1)
    except Exception:
        pass
    du = shutil.disk_usage(work_dir)
    return {
        "cpu_count": os.cpu_count() or 1,
        "mem_total_mb": mem_total_mb,
        "mem_available_mb": mem_avail_mb,
        "disk_free_gb": round(du.free / (1024**3), 2),
        "disk_total_gb": round(du.total / (1024**3), 2),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
    }


def _build_native_eval_panels(tokenizer: Any, vocab_size: int) -> Dict[str, List[List[int]]]:
    """Deterministic disjoint four-panel token sequences via native tokenizer.

    Note: these are fixed native-tokenizer sanity/diagnostic panels for
    unblocked execution verification, NOT held-out public benchmark scores.
    """
    prompts = {
        "train": [
            "Question: What is the sum of 14 and 27? Answer: 41.",
            "Question: If a train travels 60 km in 1 hour, how far in 2 hours? Answer: 120 km.",
            "Question: All mammals breathe air. A whale is a mammal. Conclusion: A whale breathes air.",
            "Question: What is 9 multiplied by 8? Answer: 72.",
        ],
        "development": [
            "Question: What is the sum of 19 and 23? Answer: 42.",
            "Question: What is 7 multiplied by 6? Answer: 42.",
        ],
        "retention": [
            "Question: What is the capital of France? Answer: Paris.",
            "Question: Water freezes at what temperature in Celsius? Answer: 0.",
        ],
        "independent": [
            "Question: What is 12 plus 15? Answer: 27.",
            "Question: Which planet is known as the Red Planet? Answer: Mars.",
        ],
    }
    seen = set()
    panels: Dict[str, List[List[int]]] = {}
    for split, texts in prompts.items():
        rows: List[List[int]] = []
        for t in texts:
            ids = [int(i) for i in tokenizer.encode(t) if 0 <= int(i) < vocab_size]
            if len(ids) < 2:
                ids = [1, 2, 3]
            key = tuple(ids)
            if key in seen:
                raise ValueError(f"Duplicate sequence across native panels in {split}")
            seen.add(key)
            rows.append(ids)
        panels[split] = rows
    return panels


def _verify_native_model(ckpt_dir: Path) -> Dict[str, Any]:
    import torch
    from vincent.neural_fusion.vincent_native.architecture import load_vincent_checkpoint

    t0 = time.perf_counter()
    model, tokenizer, manifest = load_vincent_checkpoint(ckpt_dir)
    model.cpu()
    model.eval()
    total_params = sum(int(p.numel()) for p in model.parameters())
    trainable_params = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    with torch.inference_mode():
        sample = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        logits = model(sample)["logits"]
        finite_logits = bool(torch.isfinite(logits).all())
    load_s = time.perf_counter() - t0
    if not finite_logits:
        raise ValueError("Nonfinite logits in native checkpoint forward pass")
    return {
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "load_seconds": round(load_s, 3),
        "vocab_size": int(model.vocab_size),
        "max_seq_len": int(model.max_seq_len),
        "module_param_elements": total_params,
        "trainable_param_elements": trainable_params,
        "manifest_semantic_total": int(manifest["expected_counts"]["total"]),
        "manifest_trainable": int(manifest["expected_counts"]["trainable"]),
        "manifest_frozen": int(manifest["expected_counts"]["frozen"]),
        "manifest_physical_elements": int(manifest["expected_physical_elements"]),
        "matches_617426443": int(manifest["expected_counts"]["total"]) == EXPECTED_TOTAL_COEFFICIENTS,
        "finite_forward_pass": finite_logits,
        "tokenizer_loaded": tokenizer is not None,
    }, model, tokenizer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["verify", "cycle"], required=True)
    p.add_argument("--volume-path", default=DEFAULT_CANDIDATE_VOLUME)
    p.add_argument("--manifest-sha", default=PINNED_CANDIDATE_MANIFEST_SHA256)
    p.add_argument("--seconds", type=int, default=600)
    p.add_argument("--max-trials", type=int, default=1)
    p.add_argument("--cpu-threads", type=int, default=os.cpu_count() or 2)
    p.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID", "local"))
    p.add_argument("--work-dir", type=Path, default=None)
    p.add_argument("--receipt-out", type=Path, default=None)
    a = p.parse_args()

    t_start = time.perf_counter()
    temp_ctx = tempfile.TemporaryDirectory(prefix="vincent_gh_native_") if a.work_dir is None else None
    work_dir = Path(temp_ctx.name) if temp_ctx else a.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = work_dir / "candidate"
    state_db = work_dir / "native_frontier.db"
    cand_out = work_dir / "isolated_candidate"

    try:
        storage = DatabricksVolumeStorageClient.from_env()
        dl_receipt = storage.download_candidate_checkpoint(
            ckpt_dir,
            volume_path=a.volume_path,
            expected_manifest_sha256=a.manifest_sha,
        )
        verify_receipt, model, tokenizer = _verify_native_model(ckpt_dir)
        vocab_size = int(model.vocab_size)
        del model  # free before trial loop reloads cleanly

        out: Dict[str, Any] = {
            "mode": a.mode,
            "run_id": a.run_id,
            "actual_model": True,
            "databricks_compute_used": False,
            "gpu_used": False,
            "cost_inr": 0,
            "promotion_allowed": False,
            "storage_verification": dl_receipt,
            "model_verification": verify_receipt,
            "system_profile": _system_profile(work_dir),
        }

        if a.mode == "cycle":
            # Sync persistent SQLite research state from private Databricks Volume.
            remote_db = f"{STATE_VOLUME_DIR}/native_frontier.db"
            existed = storage.download_file_if_exists(remote_db, state_db)
            panels = _build_native_eval_panels(tokenizer, vocab_size)
            identity = digest(["github-native-frontier-v1", a.manifest_sha])
            q = NativeQueue(state_db, identity)
            replenished = q.replenish(10)

            deadline = time.monotonic() + max(10, a.seconds)
            completed = 0
            gradient_updates = 0
            trial_receipts: List[Dict[str, Any]] = []
            saved_remote_candidate = None

            while completed < a.max_trials and time.monotonic() < deadline:
                item = q.claim(worker_id=f"gh-{a.run_id}", lease_seconds=900.0)
                if item is None:
                    break
                key, cfg = item
                # Bound initial GitHub CPU smoke trial steps for deterministic receipt timing.
                run_cfg = dict(cfg, steps=min(int(cfg["steps"]), 2), scope="head")
                try:
                    rec = native_trial(
                        ckpt_dir,
                        a.manifest_sha,
                        panels,
                        run_cfg,
                        cpu_threads=a.cpu_threads,
                        candidate_out_dir=cand_out if completed == 0 else None,
                    )
                    q.finish(key, rec)
                    completed += 1
                    gradient_updates += int(rec.get("completed_updates", 0))
                    trial_receipts.append({
                        "trial_id": key[:16],
                        "status": rec["status"],
                        "updates": rec["completed_updates"],
                        "dev_acc_delta": rec["dev_accuracy_delta"],
                        "dev_ce_before": round(rec["dev_ce_before"], 6),
                        "dev_ce_after": round(rec["dev_ce_after"], 6),
                        "retention_ce_before": round(rec["retention_ce_before"], 6),
                        "retention_ce_after": round(rec["retention_ce_after"], 6),
                        "forgetting_count": rec["forgetting_count"],
                        "elapsed_seconds": round(rec["elapsed_seconds"], 3),
                    })
                    if completed == 0 or (cand_out / "candidate_manifest.json").is_file():
                        if saved_remote_candidate is None and (cand_out / "trainable_delta.pt").is_file():
                            remote_dir = f"{CANDIDATE_OUT_VOLUME_DIR}/gh_run_{a.run_id}"
                            storage.upload_file(cand_out / "trainable_delta.pt", f"{remote_dir}/trainable_delta.pt")
                            storage.upload_file(cand_out / "candidate_manifest.json", f"{remote_dir}/candidate_manifest.json")
                            saved_remote_candidate = remote_dir
                            q.record_training_run(run_cfg, a.manifest_sha, rec, candidate_dir=remote_dir)
                except Exception as exc:
                    q.finish(key, {"status": "HOLD", "error": type(exc).__name__, "actual_model": False, "promotion_allowed": False})
                    trial_receipts.append({"trial_id": key[:16], "status": "HOLD", "error": type(exc).__name__})
                    break

            # Persist updated research queue & memory back to private Databricks Volume.
            storage.upload_file(state_db, remote_db, overwrite=True)

            elapsed_cycle = time.perf_counter() - t_start
            out["cycle"] = {
                "state_db_existed_remotely": existed,
                "state_db_synced_back": True,
                "replenished": replenished,
                "completed_experiments": completed,
                "total_gradient_updates": gradient_updates,
                "experiments_per_15m_projected": round((completed / max(elapsed_cycle, 1e-6)) * 900.0, 2),
                "isolated_candidate_volume_dir": saved_remote_candidate,
                "panel_kind": "diagnostic_tokenizer_panel_not_benchmark",
                "queue_summary": q.summary(),
                "memory_summary": q.memory_summary(),
                "trials": trial_receipts,
            }

        out["total_elapsed_seconds"] = round(time.perf_counter() - t_start, 3)
        out["system_profile_final"] = _system_profile(work_dir)
        text = json.dumps(out, indent=2, sort_keys=True)
        if a.receipt_out:
            a.receipt_out.parent.mkdir(parents=True, exist_ok=True)
            a.receipt_out.write_text(text + "\n", encoding="utf-8")
        print(text)
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


if __name__ == "__main__":
    main()
