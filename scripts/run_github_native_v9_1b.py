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
import threading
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
from vincent.optimization_engine.deepseek_teacher import generate_teacher_batch
from vincent.optimization_engine.folding_gate import run_folding_gate
try:
    from vincent.optimization_engine.auto_expansion import expansion_decision
except Exception:  # fail-open: auto-expansion is optional
    expansion_decision = None
from vincent.optimization_engine.weights_persistence import resume_weights_if_present, upload_weights
from vincent.optimization_engine.v8_self_improving import HypothesisCandidate, ResearchExperienceMemory
from vincent.optimization_engine.v9_autonomous_intelligence import (
    V9_SCHEMA,
    plan_adaptive_utilization,
    run_v9_autonomous_cycle,
)

V6_VOLUME_DIR = "/Volumes/workspace/default/vincent_checkpoint_sync/_native_frontier_candidates/gh_v6_52003454702"
V8_STATE_VOLUME_DIR = "/Volumes/workspace/default/vincent_checkpoint_sync/_native_frontier_v8_1b"
V9_STATE_VOLUME_DIR = "/Volumes/workspace/default/vincent_checkpoint_sync/_native_frontier_v9_1b"


# DeepSeek teacher: one larger batch per hour (every 4th recorded 15-min cycle),
# stored and consumed over the next 4 cycles; per-cycle use is scaled to
# 64 candidates + 128 texts rotating through the 128/256 batch, no API call
# on the other cycles.
TEACHER_PERIOD_CYCLES = 4
TEACHER_BATCH_CANDIDATES = 128
TEACHER_BATCH_TEXTS = 256
TEACHER_CANDIDATES_PER_CYCLE = 64
TEACHER_TEXTS_PER_CYCLE = 128
TEACHER_MAX_TOKENS = 24576


def _rotating_slice(items, start, count):
    if not items or count <= 0:
        return []
    return [items[(start + i) % len(items)] for i in range(min(count, len(items)))]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--volume-path", default=DEFAULT_CANDIDATE_VOLUME)
    p.add_argument("--manifest-sha", default=PINNED_CANDIDATE_MANIFEST_SHA256)
    p.add_argument("--local-ckpt-dir", type=Path, default=None)
    p.add_argument("--local-v6-delta", type=Path, default=None)
    p.add_argument("--cycles", type=int, default=1, help="Minimum cycles; adaptive mode adds more to fill the slot")
    p.add_argument("--adaptive-utilization", action="store_true", default=True)
    p.add_argument("--no-adaptive-utilization", dest="adaptive_utilization", action="store_false")
    p.add_argument("--max-cycles", type=int, default=64)
    p.add_argument("--reserve-seconds", type=int, default=300, help="Time kept for checkpoint save/upload")
    p.add_argument("--deepseek-teacher", action="store_true", default=True, help="DeepSeek parallel teacher lane")
    p.add_argument("--no-deepseek-teacher", dest="deepseek_teacher", action="store_false")
    p.add_argument("--deepseek-max-tokens", type=int, default=TEACHER_MAX_TOKENS)
    p.add_argument("--steps-per-cycle", type=int, default=4)
    p.add_argument("--base-lr", type=float, default=1e-6)
    p.add_argument("--max-candidates-score", type=int, default=12)
    p.add_argument("--d-reason", type=int, default=V7_DEFAULT_D_REASON)
    p.add_argument("--d-ff", type=int, default=V7_DEFAULT_D_FF)
    p.add_argument("--num-blocks", type=int, default=V7_DEFAULT_NUM_BLOCKS)
    p.add_argument("--cpu-threads", type=int, default=os.cpu_count() or 4)
    p.add_argument("--deadline-seconds", type=int, default=780)
    p.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID", "local"))
    p.add_argument("--save-state-to-volume", action="store_true")
    p.add_argument("--receipt-out", type=Path, default=None)
    p.add_argument("--frontier-data-dir", default="")
    a = p.parse_args()
        # Scale up per-cycle training regardless of older workflow args;
        # adaptive planning still stops at the deadline reserve.
    a.steps_per_cycle = max(int(a.steps_per_cycle), 4)
    a.max_candidates_score = max(int(a.max_candidates_score), 12)
    a.max_cycles = max(int(a.max_cycles), 64)
    a.deepseek_max_tokens = min(max(int(a.deepseek_max_tokens), 8192), TEACHER_MAX_TOKENS)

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

            # Previous cycle's DeepSeek teacher batch, consumed by this cycle.
            teacher_prev: Dict[str, Any] = {"status": "none", "candidates": [], "training_texts": []}
            if a.deepseek_teacher and a.save_state_to_volume:
                if storage is None:
                    storage = DatabricksVolumeStorageClient.from_env()
                prev_path = state_dir / "deepseek_next_cycle.json"
                if storage.download_file_if_exists(f"{V9_STATE_VOLUME_DIR}/deepseek_next_cycle.json", prev_path):
                    try:
                        teacher_prev = json.loads(prev_path.read_text(encoding="utf-8"))
                    except (json.JSONDecodeError, ValueError):
                        teacher_prev = {"status": "unreadable", "candidates": [], "training_texts": []}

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

            # Consume stored hourly DeepSeek batch over 4 cycles (no API call
            # on reuse cycles); scaled rotating slice each 15-min cycle.
            teacher_batch_age = max(0, min(TEACHER_PERIOD_CYCLES, int(teacher_prev.get("teacher_batch_age") or 0)))
            teacher_cycles_remaining = int(teacher_prev.get("cycles_remaining", TEACHER_PERIOD_CYCLES - teacher_batch_age) or 0)
            teacher_all_candidates = list(teacher_prev.get("candidates") or [])[:TEACHER_BATCH_CANDIDATES] if teacher_cycles_remaining > 0 else []
            teacher_all_texts = list(teacher_prev.get("training_texts") or [])[:TEACHER_BATCH_TEXTS] if teacher_cycles_remaining > 0 else []
            if not teacher_all_candidates and not teacher_all_texts:
                teacher_batch_age = 0
                teacher_cycles_remaining = 0
            teacher_candidates_slice = _rotating_slice(teacher_all_candidates, teacher_batch_age * 8, TEACHER_CANDIDATES_PER_CYCLE)
            teacher_candidates_consumed = 0
            teacher_texts_consumed = 0
            if teacher_all_candidates or teacher_all_texts:
                teacher_prev["teacher_batch_age"] = teacher_batch_age + 1
                teacher_prev["cycles_remaining"] = max(0, teacher_cycles_remaining - 1)
            teacher_text_rows = 0
            teacher_text_row_pool = []
            teacher_base_train = list(panels["train"])
            if getattr(a, "frontier_data_dir", ""):
                from vincent.datafactory.frontier_loader import load_frontier_texts
                _ftexts, _fstats = load_frontier_texts(a.frontier_data_dir)
                teacher_all_texts.extend(_ftexts)
                print("FRONTIER_LOADER", _fstats, flush=True)
            for text in teacher_all_texts:
                ids = tokenizer.encode(str(text))[: max(8, int(cfg_meta["max_seq_len"]) - 1)]
                if len(ids) >= 2:
                    teacher_text_row_pool.append(ids)
                    pass
            teacher_initial_rows = _rotating_slice(teacher_text_row_pool, teacher_batch_age * 16, TEACHER_TEXTS_PER_CYCLE)
            panels["train"] = teacher_base_train + teacher_initial_rows
            teacher_text_rows = len(teacher_initial_rows)
            teacher_texts_consumed = teacher_text_rows
            teacher_candidates = [
                HypothesisCandidate(
                    hypothesis_id=f"DS-{a.run_id}-{i}",
                    lr=float(c["lr"]),
                    kl_weight=float(c["kl_weight"]),
                    margin_weight=float(c["margin_weight"]),
                    max_grad_norm=float(c["max_grad_norm"]),
                    micro_steps=4,
                    rationale_text=str(c.get("rationale_text") or "deepseek_teacher"),
                )
                for i, c in enumerate(teacher_candidates_slice)
            ]

            # Auto-expansion: apply config persisted by previous cycle (fail-open).
            expansion_config = {"num_blocks": int(a.num_blocks)}
            auto_expansion_state = {"applied_num_blocks": int(a.num_blocks), "source": "default"}
            try:
                if a.save_state_to_volume:
                    if storage is None:
                        storage = DatabricksVolumeStorageClient.from_env()
                    _exp_path = state_dir / "auto_expansion_state.json"
                    if storage.download_file_if_exists(f"{V9_STATE_VOLUME_DIR}/auto_expansion_state.json", _exp_path):
                        _exp_cfg = json.loads(_exp_path.read_text(encoding="utf-8"))
                        _nb = int(_exp_cfg.get("num_blocks") or a.num_blocks)
                        if int(a.num_blocks) <= _nb <= 64:
                            expansion_config = dict(_exp_cfg, num_blocks=_nb)
                            auto_expansion_state = {"applied_num_blocks": _nb, "source": "persisted_next_cycle"}
            except Exception as exc:
                expansion_config = {"num_blocks": int(a.num_blocks)}
                auto_expansion_state = {"applied_num_blocks": int(a.num_blocks), "source": "default", "load_error": f"{type(exc).__name__}:{exc}"}
            t_build = time.perf_counter()
            v7_model, build_report = build_v7_one_billion_model(
                base_model,
                parent_manifest_sha=a.manifest_sha,
                v6_delta_path=v6_delta_path,
                d_reason=a.d_reason,
                d_ff=a.d_ff,
                num_blocks=int(expansion_config.get("num_blocks") or a.num_blocks),
                use_activation_checkpointing=True,
                seed=261226,
                sample_ids=sample_ids,
            )
            build_seconds = round(time.perf_counter() - t_build, 4)
            audit = build_report["parameter_audit"]

            weights_resume: Dict[str, Any] = {"resumed": False, "reason": "save_state_to_volume_disabled"}
            if a.save_state_to_volume:
                if storage is None:
                    storage = DatabricksVolumeStorageClient.from_env()
                weights_resume = resume_weights_if_present(
                    storage, v7_model, volume_dir=V9_STATE_VOLUME_DIR, work_dir=work)
            protector = V7RetentionProtector(kl_weight=8.0, margin_weight=16.0, margin_ratio=0.95)
            ret_ref = protector.capture_references(v7_model, panels["retention"])
            dev_before = evaluate_model_panel(v7_model, panels["development"])
            dev_before.pop("bits", None)

            opt = AdafactorFactoredOptimizer(v7_model.parameters(), lr=a.base_lr)
            est_opt_mb = round(opt.estimate_state_bytes() / (1024 * 1024), 2)
            folding: Dict[str, Any] = {"enabled": False, "reason": "not_run"}
            folder = None
            try:
                folding = run_folding_gate(v7_model, panels["train"][0])
                folder = folding.pop("folder", None)
            except Exception as exc:  # fail-open: dense path remains exact
                folding = {"enabled": False, "reason": f"gate_error:{type(exc).__name__}:{exc}"}
                folder = None

            # DeepSeek teacher lane runs in parallel with native training and
            # prepares candidates/texts for the NEXT cycle. Fail-open.
            teacher_result: Dict[str, Any] = {"status": "disabled", "tokens_used": 0}
            teacher_thread = None
            teacher_active = bool(a.deepseek_teacher and len(memory.records) % TEACHER_PERIOD_CYCLES == 0)
            if teacher_active:
                def _teacher_worker() -> None:
                    teacher_result.update(
                        generate_teacher_batch(
                            memory.build_context_summary(),
                            memory.records,
                            max_tokens=a.deepseek_max_tokens,
                            run_id=f"v9-{a.run_id}",
                        )
                    )

                teacher_thread = threading.Thread(target=_teacher_worker, name="deepseek-teacher", daemon=True)
                teacher_thread.start()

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
                # Each adaptive cycle consumes a fresh rotating slice
                # of the stored batch until the deadline reserve.
                teacher_extra_candidates = _rotating_slice(teacher_candidates, ci * 4, TEACHER_CANDIDATES_PER_CYCLE)
                teacher_candidates_consumed += len(teacher_extra_candidates)
                teacher_cycle_rows = _rotating_slice(teacher_text_row_pool, teacher_batch_age * 16 + ci * 8, TEACHER_TEXTS_PER_CYCLE)
                panels["train"] = teacher_base_train + teacher_cycle_rows
                if ci > 0:
                    teacher_texts_consumed += len(teacher_cycle_rows)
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
                    extra_candidates=teacher_extra_candidates or None,
                    folder=folder,
                )
                measured_cycle_seconds = time.perf_counter() - t_cycle
                crec["utilization_plan"] = plan
                cycles.append(crec)
                cursor = int(crec["cursor_after"])
                ci += 1

            if folder is not None:
                folder.close()
                folder = None
            dev_after = evaluate_model_panel(v7_model, panels["development"])
            dev_after.pop("bits", None)
            # Auto-expansion decision from memory records; applied next cycle, fail-open.
            auto_expansion = dict(auto_expansion_state)
            try:
                if expansion_decision is None:
                    auto_expansion.update({"triggered": False, "reason": "unavailable_fail_open", "applied_next_cycle": False})
                else:
                    _exp_records = []
                    for _r in memory.records:
                        _rec = dict(_r)
                        if _rec.get("dev_ce_after") is None and _rec.get("dev_ce") is not None:
                            _rec["dev_ce_after"] = _rec.get("dev_ce")
                        if _rec.get("dev_ce_after") is None and _rec.get("dev_ce_before") is not None and _rec.get("dev_ce_delta") is not None:
                            _rec["dev_ce_after"] = float(_rec["dev_ce_before"]) + float(_rec["dev_ce_delta"])
                        _exp_records.append(_rec)
                    _decision = expansion_decision(_exp_records, dict(expansion_config))
                    _next_cfg = _decision.pop("expansion_config", None)
                    auto_expansion.update(_decision)
                    auto_expansion["records_considered"] = len(_exp_records)
                    auto_expansion["applied_next_cycle"] = False
                    if _decision.get("triggered") and _next_cfg:
                        auto_expansion["next_num_blocks"] = int(_next_cfg.get("num_blocks") or expansion_config.get("num_blocks") or a.num_blocks)
                        if a.save_state_to_volume:
                            if storage is None:
                                storage = DatabricksVolumeStorageClient.from_env()
                            storage.upload_json_atomic(_next_cfg, f"{V9_STATE_VOLUME_DIR}/auto_expansion_state.json")
                            auto_expansion["applied_next_cycle"] = True
                            auto_expansion["persisted_to"] = f"{V9_STATE_VOLUME_DIR}/auto_expansion_state.json"
            except Exception as exc:
                auto_expansion.update({"triggered": False, "reason": "error_fail_open", "error": f"{type(exc).__name__}:{exc}", "applied_next_cycle": False})

            if teacher_thread is not None:
                teacher_thread.join(timeout=max(5.0, deadline_ts - time.time()))
                if teacher_thread.is_alive():
                    teacher_result = {"status": "timeout", "tokens_used": 0}

            weights_saved: Dict[str, Any] = {"saved": False, "reason": "save_state_to_volume_disabled"}
            if a.save_state_to_volume:
                if storage is None:
                    storage = DatabricksVolumeStorageClient.from_env()
                try:
                    weights_saved = upload_weights(
                        storage, v7_model, volume_dir=V9_STATE_VOLUME_DIR,
                        version_id=f"v9_{a.run_id}_step{opt.step_count}", work_dir=work,
                        extra={"run_id": a.run_id, "training_cursor": cursor,
                               "step_count": opt.step_count,
                               "folding_enabled": bool(folding.get("enabled"))})
                except Exception as exc:
                    weights_saved = {"saved": False, "error": f"{type(exc).__name__}:{exc}"}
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
                if teacher_result.get("status") == "ok" and (
                    teacher_result.get("training_texts") or teacher_result.get("candidates")
                ):
                    storage.upload_json_atomic(
                        teacher_result, f"{V9_STATE_VOLUME_DIR}/deepseek_next_cycle.json"
                    )
                elif teacher_all_candidates or teacher_all_texts:
                    storage.upload_json_atomic(teacher_prev, f"{V9_STATE_VOLUME_DIR}/deepseek_next_cycle.json")
                uploaded.append(f"{V9_STATE_VOLUME_DIR}/deepseek_next_cycle.json")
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
                "external_ai_used": teacher_result.get("status") == "ok" or teacher_text_rows > 0,
                "deepseek_teacher": {
                    "status": teacher_result.get("status"),
                    "model": teacher_result.get("model", "deepseek-v4.1-flash"),
                    "tokens_used": int(teacher_result.get("tokens_used") or 0),
                    "prompt_tokens": int(teacher_result.get("prompt_tokens") or 0),
                    "completion_tokens": int(teacher_result.get("completion_tokens") or 0),
                    "candidates_generated": len(teacher_result.get("candidates") or []),
                    "training_texts_generated": len(teacher_result.get("training_texts") or []),
                    "salvaged_from_truncated_json": bool(teacher_result.get("salvaged_from_truncated_json")),
                    "text_fallback_used": bool(teacher_result.get("text_fallback_used")),
                    "previous_batch_status": teacher_prev.get("status"),
                    "previous_candidates_consumed": len(teacher_candidates),
                    "previous_training_text_rows_consumed": teacher_text_rows,
                "teacher_active": teacher_active,
                "teacher_period_cycles": TEACHER_PERIOD_CYCLES,
                "teacher_batch_age": teacher_batch_age,
                "cycles_remaining": teacher_cycles_remaining,
                "teacher_batch_candidates": len(teacher_all_candidates),
                "teacher_batch_texts": len(teacher_all_texts),
                "teacher_candidates_per_cycle": TEACHER_CANDIDATES_PER_CYCLE,
                "teacher_texts_per_cycle": TEACHER_TEXTS_PER_CYCLE,
                "teacher_candidates_consumed": teacher_candidates_consumed,
                "teacher_texts_consumed": teacher_texts_consumed,
                "teacher_data_consumed_per_cycle": {"candidates": teacher_candidates_consumed, "training_texts": teacher_texts_consumed, "adaptive_cycles": len(cycles)},
                "teacher_max_tokens": TEACHER_MAX_TOKENS,
                    "error": teacher_result.get("error"),
                },
                "gpu_used": False,
                "databricks_compute_used": False,
                "cost_inr": 0,
                "promotion_allowed": False,
                "resumed_from_volume": resumed_from,
                "folding": folding,
            "auto_expansion": auto_expansion,
                "weights_resume": weights_resume,
                "weights_saved": weights_saved,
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
