"""Resumable, read-only H-007 benchmark for the verified native V9B checkpoint.

Runs on the existing authorized GitHub native CPU workflow after H-003/H-004/H-006.
All prompts, outputs, token IDs, tensors and checkpoint bytes stay in runner memory.
Only sanitized numeric aggregates are written to the existing research-state branch.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import resource
import statistics
import time
from collections import Counter
from pathlib import Path

import torch

SCHEMA = "vincent-native-v9b-fold-progress-v1"
STAGE = "H-007"
RELEASE_ID = 484448688
PROMPT_COUNT = 50
CHUNK_SIZE = 5
MAX_NEW_TOKENS = 64
BATCH_SIZE = 2
MAX_RESUME_ATTEMPTS = 12
GIB = 1024 ** 3
MAX_FOLDED_BYTES = GIB
MEMORY_RESERVE_BYTES = 768 * 1024 ** 2


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _state_digest(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach()
        if value.is_quantized:
            value = value.int_repr()
        if value.layout != torch.strided:
            value = value.to_dense()
        value = value.cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(memoryview(value.view(torch.uint8).numpy()))
    return digest.hexdigest()


def _fold_source_digest(engine_dir, bridge_dir):
    root = Path(engine_dir)
    sources = (
        (root / "experiments/v9b_r3/cpu_inference_acceleration.py", "cpu_inference_acceleration.py"),
        (root / "experiments/v9b_r3/cpu_inference_bench.py", "cpu_inference_bench.py"),
        (root / "vincent/neural_fusion/bridge_fold.py", "bridge_fold.py"),
        (Path(bridge_dir) / "local_access.py", "local_access.py"),
    )
    digest = hashlib.sha256()
    for path, name in sources:
        require(path.is_file() and not path.is_symlink(), "fold source missing")
        raw = path.read_bytes()
        digest.update(name.encode("utf-8"))
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


def _estimate_fold_bytes(model):
    from vincent.neural_fusion.vincent_native.architecture import HeterogeneousPeerBranch
    from vincent.neural_fusion.bridge_fold import branch_kind

    total = 0
    for branch in (m for m in model.modules() if isinstance(m, HeterogeneousPeerBranch)):
        kind = branch_kind(branch)
        d = int(branch.in_bridge.in_features)
        mid = int(getattr(branch, "mid_dim", 0))
        out = int(branch.out_bridge.out_features)
        if kind in ("situ", "swiglu"):
            total += (2 * mid * d + out * mid) * 4
        elif kind == "matrix_proj":
            total += out * d * 4
        elif kind == "slice":
            total += d * d * 4
    return int(total)


def _peak_rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value * (1024 if os.name == "posix" else 1))


def _rejected_result(status, model, state_before, *, fold_sha, driver_sha, estimated_bytes=0,
                     available_bytes=None, error_type=None):
    unchanged = _state_digest(model) == state_before
    return {
        "id": "NAT-H007-CPU-FOLD",
        "hypothesis": "H-007-ACTUAL-617M-FP32-FOLD",
        "stage": STAGE,
        "status": status,
        "actual_model": True,
        "tested": 0,
        "finite": True,
        "model_state_unchanged": unchanged,
        "fold_source_sha256": fold_sha,
        "fold_driver_sha256": driver_sha,
        "estimated_folded_operator_bytes": int(estimated_bytes),
        "available_memory_bytes": available_bytes,
        "error_type": error_type,
        "semantic_coefficients": 617_426_443,
        "neural_banks": 27,
        "expansion_blocks": 56,
        "peak_rss_bytes": _peak_rss_bytes(),
        "checkpoint_writes": 0,
        "model_or_data_published": False,
        "controller_admission_candidate": False,
        "production_enabled": False,
        "default_path_unchanged": True,
        "optimizer_steps": 0,
        "remote_bytes_written": 0,
    }


def _safe_report(report):
    fields = (
        "mode", "prompts", "groups", "waves", "fallback_count", "audited_steps",
        "audited_rows", "max_abs_deviation", "max_rel_deviation", "min_margin",
        "decode_steps", "kv_cache_bytes", "prefill_seconds", "decode_seconds",
        "reference_seconds", "distribution_positions", "distribution_kl_sum",
        "distribution_kl_mean", "distribution_kl_max", "distribution_tv_sum",
        "distribution_total_variation_mean", "distribution_tv_max",
        "sum_sq_logit_error", "sum_sq_reference_logits",
        "relative_l2_logit_deviation", "decode_token_latency_seconds",
        "prefill_amortized_ttft_seconds", "fold_bridges", "lvpa",
        "value_cache_mode", "folded_branches", "folded_bytes",
        "fold_compile_seconds", "unique_folded_bytes", "duplicate_matrix_count",
        "duplicate_matrix_bytes", "duplicate_branch_groups",
        "duplicate_branch_candidates", "branch_cse_hits", "atol", "rtol",
    )
    result = {}
    for key in fields:
        value = report.get(key)
        if isinstance(value, (str, bool, int, float)) or value is None:
            result[key] = value
        elif isinstance(value, (list, tuple)) and all(
            isinstance(x, (int, float)) and math.isfinite(float(x)) for x in value
        ):
            result[key] = [float(x) for x in value]
    return result


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(float(x) for x in values)
    position = (len(ordered) - 1) * q / 100.0
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def latency_summary(report, batch_size):
    ttft = report.get("prefill_amortized_ttft_seconds", [])
    decode = report.get("decode_token_latency_seconds", [])
    median_decode = statistics.median(decode) if decode else None
    return {
        "ttft_median_ms": None if not ttft else 1000.0 * statistics.median(ttft),
        "ttft_p95_ms": None if not ttft else 1000.0 * percentile(ttft, 95),
        "decode_median_ms_per_token": None if median_decode is None else 1000.0 * median_decode,
        "decode_p95_ms_per_token": None if not decode else 1000.0 * percentile(decode, 95),
        "decode_tokens_per_second": None if not median_decode or median_decode <= 0 else 1.0 / median_decode,
        "timed_prefill_prompts": len(ttft),
        "timed_decode_steps": len(decode),
        "decode_batch_size": batch_size,
    }


def task_accuracy(tasks, outputs, numeric_answer, parse_expected):
    parsed = 0
    correct = 0
    for task, output in zip(tasks, outputs):
        predicted = numeric_answer(output["generated_text"])
        expected = parse_expected(task["expected"])
        parsed += int(predicted is not None)
        correct += int(predicted is not None and expected is not None and predicted == expected)
    return {
        "tested": len(tasks),
        "parsed": parsed,
        "exact": correct,
        "exact_accuracy": correct / len(tasks) if tasks else None,
    }


def token_agreement(reference, candidate):
    if len(reference) != len(candidate):
        return {"prompts_equal": False, "positions_equal": 0, "positions_total": 0}
    total = equal = prompt_equal = 0
    for left, right in zip(reference, candidate):
        a, b = left["generated_ids"], right["generated_ids"]
        total += max(len(a), len(b))
        equal += sum(x == y for x, y in zip(a, b))
        prompt_equal += int(a == b)
    return {
        "prompts_equal": prompt_equal == len(reference),
        "prompts_equal_count": prompt_equal,
        "prompts_total": len(reference),
        "positions_equal": equal,
        "positions_total": total,
    }


def run_incremental(model, tokenizer, prompts, exact_batch_greedy, *, max_new_tokens, batch_size, fold, lvpa, operator_compiler=None):
    report = {}
    started = time.perf_counter()
    outputs = exact_batch_greedy(
        model, tokenizer, prompts,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        decode_rows=batch_size,
        prefill_rows=1,
        audit="all",
        report=report,
        fold_bridges=fold,
        lvpa=lvpa,
        operator_compiler=operator_compiler,
        close_operator_compiler=operator_compiler is None,
    )
    return outputs, report, time.perf_counter() - started


def run_existing_engine_timed(model, tokenizer, prompts, batch_greedy, *, max_new_tokens, batch_size):
    """Instrument the existing full-context engine without changing its algorithm."""
    forward_times = []
    original_forward = model.forward
    had_instance_forward = "forward" in model.__dict__
    previous_instance_forward = model.__dict__.get("forward")

    def timed_forward(*args, **kwargs):
        started = time.perf_counter()
        try:
            return original_forward(*args, **kwargs)
        finally:
            forward_times.append(time.perf_counter() - started)

    model.forward = timed_forward
    started = time.perf_counter()
    try:
        outputs = batch_greedy(
            model, tokenizer, prompts,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
        )
    finally:
        if had_instance_forward:
            model.forward = previous_instance_forward
        else:
            delattr(model, "forward")
    wall = time.perf_counter() - started

    encoded = [
        tokenizer.encode(tokenizer.render_chat(
            [{"role": "user", "content": prompt}], add_generation_prompt=True
        ))
        for prompt in prompts
    ]
    order = sorted(range(len(prompts)), key=lambda i: (len(encoded[i]), i))
    prefill_times = []
    decode_times = []
    cursor = 0
    for start in range(0, len(order), batch_size):
        indexes = order[start:start + batch_size]
        steps = max(len(outputs[i]["generated_ids"]) for i in indexes)
        require(steps > 0 and cursor + steps <= len(forward_times), "baseline timing partition")
        prefill_times.append(forward_times[cursor])
        decode_times.extend(forward_times[cursor + 1:cursor + steps])
        cursor += steps
    require(cursor == len(forward_times), "baseline forward-call accounting")
    generated = sum(len(row["generated_ids"]) for row in outputs)
    return outputs, {
        "wall_seconds": wall,
        "generated_tokens": generated,
        "tokens_per_second": generated / wall if wall else None,
        "batch_prefill_forward_median_ms": 1000.0 * statistics.median(prefill_times),
        "batch_prefill_forward_p95_ms": 1000.0 * percentile(prefill_times, 95),
        "decode_forward_median_ms_per_step": None if not decode_times else 1000.0 * statistics.median(decode_times),
        "decode_forward_p95_ms_per_step": None if not decode_times else 1000.0 * percentile(decode_times, 95),
        "forward_calls": len(forward_times),
        "batches": len(prefill_times),
        "prefill_forward_seconds": [float(x) for x in prefill_times],
        "decode_forward_seconds": [float(x) for x in decode_times],
    }


def energy_uj():
    values = []
    for path in Path("/sys/class/powercap").glob("intel-rapl*/energy_uj"):
        try:
            values.append(int(path.read_text().strip()))
        except (OSError, ValueError):
            pass
    return sum(values) if values else None




def _validate_progress(progress, *, panel_sha256, script_sha256, fold_sha256, driver_sha256):
    if not isinstance(progress, dict):
        return False
    if progress.get("schema") != SCHEMA or progress.get("stage") != STAGE:
        return False
    if progress.get("release_id") != RELEASE_ID:
        return False
    if progress.get("panel_sha256") != panel_sha256:
        return False
    if progress.get("script_sha256") != script_sha256:
        return False
    if progress.get("fold_source_sha256") != fold_sha256:
        return False
    if progress.get("fold_driver_sha256") != driver_sha256:
        return False
    if progress.get("tested") != PROMPT_COUNT or progress.get("chunk_size") != CHUNK_SIZE:
        return False
    if progress.get("checkpoint_writes") != 0 or progress.get("model_or_data_published") is not False:
        return False
    if progress.get("status") == "COMPLETED":
        result = progress.get("final_result")
        return bool(
            progress.get("completed_count") == PROMPT_COUNT
            and progress.get("resume_cursor") == PROMPT_COUNT
            and isinstance(progress.get("chunks"), list)
            and len(progress["chunks"]) == PROMPT_COUNT // CHUNK_SIZE
            and all(
                isinstance(chunk, dict)
                and chunk.get("start") == index * CHUNK_SIZE
                and chunk.get("count") == CHUNK_SIZE
                and all(isinstance(chunk.get(key), dict) for key in ("baseline", "unfolded", "folded", "lvpa"))
                for index, chunk in enumerate(progress["chunks"])
            )
            and isinstance(result, dict)
            and result.get("stage") == STAGE
            and result.get("tested") == PROMPT_COUNT
            and (
                result.get("model_state_unchanged") is True
                or result.get("status") == "REJECTED_MODEL_MUTATION"
            )
            and result.get("checkpoint_writes") == 0
            and result.get("fold_source_sha256") == fold_sha256
            and result.get("fold_driver_sha256") == driver_sha256
        )
    if progress.get("status") != "PARTIAL_PROGRESS_SAVED":
        return False
    completed = progress.get("completed_count")
    cursor = progress.get("resume_cursor")
    attempts = progress.get("resume_attempts")
    chunks = progress.get("chunks")
    if type(completed) is not int or type(cursor) is not int or completed != cursor:
        return False
    if not 0 <= completed < PROMPT_COUNT:
        return False
    if type(attempts) is not int or not 0 <= attempts < MAX_RESUME_ATTEMPTS:
        return False
    if not isinstance(chunks, list) or completed != sum(int(c.get("count", -1)) for c in chunks if isinstance(c, dict)):
        return False
    expected_start = 0
    for chunk in chunks:
        if not isinstance(chunk, dict) or chunk.get("start") != expected_start:
            return False
        count = chunk.get("count")
        if type(count) is not int or count < 1 or count > CHUNK_SIZE:
            return False
        if not all(isinstance(chunk.get(key), dict) for key in ("baseline", "unfolded", "folded", "lvpa")):
            return False
        expected_start += count
    return expected_start == completed


def _new_progress(*, panel_sha256, script_sha256, fold_sha256, driver_sha256, parent_run_id):
    return {
        "schema": SCHEMA,
        "status": "PARTIAL_PROGRESS_SAVED",
        "stage": STAGE,
        "release_id": RELEASE_ID,
        "panel_sha256": panel_sha256,
        "script_sha256": script_sha256,
        "fold_source_sha256": fold_sha256,
        "fold_driver_sha256": driver_sha256,
        "tested": PROMPT_COUNT,
        "chunk_size": CHUNK_SIZE,
        "completed_count": 0,
        "resume_cursor": 0,
        "resume_attempts": 0,
        "chunks": [],
        "compile_seconds_accumulated": 0.0,
        "last_parent_run_id": str(parent_run_id),
        "checkpoint_writes": 0,
        "model_or_data_published": False,
    }


def _aggregate_variant(chunks, key, *, baseline=False):
    records = [c[key] for c in chunks]
    tokens = sum(int(r.get("generated_tokens", 0)) for r in records)
    accuracy_exact = sum(int(r.get("accuracy", {}).get("exact", 0)) for r in records)
    accuracy_parsed = sum(int(r.get("accuracy", {}).get("parsed", 0)) for r in records)
    tested = sum(int(r.get("accuracy", {}).get("tested", 0)) for r in records)
    if baseline:
        wall = sum(float(r.get("wall_seconds", 0.0)) for r in records)
        ttft = [x for r in records for x in r.get("ttft_seconds", [])]
        decode = [x for r in records for x in r.get("decode_seconds", [])]
        return {
            "wall_seconds": wall,
            "generated_tokens": tokens,
            "tokens_per_second": tokens / wall if wall > 0 else None,
            "accuracy": {"tested": tested, "parsed": accuracy_parsed, "exact": accuracy_exact,
                         "exact_accuracy": accuracy_exact / tested if tested else None},
            "ttft": latency_summary({"prefill_amortized_ttft_seconds": ttft,
                                     "decode_token_latency_seconds": decode}, BATCH_SIZE),
        }

    reports = [r.get("report", {}) for r in records]
    ttft = [x for rep in reports for x in rep.get("prefill_amortized_ttft_seconds", [])]
    decode = [x for rep in reports for x in rep.get("decode_token_latency_seconds", [])]
    wall = sum(float(r.get("wall_seconds", 0.0)) for r in records)
    model_compute = sum(float(rep.get("prefill_seconds", 0.0)) + float(rep.get("decode_seconds", 0.0))
                        for rep in reports)
    reference = sum(float(rep.get("reference_seconds", 0.0)) for rep in reports)
    fallbacks = sum(int(rep.get("fallback_count", 0)) for rep in reports)
    effective_runtime = max(0.0, wall - reference) if fallbacks == 0 else wall
    positions = sum(int(rep.get("distribution_positions", 0)) for rep in reports)
    kl_sum = sum(float(rep.get("distribution_kl_sum", 0.0)) for rep in reports)
    tv_sum = sum(float(rep.get("distribution_tv_sum", 0.0)) for rep in reports)
    err_sq = sum(float(rep.get("sum_sq_logit_error", 0.0)) for rep in reports)
    ref_sq = sum(float(rep.get("sum_sq_reference_logits", 0.0)) for rep in reports)
    agreement = [r.get("agreement") for r in records if r.get("agreement")]
    prompt_equal = sum(int(a.get("prompts_equal_count", 0)) for a in agreement)
    prompt_total = sum(int(a.get("prompts_total", 0)) for a in agreement)
    position_equal = sum(int(a.get("positions_equal", 0)) for a in agreement)
    position_total = sum(int(a.get("positions_total", 0)) for a in agreement)
    return {
        "wall_seconds_including_audit": wall,
        "runtime_seconds_including_reference_checks": wall,
        "model_compute_seconds": model_compute,
        "effective_runtime_seconds": effective_runtime,
        "generated_tokens": tokens,
        "tokens_per_second": tokens / effective_runtime if effective_runtime > 0 else None,
        "accuracy": {"tested": tested, "parsed": accuracy_parsed, "exact": accuracy_exact,
                     "exact_accuracy": accuracy_exact / tested if tested else None},
        "greedy_token_agreement": prompt_equal / prompt_total if prompt_total else None,
        "greedy_prompts_equal": prompt_equal,
        "greedy_prompts_total": prompt_total,
        "token_positions_agreement": position_equal / position_total if position_total else None,
        "token_positions_equal": position_equal,
        "token_positions_total": position_total,
        "fallback_count": fallbacks,
        "max_absolute_logit_error": max((float(r.get("max_abs_deviation", 0.0)) for r in reports), default=0.0),
        "max_relative_logit_error": max((float(r.get("max_rel_deviation", 0.0)) for r in reports), default=0.0),
        "relative_l2_logit_error": math.sqrt(err_sq / ref_sq) if ref_sq > 0 else None,
        "kl_divergence_mean": kl_sum / positions if positions else None,
        "kl_divergence_max": max((float(r.get("distribution_kl_max", 0.0)) for r in reports), default=0.0),
        "total_variation_mean": tv_sum / positions if positions else None,
        "total_variation_max": max((float(r.get("distribution_tv_max", 0.0)) for r in reports), default=0.0),
        "latency": latency_summary({"prefill_amortized_ttft_seconds": ttft,
                                    "decode_token_latency_seconds": decode}, BATCH_SIZE),
        "audit_reference_seconds": reference,
    }


def _candidate_gate(candidate, baseline_accuracy, *, speedup, existing_speedup):
    accuracy = candidate.get("accuracy", {})
    finite_metrics = (
        "max_absolute_logit_error", "max_relative_logit_error", "relative_l2_logit_error",
        "kl_divergence_mean", "total_variation_mean",
    )
    return bool(
        all(candidate.get(key) is not None and math.isfinite(float(candidate[key])) for key in finite_metrics)
        and candidate.get("greedy_token_agreement") == 1.0
        and candidate.get("token_positions_agreement") == 1.0
        and accuracy.get("tested") == baseline_accuracy.get("tested") == PROMPT_COUNT
        and accuracy.get("exact") == baseline_accuracy.get("exact")
        and candidate.get("fallback_count") == 0
        and candidate.get("max_absolute_logit_error") is not None
        and candidate.get("max_absolute_logit_error") <= 1e-3
        and candidate.get("max_relative_logit_error") is not None
        and candidate.get("max_relative_logit_error") <= 1e-3
        and candidate.get("relative_l2_logit_error") <= 1e-3
        and candidate.get("kl_divergence_mean") is not None
        and candidate.get("kl_divergence_mean") <= 1e-4
        and candidate.get("total_variation_mean") is not None
        and candidate.get("total_variation_mean") <= 1e-3
        and speedup is not None
        and speedup >= 1.5
        and existing_speedup is not None
        and existing_speedup >= 1.0
    )


def run_h007(
    model,
    tokenizer,
    volume,
    *,
    bridge_dir,
    engine_dir,
    state_session,
    token,
    parent_run_id,
    script_sha256,
    soft_deadline_wall,
    load_progress,
    save_progress,
):
    from vincent.neural_fusion.vincent_native.training_and_datasets import (
        load_verified_trading_corpus, load_pinned_validation
    )
    from vincent.neural_fusion.paired_checkpoint_eval import build_panels, batch_greedy
    from vincent.neural_fusion.vincent_native.pilot_acceptance import numeric_answer
    from vincent_native_v9b_diagnostics import parse_expected
    from experiments.v9b_r3.cpu_inference_acceleration import (
        available_memory_bytes, exact_batch_greedy
    )
    from vincent.neural_fusion.bridge_fold import BridgeFolder
    from local_access import PANEL

    require(model.training is False, "native model must be in evaluation mode")
    require(all(not p.requires_grad for p in model.parameters()), "native model must be frozen")
    fold_sha = _fold_source_digest(engine_dir, bridge_dir)
    driver_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    root = os.path.join(volume, "native_unification_inputs_v2")
    train_rows, _ = load_verified_trading_corpus(os.path.join(root, "corpus"))
    validation_rows, _ = load_pinned_validation(os.path.join(root, "validation"))
    tasks, evidence = build_panels(train_rows, validation_rows)
    require(
        len(tasks) == 176 and evidence.get("exact_prompt_overlap") == 0
        and evidence.get("task_sha256") == PANEL,
        "native H-007 panel identity",
    )

    grouped = {}
    for task in tasks:
        grouped.setdefault(task["family"], []).append(task)
    for rows in grouped.values():
        rows.sort(key=lambda row: (row["panel"], row["id"]))
    selected = []
    families = sorted(grouped)
    while len(selected) < PROMPT_COUNT:
        progressed = False
        for family in families:
            if grouped[family]:
                selected.append(grouped[family].pop(0))
                progressed = True
                if len(selected) == PROMPT_COUNT:
                    break
        if not progressed:
            break
    require(len(selected) == PROMPT_COUNT, "H-007 stratified sample incomplete")
    require(all(len(tokenizer.encode(tokenizer.render_chat(
        [{"role": "user", "content": t["prompt"]}], add_generation_prompt=True
    ))) + MAX_NEW_TOKENS <= model.max_seq_len for t in selected), "H-007 context overflow")

    state_before = _state_digest(model)
    loaded, progress_sha = load_progress()
    if (isinstance(loaded, dict) and loaded.get("schema") == SCHEMA
            and loaded.get("stage") == STAGE
            and loaded.get("status") == "PARTIAL_PROGRESS_SAVED"
            and int(loaded.get("resume_attempts", 0)) >= MAX_RESUME_ATTEMPTS):
        return _rejected_result(
            "REJECTED_RESUME_LIMIT", model, state_before,
            fold_sha=fold_sha, driver_sha=driver_sha,
        )
    if _validate_progress(loaded, panel_sha256=PANEL, script_sha256=script_sha256,
                          fold_sha256=fold_sha, driver_sha256=driver_sha):
        progress = loaded
        if progress.get("status") == "COMPLETED":
            return dict(progress["final_result"])
        progress["resume_attempts"] = int(progress.get("resume_attempts", 0)) + 1
    else:
        progress = _new_progress(panel_sha256=PANEL, script_sha256=script_sha256,
                                 fold_sha256=fold_sha, driver_sha256=driver_sha,
                                 parent_run_id=parent_run_id)

    progress["last_parent_run_id"] = str(parent_run_id)
    progress_sha = save_progress(progress, progress_sha)
    estimated_bytes = _estimate_fold_bytes(model)
    available = available_memory_bytes()
    if estimated_bytes <= 0:
        return _rejected_result(
            "REJECTED_NO_FOLDABLE_OPERATORS", model, state_before,
            fold_sha=fold_sha, driver_sha=driver_sha, estimated_bytes=estimated_bytes,
            available_bytes=available,
        )
    if estimated_bytes > MAX_FOLDED_BYTES or available is None or available < estimated_bytes + MEMORY_RESERVE_BYTES:
        return _rejected_result(
            "REJECTED_RESOURCE_ENVELOPE", model, state_before,
            fold_sha=fold_sha, driver_sha=driver_sha, estimated_bytes=estimated_bytes,
            available_bytes=available,
        )
    model.eval()

    compile_started = time.perf_counter()
    folder = BridgeFolder(model, install=False)
    try:
        try:
            fold_info = folder.prepare()
        except Exception as exc:
            return _rejected_result(
                "REJECTED_COMPILER_FAILURE", model, state_before,
                fold_sha=fold_sha, driver_sha=driver_sha, estimated_bytes=estimated_bytes,
                available_bytes=available, error_type=type(exc).__name__,
            )
        compile_seconds = time.perf_counter() - compile_started
        if fold_info.get("folded_branches", 0) <= 0 or fold_info.get("folded_bytes", 0) > MAX_FOLDED_BYTES:
            return _rejected_result(
                "REJECTED_COMPILED_RESOURCE_ENVELOPE", model, state_before,
                fold_sha=fold_sha, driver_sha=driver_sha, estimated_bytes=estimated_bytes,
                available_bytes=available,
            )
        folder.compile_report = dict(fold_info)
        progress["compile_seconds_accumulated"] = (
            float(progress.get("compile_seconds_accumulated", 0.0)) + compile_seconds
        )
        progress_sha = save_progress(progress, progress_sha)

        cursor = int(progress["resume_cursor"])
        while cursor < PROMPT_COUNT:
            if time.perf_counter() >= soft_deadline_wall and cursor > 0:
                break
            batch = selected[cursor:cursor + CHUNK_SIZE]
            prompts = [t["prompt"] for t in batch]
            try:
                baseline_outputs, baseline, _ = run_existing_engine_timed(
                    model, tokenizer, prompts, batch_greedy,
                    max_new_tokens=MAX_NEW_TOKENS, batch_size=BATCH_SIZE,
                )
                baseline["accuracy"] = task_accuracy(batch, baseline_outputs, numeric_answer, parse_expected)
                baseline_record = {
                    "wall_seconds": float(baseline["wall_seconds"]),
                    "generated_tokens": int(baseline["generated_tokens"]),
                    "accuracy": baseline["accuracy"],
                    "ttft_seconds": baseline["prefill_forward_seconds"],
                    "decode_seconds": baseline["decode_forward_seconds"],
                }

                unfolded, unfolded_report, unfolded_wall = run_incremental(
                    model, tokenizer, prompts, exact_batch_greedy,
                    max_new_tokens=MAX_NEW_TOKENS, batch_size=BATCH_SIZE,
                    fold=False, lvpa=False,
                )
                folded, folded_report, folded_wall = run_incremental(
                    model, tokenizer, prompts, exact_batch_greedy,
                    max_new_tokens=MAX_NEW_TOKENS, batch_size=BATCH_SIZE,
                    fold=True, lvpa=False, operator_compiler=folder,
                )
                lvpa, lvpa_report, lvpa_wall = run_incremental(
                    model, tokenizer, prompts, exact_batch_greedy,
                    max_new_tokens=MAX_NEW_TOKENS, batch_size=BATCH_SIZE,
                    fold=True, lvpa=True, operator_compiler=folder,
                )
            except Exception as exc:
                diagnostic_type = type(exc).__name__
                if "Exact token audit mismatch" in str(exc):
                    return _rejected_result(
                        "REJECTED_NUMERICAL_DRIFT", model, state_before,
                        fold_sha=fold_sha, driver_sha=driver_sha,
                        estimated_bytes=estimated_bytes, available_bytes=available,
                        error_type=diagnostic_type,
                    )
                if isinstance(exc, (ValueError, TypeError, AttributeError, AssertionError, MemoryError)):
                    return _rejected_result(
                        "REJECTED_RUNTIME_VALIDATION", model, state_before,
                        fold_sha=fold_sha, driver_sha=driver_sha,
                        estimated_bytes=estimated_bytes, available_bytes=available,
                        error_type=diagnostic_type,
                    )
                progress["resume_attempts"] = int(progress.get("resume_attempts", 0)) + 1
                progress["last_error_type"] = diagnostic_type
                progress["last_parent_run_id"] = str(parent_run_id)
                progress_sha = save_progress(progress, progress_sha)
                if progress["resume_attempts"] >= MAX_RESUME_ATTEMPTS:
                    return _rejected_result(
                        "REJECTED_RETRY_LIMIT", model, state_before,
                        fold_sha=fold_sha, driver_sha=driver_sha,
                        estimated_bytes=estimated_bytes, available_bytes=available,
                        error_type=diagnostic_type,
                    )
                return {
                    "status": "PARTIAL_PROGRESS_SAVED",
                    "stage": STAGE,
                    "actual_model": True,
                    "completed_count": int(progress["completed_count"]),
                    "tested": PROMPT_COUNT,
                    "resume_cursor": int(progress["resume_cursor"]),
                    "resume_attempts": int(progress["resume_attempts"]),
                    "compile_seconds_accumulated": progress["compile_seconds_accumulated"],
                    "checkpoint_writes": 0,
                }

            def record(outputs, report, wall):
                return {
                    "wall_seconds": float(wall),
                    "generated_tokens": sum(len(r["generated_ids"]) for r in outputs),
                    "accuracy": task_accuracy(batch, outputs, numeric_answer, parse_expected),
                    "agreement": token_agreement(baseline_outputs, outputs),
                    "report": _safe_report(report),
                }

            chunk_record = {
                "start": cursor,
                "count": len(batch),
                "baseline": baseline_record,
                "unfolded": record(unfolded, unfolded_report, unfolded_wall),
                "folded": record(folded, folded_report, folded_wall),
                "lvpa": record(lvpa, lvpa_report, lvpa_wall),
            }
            progress["chunks"].append(chunk_record)
            cursor += len(batch)
            progress["completed_count"] = cursor
            progress["resume_cursor"] = cursor
            progress["last_parent_run_id"] = str(parent_run_id)
            progress["checkpoint_writes"] = 0
            progress["model_or_data_published"] = False
            progress_sha = save_progress(progress, progress_sha)
            if cursor < PROMPT_COUNT and time.perf_counter() >= soft_deadline_wall:
                break

        if cursor < PROMPT_COUNT:
            progress["status"] = "PARTIAL_PROGRESS_SAVED"
            progress["last_parent_run_id"] = str(parent_run_id)
            progress["resume_attempts"] = int(progress.get("resume_attempts", 0))
            progress_sha = save_progress(progress, progress_sha)
            return {
                "status": "PARTIAL_PROGRESS_SAVED",
                "stage": STAGE,
                "actual_model": True,
                "completed_count": cursor,
                "tested": PROMPT_COUNT,
                "resume_cursor": cursor,
                "resume_attempts": progress["resume_attempts"],
                "compile_seconds_accumulated": progress["compile_seconds_accumulated"],
                "checkpoint_writes": 0,
            }

        chunks = progress["chunks"]
        baseline = _aggregate_variant(chunks, "baseline", baseline=True)
        unfolded = _aggregate_variant(chunks, "unfolded")
        folded = _aggregate_variant(chunks, "folded")
        lvpa_result = _aggregate_variant(chunks, "lvpa")
        compile_total = float(progress.get("compile_seconds_accumulated", 0.0))
        folded_speedup = (
            unfolded["effective_runtime_seconds"] /
            max(folded["effective_runtime_seconds"] + compile_total, 1e-9)
        )
        lvpa_speedup = (
            unfolded["effective_runtime_seconds"] /
            max(lvpa_result["effective_runtime_seconds"] + compile_total, 1e-9)
        )
        folded_existing_speedup = baseline["wall_seconds"] / max(
            folded["effective_runtime_seconds"] + compile_total, 1e-9
        )
        lvpa_existing_speedup = baseline["wall_seconds"] / max(
            lvpa_result["effective_runtime_seconds"] + compile_total, 1e-9
        )
        folded_ok = _candidate_gate(
            folded, baseline["accuracy"], speedup=folded_speedup,
            existing_speedup=folded_existing_speedup,
        )
        lvpa_ok = _candidate_gate(
            lvpa_result, baseline["accuracy"], speedup=lvpa_speedup,
            existing_speedup=lvpa_existing_speedup,
        )
        candidates = []
        if folded_ok:
            candidates.append(("bridge_fold_fp32", folded_speedup))
        if lvpa_ok:
            candidates.append(("bridge_fold_fp32_lvpa", lvpa_speedup))
        candidates.sort(key=lambda item: item[1], reverse=True)
        selected_candidate = candidates[0][0] if candidates else None
        selected_metrics = lvpa_result if selected_candidate == "bridge_fold_fp32_lvpa" else folded
        selected_result = lvpa_result if selected_candidate == "bridge_fold_fp32_lvpa" else folded
        model_after = _state_digest(model)
        model_unchanged = model_after == state_before
        if not model_unchanged:
            candidates = []
            selected_candidate = None
            selected_metrics = {}
        status = "ACCEPTED" if candidates else ("REJECTED_MODEL_MUTATION" if not model_unchanged else "REJECTED")
        final_result = {
            "id": "NAT-H007-CPU-FOLD",
            "hypothesis": "H-007-ACTUAL-617M-FP32-FOLD",
            "stage": STAGE,
            "status": status,
            "actual_model": True,
            "tested": PROMPT_COUNT,
            "exact_correct": baseline["accuracy"]["exact"],
            "exact_accuracy": baseline["accuracy"]["exact_accuracy"],
            "accuracy": selected_metrics.get("accuracy"),
            "baseline_accuracy": baseline["accuracy"],
            "max_absolute_logit_error": selected_metrics.get("max_absolute_logit_error"),
            "max_relative_logit_error": selected_metrics.get("max_relative_logit_error"),
            "relative_l2_logit_error": selected_metrics.get("relative_l2_logit_error"),
            "kl_divergence_mean": selected_metrics.get("kl_divergence_mean"),
            "total_variation_mean": selected_metrics.get("total_variation_mean"),
            "fallback_count": selected_metrics.get("fallback_count"),
            "greedy_token_agreement": selected_metrics.get("greedy_token_agreement"),
            "token_positions_agreement": selected_metrics.get("token_positions_agreement"),
            "selected_families": len(families),
            "selected_panels": dict(Counter(t["panel"] for t in selected)),
            "semantic_coefficients": 617_426_443,
            "neural_banks": 27,
            "expansion_blocks": 56,
            "baseline": baseline,
            "optimized_unfolded": unfolded,
            "folded_fp32": folded,
            "folded_fp32_lvpa": lvpa_result,
            "compile_seconds": compile_total,
            "compile_break_even_prompts": (
                compile_total / max(
                    (unfolded["effective_runtime_seconds"] - selected_result["effective_runtime_seconds"]) / PROMPT_COUNT,
                    1e-9,
                )
                if unfolded["effective_runtime_seconds"] > selected_result["effective_runtime_seconds"] else None
            ),
            "compile_break_even_prompts_folded": (
                compile_total / max(
                    (unfolded["effective_runtime_seconds"] - folded["effective_runtime_seconds"]) / PROMPT_COUNT,
                    1e-9,
                )
                if unfolded["effective_runtime_seconds"] > folded["effective_runtime_seconds"] else None
            ),
            "compile_break_even_prompts_lvpa": (
                compile_total / max(
                    (unfolded["effective_runtime_seconds"] - lvpa_result["effective_runtime_seconds"]) / PROMPT_COUNT,
                    1e-9,
                )
                if unfolded["effective_runtime_seconds"] > lvpa_result["effective_runtime_seconds"] else None
            ),
            "speedup_vs_unfolded_fp32": round(candidates[0][1] if candidates else folded_speedup, 6),
            "speedup_vs_existing_engine": round(
                lvpa_existing_speedup if selected_candidate == "bridge_fold_fp32_lvpa" else folded_existing_speedup, 6
            ),
            "estimated_folded_operator_bytes": estimated_bytes,
            "folded_fp32_speedup_vs_unfolded": round(folded_speedup, 6),
            "lvpa_speedup_vs_unfolded_fp32": round(lvpa_speedup, 6),
            "selected_candidate": selected_candidate,
            "finite": True,
            "model_state_unchanged": model_unchanged,
            "fold_source_sha256": fold_sha,
            "fold_driver_sha256": driver_sha,
            "folded_branches": fold_info.get("folded_branches"),
            "folded_operator_bytes": fold_info.get("folded_bytes"),
            "unique_folded_operator_bytes": fold_info.get("unique_folded_bytes"),
            "duplicate_matrix_count": fold_info.get("duplicate_matrix_count"),
            "duplicate_matrix_bytes": fold_info.get("duplicate_matrix_bytes"),
            "duplicate_branch_groups": fold_info.get("duplicate_branch_groups"),
            "duplicate_branch_candidates": fold_info.get("duplicate_branch_candidates"),
            "branch_cse_hits": folder.branch_cse_hits,
            "peak_rss_bytes": _peak_rss_bytes(),
            "checkpoint_writes": 0,
            "model_or_data_published": False,
            "controller_admission_candidate": bool(candidates),
            "production_enabled": False,
            "default_path_unchanged": True,
            "optimizer_steps": 0,
            "remote_bytes_written": 0,
        }
        progress["status"] = "COMPLETED"
        progress["final_result"] = final_result
        progress["last_parent_run_id"] = str(parent_run_id)
        progress_sha = save_progress(progress, progress_sha)
        return final_result
    finally:
        folder.close()
