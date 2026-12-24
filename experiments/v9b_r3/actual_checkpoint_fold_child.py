"""Private actual-checkpoint CPU folding comparison. Read-only; writes only a redacted scratch receipt."""
from __future__ import annotations

import hashlib
import json
import os
import resource
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

GIB = 1024 ** 3
PANEL_SHA256 = "99a721b9441baa50dd880fc54cacaaeb18b968a3fa87053931467e31e60b91ec"
TOPOLOGY = {
    "peer_banks": 27,
    "expansion_blocks": 56,
    "parameters": 73_586_059,
    "persistent": 543_840_384,
    "semantic": 617_426_443,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def semantic_inventory(model, PeerBlockBank):
    parameters = dict(model.named_parameters())
    state = model.state_dict()
    require(set(parameters).issubset(state), "parameter/state inventory mismatch")
    parameter_count = sum(int(value.numel()) for value in parameters.values())
    persistent_count = sum(
        int(value.numel()) for name, value in state.items()
        if name not in parameters and not name.endswith("_scale")
    )
    return {
        "parameters": parameter_count,
        "persistent": persistent_count,
        "semantic": parameter_count + persistent_count,
        "peer_banks": len(model.peer_ids),
        "expansion_blocks": sum(
            len(peer.blocks) for _, peer in model.iter_peers()
            if isinstance(peer, PeerBlockBank)
        ),
    }


def state_digest(model, torch):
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


def task_accuracy(tasks, outputs, numeric_answer):
    parsed = 0
    correct = 0
    for task, output in zip(tasks, outputs):
        predicted = numeric_answer(output["generated_text"])
        expected = numeric_answer(str(task["expected"]))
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


def run_incremental(model, tokenizer, prompts, exact_batch_greedy, *, max_new_tokens, batch_size, fold, lvpa, portable_gemm=None):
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
        portable_gemm=portable_gemm,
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
    }


def energy_uj():
    values = []
    for path in Path("/sys/class/powercap").glob("intel-rapl*/energy_uj"):
        try:
            values.append(int(path.read_text().strip()))
        except (OSError, ValueError):
            pass
    return sum(values) if values else None


def write_receipt(root, receipt):
    (root / "fold.json").write_text(json.dumps(receipt, sort_keys=True, allow_nan=False))


def child(root: Path, binding: str, deadline: float) -> None:
    receipt = {
        "status": "HOLD",
        "stage": "ADMISSION",
        "source_binding": binding,
        "actual_model": False,
        "optimizer_steps": 0,
        "checkpoint_writes": 0,
        "remote_bytes_written": 0,
        "quality_claim_allowed": False,
        "promotion_allowed": False,
    }
    model = None
    started = time.monotonic()
    cpu_started = time.process_time()
    energy_start = energy_uj()
    try:
        from experiments.v9b_round7_pilot.admit import private, VOLUME
        private()
        require(root.is_absolute() and root.is_dir() and not root.is_symlink()
                and root.stat().st_uid == os.geteuid(), "scratch ownership")
        require(len(binding) == 40, "source binding")
        config = json.loads((root / "config.json").read_text())
        max_seconds = int(config["max_seconds"])
        max_new_tokens = int(config["max_new_tokens"])
        batch_size = int(config["batch_size"])
        prompt_count = int(config["prompt_count"])
        require(max_seconds <= 7200 and max_new_tokens <= 64 and batch_size == 2
                and prompt_count == 50, "evaluation bounds")

        receipt["stage"] = "PREFLIGHT"
        from experiments.v9b_round7_pilot.runtime import preflight_unified_actual
        threads = preflight_unified_actual()
        require(threads == 4, "locked CPU thread count")
        import torch
        torch.set_num_threads(threads)
        require(torch.version.cuda is None and not torch.cuda.is_available(), "CPU-only runtime")

        from bridge.private_v9b_bundle import PARENT, INPUTS, inventory
        from experiments.v9b_engine.resources import available_memory
        from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint, PeerBlockBank
        from vincent.neural_fusion.paired_checkpoint_eval import batch_greedy, build_panels
        from vincent.neural_fusion.vincent_native.training_and_datasets import (
            load_verified_trading_corpus, load_pinned_validation,
        )
        from vincent.neural_fusion.vincent_native.pilot_acceptance import numeric_answer
        from experiments.v9b_r3.cpu_inference_acceleration import exact_batch_greedy

        from experiments.v9b_r3.cpu_inference_acceleration import load_portable_gemm
        portable_gemm = None
        portable_gemm_path = os.environ.get("VINCENT_VFOLD_GEMM_LIBRARY", "").strip()
        if portable_gemm_path:
            portable_gemm = load_portable_gemm(portable_gemm_path)

        def guard(required_ram=GIB):
            require(time.monotonic() < deadline, "experiment deadline")
            require(available_memory() >= required_ram, "CPU memory envelope")

        receipt["stage"] = "CHECKPOINT_INVENTORY"
        inventory_before = inventory(VOLUME)
        require(len(inventory_before) == 16, "checkpoint asset inventory")
        checkpoint_root = VOLUME / PARENT.rstrip("/")
        inputs_root = VOLUME / INPUTS.rstrip("/")
        receipt["checkpoint_assets_verified"] = len(inventory_before)
        receipt["checkpoint_verified_bytes"] = sum(x["size"] for x in inventory_before.values())
        guard(6 * GIB)

        receipt["stage"] = "NATIVE_RESTORE"
        restore_started = time.perf_counter()
        model, tokenizer, _ = restore_expanded_checkpoint(checkpoint_root)
        restore_seconds = time.perf_counter() - restore_started
        receipt["actual_model"] = True
        receipt["tokenizer_sha256"] = tokenizer.sha256()
        inventory_counts = semantic_inventory(model, PeerBlockBank)
        require(
            inventory_counts["peer_banks"] == TOPOLOGY["peer_banks"]
            and inventory_counts["expansion_blocks"] == TOPOLOGY["expansion_blocks"]
            and inventory_counts["parameters"] == TOPOLOGY["parameters"]
            and inventory_counts["persistent"] == TOPOLOGY["persistent"]
            and inventory_counts["semantic"] == TOPOLOGY["semantic"],
            "actual checkpoint topology or semantic inventory",
        )
        require(config["max_len"] <= model.max_seq_len, "context bound")
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        state_before = state_digest(model, torch)
        receipt["restore_seconds"] = restore_seconds
        receipt["model_parameter_inventory"] = inventory_counts
        receipt["model_state_digest_verified"] = True

        receipt["stage"] = "HELDOUT_PANEL"
        guard(2 * GIB)
        train_rows, _ = load_verified_trading_corpus(inputs_root / "corpus")
        validation_rows, _ = load_pinned_validation(inputs_root / "validation")
        tasks, panel_evidence = build_panels(train_rows, validation_rows)
        require(
            len(tasks) == 176
            and panel_evidence.get("exact_prompt_overlap") == 0
            and panel_evidence.get("task_sha256") == PANEL_SHA256,
            "held-out panel identity or overlap",
        )
        grouped = {}
        for task in tasks:
            grouped.setdefault(task["family"], []).append(task)
        for rows in grouped.values():
            rows.sort(key=lambda row: (row["panel"], row["id"]))
        selected = []
        families = sorted(grouped)
        while len(selected) < prompt_count:
            progressed = False
            for family in families:
                if grouped[family]:
                    selected.append(grouped[family].pop(0))
                    progressed = True
                    if len(selected) == prompt_count:
                        break
            if not progressed:
                break
        require(len(selected) == prompt_count, "representative prompt selection")
        prompts = [task["prompt"] for task in selected]
        result = {
            "model_parameter_inventory": inventory_counts,
            "restore_seconds": restore_seconds,
            "heldout_suite_tasks": len(tasks),
            "selected_prompts": len(prompts),
            "selected_families": len({task["family"] for task in selected}),
            "selected_panels": dict(Counter(task["panel"] for task in selected)),
            "panel_sha256": panel_evidence["task_sha256"],
            "exact_prompt_overlap": panel_evidence["exact_prompt_overlap"],
            "coding_accuracy": None,
            "language_accuracy": None,
            "coding_language_gate": "BLOCKED_29_QUARANTINED_DATASETS",
        }

        receipt["stage"] = "EXISTING_ENGINE_REFERENCE"
        guard(2 * GIB)
        reference_outputs, existing = run_existing_engine_timed(
            model, tokenizer, prompts, batch_greedy,
            max_new_tokens=max_new_tokens, batch_size=batch_size,
        )
        existing["task_accuracy"] = task_accuracy(selected, reference_outputs, numeric_answer)
        result["existing_engine"] = existing

        receipt["stage"] = "OPTIMIZED_UNFOLDED"
        guard(2 * GIB)
        unfolded, unfolded_report, unfolded_wall = run_incremental(
            model, tokenizer, prompts, exact_batch_greedy,
            max_new_tokens=max_new_tokens, batch_size=batch_size, fold=False, lvpa=False,
        )
        result["optimized_unfolded"] = {
            "wall_seconds_including_audit": unfolded_wall,
            "token_agreement_vs_existing_engine": token_agreement(reference_outputs, unfolded),
            "task_accuracy": task_accuracy(selected, unfolded, numeric_answer),
            "latency": latency_summary(unfolded_report, batch_size),
            "logit_error": {
                "max_absolute": unfolded_report.get("max_abs_deviation"),
                "max_relative_to_row_max": unfolded_report.get("max_rel_deviation"),
                "relative_l2": unfolded_report.get("relative_l2_logit_deviation"),
            },
            "distribution": {
                "positions": unfolded_report.get("distribution_positions"),
                "kl_mean": unfolded_report.get("distribution_kl_mean"),
                "kl_max": unfolded_report.get("distribution_kl_max"),
                "total_variation_mean": unfolded_report.get("distribution_total_variation_mean"),
                "total_variation_max": unfolded_report.get("distribution_tv_max"),
            },
            "fallback_count": unfolded_report.get("fallback_count"),
        }

        receipt["stage"] = "FOLDED_FP32"
        guard(2 * GIB)
        folded, folded_report, folded_wall = run_incremental(
            model, tokenizer, prompts, exact_batch_greedy,
            max_new_tokens=max_new_tokens, batch_size=batch_size, fold=True, lvpa=False,
            portable_gemm=portable_gemm,
        )
        result["folded_fp32"] = {
            "wall_seconds_including_audit": folded_wall,
            "token_agreement_vs_existing_engine": token_agreement(reference_outputs, folded),
            "token_agreement_vs_unfolded": token_agreement(unfolded, folded),
            "task_accuracy": task_accuracy(selected, folded, numeric_answer),
            "latency": latency_summary(folded_report, batch_size),
            "logit_error": {
                "max_absolute": folded_report.get("max_abs_deviation"),
                "max_relative_to_row_max": folded_report.get("max_rel_deviation"),
                "relative_l2": folded_report.get("relative_l2_logit_deviation"),
            },
            "distribution": {
                "positions": folded_report.get("distribution_positions"),
                "kl_mean": folded_report.get("distribution_kl_mean"),
                "kl_max": folded_report.get("distribution_kl_max"),
                "total_variation_mean": folded_report.get("distribution_total_variation_mean"),
                "total_variation_max": folded_report.get("distribution_tv_max"),
            },
            "folded_branches": folded_report.get("folded_branches"),
            "portable_gemm_backend": folded_report.get("portable_gemm_backend"),
            "portable_gemm_calls": folded_report.get("portable_gemm_calls", 0),
            "portable_gemm_failures": folded_report.get("portable_gemm_failures", 0),
            "folded_operator_bytes": folded_report.get("folded_bytes"),
            "unique_folded_bytes": folded_report.get("unique_folded_bytes"),
            "branch_cse_hits": folded_report.get("branch_cse_hits"),
            "duplicate_branch_candidates": folded_report.get("duplicate_branch_candidates"),
            "duplicate_matrix_bytes": folded_report.get("duplicate_matrix_bytes"),
            "compile_seconds": folded_report.get("fold_compile_seconds"),
            "kv_cache_bytes": folded_report.get("kv_cache_bytes"),
            "fallback_count": folded_report.get("fallback_count"),
            "mode": folded_report.get("mode"),
        }

        receipt["stage"] = "FOLDED_FP32_LVPA"
        guard(2 * GIB)
        lvpa_outputs, lvpa_report, lvpa_wall = run_incremental(
            model, tokenizer, prompts, exact_batch_greedy,
            max_new_tokens=max_new_tokens, batch_size=batch_size, fold=True, lvpa=True,
        )
        result["folded_fp32_lvpa"] = {
            "wall_seconds_including_audit": lvpa_wall,
            "token_agreement_vs_existing_engine": token_agreement(reference_outputs, lvpa_outputs),
            "task_accuracy": task_accuracy(selected, lvpa_outputs, numeric_answer),
            "latency": latency_summary(lvpa_report, batch_size),
            "logit_error": {
                "max_absolute": lvpa_report.get("max_abs_deviation"),
                "max_relative_to_row_max": lvpa_report.get("max_rel_deviation"),
                "relative_l2": lvpa_report.get("relative_l2_logit_deviation"),
            },
            "distribution": {
                "positions": lvpa_report.get("distribution_positions"),
                "kl_mean": lvpa_report.get("distribution_kl_mean"),
                "kl_max": lvpa_report.get("distribution_kl_max"),
                "total_variation_mean": lvpa_report.get("distribution_total_variation_mean"),
                "total_variation_max": lvpa_report.get("distribution_tv_max"),
            },
            "folded_branches": lvpa_report.get("folded_branches"),
            "folded_operator_bytes": lvpa_report.get("folded_bytes"),
            "unique_folded_bytes": lvpa_report.get("unique_folded_bytes"),
            "branch_cse_hits": lvpa_report.get("branch_cse_hits"),
            "duplicate_branch_candidates": lvpa_report.get("duplicate_branch_candidates"),
            "duplicate_matrix_bytes": lvpa_report.get("duplicate_matrix_bytes"),
            "compile_seconds": lvpa_report.get("fold_compile_seconds"),
            "kv_cache_bytes": lvpa_report.get("kv_cache_bytes"),
            "mode": lvpa_report.get("mode"),
        }

        compile_seconds = folded_report.get("fold_compile_seconds")
        unfolded_decode = unfolded_report.get("decode_token_latency_seconds", [])
        folded_decode = folded_report.get("decode_token_latency_seconds", [])
        delta = (statistics.median(unfolded_decode) - statistics.median(folded_decode)) if unfolded_decode and folded_decode else None
        result["folded_fp32"]["compile_break_even_tokens"] = (
            compile_seconds / delta if compile_seconds is not None and delta is not None and delta > 0 else None
        )
        result["folded_fp32"]["measured_speedup_vs_unfolded"] = (
            statistics.median(unfolded_decode) / statistics.median(folded_decode)
            if unfolded_decode and folded_decode and statistics.median(folded_decode) > 0 else None
        )

        receipt["stage"] = "IMMUTABILITY"
        state_after = state_digest(model, torch)
        inventory_after = inventory(VOLUME)
        require(state_after == state_before, "in-memory model state changed")
        require(inventory_after == inventory_before, "checkpoint or input inventory changed")
        result["model_state_unchanged"] = True
        result["checkpoint_inventory_unchanged"] = True
        result["checkpoint_integrity_verified"] = True
        result["checkpoint_assets_verified"] = len(inventory_before)
        result["checkpoint_verified_bytes"] = sum(x["size"] for x in inventory_before.values())
        result["actual_model"] = True
        result["optimizer_steps"] = 0
        result["checkpoint_writes"] = 0
        result["remote_bytes_written"] = 0
        result["quality_claim_allowed"] = False
        result["promotion_allowed"] = False
        result["threads"] = threads
        result["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        result["cpu_seconds"] = time.process_time() - cpu_started
        result["wall_seconds"] = time.monotonic() - started
        result["cpu_utilization_percent"] = (
            100.0 * result["cpu_seconds"] / result["wall_seconds"] if result["wall_seconds"] else None
        )
        energy_end = energy_uj()
        result["energy_uj"] = (
            energy_end - energy_start if energy_start is not None and energy_end is not None and energy_end >= energy_start else None
        )
        receipt.update(status="COMPLETE", stage="COMPLETE", result=result)
    except ModuleNotFoundError as exc:
        receipt["error_type"] = type(exc).__name__
        receipt["error_module"] = getattr(exc, "name", None) or "UNKNOWN"
        raise
    except BaseException as exc:
        receipt["error_type"] = type(exc).__name__
        raise
    finally:
        receipt["elapsed_seconds"] = time.monotonic() - started
        receipt["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        write_receipt(root, receipt)


if __name__ == "__main__":
    child(Path(sys.argv[1]), sys.argv[2], float(sys.argv[3]))
