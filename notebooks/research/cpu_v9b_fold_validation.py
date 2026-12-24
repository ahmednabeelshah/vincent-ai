# Databricks notebook source
# Stage II read-only actual-checkpoint comparison. CPU-only; no training or checkpoint writes.
# The native model source is pinned separately from this research branch.
# MAGIC %sh
# MAGIC set -euo pipefail
# MAGIC ENGINE_DIR=/tmp/v9b-engine-957dec79aaf5c074a188f443831b72f6526f76b5
# MAGIC rm -rf "$ENGINE_DIR"
# MAGIC git init "$ENGINE_DIR"
# MAGIC git -C "$ENGINE_DIR" remote add origin https://github.com/ahmednabeelshah/vincent-ai.git
# MAGIC git -C "$ENGINE_DIR" sparse-checkout init --cone
# MAGIC git -C "$ENGINE_DIR" sparse-checkout set experiments/v9b_engine experiments/v9b_next vincent/neural_fusion vincent/fusion_research
# MAGIC git -C "$ENGINE_DIR" fetch --depth=1 --filter=blob:none origin 957dec79aaf5c074a188f443831b72f6526f76b5
# MAGIC git -C "$ENGINE_DIR" checkout --detach FETCH_HEAD
# MAGIC test "$(git -C "$ENGINE_DIR" rev-parse HEAD)" = "957dec79aaf5c074a188f443831b72f6526f76b5"
# COMMAND ----------
# MAGIC %uv pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple -r /tmp/v9b-engine-957dec79aaf5c074a188f443831b72f6526f76b5/experiments/v9b_next/requirements.lock
# COMMAND ----------
dbutils.library.restartPython()
# COMMAND ----------
"""Compare the private V9B checkpoint using its exact pinned native engine source.

The notebook reads the private Unity Catalog volume directly. It never copies
checkpoint bytes to GitHub, emits prompts or model outputs, writes checkpoints,
trains, or calls external APIs. The only network fetch is the public, immutable
engine source commit; no credential is used. All results are aggregate/redacted.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import gc
import hashlib
import importlib.util
import json
import resource
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ENGINE_COMMIT = "957dec79aaf5c074a188f443831b72f6526f76b5"
ENGINE_ROOT = Path("/tmp/v9b-engine-" + ENGINE_COMMIT)
BRANCH_PINS = {
    "bridge/private_v9b_bundle.py": "2a8632fdd55208c8a86c74d3fdd5b7c4f7a4c4d4",
    "experiments/v9b_r3/cpu_inference_acceleration.py": "60bdf9f184341020a01b914a906567680d712446",
    "experiments/v9b_r3/private_checkpoint_restore.py": "e4c162c78bb1ebc836681a72f6d7a670c6acee6a",
    "vincent/neural_fusion/bridge_fold.py": "31abcb219ea42337705b305b4242292e6d6ab404",
}
ENGINE_PINS = {
    "experiments/v9b_engine/resources.py": "808978956162bf072a4dbdefd642f85b025ba1ab",
    "experiments/v9b_next/requirements.lock": "2473160852fc3d304c1e2b9b8d0e30a44a9c4c93",
    "vincent/neural_fusion/expanded_fusion.py": "4a9e863115766f34bdee95b14a821bebe194781d",
    "vincent/neural_fusion/vincent_native/architecture.py": "99de2137443076c93b834db8984ec4db686faebd",
    "vincent/neural_fusion/vincent_native/tokenizer.py": "5ec874f16d40e32a61a50b8f7fbd28362657ff77",
    "vincent/neural_fusion/kimi_situ_expansion.py": "039f12bd30107ce2cf9cc460a9b199f0603abeda",
    "vincent/neural_fusion/vincent_native/alignment_and_compression.py": "7478ad55010a0709c64d992b6e810fbd67ca297f",
    "vincent/neural_fusion/paired_checkpoint_eval.py": "495cc45ef80216930edcd811817883169e6f072f",
    "vincent/neural_fusion/vincent_native/training_and_datasets.py": "8b0cb14f381dbc2622b0b372868e293f32e4dd8f",
    "vincent/neural_fusion/frontier_datasets.py": "060d6e26f737cb10ac558b4f243c8fc3b62caec4",
    "vincent/neural_fusion/arithmetic_continuation.py": "2bb080e8e08fdb8ce3f4df53749232022540b8fe",
    "vincent/neural_fusion/structured_arithmetic.py": "a371731147b6397b98e8995eec4467fe6c615223",
    "vincent/neural_fusion/build_trading_corpus.py": "798ad22ecb121ffde19835b074f30ddf0dde45b0",
    "vincent/neural_fusion/vincent_native/pilot_acceptance.py": "be13bb014f809e19b7207417ab9de294204292bc",
    "vincent/neural_fusion/vincent_native/generated_references.py": "ba4765a2f8e118646a29dfecd28d54eb5a5aeda2",
    "vincent/neural_fusion/fusion_architecture.py": "cbd1e9124cbad3ff15e7a34ff1b63f57d7e6da29",
    "vincent/neural_fusion/unified_trading.py": "9be781ec36f9976785538368654a6b8e3fe491d9",
    "vincent/neural_fusion/structured_split_receipt_2026-12-13.json": "0bea6c754f5c2b055f2e4784d53a58a0f893f17f",
    "vincent/neural_fusion/dataset_evidence_receipt_2026-12-13.json": "168611966dd6f84af094cef151ecbddc5b8f81d3",
    "vincent/fusion_research/quant_adapters.py": "1f8b36ac64f726dab2c71d26413c681e90673eb7",
    "vincent/fusion_research/__init__.py": "2caacd4bb469226cd6f64f2be518a76320256942",
}
MAX_NEW_TOKENS = 64
BATCH_SIZE = 2
PROMPT_COUNT = 50
PANEL_SHA256 = "99a721b9441baa50dd880fc54cacaaeb18b968a3fa87053931467e31e60b91ec"

def require(condition, message):
    if not condition:
        raise ValueError(message)

def git_blob_sha1(data):
    return hashlib.sha1(
        b"blob " + str(len(data)).encode("ascii") + bytes((0,)) + data,
        usedforsecurity=False,
    ).hexdigest()

def load_branch_module(name, relative, root):
    spec = importlib.util.spec_from_file_location(name, root / relative)
    require(spec is not None and spec.loader is not None, "Pinned branch module unavailable")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

root = next(
    p for p in (Path.cwd(), *Path.cwd().parents)
    if (p / "bridge/private_v9b_bundle.py").is_file()
).resolve()
require(subprocess.check_output(
    ["git", "-C", str(ENGINE_ROOT), "rev-parse", "HEAD"], text=True
).strip() == ENGINE_COMMIT, "Native engine commit mismatch")
for relative, expected in BRANCH_PINS.items():
    path = root / relative
    require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root),
            "Pinned branch source path rejected")
    require(git_blob_sha1(path.read_bytes()) == expected, "Pinned branch source mismatch")
for relative, expected in ENGINE_PINS.items():
    path = ENGINE_ROOT / relative
    require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(ENGINE_ROOT),
            "Pinned engine source path rejected")
    require(git_blob_sha1(path.read_bytes()) == expected, "Pinned engine source mismatch")
bridge_copy = ENGINE_ROOT / "vincent/neural_fusion/bridge_fold.py"
require(not bridge_copy.exists(), "Unexpected bridge-fold module in pinned engine")
shutil.copy2(root / "vincent/neural_fusion/bridge_fold.py", bridge_copy)
require(git_blob_sha1(bridge_copy.read_bytes()) == BRANCH_PINS["vincent/neural_fusion/bridge_fold.py"],
        "Temporary bridge-fold copy mismatch")
sys.path.insert(0, str(ENGINE_ROOT))
from experiments.v9b_engine.resources import enter
try:
    resource_admission = enter(4)
except Exception as exc:
    dbutils.notebook.exit(json.dumps({
        "status": "HOLD_CPU_ADMISSION_" + type(exc).__name__,
        "stage": "cpu_admission",
        "error_type": type(exc).__name__,
        "engine_commit": ENGINE_COMMIT,
        "quality_claim_allowed": False,
        "promotion_allowed": False,
        "optimizer_steps": 0,
        "checkpoint_writes": 0,
        "remote_bytes_written": 0,
    }, sort_keys=True, allow_nan=False))

import numpy as np
import torch
torch.set_num_threads(4)
torch.set_num_interop_threads(1)

private_bundle = load_branch_module(
    "vincent_private_v9b_bundle", "bridge/private_v9b_bundle.py", root
)
restore_module = load_branch_module(
    "vincent_private_checkpoint_restore", "experiments/v9b_r3/private_checkpoint_restore.py", root
)
acceleration_module = load_branch_module(
    "vincent_cpu_inference_acceleration", "experiments/v9b_r3/cpu_inference_acceleration.py", root
)
inventory = private_bundle.inventory
MANIFEST, PARENT, INPUTS = private_bundle.MANIFEST, private_bundle.PARENT, private_bundle.INPUTS
restore_streamed = restore_module.restore_streamed
exact_batch_greedy = acceleration_module.exact_batch_greedy

from vincent.neural_fusion.expanded_fusion import PeerBlockBank
from vincent.neural_fusion.paired_checkpoint_eval import (
    batch_greedy, build_panels, verified_checkpoint,
)
from vincent.neural_fusion.vincent_native.training_and_datasets import (
    load_verified_trading_corpus, load_pinned_validation,
)
from vincent.neural_fusion.vincent_native.pilot_acceptance import numeric_answer

VOLUME = Path("/Volumes/workspace/default/vincent_checkpoints")
stage = "source_integrity"
started = time.perf_counter()
cpu_started = time.process_time()
inventory_before = None
model = None
restore_phases = []
result = {
    "actual_model": False,
    "engine_commit": ENGINE_COMMIT,
    "branch_sources_verified": len(BRANCH_PINS),
    "engine_sources_verified": len(ENGINE_PINS),
    "resource_admission": "PASS_4CPU_4GIB",
    "quality_claim_allowed": False,
    "promotion_allowed": False,
    "optimizer_steps": 0,
    "checkpoint_writes": 0,
    "remote_bytes_written": 0,
}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def git_blob_sha1(data):
    return hashlib.sha1(
        b"blob " + str(len(data)).encode("ascii") + bytes((0,)) + data,
        usedforsecurity=False,
    ).hexdigest()

def state_digest(module):
    h = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        h.update(name.encode("utf-8"))
        h.update(str(tensor.dtype).encode("ascii"))
        h.update(str(tuple(tensor.shape)).encode("ascii"))
        raw = tensor.detach().contiguous().view(torch.uint8).numpy()
        h.update(memoryview(raw))
    return h.hexdigest()

def percentile(values, q):
    return float(np.percentile(np.asarray(values, dtype=np.float64), q)) if values else None

def latency_summary(report):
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
        "decode_batch_size": BATCH_SIZE,
    }

def task_accuracy(tasks, outputs):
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
    total = 0
    equal = 0
    prompt_equal = 0
    for left, right in zip(reference, candidate):
        a, b = left["generated_ids"], right["generated_ids"]
        total += max(len(a), len(b))
        equal += sum(x == y for x, y in zip(a, b))
        if a == b:
            prompt_equal += 1
    return {
        "prompts_equal": prompt_equal == len(reference),
        "prompts_equal_count": prompt_equal,
        "prompts_total": len(reference),
        "positions_equal": equal,
        "positions_total": total,
    }

def run_incremental(model, tokenizer, prompts, *, fold, lvpa):
    report = {}
    t0 = time.perf_counter()
    outputs = exact_batch_greedy(
        model, tokenizer, prompts,
        max_new_tokens=MAX_NEW_TOKENS,
        batch_size=BATCH_SIZE,
        decode_rows=BATCH_SIZE,
        prefill_rows=1,
        audit="all",
        report=report,
        fold_bridges=fold,
        lvpa=lvpa,
    )
    return outputs, report, time.perf_counter() - t0

def energy_uj():
    values = []
    for path in Path("/sys/class/powercap").glob("intel-rapl*/energy_uj"):
        try:
            values.append(int(path.read_text().strip()))
        except (OSError, ValueError):
            pass
    return sum(values) if values else None

energy_start = energy_uj()
try:
    stage = "cpu_runtime"
    require(torch.version.cuda is None and not torch.cuda.is_available(), "CPU-only PyTorch required")
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            affinity = min(affinity, max(1, int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    threads = max(1, min(4, affinity))
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    result["cpu_threads"] = threads
    result["cuda_disabled"] = True

    stage = "source_integrity"
    root = next(
        p for p in (Path.cwd(), *Path.cwd().parents)
        if (p / "bridge/private_v9b_bundle.py").is_file()
    ).resolve()
    for relative, expected in BRANCH_PINS.items():
        path = root / relative
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root),
                "Pinned branch source path rejected")
        require(git_blob_sha1(path.read_bytes()) == expected, "Pinned branch source mismatch")
    for relative, expected in ENGINE_PINS.items():
        path = ENGINE_ROOT / relative
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(ENGINE_ROOT),
                "Pinned engine source path rejected")
        require(git_blob_sha1(path.read_bytes()) == expected, "Pinned engine source mismatch")
    result["source_files_verified"] = len(BRANCH_PINS) + len(ENGINE_PINS)

    stage = "private_checkpoint_inventory"
    inventory_before = inventory(VOLUME)
    checkpoint_root = VOLUME / PARENT.rstrip("/")
    inputs_root = VOLUME / INPUTS.rstrip("/")
    verified_checkpoint(checkpoint_root, MANIFEST)
    result["checkpoint_integrity_verified"] = True
    result["checkpoint_assets_verified"] = len(inventory_before)
    result["checkpoint_verified_bytes"] = sum(x["size"] for x in inventory_before.values())

    stage = "restore_streamed"
    restore_started = time.perf_counter()
    model, tokenizer, manifest = restore_streamed(
        checkpoint_root, phase_hook=lambda name: restore_phases.append(name)
    )
    result["restore_seconds"] = time.perf_counter() - restore_started
    result["actual_model"] = True
    stage = "model_freeze"
    model.eval().requires_grad_(False)
    stage = "model_topology"
    banks = [peer for _, peer in model.iter_peers() if isinstance(peer, PeerBlockBank)]
    result["peer_banks"] = len(model.peer_ids)
    result["expansion_blocks"] = sum(len(bank.blocks) for bank in banks)
    spec_kinds = Counter(spec["kind"] for blocks in manifest["peer_expansion"].values() for spec in blocks)
    result["checkpoint_spec_kinds"] = dict(spec_kinds)
    require(result["peer_banks"] == 27 and result["expansion_blocks"] == 56,
            "Unexpected actual checkpoint topology")
    stage = "model_parameter_inventory"
    state = model.state_dict()
    parameter_names = set(dict(model.named_parameters()))
    parameter_elements = sum(int(p.numel()) for p in model.parameters())
    total_state_elements = sum(int(t.numel()) for t in state.values())
    scale_metadata_elements = sum(
        int(t.numel()) for name, t in state.items()
        if name not in parameter_names and name.endswith("_scale")
    )
    semantic_elements = total_state_elements - scale_metadata_elements
    persistent_elements = semantic_elements - parameter_elements
    result["model_parameter_inventory"] = {
        "parameter_elements": parameter_elements,
        "persistent_elements": persistent_elements,
        "scale_metadata_elements": scale_metadata_elements,
        "semantic_elements": semantic_elements,
        "total_state_elements": total_state_elements,
    }
    require(
        parameter_elements == 73_586_059
        and persistent_elements == 543_840_384
        and scale_metadata_elements == 177_957
        and semantic_elements == 617_426_443
        and total_state_elements == 617_604_400,
        "Actual checkpoint parameter inventory mismatch",
    )
    result["checkpoint_parameter_inventory_verified"] = True
    result["restore_phases"] = len(restore_phases)
    stage = "state_digest_before"
    state_before = state_digest(model)

    stage = "heldout_panel"
    train_rows, _ = load_verified_trading_corpus(inputs_root / "corpus")
    validation_rows, _ = load_pinned_validation(inputs_root / "validation")
    tasks, panel_evidence = build_panels(train_rows, validation_rows)
    require(
        len(tasks) == 176
        and panel_evidence.get("exact_prompt_overlap") == 0
        and panel_evidence.get("task_sha256") == PANEL_SHA256,
        "Existing held-out panel contract mismatch",
    )
    result["heldout_suite_identity_verified"] = True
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
    require(len(selected) == PROMPT_COUNT, "Could not select 50 held-out prompts")
    prompts = [task["prompt"] for task in selected]
    result["heldout_suite_tasks"] = len(tasks)
    result["selected_prompts"] = len(prompts)
    result["selected_families"] = len({task["family"] for task in selected})
    result["selected_panels"] = dict(Counter(task["panel"] for task in selected))
    result["panel_sha256"] = panel_evidence["task_sha256"]

    stage = "existing_engine_reference"
    reference_started = time.perf_counter()
    with torch.inference_mode():
        reference_outputs = batch_greedy(
            model, tokenizer, prompts,
            max_new_tokens=MAX_NEW_TOKENS,
            batch_size=BATCH_SIZE,
        )
    reference_seconds = time.perf_counter() - reference_started
    reference_tokens = sum(len(row["generated_ids"]) for row in reference_outputs)
    result["existing_engine"] = {
        "wall_seconds": reference_seconds,
        "generated_tokens": reference_tokens,
        "tokens_per_second": reference_tokens / reference_seconds if reference_seconds else None,
        "task_accuracy": task_accuracy(selected, reference_outputs),
    }

    stage = "optimized_unfolded"
    unfolded, unfolded_report, unfolded_wall = run_incremental(
        model, tokenizer, prompts, fold=False, lvpa=False
    )
    result["optimized_unfolded"] = {
        "mode": unfolded_report.get("mode"),
        "wall_seconds_including_full_audit": unfolded_wall,
        "token_agreement_vs_existing_engine": token_agreement(reference_outputs, unfolded),
        "task_accuracy": task_accuracy(selected, unfolded),
        "latency": latency_summary(unfolded_report),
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

    stage = "folded_fp32"
    folded, folded_report, folded_wall = run_incremental(
        model, tokenizer, prompts, fold=True, lvpa=False
    )
    result["folded_fp32"] = {
        "wall_seconds_including_full_audit": folded_wall,
        "token_agreement_vs_existing_engine": token_agreement(reference_outputs, folded),
        "task_accuracy": task_accuracy(selected, folded),
        "latency": latency_summary(folded_report),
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

    stage = "folded_fp32_lvpa"
    lvpa, lvpa_report, lvpa_wall = run_incremental(
        model, tokenizer, prompts, fold=True, lvpa=True
    )
    result["folded_fp32_lvpa"] = {
        "wall_seconds_including_full_audit": lvpa_wall,
        "token_agreement_vs_existing_engine": token_agreement(reference_outputs, lvpa),
        "task_accuracy": task_accuracy(selected, lvpa),
        "latency": latency_summary(lvpa_report),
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
        "lvpa_enabled": lvpa_report.get("lvpa"),
    }

    unfolded_ms = result["optimized_unfolded"]["latency"]["decode_median_ms_per_token"]
    folded_ms = result["folded_fp32"]["latency"]["decode_median_ms_per_token"]
    compile_seconds = result["folded_fp32"]["compile_seconds"]
    result["folded_fp32"]["measured_speedup_over_optimized_unfolded"] = (
        unfolded_ms / folded_ms if unfolded_ms and folded_ms else None
    )
    result["folded_fp32"]["compile_break_even_tokens"] = (
        compile_seconds / ((unfolded_ms - folded_ms) / 1000.0)
        if compile_seconds is not None and unfolded_ms is not None and folded_ms is not None
        and unfolded_ms > folded_ms else None
    )

    stage = "immutability_audit"
    result["model_state_unchanged"] = state_digest(model) == state_before
    inventory_after = inventory(VOLUME)
    result["checkpoint_inventory_unchanged"] = inventory_after == inventory_before
    result["optimizer_steps"] = 0
    result["checkpoint_writes"] = 0
    result["remote_bytes_written"] = 0
    energy_end = energy_uj()
    result["energy_joules"] = (
        (energy_end - energy_start) / 1_000_000.0
        if energy_start is not None and energy_end is not None and energy_end >= energy_start else None
    )
    wall = time.perf_counter() - started
    cpu = time.process_time() - cpu_started
    result["resource_usage"] = {
        "wall_seconds": wall,
        "process_cpu_seconds": cpu,
        "average_cpu_cores": cpu / wall if wall else None,
        "average_cpu_utilization_pct_of_allocated_threads": 100.0 * cpu / wall / threads if wall and threads else None,
        "allocated_threads": threads,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "energy_joules": result["energy_joules"],
    }
    result["coding_accuracy"] = None
    result["language_accuracy"] = None
    result["coding_language_gate"] = (
        "BLOCKED: the 29 registered datasets remain quarantined; this run uses "
        "only the pre-existing numeric/trading diagnostic panel."
    )
    result["status"] = (
        "PASS_PARITY"
        if result["model_state_unchanged"]
        and result["checkpoint_inventory_unchanged"]
        and result["optimized_unfolded"]["mode"] == "incremental"
        and result["optimized_unfolded"]["token_agreement_vs_existing_engine"]["prompts_equal"]
        and result["folded_fp32"]["token_agreement_vs_existing_engine"]["prompts_equal"]
        and result["folded_fp32"]["mode"] == "incremental"
        and result["folded_fp32"]["folded_branches"] > 0
        else "FAIL_PARITY_OR_IMMUTABILITY"
    )
    result["stage"] = "complete"
except Exception as exc:
    last_phase = restore_phases[-1] if restore_phases else "none"
    result["status"] = "HOLD_" + stage + "_" + type(exc).__name__ + "_at_" + last_phase
    result["stage"] = stage
    result["error_type"] = type(exc).__name__
    result["restore_phase_count"] = len(restore_phases)
    result["restore_last_phase"] = last_phase
    result["diagnostic_metrics"] = {
        "optimizer_steps": 0,
        "restore_phase_count": len(restore_phases),
        "restore_phase_code": (restore_phases.index(last_phase) + 1) if restore_phases else 0,
    }
    result["quality_claim_allowed"] = False
    result["promotion_allowed"] = False
    if inventory_before is not None:
        try:
            result["checkpoint_inventory_unchanged"] = inventory(VOLUME) == inventory_before
        except Exception:
            result["checkpoint_inventory_unchanged"] = False
finally:
    if model is not None:
        del model
        gc.collect()

result["elapsed_seconds"] = time.perf_counter() - started
dbutils.notebook.exit(json.dumps(result, sort_keys=True, allow_nan=False))
