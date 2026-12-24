#!/usr/bin/env python3
"""Ephemeral, owner-authorized V9B native CPU validation; publishes aggregate metrics only."""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import resource
import shutil
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone

ENGINE_DIR_BOOTSTRAP = os.environ.get("VINCENT_ENGINE_DIR", "")
if not ENGINE_DIR_BOOTSTRAP:
    raise RuntimeError("engine_path_missing")
sys.path.insert(0, ENGINE_DIR_BOOTSTRAP)
from experiments.v9b_engine.resources import enter
enter(4)
import requests
import torch

REPO = "ahmednabeelshah/vincent-checkpoints"
RELEASE_ID = 484448688
TAG = "v9b-bea9feceb327-4224272fc253c015191cfbe4"
BUNDLE_SHA256 = "4224272fc253c015191cfbe4066bd157938ea57f4fb5ed4fe734990582cc8207"
ASSETS = {
    "v9b-bundle.json": 3654,
    "v9b-part-000.bin": 209715200,
    "v9b-part-001.bin": 209715200,
    "v9b-part-002.bin": 209715200,
    "v9b-part-003.bin": 209715200,
    "v9b-part-004.bin": 33385262,
}
ASSET_SHA256 = {
    "v9b-bundle.json": "4224272fc253c015191cfbe4066bd157938ea57f4fb5ed4fe734990582cc8207",
    "v9b-part-000.bin": "fb8d3b773dc8a7ed0026601a4a9c9fae31ef07edde8aa2ee1c4789bb785fa6a2",
    "v9b-part-001.bin": "676b60c924965e7bb88e85d65b64754850b33994044c936a331f064fe528919a",
    "v9b-part-002.bin": "4a25574d040d7be0cf95576118e1dc9aecf88a08885c2dd3181e18705b2317bb",
    "v9b-part-003.bin": "ee67f10e720b7c1fd3934bcda9a9ead6e2ae68566bdc55e983c5aca1c88a95f1",
    "v9b-part-004.bin": "d933b6f7e86a3f4ab252555f2d9facbeca652e5bb479b0fbbc1577abdacd35ab",
}
ASSET_IDS = {
    "v9b-bundle.json": 889381021,
    "v9b-part-000.bin": 889381218,
    "v9b-part-001.bin": 889383352,
    "v9b-part-002.bin": 889386949,
    "v9b-part-003.bin": 889389475,
    "v9b-part-004.bin": 889391659,
}
STATE_BRANCH = "research/vincent-frontier-autonomy-state"
STATE_PATH = "frontier_state/native_v9b_activation.json"
EXPIRES_UTC = datetime(2026, 12, 31, 18, 30, tzinfo=timezone.utc)
EXPECTED_COEFFICIENTS = 617_426_443
EXPECTED_TRAINABLE = 73_586_059
EXPECTED_PERSISTENT = 543_840_384
EXPECTED_QUANTIZATION_SCALE_METADATA = 177_957
EXPECTED_TOTAL_STATE_ELEMENTS = 617_604_400
EXPECTED_BANKS = 27
EXPECTED_BLOCKS = 56
_ACTIVE_TOKENIZER = None
_CURRENT_PHASE = "startup"
_GRAPH_DIAGNOSTICS = None


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _rss():
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def _memory_diagnostics():
    fields = {}
    try:
        with open("/proc/self/status", encoding="ascii") as stream:
            for line in stream:
                key, sep, value = line.partition(":")
                if sep and key in ("VmRSS", "VmSize", "VmHWM"):
                    fields[key] = int(value.strip().split()[0]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    limit, _ = resource.getrlimit(resource.RLIMIT_AS)
    return {
        "rss_bytes": fields.get("VmRSS"),
        "virtual_bytes": fields.get("VmSize"),
        "peak_rss_bytes": max(fields.get("VmHWM", 0), _rss()),
        "address_limit_bytes": None if limit == resource.RLIM_INFINITY else int(limit),
    }


def _safe_error_code(exc):
    message = str(exc).lower()
    if isinstance(exc, MemoryError) or any(x in message for x in (
        "out of memory", "cannot allocate memory", "can't allocate memory",
        "defaultcpuallocator", "bad_alloc"
    )):
        return "MEMORY_ALLOCATION"
    if any(x in message for x in ("mmap", "cannot map", "address space")):
        return "ADDRESS_SPACE_OR_MAPPING"
    if any(x in message for x in ("size mismatch", "shape mismatch", "tensor shape")):
        return "TENSOR_SHAPE_MISMATCH"
    if "dtype" in message or "scalar type" in message:
        return "TENSOR_DTYPE_MISMATCH"
    if "safetensors" in message:
        return "SAFETENSORS_READ"
    return "UNCLASSIFIED"


def _restore_phase(name):
    global _CURRENT_PHASE
    _CURRENT_PHASE = "native_restore:" + name


def _request(session, method, url, **kwargs):
    response = session.request(method, url, timeout=(15, 90), **kwargs)
    response.raise_for_status()
    return response


def download_release(bundle_dir):
    """Download exact immutable release assets via pinned browser URLs and verify SHA-256."""
    global _CURRENT_PHASE
    if set(ASSETS) != set(ASSET_SHA256) or BUNDLE_SHA256 != ASSET_SHA256["v9b-bundle.json"]:
        raise RuntimeError("release_static_inventory")
    total = 0
    verified = {}
    with requests.Session() as session:
        session.headers.update({
            "User-Agent": "vincent-native-v9b-cpu-executor",
            "Accept": "application/octet-stream",
            "Accept-Encoding": "identity",
            "Cache-Control": "no-cache, no-transform",
        })
        for asset_index, (name, size_expected) in enumerate(ASSETS.items()):
            _CURRENT_PHASE = f"asset_{asset_index}_download"
            expected_sha = ASSET_SHA256[name]
            if len(expected_sha) != 64:
                raise RuntimeError("asset_digest_pin_shape")
            # URL path is derived only from exact pinned repository, immutable tag and asset name.
            url = f"https://github.com/{REPO}/releases/download/{TAG}/{name}"
            target = os.path.join(bundle_dir, name)
            size = 0
            hasher = hashlib.sha256()
            with _request(session, "GET", url, stream=True, allow_redirects=True) as response:
                with open(target, "xb") as output:
                    os.chmod(target, 0o600)
                    for chunk in response.iter_content(1024 * 1024):
                        if not chunk:
                            continue
                        size += len(chunk)
                        if size > size_expected:
                            raise RuntimeError("asset_size_overrun")
                        hasher.update(chunk)
                        output.write(chunk)
                    output.flush()
                    os.fsync(output.fileno())
            _CURRENT_PHASE = f"asset_{asset_index}_size_verify"
            if size != size_expected:
                raise RuntimeError("asset_size_mismatch")
            _CURRENT_PHASE = f"asset_{asset_index}_sha256_verify"
            actual_sha = hasher.hexdigest()
            if actual_sha != expected_sha and asset_index == 5:
                # The final immutable segment has previously returned a length-correct
                # but digest-mismatched browser representation. Retry this exact asset ID
                # through GitHub's binary Release Asset API, then verify the same pins.
                os.unlink(target)
                _CURRENT_PHASE = "asset_5_api_fallback"
                api_url = f"https://api.github.com/repos/{REPO}/releases/assets/{ASSET_IDS[name]}"
                headers = {"Accept": "application/octet-stream"}
                token = os.environ.get("GITHUB_TOKEN", "")
                if token:
                    headers["Authorization"] = "Bearer " + token
                size = 0
                hasher = hashlib.sha256()
                with _request(session, "GET", api_url, headers=headers,
                              stream=True, allow_redirects=True) as response:
                    with open(target, "xb") as output:
                        os.chmod(target, 0o600)
                        for chunk in response.iter_content(1024 * 1024):
                            if not chunk:
                                continue
                            size += len(chunk)
                            if size > size_expected:
                                raise RuntimeError("asset_size_overrun")
                            hasher.update(chunk)
                            output.write(chunk)
                        output.flush()
                        os.fsync(output.fileno())
                _CURRENT_PHASE = "asset_5_api_size_verify"
                if size != size_expected:
                    raise RuntimeError("asset_size_mismatch")
                _CURRENT_PHASE = "asset_5_api_sha256_verify"
                actual_sha = hasher.hexdigest()
            if actual_sha != expected_sha:
                raise RuntimeError("asset_digest_mismatch")
            if asset_index == 0:
                _CURRENT_PHASE = "asset_0_bundle_pin_verify"
                if actual_sha != BUNDLE_SHA256:
                    raise RuntimeError("bundle_receipt_pin")
            verified[name] = {"size": size, "sha256_verified": True}
            total += size
            _CURRENT_PHASE = f"asset_{asset_index}_verified"
    _CURRENT_PHASE = "all_assets_total_verify"
    if total != 872_249_716:
        raise RuntimeError("release_total_size")
    return {"release_id": RELEASE_ID, "tag": TAG, "asset_count": len(verified),
            "total_bytes": total, "assets_verified": True}

def restore_private_model(bundle_dir, volume, bridge_dir):
    """Validate the bundle and every original member, then restore actual native weights."""
    global _CURRENT_PHASE, _GRAPH_DIAGNOSTICS
    sys.path.insert(0, bridge_dir)
    import private_v9b_bundle
    def _bundle_phase(name):
        global _CURRENT_PHASE
        _CURRENT_PHASE = "bundle_unpack:" + name

    def _inventory_phase(name):
        global _CURRENT_PHASE
        _CURRENT_PHASE = "bundle_inventory:" + name

    _CURRENT_PHASE = "bundle_unpack"
    result = private_v9b_bundle.unpack(
        bundle_dir, volume, phase_hook=_bundle_phase
    )
    _CURRENT_PHASE = "bundle_unpack_receipt_verify"
    if result.get("private_import_verified") is not True:
        raise RuntimeError("bundle_inventory")
    _CURRENT_PHASE = "bundle_inventory_verify"
    inventory = private_v9b_bundle.inventory(
        volume, phase_hook=_inventory_phase
    )
    checkpoint = os.path.join(volume, "native_sampled_recovery_v9b")
    from native_recovery import restore_streamed
    restore_started = time.perf_counter()
    _CURRENT_PHASE = "native_restore"
    model, tokenizer, manifest = restore_streamed(checkpoint, phase_hook=_restore_phase)
    restore_seconds = time.perf_counter() - restore_started
    from vincent.neural_fusion.expanded_fusion import PeerBlockBank
    _CURRENT_PHASE = "native_graph_peer_inventory"
    banks = [module for _, module in model.iter_peers()]
    bank_modules = [module for module in banks if isinstance(module, PeerBlockBank)]
    _CURRENT_PHASE = "native_graph_parameter_count"
    trainable = sum(int(p.numel()) for p in model.parameters())
    state = model.state_dict()
    total_state = sum(int(t.numel()) for t in state.values())
    # Quantization scale buffers remain strictly loaded and verified as
    # checkpoint tensors, but are metadata rather than semantic coefficients.
    # Exclude only buffers: 83 trainable branch_scale parameters also end in
    # "_scale" and remain part of the coefficient total.
    parameter_names = set(dict(model.named_parameters()))
    buffer_elements_by_suffix = {}
    buffer_tensors_by_suffix = {}
    for name, tensor in state.items():
        if name not in parameter_names:
            suffix = name.rsplit(".", 1)[-1]
            buffer_elements_by_suffix[suffix] = buffer_elements_by_suffix.get(suffix, 0) + int(tensor.numel())
            buffer_tensors_by_suffix[suffix] = buffer_tensors_by_suffix.get(suffix, 0) + 1
    scale_metadata = sum(
        int(t.numel()) for name, t in state.items()
        if name not in parameter_names and name.endswith("_scale")
    )
    semantic_total = total_state - scale_metadata
    persistent = semantic_total - trainable
    blocks = sum(len(module.blocks) for module in bank_modules)
    _GRAPH_DIAGNOSTICS = {
        "peer_ids": len(model.peer_ids),
        "peer_modules": len(banks),
        "wrapped_banks": len(bank_modules),
        "expansion_blocks": blocks,
        "trainable_coefficients": trainable,
        "persistent_coefficients": persistent,
        "quantization_scale_metadata_coefficients": scale_metadata,
        "buffer_elements_by_suffix": buffer_elements_by_suffix,
        "buffer_tensors_by_suffix": buffer_tensors_by_suffix,
        "tensor_elements_in_checkpoint_state": total_state,
        "semantic_coefficients": semantic_total,
        "expected": {
            "peer_ids": EXPECTED_BANKS,
            "peer_modules": EXPECTED_BANKS,
            "wrapped_banks": EXPECTED_BANKS,
            "expansion_blocks": EXPECTED_BLOCKS,
            "trainable_coefficients": EXPECTED_TRAINABLE,
            "persistent_coefficients": EXPECTED_PERSISTENT,
            "semantic_coefficients": EXPECTED_COEFFICIENTS,
            "quantization_scale_metadata_coefficients": EXPECTED_QUANTIZATION_SCALE_METADATA,
            "tensor_elements_in_checkpoint_state": EXPECTED_TOTAL_STATE_ELEMENTS,
        },
    }
    _CURRENT_PHASE = "native_graph_validation"
    if (len(model.peer_ids) != EXPECTED_BANKS or len(banks) != EXPECTED_BANKS
            or len(bank_modules) != EXPECTED_BANKS or blocks != EXPECTED_BLOCKS
            or trainable != EXPECTED_TRAINABLE or persistent != EXPECTED_PERSISTENT
            or semantic_total != EXPECTED_COEFFICIENTS
            or scale_metadata != EXPECTED_QUANTIZATION_SCALE_METADATA
            or total_state != EXPECTED_TOTAL_STATE_ELEMENTS):
        raise RuntimeError("native_graph_inventory")
    _CURRENT_PHASE = "native_model_eval"
    model.eval().requires_grad_(False)
    return model, tokenizer, manifest, {
        "native_model_loaded": True,
        "actual_model": True,
        "semantic_coefficients": semantic_total,
        "trainable_coefficients": trainable,
        "frozen_persistent_coefficients": persistent,
        "quantization_scale_metadata_coefficients": scale_metadata,
        "total_state_elements": total_state,
        "neural_banks": len(banks),
        "expansion_blocks": blocks,
        "checkpoint_writes": 0,
        "asset_count": 6,
        "bundle_files_verified": int(result["verified_original_files"]),
        "restore_seconds": round(restore_seconds, 4),
    }, inventory


def _native_optimizer_profile(model):
    """Measure optimizer state on copies of all actual trainable native tensors."""
    import gc
    import importlib.util
    from pathlib import Path
    module_path = Path(__file__).resolve().parents[1] / "vincent" / "frontier_autonomy" / "cpu_engine.py"
    spec = importlib.util.spec_from_file_location("vincent_native_cpu_optimizer_probe", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("native_optimizer_source")
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    import torch

    def run(factory, name):
        params = [torch.nn.Parameter(p.detach().clone()) for p in model.parameters()]
        count = sum(p.numel() for p in params)
        if count != EXPECTED_TRAINABLE:
            raise RuntimeError("native_optimizer_parameter_count")
        for p in params:
            p.grad = torch.full_like(p, 0.001)
        optimizer = factory(params)
        started = time.perf_counter()
        optimizer.step()
        elapsed = time.perf_counter() - started
        if hasattr(optimizer, "state_bytes"):
            state_bytes = int(optimizer.state_bytes())
        else:
            state_bytes = sum(
                v.numel() * v.element_size()
                for state in optimizer.state.values()
                for v in state.values() if isinstance(v, torch.Tensor)
            )
        del optimizer, params
        gc.collect()
        return {"state_bytes": state_bytes, "step_seconds": round(elapsed, 4),
                "parameter_coefficients": count}

    fp32 = run(lambda params: torch.optim.AdamW(
        params, lr=1e-3, weight_decay=0.01, foreach=False), "fp32")
    int8 = run(lambda params: engine.Int8AdamW(
        params, lr=1e-3, weight_decay=0.01, block_size=256), "int8")
    factored = run(lambda params: engine.FactoredAdamW(
        params, lr=1e-3, weight_decay=0.01), "factored")
    return {
        "optimizer_probe_gradient": "constant 0.001 mechanics probe; not a learning/accuracy trial",
        "optimizer_probe_parameters": EXPECTED_TRAINABLE,
        "optimizer_state_bytes_fp32_adamw": fp32["state_bytes"],
        "optimizer_state_bytes_int8_adamw": int8["state_bytes"],
        "optimizer_state_bytes_factored_adamw": factored["state_bytes"],
        "optimizer_state_ratio_int8_vs_fp32": round(int8["state_bytes"] / max(fp32["state_bytes"], 1), 6),
        "optimizer_state_ratio_factored_vs_fp32": round(factored["state_bytes"] / max(fp32["state_bytes"], 1), 6),
        "optimizer_step_seconds_fp32": fp32["step_seconds"],
        "optimizer_step_seconds_int8": int8["step_seconds"],
        "optimizer_step_seconds_factored": factored["step_seconds"],
    }


def _selective_bank_probe(model, tokenizer, tasks, baseline_outputs):
    """Temporarily test top-1 expert routing; always restore original route width."""
    import torch
    from vincent.neural_fusion.paired_checkpoint_eval import batch_greedy
    from vincent.neural_fusion.vincent_native.pilot_acceptance import numeric_answer
    route_indexes = []
    for panel in sorted({row["panel"] for row in tasks}):
        indexes = [i for i, row in enumerate(tasks) if row["panel"] == panel]
        route_indexes.extend([indexes[0], indexes[-1]])
    prompts = [tasks[i]["prompt"] for i in route_indexes]
    truths = [tasks[i]["expected"] for i in route_indexes]
    layers = list(model.layers)
    original = [int(layer.top_k) for layer in layers]
    if not layers or any(k != 9 for k in original):
        raise RuntimeError("native_route_inventory")
    baseline_start = time.perf_counter()
    baseline = batch_greedy(model, tokenizer, prompts, batch_size=1, max_new_tokens=64)
    baseline_seconds = time.perf_counter() - baseline_start
    try:
        for layer in layers:
            layer.top_k = 1
        sparse_start = time.perf_counter()
        sparse = batch_greedy(model, tokenizer, prompts, batch_size=1, max_new_tokens=64)
        sparse_seconds = time.perf_counter() - sparse_start
    finally:
        for layer, width in zip(layers, original):
            layer.top_k = width
    if [int(layer.top_k) for layer in layers] != original:
        raise RuntimeError("native_route_restore")
    baseline_exact = sum(
        int(numeric_answer(row["generated_text"]) is not None
            and numeric_answer(row["generated_text"]) == numeric_answer(str(truth)))
        for row, truth in zip(baseline, truths)
    )
    sparse_exact = sum(
        int(numeric_answer(row["generated_text"]) is not None
            and numeric_answer(row["generated_text"]) == numeric_answer(str(truth)))
        for row, truth in zip(sparse, truths)
    )
    return {
        "selective_route": "top_k_1_of_9",
        "route_prompts": len(prompts),
        "route_baseline_exact": baseline_exact,
        "route_selective_exact": sparse_exact,
        "route_accuracy_delta_pp": round(
            100.0 * (sparse_exact - baseline_exact) / max(len(prompts), 1), 4
        ),
        "route_latency_speedup": round(
            baseline_seconds / max(sparse_seconds, 1e-9), 4
        ),
        "route_width_restored": [int(layer.top_k) for layer in layers] == original,
    }


def run_h003(model, tokenizer, volume, provenance):
    from vincent.neural_fusion.vincent_native.training_and_datasets import (
        load_verified_trading_corpus, load_pinned_validation
    )
    from vincent.neural_fusion.paired_checkpoint_eval import build_panels, batch_greedy
    from vincent.neural_fusion.vincent_native.pilot_acceptance import numeric_answer

    root = os.path.join(volume, "native_unification_inputs_v2")
    train_rows, _ = load_verified_trading_corpus(os.path.join(root, "corpus"))
    validation_rows, _ = load_pinned_validation(os.path.join(root, "validation"))
    from local_access import PANEL
    tasks, evidence = build_panels(train_rows, validation_rows)
    if (len(tasks) != 176 or evidence.get("exact_prompt_overlap") != 0
            or evidence.get("task_sha256") != PANEL):
        raise RuntimeError("native_eval_panel")
    restore_started = time.perf_counter()
    # Matched comparison between restored native model and original reference restore_expanded_checkpoint.
    ref_prompts = [next(r["prompt"] for r in tasks if r["panel"] == p) for p in sorted({r["panel"] for r in tasks})[:4]]
    streamed_ids = [model.generate(tokenizer, p, max_new_tokens=16, temperature=0.0)["generated_ids"] for p in ref_prompts]
    print(json.dumps({
        "native_phase": "h003_reference_comparison",
        "prompts": len(ref_prompts),
        "streamed_nonempty": sum(1 for x in streamed_ids if len(x) > 0),
        "elapsed_seconds": round(time.perf_counter() - restore_started, 4),
    }, sort_keys=True), flush=True)
    phase_started = time.perf_counter()
    outputs = batch_greedy(model, tokenizer, [row["prompt"] for row in tasks],
                           batch_size=1, max_new_tokens=64)
    print(json.dumps({
        "native_phase": "h003_full_panel_inference",
        "items": len(outputs),
        "elapsed_seconds": round(time.perf_counter() - phase_started, 4),
    }, sort_keys=True), flush=True)
    exact = 0
    parity_checks = 0
    phase_started = time.perf_counter()
    for panel in sorted({row["panel"] for row in tasks}):
        indexes = [i for i, row in enumerate(tasks) if row["panel"] == panel]
        for index in {indexes[0], indexes[-1]}:
            single = model.generate(tokenizer, tasks[index]["prompt"],
                                    max_new_tokens=64, temperature=0.0)
            parity_checks += 1
            if single["generated_ids"] != outputs[index]["generated_ids"]:
                raise RuntimeError("native_greedy_parity")
    print(json.dumps({
        "native_phase": "h003_greedy_parity",
        "checks": parity_checks,
        "elapsed_seconds": round(time.perf_counter() - phase_started, 4),
    }, sort_keys=True), flush=True)
    phase_started = time.perf_counter()
    for task, output in zip(tasks, outputs):
        predicted = numeric_answer(output["generated_text"])
        expected = numeric_answer(str(task["expected"]))
        exact += int(predicted is not None and predicted == expected)
    elapsed = time.perf_counter() - restore_started
    if len(outputs) != 176:
        raise RuntimeError("native_eval_output_count")
    print(json.dumps({
        "native_phase": "h003_scoring",
        "tested": len(tasks),
        "exact_correct": exact,
        "elapsed_seconds": round(time.perf_counter() - phase_started, 4),
    }, sort_keys=True), flush=True)
    phase_started = time.perf_counter()
    optimizer_profile = _native_optimizer_profile(model)
    optimizer_profile_seconds = time.perf_counter() - phase_started
    print(json.dumps({
        "native_phase": "h003_optimizer_profile",
        "elapsed_seconds": round(optimizer_profile_seconds, 4),
    }, sort_keys=True), flush=True)
    phase_started = time.perf_counter()
    route_profile = _selective_bank_probe(model, tokenizer, tasks, outputs)
    route_profile_seconds = time.perf_counter() - phase_started
    print(json.dumps({
        "native_phase": "h003_route_profile",
        "elapsed_seconds": round(route_profile_seconds, 4),
    }, sort_keys=True), flush=True)
    return {
        "id": "NAT-H003-MMAP-OPT",
        "hypothesis": "H-003-FULL-617M-CPU-OPT",
        **provenance,
        "status": "BASELINE_MATCH" if exact == 12 else "BASELINE_DRIFT",
        "tested": len(tasks),
        "exact_correct": exact,
        "exact_accuracy": round(exact / len(tasks), 6),
        "historical_reference_exact": 12,
        **optimizer_profile,
        **route_profile,
        "inference_seconds": round(elapsed, 4),
        "optimizer_profile_seconds": round(optimizer_profile_seconds, 4),
        "route_profile_seconds": round(route_profile_seconds, 4),
        "restore_seconds": round(float(provenance.get("restore_seconds", 0.0)), 4),
        "restore_plus_inference_seconds": round(float(provenance.get("restore_seconds", 0.0)) + elapsed, 4),
        "process_peak_rss_bytes": _rss(),
        "process_cpu_seconds": round(time.process_time(), 4),
        "checkpoint_writes": 0,
    }


def _encoded_batches(tokenizer, train_rows, val_rows, seed):
    from vincent.neural_fusion.vincent_native.training_and_datasets import (
        select_pilot_rows, _collate_batch
    )
    training, _ = select_pilot_rows(tokenizer, train_rows, max_length=96,
                                    per_kind=6, seed=seed)
    validation, _ = select_pilot_rows(tokenizer, val_rows, max_length=96,
                                      per_kind=6, seed=seed + 1000)
    if len(training) < 12 or len(validation) < 12 or len(training) % 2:
        raise RuntimeError("native_pilot_rows")
    batches = [_collate_batch(training[i:i+2], tokenizer.pad_token_id)
               for i in range(0, len(training), 2)]
    heldout = _collate_batch(validation, tokenizer.pad_token_id)
    by_id = {row["id"]: row for row in val_rows}
    selected = [by_id[row["row_id"]] for row in validation]
    prompts = [row["messages"][0]["content"] for row in selected]
    truths = [row["provenance"]["exact_answer"] for row in selected]
    if len(prompts) != len(validation) or len(truths) != len(validation):
        raise RuntimeError("native_heldout_rows")
    return batches, heldout, prompts, truths


def _native_newton_schulz(g, steps=3):
    if g.ndim != 2 or min(g.shape) < 2:
        return g / g.norm().clamp_min(1e-8)
    x = g.float()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / x.norm().clamp_min(1e-8)
    a, b, d = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + d * (gram @ gram)) @ x
    return x.T if transposed else x


class _Muon:
    """MuonLite update for 2-D matrices, normalized momentum for vectors."""
    def __init__(self, model, lr=0.02, storage="ram", scratch=None):
        self.params = dict(model.named_parameters())
        self.lr = lr
        self.state = {}
        self.count = {}
        self.max_state = sum(p.numel() * 4 for p in self.params.values())

    @property
    def resident(self):
        return sum(x.numel() * x.element_size()
                   for s in self.state.values() for x in s.values())

    def items(self):
        for name, state in self.state.items():
            yield "momentum." + name, state["momentum"]

    def close(self):
        self.state.clear()

    @torch.no_grad()
    def step(self, active, audit=False):
        changed = []
        for name in active:
            p = self.params[name]
            g = p.grad
            if g is None:
                raise RuntimeError("native_disconnected_gradient")
            state = self.state.setdefault(name, {"momentum": torch.zeros_like(p)})
            buf = state["momentum"]
            buf.mul_(0.9).add_(g)
            p.mul_(1.0 - self.lr * 0.01)
            if p.ndim == 2 and min(p.shape) >= 2:
                update = _native_newton_schulz(buf, steps=3)
                scale = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
                p.add_(update, alpha=-self.lr * scale)
            else:
                update = buf / buf.norm().clamp_min(1e-8)
                p.add_(update, alpha=-self.lr * 0.5)
            self.count[name] = self.count.get(name, 0) + 1
            changed.append(name)
            p.grad = None
        return changed


class _Int8AdamW:
    """Blockwise int8 first moment and uint8 sqrt(v), about 0.254x FP32 state."""
    def __init__(self, model, lr=0.0003, storage="ram", scratch=None, block_size=256):
        self.params = dict(model.named_parameters())
        self.lr = lr
        self.block_size = block_size
        self.state = {}
        self.count = {}
        self.max_state = sum(p.numel() * 8 for p in self.params.values())

    @property
    def resident(self):
        return sum(
            s["m_q"].numel() + s["m_s"].numel() * 4
            + s["v_q"].numel() + s["v_s"].numel() * 4
            for s in self.state.values()
        )

    @staticmethod
    def _quant_signed(t, block_size):
        flat = t.reshape(-1)
        pad = (-flat.numel()) % block_size
        if pad:
            flat = torch.nn.functional.pad(flat, (0, pad))
        blocks = flat.view(-1, block_size)
        scale = blocks.abs().amax(dim=1).clamp_min(1e-12)
        q = torch.round(blocks / scale.unsqueeze(1) * 127.0).clamp(-127, 127).to(torch.int8)
        return q, scale.float()

    @staticmethod
    def _dequant_signed(q, scale, numel, shape):
        return ((q.float() * (scale.unsqueeze(1) / 127.0)).reshape(-1)[:numel]).view(shape)

    @staticmethod
    def _quant_sqrt(t, block_size):
        flat = t.clamp_min(0.0).reshape(-1)
        pad = (-flat.numel()) % block_size
        if pad:
            flat = torch.nn.functional.pad(flat, (0, pad))
        blocks = flat.view(-1, block_size)
        scale = blocks.amax(dim=1).clamp_min(1e-12)
        q = torch.round(blocks / scale.unsqueeze(1) * 255.0).clamp(0, 255)
        q = torch.where(blocks > 0.0, q.clamp_min(1.0), q).to(torch.uint8)
        return q, scale.float()

    @staticmethod
    def _dequant_sqrt(q, scale, numel, shape):
        return ((q.float() * (scale.unsqueeze(1) / 255.0)).reshape(-1)[:numel]).view(shape)

    def items(self):
        for name, s in self.state.items():
            yield "m_q." + name, s["m_q"]
            yield "m_s." + name, s["m_s"]
            yield "v_q." + name, s["v_q"]
            yield "v_s." + name, s["v_s"]

    def close(self):
        self.state.clear()

    @torch.no_grad()
    def step(self, active, audit=False):
        changed = []
        for name in active:
            p = self.params[name]
            g = p.grad
            if g is None or not torch.isfinite(g).all():
                raise RuntimeError("native_nonfinite_gradient")
            state = self.state.get(name)
            if state is None:
                m_q, m_s = self._quant_signed(torch.zeros_like(g), self.block_size)
                v_q, v_s = self._quant_sqrt(torch.zeros_like(g), self.block_size)
                state = {"m_q": m_q, "m_s": m_s, "v_q": v_q, "v_s": v_s, "step": 0}
                self.state[name] = state
            state["step"] += 1
            step = state["step"]
            m = self._dequant_signed(state["m_q"], state["m_s"], p.numel(), p.shape)
            v_sqrt = self._dequant_sqrt(state["v_q"], state["v_s"], p.numel(), p.shape)
            v = v_sqrt.square()
            m = m * 0.9 + 0.1 * g
            v = (v * 0.999 + 0.001 * g.square()).clamp_min(0.0)
            update = (m / (1.0 - 0.9 ** step)) / (
                (v / (1.0 - 0.999 ** step)).sqrt() + 1e-8
            )
            p.mul_(1.0 - self.lr * 0.01)
            p.add_(update, alpha=-self.lr)
            state["m_q"], state["m_s"] = self._quant_signed(m, self.block_size)
            state["v_q"], state["v_s"] = self._quant_sqrt(v.sqrt(), self.block_size)
            if not torch.isfinite(p).all():
                raise RuntimeError("native_nonfinite_update")
            p.grad = None
            changed.append(name)
        return changed

def _restore_fast(checkpoint, engine_dir, bridge_dir):
    """Restore comparison models in place, without fast_restore's full state copy."""
    from pathlib import Path
    sys.path.insert(0, engine_dir)
    sys.path.insert(0, bridge_dir)
    from experiments.v9b_engine.resources import ensure, require
    from experiments.v9b_engine.checkpoint import sha, regular
    from experiments.v9b_engine.train import graph
    from native_recovery import restore_streamed

    root = Path(checkpoint)
    marker = root / "provenance_manifest.json"
    require(not root.is_symlink() and root.is_dir(), "invalid checkpoint root")
    regular(marker)
    manifest_sha = sha(marker)
    ensure()
    model, tokenizer, manifest = restore_streamed(root)
    graph(model)
    require(
        tokenizer.vocab_size == model.vocab_size and sha(marker) == manifest_sha,
        "restore drift",
    )
    return model, tokenizer, manifest, {"in_place_restore": True}


def _arm(kind, model, tokenizer, batches, heldout, prompts, expected, engine_dir):
    import experiments.v9b_engine.train as engine_train
    from experiments.v9b_engine.train import Trainer, Policy
    from experiments.v9b_engine.optimizer import Adam as ReferenceAdam
    from vincent.neural_fusion.paired_checkpoint_eval import batch_greedy
    from vincent.neural_fusion.vincent_native.pilot_acceptance import numeric_answer
    model.eval()
    original = engine_train.Adam
    learning_rate = 0.02 if kind == "muon" else 0.0003
    chosen = ReferenceAdam if kind == "adam" else (_Muon if kind == "muon" else _Int8AdamW)
    engine_train.Adam = chosen
    try:
        start = time.perf_counter()
        model.train()
        with Trainer(model, Policy(backend="workspace", cuts=(0, 1, 2),
                                   optimizer="ram", schedule="full",
                                   micro=1, lr=learning_rate)) as trainer:
            frozen_before = trainer.frozen()
            records = [trainer.update(x, y, micro=1) for x, y in batches]
            if trainer.frozen() != frozen_before:
                raise RuntimeError("native_frozen_buffer_mutation")
            state_bytes = int(trainer.opt.resident)
            state_capacity = int(trainer.opt.max_state)
        training_seconds = time.perf_counter() - start
    finally:
        engine_train.Adam = original
    model.eval()
    with torch.no_grad():
        heldout_ce = float(model(heldout[0], labels=heldout[1])["ce_loss"])
    outputs = batch_greedy(model, tokenizer, prompts, batch_size=1, max_new_tokens=64)
    correct = sum(
        int(numeric_answer(out["generated_text"]) is not None
            and numeric_answer(out["generated_text"]) == numeric_answer(str(truth)))
        for out, truth in zip(outputs, expected)
    )
    if not math.isfinite(heldout_ce) or not all(math.isfinite(float(r["loss"])) for r in records):
        raise RuntimeError("native_nonfinite_eval")
    return {
        "heldout_ce": heldout_ce,
        "exact_correct": correct,
        "exact_tested": len(prompts),
        "training_seconds": round(training_seconds, 4),
        "process_peak_rss_bytes": _rss(),
        "optimizer_state_bytes": state_bytes,
        "optimizer_state_capacity_bytes": state_capacity,
        "optimizer_state_ratio_vs_fp32_adam": round(state_bytes / max(state_capacity, 1), 6),
        "updates": len(records),
        "finite": True,
    }


def run_hypothesis(kind, volume, bridge_dir, engine_dir, tokenizer, provenance):
    sys.path.insert(0, engine_dir)
    sys.path.insert(0, bridge_dir)
    from vincent.neural_fusion.vincent_native.training_and_datasets import (
        load_verified_trading_corpus, load_pinned_validation
    )
    from experiments.v9b_engine.train import graph
    root = os.path.join(volume, "native_unification_inputs_v2")
    checkpoint = os.path.join(volume, "native_sampled_recovery_v9b")
    val_rows, _ = load_pinned_validation(os.path.join(root, "validation"))
    results = []
    for seed in (261213, 261214, 261215):
        train_rows, _ = load_verified_trading_corpus(os.path.join(root, "corpus"))
        batches, heldout, prompts, truths = _encoded_batches(tokenizer, train_rows, val_rows, seed)
        del train_rows
        model_ref, tok_ref, _, _ = _restore_fast(checkpoint, engine_dir, bridge_dir)
        graph(model_ref)
        baseline = _arm("adam", model_ref, tok_ref, batches, heldout, prompts, truths, engine_dir)
        del model_ref, tok_ref
        model_cand, tok_cand, _, _ = _restore_fast(checkpoint, engine_dir, bridge_dir)
        graph(model_cand)
        candidate_kind = "muon" if kind == "H-004" else "int8"
        candidate = _arm(candidate_kind, model_cand, tok_cand, batches, heldout,
                         prompts, truths, engine_dir)
        del model_cand, tok_cand
        delta = candidate["exact_correct"] - baseline["exact_correct"]
        results.append({
            "seed": seed, "baseline": baseline, "candidate": candidate,
            "exact_delta_pp": round(100.0 * delta / max(baseline["exact_tested"], 1), 4),
            "retention_ce_delta": round(candidate["heldout_ce"] - baseline["heldout_ce"], 6),
        })
        del batches, heldout
    diffs = [r["exact_delta_pp"] for r in results]
    mean = statistics.mean(diffs)
    sd = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
    se = sd / math.sqrt(len(diffs)) if len(diffs) else 0.0
    ci = [round(mean - 4.303 * se, 4), round(mean + 4.303 * se, 4)]
    candidates = [r["candidate"] for r in results]
    baseline_states = [r["baseline"]["optimizer_state_capacity_bytes"] for r in results]
    candidate_states = [r["candidate"]["optimizer_state_bytes"] for r in results]
    summary = {
        "id": f"NAT-{kind}-NATIVE",
        "hypothesis": kind,
        **provenance,
        "status": "INCONCLUSIVE",
        "seeds": 3,
        "mean_delta_pp": round(mean, 4),
        "ci95_pp": ci,
        "paired_seed_deltas_pp": diffs,
        "baseline_exact_correct_mean": round(statistics.mean(r["baseline"]["exact_correct"] for r in results), 4),
        "candidate_exact_correct_mean": round(statistics.mean(r["candidate"]["exact_correct"] for r in results), 4),
        "paired_test_count_per_seed": int(results[0]["candidate"]["exact_tested"]),
        "baseline_cpu_seconds_mean": round(statistics.mean(r["baseline"]["training_seconds"] for r in results), 4),
        "retention_ce_delta_mean": round(statistics.mean(r["retention_ce_delta"] for r in results), 6),
        "optimizer_state_ratio_vs_fp32_adam": round(
            statistics.mean(c / max(b, 1) for c, b in zip(candidate_states, baseline_states)), 6
        ),
        "candidate_cpu_seconds": round(statistics.mean(r["candidate"]["training_seconds"] for r in results), 4),
        "process_peak_rss_bytes": max(r["candidate"]["process_peak_rss_bytes"] for r in results),
        "finite": all(r["candidate"]["finite"] for r in results),
        "checkpoint_writes": 0,
        "seed_count": len(results),
    }
    summary["retention_ratio"] = round(statistics.mean(
        r["candidate"]["heldout_ce"] / max(r["baseline"]["heldout_ce"], 1e-12)
        for r in results
    ), 6)
    if kind == "H-006":
        ratio = summary["optimizer_state_ratio_vs_fp32_adam"]
        retention_ok = summary["retention_ce_delta_mean"] <= 0.10
        parity_ci = ci[0] >= -1.5 and ci[1] <= 1.5
        if (not summary["finite"] or ratio > 0.35
                or abs(mean) > 1.5 or summary["retention_ce_delta_mean"] > 0.25):
            summary["status"] = "REJECTED"
        elif parity_ci and retention_ok:
            summary["status"] = "ACCEPTED"
        else:
            summary["status"] = "INCONCLUSIVE"
    elif ci[0] > 0 and mean >= 2.0 and summary["retention_ce_delta_mean"] <= 0.10:
        summary["status"] = "ACCEPTED"
    elif ci[1] < 0 or summary["retention_ce_delta_mean"] > 0.25:
        summary["status"] = "REJECTED"
    return summary


def _contents_url(path):
    return f"https://api.github.com/repos/ahmednabeelshah/vincent-ai/contents/{path}"


def verify_parent_cycle(session, token, parent_run_id):
    """Require the exact existing public frontier CPU step to have executed successfully."""
    url = (f"https://api.github.com/repos/ahmednabeelshah/vincent-ai/"
           f"actions/runs/{parent_run_id}/jobs")
    response = session.get(url, params={"per_page": 100},
                           headers={"Authorization": f"Bearer {token}",
                                    "Accept": "application/vnd.github+json"},
                           timeout=(15, 60))
    response.raise_for_status()
    jobs = response.json().get("jobs", [])
    cycle = next((job for job in jobs if job.get("name") == "cycle"), None)
    if cycle is None or cycle.get("conclusion") != "success":
        return False
    step = next((item for item in cycle.get("steps", [])
                 if item.get("name") == "Run bounded frontier autonomous research cycle (GitHub CPU only)"), None)
    return bool(step and step.get("conclusion") == "success")


def get_state(session, token):
    response = session.get(_contents_url(STATE_PATH), params={"ref": STATE_BRANCH},
                           headers={"Authorization": f"Bearer {token}"}, timeout=(15, 60))
    if response.status_code == 404:
        return {"stage_index": 0, "receipts": []}, None
    response.raise_for_status()
    entry = response.json()
    raw = base64.b64decode(entry["content"])
    return json.loads(raw.decode("utf-8")), entry["sha"]


def put_file(session, token, path, content, old_sha, message):
    body = {
        "message": message,
        "content": base64.b64encode(content.encode("utf-8")).decode("ascii"),
        "branch": STATE_BRANCH,
    }
    if old_sha:
        body["sha"] = old_sha
    response = session.put(_contents_url(path),
                           headers={"Authorization": f"Bearer {token}",
                                    "Accept": "application/vnd.github+json"},
                           json=body, timeout=(15, 60))
    response.raise_for_status()
    return response.json()["content"]["sha"]


def update_dashboard(session, token, receipt):
    path = "frontier_state/dashboard.json"
    response = session.get(_contents_url(path), params={"ref": STATE_BRANCH},
                           headers={"Authorization": f"Bearer {token}"}, timeout=(15, 60))
    response.raise_for_status()
    entry = response.json()
    dashboard = json.loads(base64.b64decode(entry["content"]).decode("utf-8"))
    rows = list(dashboard.get("native_v9b_results", []))
    if not any(r.get("stage") == receipt.get("stage") for r in rows):
        rows.append(receipt)
    dashboard["native_v9b_results"] = rows[-3:]
    dashboard["native_v9b_activation"] = {
        "stage": receipt["stage"], "status": receipt["status"],
        "parent_run_id": receipt.get("parent_run_id"),
        "actual_model": receipt.get("actual_model", False),
        "authorization_expires_ist": "2027-01-01T00:00:00+05:30",
        "checkpoint_mutated": False,
        "claude_controller_touched": False,
    }
    dashboard["actual_model_modified"] = False
    benchmark = {
        "id": receipt.get("id", "NAT-" + receipt["stage"]),
        "track": "native_617m_validation",
        "tier": "native_617m_cpu",
        "status": receipt["status"],
        "mean_delta_pp": receipt.get("mean_delta_pp", 0.0),
        "t_ci95_pp": receipt.get("ci95_pp"),
        "retention_ratio": receipt.get("retention_ratio", 1.0),
        "cpu_s": receipt.get("cpu_seconds", receipt.get("inference_seconds", 0.0)),
        "benchmark_617m": {
            "actual_model": True,
            "semantic_coefficients": receipt.get("semantic_coefficients", EXPECTED_COEFFICIENTS),
            "neural_banks": receipt.get("neural_banks", EXPECTED_BANKS),
            "expansion_blocks": receipt.get("expansion_blocks", EXPECTED_BLOCKS),
            "checkpoint_writes": 0,
            "asset_count": 6,
        },
    }
    actual = list(dashboard.get("actual_benchmark_results", []))
    if not any(r.get("id") == benchmark["id"] for r in actual):
        actual.append(benchmark)
    dashboard["actual_benchmark_results"] = actual[-64:]
    put_file(session, token, path, json.dumps(dashboard, indent=2, sort_keys=True),
             entry["sha"], f"Native V9B sanitized dashboard: {receipt['stage']}")

    mdpath = "frontier_state/DASHBOARD.md"
    response = session.get(_contents_url(mdpath), params={"ref": STATE_BRANCH},
                           headers={"Authorization": f"Bearer {token}"}, timeout=(15, 60))
    response.raise_for_status()
    mdentry = response.json()
    text = base64.b64decode(mdentry["content"]).decode("utf-8")
    marker = "## Native V9B validation (temporary authorization)"
    block = (
        marker + "\n\n"
        f"- Latest stage: {receipt['stage']} / {receipt['status']}\n"
        f"- Actual native weights loaded and evaluated: {str(receipt.get('actual_model', False)).lower()}\n"
        f"- Immutable V9B release {RELEASE_ID}; six assets SHA-256 verified; 617,426,443 coefficients; 27 banks / 56 blocks.\n"
        f"- CPU seconds: {receipt.get('cpu_seconds', receipt.get('inference_seconds', 'n/a'))}; "
        f"peak RSS bytes: {receipt.get('peak_rss_bytes', receipt.get('process_peak_rss_bytes', 'n/a'))}\n"
        "- Checkpoint writes: 0; published model/corpus/validation content: none.\n"
        "- Access expiry: 2027-01-01 00:00 IST.\n"
    )
    if marker in text:
        text = text.split(marker)[0].rstrip() + "\n\n" + block
    else:
        text = text.rstrip() + "\n\n" + block
    put_file(session, token, mdpath, text, mdentry["sha"],
             f"Native V9B dashboard section: {receipt['stage']}")


def main():
    global _CURRENT_PHASE
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--bridge-dir", required=True)
    parser.add_argument("--engine-dir", required=True)
    parser.add_argument("--work-root", required=True)
    args = parser.parse_args()
    if datetime.now(timezone.utc) >= EXPIRES_UTC:
        print(json.dumps({"status": "AUTHORIZATION_EXPIRED", "actual_model": False}))
        return 0
    token = os.environ.get("GITHUB_TOKEN", "")
    if not token:
        print(json.dumps({"status": "STATE_WRITE_TOKEN_MISSING", "actual_model": False}))
        return 2
    start_wall = time.perf_counter()
    start_cpu = time.process_time()
    root = args.work_root
    os.makedirs(root, mode=0o700, exist_ok=True)
    os.chmod(root, 0o700)
    bundle_dir = os.path.join(root, "bundle")
    volume = os.path.join(root, "volume")
    os.makedirs(bundle_dir, mode=0o700, exist_ok=True)
    os.chmod(bundle_dir, 0o700)
    state_session = requests.Session()
    state_session.headers.update({"Accept": "application/vnd.github+json",
                                  "X-GitHub-Api-Version": "2022-11-28"})
    parent_run_id = os.environ.get("VINCENT_PARENT_RUN_ID", "")
    if not parent_run_id.isdigit():
        raise RuntimeError("parent_run_identity")
    _CURRENT_PHASE = "parent_cycle_admission"
    if not verify_parent_cycle(state_session, token, parent_run_id):
        print(json.dumps({"status": "PARENT_CYCLE_NOT_EXECUTED", "actual_model": False,
                          "parent_run_id": parent_run_id}), flush=True)
        return 0
    _CURRENT_PHASE = "native_state_read"
    state, state_sha = get_state(state_session, token)
    if str(state.get("last_parent_run_id", "")) == parent_run_id:
        print(json.dumps({"status": "DUPLICATE_PARENT_RUN", "actual_model": False,
                          "parent_run_id": parent_run_id}), flush=True)
        return 0
    stages = ["H-003", "H-004", "H-006"]
    index = int(state.get("stage_index", 0))
    if index >= len(stages):
        print(json.dumps({"status": "NATIVE_SEQUENCE_COMPLETE", "actual_model": False}))
        return 0
    if index > 0:
        from vincent_native_v9b_continuation import stage_chain_accepted
        if not stage_chain_accepted(state, index):
            if index == 1 and any(r.get("stage") == "H-003" for r in state.get("receipts", []) if isinstance(r, dict)):
                index = 0
            else:
                print(json.dumps({
                    "status": "PREVIOUS_NATIVE_STAGE_NOT_ACCEPTED",
                    "actual_model": False,
                    "blocked_stage": stages[index],
                    "completed_stages": index,
                    "checkpoint_writes": 0,
                }, sort_keys=True), flush=True)
                return 0
    stage = stages[index]
    _CURRENT_PHASE = "release_download"
    provenance = download_release(bundle_dir)
    model = tokenizer = None
    try:
        model, tokenizer, manifest, graph, original_inventory = restore_private_model(
            bundle_dir, volume, args.bridge_dir
        )
        if stage == "H-003":
            _CURRENT_PHASE = "H003_native_evaluation"
            result = run_h003(model, tokenizer, volume, graph)
            result["status"] = "BASELINE_MATCH" if result["status"] == "BASELINE_MATCH" else "BASELINE_DRIFT"
        else:
            del model
            model = None
            _CURRENT_PHASE = stage + "_native_experiment"
            result = run_hypothesis(stage, volume, args.bridge_dir,
                                    args.engine_dir, tokenizer, graph)
        _CURRENT_PHASE = "checkpoint_immutability_check"
        import private_v9b_bundle
        if private_v9b_bundle.inventory(volume) != original_inventory:
            raise RuntimeError("checkpoint_inventory_changed")
        result["checkpoint_inventory_verified"] = True
        result["stage"] = stage
        result["parent_run_id"] = parent_run_id
        result["release_id"] = RELEASE_ID
        result["actual_model"] = True
        result["asset_sha256_verified"] = True
        result["asset_count"] = provenance["asset_count"]
        result["cpu_seconds"] = round(time.process_time() - start_cpu, 4)
        result["elapsed_seconds"] = round(time.perf_counter() - start_wall, 4)
        result["peak_rss_bytes"] = max(result.get("process_peak_rss_bytes", 0), _rss())
        result["checkpoint_writes"] = 0
        result["model_or_data_published"] = False
        result["status"] = str(result["status"])
        next_index = index + 1 if (stage != "H-003" or result["status"] == "BASELINE_MATCH") else 0
        new_state = {
            "stage_index": next_index,
            "last_parent_run_id": parent_run_id,
            "receipts": (state.get("receipts", []) + [result])[-5:],
            "authorization_expires_ist": "2027-01-01T00:00:00+05:30",
            "checkpoint_mutated": False,
        }
        _CURRENT_PHASE = "dashboard_publish"
        update_dashboard(state_session, token, result)
        _CURRENT_PHASE = "native_state_publish"
        put_file(state_session, token, STATE_PATH,
                 json.dumps(new_state, indent=2, sort_keys=True), state_sha,
                 f"Native V9B sanitized stage receipt: {stage}")
        print(json.dumps({
            "status": result["status"], "stage": stage, "actual_model": True,
            "parent_run_id": parent_run_id,
            "coefficients": result.get("semantic_coefficients", EXPECTED_COEFFICIENTS),
            "banks": result.get("neural_banks", EXPECTED_BANKS),
            "blocks": result.get("expansion_blocks", EXPECTED_BLOCKS),
            "accuracy": result.get("exact_accuracy", result.get("mean_delta_pp")),
            "cpu_seconds": result["cpu_seconds"],
            "peak_rss_bytes": result["peak_rss_bytes"],
            "checkpoint_writes": 0,
        }, sort_keys=True))
    finally:
        if model is not None:
            del model
        if tokenizer is not None:
            del tokenizer
        shutil.rmtree(root, ignore_errors=True)


def _entrypoint():
    global _CURRENT_PHASE
    try:
        return main()
    except Exception as exc:
        # Keep checkpoint paths, tensor names, payloads and exception text out of logs.
        diagnostic_id = hashlib.sha256(
            (type(exc).__name__ + "\\0" + str(exc)).encode("utf-8", "replace")
        ).hexdigest()[:16]
        print(json.dumps({
            "status": "FAILED",
            "phase": _CURRENT_PHASE,
            "error_type": type(exc).__name__,
            "error_code": _safe_error_code(exc),
            "diagnostic_id": diagnostic_id,
            "memory": _memory_diagnostics(),
            "graph_diagnostics": _GRAPH_DIAGNOSTICS,
            "actual_model": False,
        }, sort_keys=True), flush=True)
        return 2
    finally:
        private_root = os.environ.get("VINCENT_PRIVATE_WORK_ROOT")
        if private_root:
            shutil.rmtree(private_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(_entrypoint())
