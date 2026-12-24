#!/usr/bin/env python3
"""One-shot, ephemeral native V9B restore and deterministic FP32 inference probe."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path


def safe_error_code(exc):
    message = str(exc).lower()
    if isinstance(exc, MemoryError) or any(x in message for x in (
        "out of memory", "cannot allocate memory", "can't allocate memory",
        "defaultcpuallocator", "bad_alloc"
    )):
        return "MEMORY_ALLOCATION"
    if any(x in message for x in ("mmap", "cannot map", "address space")):
        return "ADDRESS_SPACE_OR_MAPPING"
    if "safetensors" in message:
        return "SAFETENSORS_READ"
    return "UNCLASSIFIED"


def main():
    os.umask(0o077)
    bridge_dir = str(Path(__file__).resolve().parents[1] / "bridge")
    sys.path.insert(0, bridge_dir)
    executor_path = Path(__file__).with_name("vincent_native_v9b.py")
    spec = importlib.util.spec_from_file_location("vincent_native_v9b_executor", executor_path)
    executor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(executor)

    import torch
    import private_v9b_bundle

    root = Path(os.environ["VINCENT_PRIVATE_WORK_ROOT"])
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    os.chmod(root, 0o700)
    bundle = root / "bundle"
    volume = root / "volume"
    bundle.mkdir(mode=0o700)
    try:
        executor._CURRENT_PHASE = "release_download"
        release = executor.download_release(str(bundle))
        executor._CURRENT_PHASE = "native_restore"
        model, tokenizer, manifest, provenance, original_inventory = executor.restore_private_model(
            str(bundle), str(volume), bridge_dir
        )
        executor._CURRENT_PHASE = "native_restore:fp32_inference"
        model.eval().requires_grad_(False)
        token_ids = tokenizer.encode(
            "Margin is collateral for a position.", add_bos=True
        )[:24]
        if len(token_ids) < 2:
            raise RuntimeError("fp32_probe_tokenization")
        ids = torch.tensor([token_ids], dtype=torch.long, device="cpu")
        with torch.inference_mode():
            logits_a = model(ids)["logits"]
            logits_b = model(ids)["logits"]
        fp32 = logits_a.dtype == torch.float32 and logits_b.dtype == torch.float32
        parity = fp32 and torch.equal(logits_a, logits_b)
        if not parity:
            raise RuntimeError("fp32_deterministic_parity")
        del logits_a, logits_b, ids
        executor._CURRENT_PHASE = "checkpoint_immutability_check"
        after_inventory = private_v9b_bundle.inventory(
            volume, phase_hook=lambda name: setattr(
                executor, "_CURRENT_PHASE", "checkpoint_immutability_check:" + name
            )
        )
        if after_inventory != original_inventory:
            raise RuntimeError("checkpoint_inventory_changed")
        expected = {
            "semantic_coefficients": executor.EXPECTED_COEFFICIENTS,
            "neural_banks": executor.EXPECTED_BANKS,
            "expansion_blocks": executor.EXPECTED_BLOCKS,
            "quantization_scale_metadata_coefficients": executor.EXPECTED_QUANTIZATION_SCALE_METADATA,
            "total_state_elements": executor.EXPECTED_TOTAL_STATE_ELEMENTS,
        }
        observed = {
            "semantic_coefficients": provenance["semantic_coefficients"],
            "neural_banks": provenance["neural_banks"],
            "expansion_blocks": provenance["expansion_blocks"],
            "quantization_scale_metadata_coefficients": provenance["quantization_scale_metadata_coefficients"],
            "total_state_elements": provenance["total_state_elements"],
        }
        if observed != expected or manifest.get("tensor_count") <= 0:
            raise RuntimeError("native_inventory_mismatch")
        result = {
            "status": "NATIVE_RESTORE_OK",
            "actual_model": True,
            "asset_count": release["asset_count"],
            **observed,
            "fp32_inference": True,
            "deterministic_parity": True,
            "checkpoint_inventory_unchanged": True,
            "checkpoint_writes": 0,
            "model_or_data_published": False,
            "peak_rss_bytes": executor._rss(),
        }
        print(json.dumps(result, sort_keys=True), flush=True)
        del model, tokenizer
        return 0
    except Exception as exc:
        diagnostic_id = hashlib.sha256(
            (type(exc).__name__ + "\\0" + str(exc)).encode("utf-8", "replace")
        ).hexdigest()[:16]
        print(json.dumps({
            "status": "NATIVE_RESTORE_FAILED",
            "phase": executor._CURRENT_PHASE,
            "error_type": type(exc).__name__,
            "error_code": safe_error_code(exc),
            "diagnostic_id": diagnostic_id,
            "memory": executor._memory_diagnostics(),
            "graph_diagnostics": getattr(executor, "_GRAPH_DIAGNOSTICS", None),
            "actual_model": False,
            "checkpoint_writes": 0,
            "model_or_data_published": False,
        }, sort_keys=True), flush=True)
        return 2
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
