# Databricks notebook source
# MAGIC %uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0

# COMMAND ----------

# MAGIC %uv pip install numpy==2.2.6 numba==0.61.2 llvmlite==0.44.0 safetensors==0.7.0

# COMMAND ----------

if __name__ == "__main__" and "dbutils" in globals():
    dbutils.library.restartPython()

# COMMAND ----------

"""Standalone Read-Only Native Intelligence & Parity Benchmark for Vincent AI Four-Source Migration.

Pure Python 3 standard library preflight + optional PyTorch/safetensors native evaluation.
Never mutates parent or candidate checkpoints. Never promotes. Never fabricates scores.

Verifies:
1. Immutable parent and candidate manifest/shard SHA-256 integrity.
2. Exact V9B parameter accounting (including 83 trainable scalar F32 branch_scale params).
3. Four-source allowlist exclusivity, pinned revisions, slot_id/peer_ids order, router shapes.
4. Slot-level physical replacement deltas (preserved GLM-5.3 unchanged; replaced slots changed).
5. Quantization finiteness and non-degeneracy across candidate I8/F32 tensors.
6. When PyTorch + safetensors are available: slot-aware restore, forward finiteness,
   TTFT/decode latency, peak RSS, 27-slot ablation sensitivity, gradient flow on
   trainable params (frozen buffers untouched), and paired held-out eval when provided.
"""

import hashlib
import json
import math
import os
import re
import resource
import struct
import sys
import time
from pathlib import Path
from typing import Any

PARENT_SHA256 = "bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661"
CANDIDATE_SHA256 = "55b00b1b17d6c2a81502cac80b7bd6e61b7c3a52328ad63b7a1ffc2bf641171c"
PARENT_PATH = Path("/Volumes/workspace/default/vincent_parent_readonly/native_sampled_recovery_v9b")
CANDIDATE_PATH = Path("/Volumes/workspace/default/vincent_checkpoint_sync/candidate-four-source-pr146-cbecca1")
INPUT_PATH = PARENT_PATH.parent / "native_unification_inputs_v2"
CPU_RUNNER_UUID = "25bdd244-46f5-4d44-a661-d040d7624235"
DEDICATED_WRITER_UUID = "18be4dba-8724-4a92-aae1-461d83bb3e1b"
AUTHORIZED_READERS = frozenset({CPU_RUNNER_UUID, DEDICATED_WRITER_UUID})
PANEL_SHA256 = "99a721b9441baa50dd880fc54cacaaeb18b968a3fa87053931467e31e60b91ec"
APPROVED_SOURCES: dict[str, str] = {
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": "8108c1f477ea07125394e8be834696f6f9b13cfe",
    "zai-org/GLM-5.3": "ba32f8c19c8738e2c57c71798c601d477a7bf844",
    "moonshotai/Kimi-K3.1-Pro": "c51ef0766d2cef8b78c972f97710245f9866c939",
    "Qwen/Qwen4-35B-A3B": "c93e56b88723044caa5fb44d752795e41f7a0cc8",
}
PRESERVED_SOURCE_REPO = "zai-org/GLM-5.3"
EXPECTED_COUNTS = {"total": 617_426_443, "trainable": 73_586_059, "frozen": 543_840_384}
EXPECTED_QUANT_SCALE_METADATA = 177_957
EXPECTED_PHYSICAL_ELEMENTS = 617_604_400
EXPECTED_TENSOR_COUNT = 645
EXPECTED_SLOTS = 27
EXPECTED_EXPANSIONS = 56
EXPECTED_BRANCH_SCALES = 83
DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _peak_rss_bytes() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def _parse_header(path: Path) -> tuple[int, dict[str, Any]]:
    p = Path(path)
    size = p.stat().st_size
    with p.open("rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        if not (0 < hdr_len <= 16 * 1024 * 1024) or hdr_len + 8 > size:
            raise ValueError(f"Invalid safetensors header in {p}")
        meta = json.loads(fh.read(hdr_len))
    return hdr_len + 8, meta


def _read_tensor(path: Path, key: str, cache: dict[Path, tuple[int, dict[str, Any]]]) -> tuple[list[int], str, bytes]:
    p = Path(path)
    if p not in cache:
        cache[p] = _parse_header(p)
    off, meta = cache[p]
    e = meta[key]
    a, b = e["data_offsets"]
    with p.open("rb") as fh:
        fh.seek(off + a)
        raw = fh.read(b - a)
    if len(raw) != b - a:
        raise ValueError(f"Truncated tensor {key} in {p}")
    return list(e["shape"]), str(e["dtype"]), raw


def compute_semantic_counts(tensor_shapes: dict[str, tuple[list[int], str]]) -> tuple[dict[str, int], int, int, int]:
    """Exact V9B accounting matching vincent/four_source_migration/inventory.py."""
    trainable = frozen = scale_meta = branch_scales = 0
    for k, (sh, dt) in tensor_shapes.items():
        n = math.prod(sh)
        if k.endswith("_q"):
            pair = tensor_shapes.get(k[:-2] + "_scale")
            expected_scale = [sh[0]] if len(sh) == 2 else [1]
            if (dt != "I8" or len(sh) not in (1, 2) or any(d <= 0 for d in sh)
                    or pair is None or list(pair[0]) != expected_scale or pair[1] != "F32"):
                raise ValueError(f"Invalid or missing quantization pair: {k}")
            frozen += n
        elif k.endswith(".branch_scale"):
            if dt != "F32" or len(sh) != 0 or k[:-6] + "_q" in tensor_shapes:
                raise ValueError(f"Invalid native branch scale parameter: {k}")
            trainable += n
            branch_scales += 1
        elif k.endswith("_scale"):
            mate = tensor_shapes.get(k[:-6] + "_q")
            if mate is None or mate[1] != "I8":
                raise ValueError(f"Unpaired quantization scale: {k}")
            scale_meta += n
        else:
            trainable += n
    return {"total": trainable + frozen, "trainable": trainable, "frozen": frozen}, scale_meta, trainable + frozen + scale_meta, branch_scales


def verify_checkpoint_integrity(root: Path, *, expected_manifest_sha: str | None = None) -> tuple[dict[str, Any], dict[str, Any], dict[str, str], dict[str, tuple[list[int], str]]]:
    root = Path(root)
    mp = root / "provenance_manifest.json"
    if not mp.is_file() or mp.is_symlink():
        raise FileNotFoundError(f"Missing provenance_manifest.json: {mp}")
    actual_sha = _sha256_file(mp)
    if expected_manifest_sha is not None and actual_sha != expected_manifest_sha:
        raise ValueError(f"Manifest SHA-256 mismatch: {actual_sha} != {expected_manifest_sha}")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    for fname, dig in {
        **manifest["shard_sha256"],
        "config.json": manifest["config_sha256"],
        "model.safetensors.index.json": manifest["index_sha256"],
        "tokenizer.json": manifest["tokenizer_file_sha256"],
    }.items():
        if Path(fname).name != fname or not re.fullmatch(r"[a-f0-9]{64}", dig):
            raise ValueError(f"Unsafe manifest entry: {fname}")
        fp = root / fname
        if fp.is_symlink() or not fp.is_file() or _sha256_file(fp) != dig:
            raise ValueError(f"Checksum mismatch on {fname} in {root}")
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    idx = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    shapes: dict[str, tuple[list[int], str]] = {}
    for sname in sorted(manifest["shard_sha256"]):
        _, meta = _parse_header(root / sname)
        for k, e in meta.items():
            if k == "__metadata__":
                continue
            if k in shapes or idx.get(k) != sname:
                raise ValueError(f"Index/shard mismatch on {k}")
            shapes[k] = (list(e["shape"]), str(e["dtype"]))
    if set(shapes) != set(idx):
        raise ValueError("Tensor inventory mismatch")
    return manifest, cfg, idx, shapes


def run_benchmark(
    *,
    parent_dir: Path,
    candidate_dir: Path,
    eval_jsonl_path: Path | None = None,
    max_eval_items: int = 176,
    max_new_tokens: int = 16,
    expected_parent_sha: str = PARENT_SHA256,
    strict_counts: bool = True,
    expected_candidate_sha: str | None = None,
    paired_panels: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    p_manifest, p_cfg, p_idx, p_shapes = verify_checkpoint_integrity(parent_dir, expected_manifest_sha=expected_parent_sha)
    c_manifest, c_cfg, c_idx, c_shapes = verify_checkpoint_integrity(candidate_dir, expected_manifest_sha=expected_candidate_sha)

    if c_manifest.get("parent_provenance_sha256") != expected_parent_sha:
        raise ValueError("Candidate parent provenance mismatch")
    if c_manifest.get("source_backbone") is not None:
        raise ValueError("Candidate must remain model-neutral (source_backbone=None)")

    sem, scale_meta, physical, branch_scales = compute_semantic_counts(c_shapes)
    slot_ids: list[str] = []
    for l_idx, lspecs in enumerate(c_cfg["layer_peer_specs"]):
        for spec in lspecs:
            if APPROVED_SOURCES.get(spec["repo"]) != spec["revision"]:
                raise ValueError(f"Excluded or unpinned candidate source: {spec['repo']}@{spec['revision']}")
            slot_ids.append(spec["slot_id"])
        rkey = f"layers.{l_idx}.router.weight"
        if rkey in c_shapes and (len(c_shapes[rkey][0]) != 2 or c_shapes[rkey][0][0] != len(lspecs)):
            raise ValueError(f"Router shape mismatch on {rkey}")
    if len(slot_ids) != len(set(slot_ids)) or list(c_manifest.get("peer_ids", [])) != slot_ids or list(c_cfg.get("peer_ids", [])) != slot_ids:
        raise ValueError("Candidate slot_id / peer_ids routing mismatch")

    exp_count = 0
    for owner, blocks in c_cfg.get("peer_expansion", {}).items():
        if owner not in slot_ids:
            raise ValueError(f"Orphan expansion owner: {owner}")
        for b in blocks:
            if b.get("slot_id") != owner or APPROVED_SOURCES.get(b["repo"]) != b["revision"]:
                raise ValueError(f"Invalid expansion provenance: {owner}")
            exp_count += 1

    if strict_counts:
        if (len(slot_ids) != EXPECTED_SLOTS or exp_count != EXPECTED_EXPANSIONS
                or len(c_shapes) != EXPECTED_TENSOR_COUNT or physical != EXPECTED_PHYSICAL_ELEMENTS
                or sem != EXPECTED_COUNTS or scale_meta != EXPECTED_QUANT_SCALE_METADATA
                or branch_scales != EXPECTED_BRANCH_SCALES):
            raise ValueError("Locked V9B count/topology invariant mismatch")

    # Report derived normalization separately from literal source-weight transfer.
    receipt_path = candidate_dir / "stage_receipt.json"
    if (receipt_path.is_symlink() or not receipt_path.is_file() or
            _sha256_file(receipt_path) != c_manifest.get("stage_receipt_sha256")):
        raise ValueError("Invalid migration stage receipt")
    stage_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    derived = {}
    for rec in stage_receipt["slot_receipts"]:
        for key, tr in rec.get("tensor_records", {}).items():
            method = tr.get("mapping_method")
            if method is None:
                continue
            if (method != "source_rms_gain_initializer_v1" or key in derived or
                    not re.fullmatch(r"layers\.\d+\.peers\.\d+\.(?:base|blocks\.\d+)\.norm_weight_q", key) or
                    tr.get("shape") != [12288] or tr.get("dtype") != "I8" or
                    tr.get("source_repo") != rec["target_repo"] or
                    APPROVED_SOURCES.get(tr["source_repo"]) != tr.get("source_revision")):
                raise ValueError("Invalid derived normalization evidence")
            derived[key] = tr
    derived_count = 12288 * len(derived)
    if (stage_receipt.get("derived_norm_coefficients", 0) != derived_count or
            c_cfg.get("four_source_migration", {}).get("derived_norm_coefficients", 0) != derived_count):
        raise ValueError("Derived normalization accounting mismatch")

    # Verify slot-level physical replacement deltas against immutable parent
    p_cache: dict[Path, tuple[int, dict[str, Any]]] = {}
    c_cache: dict[Path, tuple[int, dict[str, Any]]] = {}
    preserved_slots = 0
    replaced_slots = 0
    replaced_tensors = 0
    quant_finiteness_checked = 0

    for l_idx, (pspecs, cspecs) in enumerate(zip(p_cfg["layer_peer_specs"], c_cfg["layer_peer_specs"])):
        for s_idx, (ps, cs) in enumerate(zip(pspecs, cspecs)):
            prefix = f"layers.{l_idx}.peers.{s_idx}."
            q_keys = sorted(k for k in c_shapes if k.startswith(prefix) and k.endswith("_q"))
            is_pres = ps["repo"] == PRESERVED_SOURCE_REPO and ps.get("revision") == APPROVED_SOURCES[PRESERVED_SOURCE_REPO]
            changed_in_slot = 0
            for k in q_keys:
                _, _, praw = _read_tensor(parent_dir / p_idx[k], k, p_cache)
                csh, cdt, craw = _read_tensor(candidate_dir / c_idx[k], k, c_cache)
                changed = _sha256_bytes(praw) != _sha256_bytes(craw)
                sk = k[:-2] + "_scale"
                if sk in c_shapes and cdt == "I8":
                    _, _, sraw = _read_tensor(candidate_dir / c_idx[sk], sk, c_cache)
                    s_vals = [v[0] for v in struct.iter_unpack("<f", sraw)]
                    if any(not math.isfinite(v) or v <= 0.0 for v in s_vals):
                        raise ValueError(f"Invalid quantization scale values in {sk}")
                    quant_finiteness_checked += 1
                    _, _, psraw = _read_tensor(parent_dir / p_idx[sk], sk, p_cache)
                    if k in derived:
                        tr = derived[k]
                        dtype = tr.get("source_dtype")
                        shape = tr.get("source_shape")
                        raw_hex = tr.get("source_norm_raw_hex")
                        width = {"BF16": 2, "F16": 2, "F32": 4}.get(dtype)
                        if (is_pres or not width or not isinstance(shape, list) or len(shape) != 1 or
                                not isinstance(shape[0], int) or not 0 < shape[0] <= 65536 or shape == [12288] or
                                not isinstance(raw_hex, str) or len(raw_hex) != shape[0]*width*2):
                            raise ValueError("Invalid derived normalization geometry")
                        raw = bytes.fromhex(raw_hex)
                        if tr.get("source_raw_sha256") != [_sha256_bytes(raw)]:
                            raise ValueError("Derived normalization source hash mismatch")
                        vals = ([struct.unpack("<f", b"\x00\x00"+raw[i:i+2])[0] for i in range(0,len(raw),2)]
                                if dtype == "BF16" else [v[0] for v in struct.iter_unpack("<e" if dtype == "F16" else "<f",raw)])
                        if any(not math.isfinite(v) for v in vals):
                            raise ValueError("Nonfinite derived norm source")
                        gain = math.sqrt(math.fsum(v*v for v in vals)/len(vals))
                        if not math.isfinite(gain) or gain < 1e-8 or craw != bytes([127])*12288 or sraw != struct.pack("<f",gain/127):
                            raise ValueError("Derived normalization reconstruction mismatch")
                    changed = changed or psraw != sraw
                if changed:
                    changed_in_slot += 1
            if is_pres:
                if changed_in_slot != 0:
                    raise ValueError(f"Preserved GLM-5.3 slot ({l_idx},{s_idx}) was unexpectedly mutated")
                preserved_slots += 1
            else:
                if changed_in_slot == 0:
                    raise ValueError(f"Excluded slot ({l_idx},{s_idx}) had zero physical tensor changes")
                replaced_slots += 1
                replaced_tensors += changed_in_slot

    report: dict[str, Any] = {
        "status": "BENCHMARK_PREFLIGHT_VERIFIED",
        "parent_sha256": expected_parent_sha,
        "candidate_manifest_sha256": _sha256_file(candidate_dir / "provenance_manifest.json"),
        "slot_count": len(slot_ids),
        "expansion_block_count": exp_count,
        "preserved_slots": preserved_slots,
        "replaced_slots": replaced_slots,
        "replaced_q_tensors": replaced_tensors,
        "quant_scale_tensors_checked": quant_finiteness_checked,
        "semantic_counts": sem,
        "quant_scale_metadata": scale_meta,
        "branch_scale_scalars": branch_scales,
        "physical_elements": physical,
        "approved_sources_only": True,
        "derived_norm_coefficients": derived_count,
        "derived_norm_is_exact_weight_transfer": False if derived_count else None,
        "original_checkpoint_writes": 0,
        "promoted": False,
        "intelligence_improvement_claimed": False,
        "peak_rss_bytes": _peak_rss_bytes(),
    }

    # Optional native PyTorch paired evaluation
    try:
        import torch
        import torch.nn.functional as F
        from vincent.neural_fusion.vincent_native.architecture import load_vincent_checkpoint
    except ImportError:
        report["native_torch_status"] = "TORCH_UNAVAILABLE"
        report["elapsed_seconds"] = round(time.perf_counter() - t0, 4)
        return report

    t_restore = time.perf_counter()
    p_model, p_tok, _ = load_vincent_checkpoint(parent_dir)
    c_model, c_tok, _ = load_vincent_checkpoint(candidate_dir)
    p_model.eval()
    c_model.eval()
    restore_s = time.perf_counter() - t_restore

    probe_ids = torch.randint(0, c_model.vocab_size, (1, 16), generator=torch.Generator().manual_seed(20261226))
    with torch.no_grad():
        t_p = time.perf_counter()
        p_logits = p_model(probe_ids)["logits"]
        p_ms = (time.perf_counter() - t_p) * 1000.0
        t_c = time.perf_counter()
        c_logits = c_model(probe_ids)["logits"]
        c_ms = (time.perf_counter() - t_c) * 1000.0
        finite_ok = bool(torch.isfinite(p_logits).all() and torch.isfinite(c_logits).all())
        logit_l2_diff = float(torch.linalg.vector_norm((c_logits - p_logits).float()).item())

    # Bounded gradient check on trainable parameters (frozen peer buffers untouched)
    c_model.zero_grad(set_to_none=True)
    out = c_model(probe_ids, labels=probe_ids)
    out["loss"].backward()
    trainable_grads = sum(1 for p in c_model.parameters() if p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all())
    frozen_has_grad = any(b.grad is not None for b in c_model.buffers() if hasattr(b, "grad"))
    c_model.zero_grad(set_to_none=True)

    # Per-slot ablation sensitivity across all slot_ids
    ablation_deltas = 0
    with torch.no_grad():
        for sid in c_model.peer_ids:
            ab_logits = c_model(probe_ids, omit_peer=sid)["logits"]
            if not torch.equal(ab_logits, c_logits):
                ablation_deltas += 1

    # Optional paired held-out evaluation JSONL
    eval_summary: dict[str, Any] = {"status": "EVAL_PANEL_NOT_PROVIDED"}
    if eval_jsonl_path is not None and Path(eval_jsonl_path).is_file():
        items = [json.loads(line) for line in Path(eval_jsonl_path).read_text(encoding="utf-8").splitlines() if line.strip()][:max_eval_items]
        p_correct = c_correct = forgetting = 0
        p_nll = c_nll = 0.0
        for item in items:
            prompt = str(item.get("prompt", ""))
            expected = str(item.get("answer", "")).strip()
            with torch.no_grad():
                p_gen = p_model.generate(p_tok, prompt, max_new_tokens=max_new_tokens, temperature=0.0)["generated_text"].strip()
                c_gen = c_model.generate(c_tok, prompt, max_new_tokens=max_new_tokens, temperature=0.0)["generated_text"].strip()
            p_ok = p_gen == expected
            c_ok = c_gen == expected
            p_correct += int(p_ok)
            c_correct += int(c_ok)
            forgetting += int(p_ok and not c_ok)
        eval_summary = {
            "status": "EVAL_PANEL_COMPLETED",
            "items": len(items),
            "parent_correct": p_correct,
            "candidate_correct": c_correct,
            "forgetting_count": forgetting,
            "accuracy_delta": (c_correct - p_correct) / max(len(items), 1),
        }

    if paired_panels is not None:
        if not finite_ok or not trainable_grads or frozen_has_grad:
            raise ValueError("Native finite-gradient contract failed")
        from decimal import Decimal
        from experiments.v9b_r3.cpu_runtime import frozen_cache
        from vincent.neural_fusion.paired_checkpoint_eval import batch_greedy
        from vincent.neural_fusion.vincent_native.pilot_acceptance import numeric_answer
        # Match the already reviewed 64-token/batch-4 historical generation contract.
        # Use only immutable exact caches with measured parity; never train on evaluation rows.
        def guard():
            if time.perf_counter() - t0 > 14400:
                raise RuntimeError("CPU diagnostic time bound exceeded")
        def evaluate(model, tok):
            model.requires_grad_(False)
            answers = {}
            optimizations = {}
            for name, rows in paired_panels.items():
                guard()
                prompts = [r["prompt"] for r in rows]
                with torch.inference_mode(), frozen_cache(model, probe_ids) as optimization:
                    # Check representative actual-model greedy parity before using batched generation.
                    sample = prompts[:2]
                    ref = [model.generate(tok, x, max_new_tokens=64, temperature=0.0)["generated_ids"] for x in sample]
                    trial = batch_greedy(model, tok, sample, max_new_tokens=64, batch_size=4)
                    if [x["generated_ids"] for x in trial] != ref:
                        raise RuntimeError("Paired batch generation parity failed")
                    outputs = batch_greedy(model, tok, prompts, max_new_tokens=64, batch_size=4, progress_check=guard)
                if len(outputs) != len(rows):
                    raise RuntimeError("Incomplete evaluation")
                answers[name] = [
                    numeric_answer(o["generated_text"]) == Decimal(str(r["expected"]))
                    for r, o in zip(rows, outputs)
                ]
                optimizations[name] = dict(optimization)
            return answers, optimizations
        p_answers, p_opt = evaluate(p_model, p_tok)
        c_answers, c_opt = evaluate(c_model, c_tok)
        eval_summary = {"status": "PAIRED_PANELS_COMPLETED", "panels": {}, "independent_external_acceptance": False,
                        "parent_cache": p_opt, "candidate_cache": c_opt}
        for name, rows in paired_panels.items():
            a, b = p_answers[name], c_answers[name]
            eval_summary["panels"][name] = {"items": len(rows), "parent_correct": sum(a),
                "candidate_correct": sum(b), "forgetting_count": sum(x and not y for x, y in zip(a, b)),
                "accuracy_delta": (sum(b)-sum(a))/len(rows)}
    report.update({
        "status": "NATIVE_BENCHMARK_COMPLETED",
        "native_torch_status": "EXECUTED",
        "restore_seconds": round(restore_s, 4),
        "parent_forward_ms": round(p_ms, 3),
        "candidate_forward_ms": round(c_ms, 3),
        "forward_logits_finite": finite_ok,
        "logit_l2_diff_vs_parent": round(logit_l2_diff, 6),
        "trainable_params_with_finite_grad": trainable_grads,
        "frozen_buffers_with_grad": frozen_has_grad,
        "ablation_active_slots": ablation_deltas,
        "eval_panel": eval_summary,
        "peak_rss_bytes": _peak_rss_bytes(),
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    })
    return report


def _emit(payload: dict[str, Any]) -> None:
    text = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    try:
        dbutils.notebook.exit(text)  # type: ignore[name-defined]
    except NameError:
        print(text)


def verified_runtime_principal(session) -> str:
    if session is None:
        raise RuntimeError("Missing Databricks SQL session")
    rows = session.sql("SELECT current_user() AS principal").collect()
    if len(rows) != 1:
        raise PermissionError("Ambiguous runtime identity")
    principal = str(rows[0]["principal"]).casefold()
    if principal not in AUTHORIZED_READERS:
        raise PermissionError("Runtime principal not authorized")
    return principal


def failure_receipt(stage: str, exc: Exception, principal: str | None) -> dict[str, Any]:
    # The MCP's bounded quality-report schema exposes stopped_reason and
    # quality_gate.failed; failed_stage alone is not visible remotely.
    reason = stage + ":" + type(exc).__name__
    return {"status": "FOUR_SOURCE_BENCHMARK_HOLD", "verdict": "HOLD",
            "stopped_reason": reason, "failed_stage": stage, "error_class": type(exc).__name__,
            "runtime_principal_uuid": principal, "execution_device": "cpu",
            "quality_gate": {"status": "HOLD", "failed": [reason]},
            "original_checkpoint_writes": 0, "promoted": False,
            "promotion_allowed": False, "quality_claim_allowed": False}


def _main() -> None:
    """Reviewed fixed candidate; reject missing inputs and never promote."""
    stage = "RUNTIME_IDENTITY"
    start = time.monotonic()
    principal = None
    try:
        session = globals().get("spark")
        if session is None:
            from pyspark.sql import SparkSession
            session = SparkSession.getActiveSession()
        principal = verified_runtime_principal(session)
        stage = "PARENT_MANIFEST_READ"
        if _sha256_file(PARENT_PATH / "provenance_manifest.json") != PARENT_SHA256:
            raise ValueError("Parent identity mismatch")
        stage = "CANDIDATE_MANIFEST_READ"
        if _sha256_file(CANDIDATE_PATH / "provenance_manifest.json") != CANDIDATE_SHA256:
            raise ValueError("Candidate identity mismatch")
        stage = "CPU_DEPENDENCIES"
        root = next(p for p in (Path.cwd(), *Path.cwd().parents)
                    if (p / "experiments/v9b_r3/cpu_runtime.py").is_file()
                    and (p / "vincent/neural_fusion/expanded_fusion.py").is_file())
        sys.path.insert(0, str(root))
        from experiments.v9b_r3.cpu_runtime import preflight
        threads = preflight()
        import torch, safetensors, numpy, numba, llvmlite
        if (torch.__version__.split("+")[0], safetensors.__version__, numpy.__version__,
                numba.__version__, llvmlite.__version__) != ("2.11.0", "0.7.0", "2.2.6", "0.61.2", "0.44.0"):
            raise RuntimeError("Pinned dependency drift")
        stage = "TOKENIZER_PANEL"
        from experiments.v9b_r3.frozen_parent_diagnostic import answer_span
        from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
        answer_span(VincentNeutralTokenizer([]), "Boundary check", "ANSWER: -1.25", 512)
        from vincent.neural_fusion.paired_checkpoint_eval import build_panels, fresh_tasks
        from vincent.neural_fusion.vincent_native.training_and_datasets import load_verified_trading_corpus, load_pinned_validation
        from vincent.neural_fusion.build_trading_corpus import normalized
        stage = "PINNED_CORPUS_READ"
        train, _ = load_verified_trading_corpus(INPUT_PATH / "corpus")
        stage = "PINNED_VALIDATION_READ"
        val, _ = load_pinned_validation(INPUT_PATH / "validation")
        stage = "PANEL_IDENTITY"
        historical, evidence = build_panels(train, val)
        if len(historical) != 176 or evidence["task_sha256"] != PANEL_SHA256:
            raise ValueError("Historical panel identity mismatch")
        diagnostic = fresh_tasks(seed=261219, per_family=4)
        forbidden = {normalized(x["prompt"]) for x in historical}
        forbidden.update(normalized(r["messages"][0]["content"]) for r in train+val)
        if len(diagnostic) != 36 or any(normalized(x["prompt"]) in forbidden for x in diagnostic):
            raise ValueError("Diagnostic overlap")
        del train, val
        stage = "NATIVE_BENCHMARK"
        result = run_benchmark(parent_dir=PARENT_PATH, candidate_dir=CANDIDATE_PATH,
            expected_parent_sha=PARENT_SHA256, expected_candidate_sha=CANDIDATE_SHA256,
            paired_panels={"historical": historical, "post_checkpoint_diagnostic": diagnostic})
        if result.get("native_torch_status") != "EXECUTED" or result["eval_panel"]["status"] != "PAIRED_PANELS_COMPLETED":
            raise RuntimeError("Incomplete native evaluation")
        # Strict readback of all original/candidate artifact hashes after inference and gradient check.
        stage = "CHECKPOINT_READBACK"
        verify_checkpoint_integrity(PARENT_PATH, expected_manifest_sha=PARENT_SHA256)
        verify_checkpoint_integrity(CANDIDATE_PATH, expected_manifest_sha=CANDIDATE_SHA256)
        result.update(cpu_threads=threads, execution_device="cpu", checkpoint_readback=True,
                      runtime_principal_uuid=principal, verdict="BENCHMARK_COMPLETED_UNPROMOTED",
                      promotion_allowed=False, quality_claim_allowed=False,
                      wall_seconds=round(time.monotonic()-start, 3))
    except Exception as exc:
        result = failure_receipt(stage, exc, principal)
    _emit(result)


if __name__ == "__main__":
    _main()
