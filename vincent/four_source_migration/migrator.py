"""Transactional two-phase four-source migration engine.

Separates extraction (Phase A: read-only parent + HF range extraction into a
writable local stage directory) from publication (Phase B: assemble standalone
sharded candidate checkpoint and atomically commit via os.replace).
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any

from .codec import (
    encode_float_tensor,
    parse_safetensors_header,
    quantize_int8_per_channel,
    read_local_tensor,
    sha256_bytes,
    sha256_file,
    write_safetensors_file,
)
from .constants import (
    APPROVED_SOURCES,
    EXPECTED_COUNTS,
    EXPECTED_EXPANSION_BLOCKS,
    EXPECTED_PHYSICAL_ELEMENTS,
    EXPECTED_SLOTS,
    EXPECTED_TENSOR_COUNT,
    MIGRATION_SCHEMA,
    PARENT_SHA256,
)
from .hf_extractor import PinnedHFExtractor
from .mapping import SlotMigrationPlan, build_migration_plan
from .coverage import require_disjoint_paths, validate_stage_coverage
from .provenance import build_provenance_manifest, repair_config_for_four_sources


def verify_parent_checkpoint(
    parent_dir: Path,
    *,
    expected_parent_sha: str = PARENT_SHA256,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str], dict[str, tuple[list[int], str]]]:
    """Verify immutable parent manifest, all file digests, and inspect tensor inventory."""
    root = Path(parent_dir)
    mp = root / "provenance_manifest.json"
    if not mp.is_file() or mp.is_symlink():
        raise FileNotFoundError(f"Parent provenance_manifest.json missing: {mp}")
    actual_sha = sha256_file(mp)
    if actual_sha != expected_parent_sha:
        raise ValueError(f"Wrong immutable parent SHA-256: {actual_sha} != {expected_parent_sha}")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    expected_files = {
        **manifest["shard_sha256"],
        "config.json": manifest["config_sha256"],
        "model.safetensors.index.json": manifest["index_sha256"],
        "tokenizer.json": manifest["tokenizer_file_sha256"],
    }
    for name, digest in expected_files.items():
        if Path(name).name != name or not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError(f"Unsafe parent manifest entry: {name}")
        fpath = root / name
        if fpath.is_symlink() or not fpath.is_file() or sha256_file(fpath) != digest:
            raise ValueError(f"Parent integrity check failed for {name}")
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    index = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    tensor_shapes: dict[str, tuple[list[int], str]] = {}
    for shard_name in manifest["shard_sha256"]:
        _, meta = parse_safetensors_header(root / shard_name)
        for k, entry in meta.items():
            if k == "__metadata__":
                continue
            if k in tensor_shapes or index.get(k) != shard_name:
                raise ValueError(f"Parent tensor index mismatch on {k}")
            tensor_shapes[k] = (list(entry["shape"]), str(entry["dtype"]))
    if set(tensor_shapes) != set(index):
        raise ValueError("Parent tensor set does not match weight_map")
    return manifest, config, index, tensor_shapes


def extract_to_stage(
    parent_dir: Path,
    stage_dir: Path,
    extractor: PinnedHFExtractor,
    *,
    expected_parent_sha: str = PARENT_SHA256,
    max_slots: int | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Phase A: extract genuine pinned-revision slices into an isolated writable stage.

    Writes zero bytes to `parent_dir` or to any protected checkpoint sync volume.
    Produces `stage_manifest.json` + per-slot `overlay_<layer>_<slot>.safetensors`
    ready for decoupled publication by an authorized writer identity.
    """
    parent_dir = Path(parent_dir)
    stage_dir = Path(stage_dir)
    require_disjoint_paths(parent_dir, stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    manifest, config, index, tensor_shapes = verify_parent_checkpoint(
        parent_dir, expected_parent_sha=expected_parent_sha
    )
    remote_indices = {repo: extractor.fetch_index(repo, rev) for repo, rev in APPROVED_SOURCES.items()}

    def resolve_header(repo: str, rev: str, skey: str) -> tuple[list[int], str]:
        wm = remote_indices[repo]
        shard = wm[skey]
        _, meta = extractor.fetch_header(repo, rev, shard)
        entry = meta[skey]
        return list(entry["shape"]), str(entry["dtype"])

    plans, plan_summary = build_migration_plan(
        config,
        tensor_shapes,
        remote_indices=remote_indices,
        remote_header_resolver=resolve_header,
    )

    header_cache: dict[Path, tuple[int, dict[str, Any]]] = {}
    slot_receipts: list[dict[str, Any]] = []
    replaced_coeffs = 0
    preserved_coeffs = 0
    stage_overlays: dict[str, str] = {}
    errors: list[dict[str, str]] = []

    processed = 0
    for plan in plans:
        if max_slots is not None and processed >= max_slots:
            break
        processed += 1

        if plan.action == "PRESERVE":
            coeffs = sum(math.prod(a.target_shape) for a in plan.allocations)
            preserved_coeffs += coeffs
            slot_receipts.append(
                {
                    "slot_id": plan.slot_id,
                    "layer": plan.layer,
                    "slot": plan.slot,
                    "action": "PRESERVE",
                    "original_repo": plan.original_repo,
                    "target_repo": plan.target_repo,
                    "target_revision": plan.target_revision,
                    "coefficients": coeffs,
                    "expansion_blocks": len(plan.expansion_block_ids),
                    "status": "PRESERVED_COMPATIBLE",
                }
            )
            continue

        overlay_name = f"overlay_L{plan.layer}_P{plan.slot}.safetensors"
        receipt_name = f"overlay_L{plan.layer}_P{plan.slot}.receipt.json"
        overlay_path = stage_dir / overlay_name
        receipt_path = stage_dir / receipt_name

        if resume and overlay_path.is_file() and receipt_path.is_file():
            prev = json.loads(receipt_path.read_text(encoding="utf-8"))
            if prev.get("parent_sha256") == expected_parent_sha and sha256_file(overlay_path) == prev.get("overlay_sha256"):
                stage_overlays[overlay_name] = prev["overlay_sha256"]
                replaced_coeffs += int(prev.get("replaced_coefficients", 0))
                slot_receipts.append(prev)
                continue

        overlay_tensors: dict[str, tuple[list[int], str, bytes]] = {}
        tensor_records: dict[str, dict[str, Any]] = {}
        slot_errors: list[str] = []

        for alloc in plan.allocations:
            try:
                sl = extractor.extract_slice(
                    alloc.source_repo,
                    alloc.source_revision,
                    alloc.source_key,
                    row_start=alloc.row_start,
                    row_count=alloc.row_count,
                    col_start=alloc.col_start,
                    col_count=alloc.col_count,
                )
                if sl.logical_shape != alloc.target_shape:
                    raise ValueError(
                        f"Extracted shape {sl.logical_shape} != target {alloc.target_shape} for {alloc.target_key}"
                    )
                old_shape, old_dtype, old_raw = read_local_tensor(
                    parent_dir / index[alloc.target_key], alloc.target_key, header_cache=header_cache
                )
                if old_shape != alloc.target_shape or old_dtype != alloc.target_dtype:
                    raise ValueError(f"Parent tensor schema drift on {alloc.target_key}")

                if alloc.target_dtype == "I8" and alloc.target_scale_key is not None:
                    q_raw, s_raw, s_shape = quantize_int8_per_channel(sl.values, alloc.target_shape)
                    old_s_shape, old_s_dtype, old_s_raw = read_local_tensor(
                        parent_dir / index[alloc.target_scale_key], alloc.target_scale_key, header_cache=header_cache
                    )
                    if old_s_shape != s_shape or old_s_dtype != "F32":
                        raise ValueError(f"Scale schema mismatch on {alloc.target_scale_key}")
                    if sha256_bytes(old_raw) == sha256_bytes(q_raw):
                        raise ValueError(f"No physical weight change on {alloc.target_key}")
                    overlay_tensors[alloc.target_key] = (alloc.target_shape, "I8", q_raw)
                    overlay_tensors[alloc.target_scale_key] = (s_shape, "F32", s_raw)
                    tensor_records[alloc.target_key] = {
                        "old_sha256": sha256_bytes(old_raw),
                        "new_sha256": sha256_bytes(q_raw),
                        "shape": alloc.target_shape,
                        "dtype": "I8",
                        "source_repo": alloc.source_repo,
                        "source_revision": alloc.source_revision,
                        "source_key": alloc.source_key,
                        "row_start": alloc.row_start,
                        "row_count": alloc.row_count,
                        "col_start": alloc.col_start,
                        "col_count": alloc.col_count,
                        "source_raw_sha256": sl.raw_sha256s,
                        "is_anchor": alloc.is_anchor,
                    }
                    tensor_records[alloc.target_scale_key] = {
                        "old_sha256": sha256_bytes(old_s_raw),
                        "new_sha256": sha256_bytes(s_raw),
                        "shape": s_shape,
                        "dtype": "F32",
                    }
                else:
                    enc_raw = encode_float_tensor(sl.values, alloc.target_dtype)
                    if sha256_bytes(old_raw) == sha256_bytes(enc_raw):
                        raise ValueError(f"No physical weight change on {alloc.target_key}")
                    overlay_tensors[alloc.target_key] = (alloc.target_shape, alloc.target_dtype, enc_raw)
                    tensor_records[alloc.target_key] = {
                        "old_sha256": sha256_bytes(old_raw),
                        "new_sha256": sha256_bytes(enc_raw),
                        "shape": alloc.target_shape,
                        "dtype": alloc.target_dtype,
                        "source_repo": alloc.source_repo,
                        "source_revision": alloc.source_revision,
                        "source_key": alloc.source_key,
                        "row_start": alloc.row_start,
                        "row_count": alloc.row_count,
                        "col_start": alloc.col_start,
                        "col_count": alloc.col_count,
                        "source_raw_sha256": sl.raw_sha256s,
                        "is_anchor": alloc.is_anchor,
                    }
            except Exception as exc:
                slot_errors.append(f"{alloc.target_key}: {type(exc).__name__}: {exc}")

        if slot_errors or not plan.allocations:
            errors.append({"slot_id": plan.slot_id, "errors": slot_errors or ["no_allocations_resolved"]})
            slot_receipts.append(
                {
                    "slot_id": plan.slot_id,
                    "layer": plan.layer,
                    "slot": plan.slot,
                    "action": "REPLACE",
                    "original_repo": plan.original_repo,
                    "target_repo": plan.target_repo,
                    "target_revision": plan.target_revision,
                    "status": "FAILED",
                    "errors": slot_errors or ["no_allocations_resolved"],
                }
            )
            continue

        overlay_sha = write_safetensors_file(overlay_path, overlay_tensors, verify_readback=True)
        coeffs = sum(math.prod(a.target_shape) for a in plan.allocations)
        replaced_coeffs += coeffs
        stage_overlays[overlay_name] = overlay_sha
        rec = {
            "slot_id": plan.slot_id,
            "layer": plan.layer,
            "slot": plan.slot,
            "action": "REPLACE",
            "original_repo": plan.original_repo,
            "target_repo": plan.target_repo,
            "target_revision": plan.target_revision,
            "parent_sha256": expected_parent_sha,
            "overlay_file": overlay_name,
            "overlay_sha256": overlay_sha,
            "replaced_coefficients": coeffs,
            "expansion_blocks": len(plan.expansion_block_ids),
            "tensor_records": tensor_records,
            "status": "STAGED_VERIFIED",
        }
        receipt_path.write_text(json.dumps(rec, sort_keys=True, indent=2), encoding="utf-8")
        slot_receipts.append(rec)

    # Confirm immutable parent was never altered during extraction.
    if sha256_file(parent_dir / "provenance_manifest.json") != expected_parent_sha:
        raise RuntimeError("Immutable parent manifest changed during extraction")

    complete = (
        len(errors) == 0
        and plan_summary["unresolved_count"] == 0
        and (max_slots is None or max_slots >= len(plans))
    )
    stage_manifest = {
        "schema": MIGRATION_SCHEMA,
        "status": "STAGE_COMPLETE_READY_TO_PUBLISH" if complete else "STAGE_PARTIAL_OR_BLOCKED",
        "parent_sha256": expected_parent_sha,
        "plan_summary": plan_summary,
        "overlays": stage_overlays,
        "replaced_coefficients": replaced_coeffs,
        "preserved_coefficients": preserved_coeffs,
        "bytes_downloaded": extractor.budget.used_bytes,
        "http_requests": extractor.budget.requests,
        "cache_hits": extractor.budget.cache_hits,
        "per_repo_bytes": dict(extractor.budget.per_repo_bytes),
        "slot_receipts": slot_receipts,
        "errors": errors,
        "original_checkpoint_writes": 0,
        "promoted": False,
    }
    (stage_dir / "stage_manifest.json").write_text(
        json.dumps(stage_manifest, sort_keys=True, indent=2), encoding="utf-8"
    )
    return stage_manifest


def assemble_and_publish(
    parent_dir: Path,
    stage_dir: Path,
    publish_dir: Path,
    *,
    expected_parent_sha: str = PARENT_SHA256,
    allow_partial: bool = False,
    strict_v9b_counts: bool = True,
) -> dict[str, Any]:
    """Phase B: assemble full standalone candidate checkpoint and publish atomically.

    Intended to be executed by the authorized checkpoint-sync writer identity.
    Never modifies `parent_dir` or any existing promoted pointer.
    """
    parent_dir = Path(parent_dir)
    stage_dir = Path(stage_dir)
    publish_dir = Path(publish_dir)
    require_disjoint_paths(parent_dir, stage_dir, publish_dir)
    if allow_partial:
        raise ValueError("Partial candidate publication is forbidden")
    if publish_dir.exists() or publish_dir.is_symlink():
        raise FileExistsError(f"Publish destination already exists (immutable candidate rule): {publish_dir}")

    parent_manifest, parent_config, parent_index, tensor_shapes = verify_parent_checkpoint(
        parent_dir, expected_parent_sha=expected_parent_sha
    )
    stage_manifest = json.loads((stage_dir / "stage_manifest.json").read_text(encoding="utf-8"))
    if stage_manifest.get("parent_sha256") != expected_parent_sha:
        raise ValueError("Stage manifest parent_sha256 mismatch")
    if not allow_partial and stage_manifest.get("status") != "STAGE_COMPLETE_READY_TO_PUBLISH":
        raise ValueError(f"Stage not ready for full publication: {stage_manifest.get('status')}")

    # Load all staged overlay tensors into a key -> (shape, dtype, raw) lookup.
    overlay_map: dict[str, tuple[list[int], str, bytes]] = {}
    for overlay_name, expected_sha in stage_manifest.get("overlays", {}).items():
        if Path(overlay_name).name != overlay_name:
            raise ValueError(f"Unsafe overlay filename: {overlay_name}")
        opath = stage_dir / overlay_name
        if opath.is_symlink() or not opath.is_file() or sha256_file(opath) != expected_sha:
            raise ValueError(f"Staged overlay checksum mismatch: {overlay_name}")
        _, meta = parse_safetensors_header(opath)
        cache: dict[Path, tuple[int, dict[str, Any]]] = {}
        for k in meta:
            if k == "__metadata__":
                continue
            if k in overlay_map:
                raise ValueError(f"Duplicate tensor key across staged overlays: {k}")
            overlay_map[k] = read_local_tensor(opath, k, header_cache=cache)

    pcache = {}
    validate_stage_coverage(parent_config, tensor_shapes, stage_manifest, overlay_map,
                            lambda k: read_local_tensor(parent_dir / parent_index[k], k, header_cache=pcache),
                            strict=strict_v9b_counts)

    # Reconstruct SlotMigrationPlan list for provenance repair.
    plans: list[SlotMigrationPlan] = []
    for rec in stage_manifest.get("slot_receipts", []):
        plans.append(
            SlotMigrationPlan(
                slot_id=rec["slot_id"],
                layer=rec["layer"],
                slot=rec["slot"],
                original_repo=rec["original_repo"],
                original_revision="",
                original_kind="",
                target_repo=rec["target_repo"],
                target_revision=rec["target_revision"],
                action=rec["action"],
            )
        )
    repaired_cfg, slot_ids = repair_config_for_four_sources(parent_config, plans)

    publish_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".candidate-{uuid.uuid4().hex[:8]}-", dir=publish_dir.parent))
    try:
        header_cache: dict[Path, tuple[int, dict[str, Any]]] = {}
        new_shard_sha: dict[str, str] = {}
        new_weight_map: dict[str, str] = {}
        total_bytes = 0
        total_elements = 0
        replaced_keys: list[str] = []

        # Stream shard-by-shard to keep peak RSS low.
        for shard_name in sorted(parent_manifest["shard_sha256"]):
            src_shard = parent_dir / shard_name
            _, meta = parse_safetensors_header(src_shard)
            shard_tensors: dict[str, tuple[list[int], str, bytes]] = {}
            for k in sorted(meta):
                if k == "__metadata__":
                    continue
                if k in overlay_map:
                    shape, dtype, raw = overlay_map[k]
                    shard_tensors[k] = (shape, dtype, raw)
                    replaced_keys.append(k)
                else:
                    shape, dtype, raw = read_local_tensor(src_shard, k, header_cache=header_cache)
                    shard_tensors[k] = (shape, dtype, raw)
                total_bytes += len(raw)
                total_elements += math.prod(shape)
                new_weight_map[k] = shard_name
            new_shard_sha[shard_name] = write_safetensors_file(
                tmp_dir / shard_name,
                shard_tensors,
                metadata={"format": "pt", "schema": MIGRATION_SCHEMA},
                verify_readback=True,
            )

        if set(new_weight_map) != set(parent_index):
            raise ValueError("Candidate tensor set diverged from parent index")
        if strict_v9b_counts:
            if len(new_weight_map) != EXPECTED_TENSOR_COUNT:
                raise ValueError(f"Expected {EXPECTED_TENSOR_COUNT} tensors, got {len(new_weight_map)}")
            if total_elements != EXPECTED_PHYSICAL_ELEMENTS:
                raise ValueError(f"Expected {EXPECTED_PHYSICAL_ELEMENTS} physical elements, got {total_elements}")

        idx_doc = {
            "metadata": {"total_size": total_bytes, "migration_schema": MIGRATION_SCHEMA},
            "weight_map": new_weight_map,
        }
        idx_path = tmp_dir / "model.safetensors.index.json"
        idx_path.write_text(json.dumps(idx_doc, sort_keys=True, indent=2), encoding="utf-8")
        idx_sha = sha256_file(idx_path)

        cfg_path = tmp_dir / "config.json"
        cfg_path.write_text(json.dumps(repaired_cfg, sort_keys=True, indent=2), encoding="utf-8")
        cfg_sha = sha256_file(cfg_path)

        tok_dst = tmp_dir / "tokenizer.json"
        shutil.copy2(parent_dir / "tokenizer.json", tok_dst)
        tok_sha = sha256_file(tok_dst)
        if tok_sha != parent_manifest["tokenizer_file_sha256"]:
            raise ValueError("Tokenizer checksum changed during candidate assembly")

        summary = {
            "stage_status": stage_manifest["status"],
            "replaced_tensor_count": len(replaced_keys),
            "replaced_coefficients": stage_manifest.get("replaced_coefficients", 0),
            "preserved_coefficients": stage_manifest.get("preserved_coefficients", 0),
            "total_physical_elements": total_elements,
            "total_tensors": len(new_weight_map),
            "expected_semantic_counts": dict(EXPECTED_COUNTS),
            "bytes_downloaded": stage_manifest.get("bytes_downloaded", 0),
            "original_checkpoint_writes": 0,
            "promoted": False,
        }
        cand_manifest = build_provenance_manifest(
            parent_manifest=parent_manifest,
            slot_ids=slot_ids,
            tensor_count=len(new_weight_map),
            payload_bytes=total_bytes,
            shard_sha256=new_shard_sha,
            index_sha256=idx_sha,
            config_sha256=cfg_sha,
            tokenizer_sha256=tok_sha,
            migration_summary=summary,
            parent_sha256=expected_parent_sha,
        )
        stage_receipt = tmp_dir / "stage_receipt.json"
        stage_receipt.write_text(json.dumps(stage_manifest, sort_keys=True, indent=2), encoding="utf-8")
        cand_manifest["stage_receipt_sha256"] = sha256_file(stage_receipt)
        mp = tmp_dir / "provenance_manifest.json"
        mp.write_text(json.dumps(cand_manifest, sort_keys=True, indent=2), encoding="utf-8")
        (tmp_dir / "migration_receipt.json").write_text(
            json.dumps(
                {
                    "status": "CANDIDATE_PUBLISHED_UNPROMOTED",
                    "candidate_manifest_sha256": sha256_file(mp),
                    "parent_sha256": expected_parent_sha,
                    "summary": summary,
                    "promoted": False,
                },
                sort_keys=True,
                indent=2,
            ),
            encoding="utf-8",
        )

        # Verify the complete candidate before making it externally visible.
        verify_candidate_checkpoint(tmp_dir, expected_parent_sha=expected_parent_sha,
                                    strict_v9b_counts=strict_v9b_counts)
        if publish_dir.exists() or publish_dir.is_symlink():
            raise FileExistsError("Candidate destination appeared during publication")
        os.replace(tmp_dir, publish_dir)
        receipt = verify_candidate_checkpoint(
            publish_dir,
            expected_parent_sha=expected_parent_sha,
            strict_v9b_counts=strict_v9b_counts,
        )
        return receipt
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)


def verify_candidate_checkpoint(
    candidate_dir: Path,
    *,
    expected_parent_sha: str = PARENT_SHA256,
    strict_v9b_counts: bool = True,
) -> dict[str, Any]:
    """Independently verify candidate hashes, four-source exclusivity, and counts."""
    root = Path(candidate_dir)
    mp = root / "provenance_manifest.json"
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if manifest.get("source_backbone") is not None:
        raise ValueError("Candidate must remain model-neutral (source_backbone=None)")
    if manifest.get("parent_provenance_sha256") != expected_parent_sha:
        raise ValueError("Candidate parent provenance mismatch")
    expected_files = {
        **manifest["shard_sha256"],
        "config.json": manifest["config_sha256"],
        "model.safetensors.index.json": manifest["index_sha256"],
        "tokenizer.json": manifest["tokenizer_file_sha256"],
    }
    for name, digest in expected_files.items():
        fpath = root / name
        if Path(name).name != name or not fpath.is_file() or fpath.is_symlink() or sha256_file(fpath) != digest:
            raise ValueError(f"Candidate integrity failure on {name}")

    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    seen_slot_ids: list[str] = []
    for layer_specs in cfg["layer_peer_specs"]:
        for spec in layer_specs:
            repo = spec["repo"]
            rev = spec["revision"]
            if APPROVED_SOURCES.get(repo) != rev:
                raise ValueError(f"Excluded or unpinned source found in candidate slot: {repo}@{rev}")
            seen_slot_ids.append(spec["slot_id"])
    if len(seen_slot_ids) != len(set(seen_slot_ids)):
        raise ValueError("Duplicate slot_id in candidate config")
    if list(manifest["peer_ids"]) != seen_slot_ids or cfg.get("peer_ids") != seen_slot_ids:
        raise ValueError("Candidate manifest peer_ids mismatch config slot_ids")

    exp_count = 0
    for owner_id, blocks in cfg.get("peer_expansion", {}).items():
        if owner_id not in seen_slot_ids:
            raise ValueError(f"Orphan expansion owner: {owner_id}")
        for b in blocks:
            if APPROVED_SOURCES.get(b["repo"]) != b["revision"]:
                raise ValueError(f"Excluded or unpinned expansion source: {b['repo']}@{b['revision']}")
            exp_count += 1

    index = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    physical_elements = 0
    trainable_elements = 0
    frozen_elements = 0
    scale_metadata_elements = 0
    actual_keys: set[str] = set()
    tensor_shapes: dict[str, list[int]] = {}
    for shard_name in manifest["shard_sha256"]:
        _, meta = parse_safetensors_header(root / shard_name)
        for k, entry in meta.items():
            if k == "__metadata__":
                continue
            if index.get(k) != shard_name:
                raise ValueError(f"Candidate shard/index mismatch on {k}")
            actual_keys.add(k)
            sh = list(entry["shape"])
            tensor_shapes[k] = sh
            numel = math.prod(sh)
            physical_elements += numel
            if k.endswith("_scale"):
                scale_metadata_elements += numel
            elif k.endswith("_q"):
                frozen_elements += numel
            else:
                trainable_elements += numel
    if actual_keys != set(index):
        raise ValueError("Candidate tensor inventory mismatch")

    stage_receipt = root / "stage_receipt.json"
    if stage_receipt.is_symlink() or not stage_receipt.is_file() or sha256_file(stage_receipt) != manifest.get("stage_receipt_sha256"):
        raise ValueError("Missing or changed physical migration receipt")
    sm = json.loads(stage_receipt.read_text(encoding="utf-8"))
    if sm.get("parent_sha256") != expected_parent_sha:
        raise ValueError("Receipt parent mismatch")
    cache = {}
    for rec in sm["slot_receipts"]:
        for k, tr in rec.get("tensor_records", {}).items():
            if k not in index or sha256_bytes(read_local_tensor(root / index[k], k, header_cache=cache)[2]) != tr["new_sha256"]:
                raise ValueError("Published replacement digest mismatch")
    semantic_counts = {
        "total": trainable_elements + frozen_elements,
        "trainable": trainable_elements,
        "frozen": frozen_elements,
    }
    # Verify runtime routing compatibility: router output dim matches peer count per layer.
    router_checks = 0
    for layer_idx, layer_specs in enumerate(cfg["layer_peer_specs"]):
        rkey = f"layers.{layer_idx}.router.weight"
        if strict_v9b_counts and rkey not in tensor_shapes:
            raise ValueError(f"Missing router tensor: {rkey}")
        if rkey in tensor_shapes:
            rshape = tensor_shapes[rkey]
            if len(rshape) != 2 or rshape[0] != len(layer_specs) or rshape[1] != cfg["d_model"]:
                raise ValueError(
                    f"Router shape mismatch on {rkey}: {rshape} vs expected [{len(layer_specs)}, d_model]"
                )
            router_checks += 1

    if strict_v9b_counts:
        if len(seen_slot_ids) != EXPECTED_SLOTS:
            raise ValueError(f"Expected {EXPECTED_SLOTS} slots, got {len(seen_slot_ids)}")
        if exp_count != EXPECTED_EXPANSION_BLOCKS:
            raise ValueError(f"Expected {EXPECTED_EXPANSION_BLOCKS} expansions, got {exp_count}")
        if len(actual_keys) != EXPECTED_TENSOR_COUNT:
            raise ValueError(f"Expected {EXPECTED_TENSOR_COUNT} tensors, got {len(actual_keys)}")
        if physical_elements != EXPECTED_PHYSICAL_ELEMENTS:
            raise ValueError(f"Expected {EXPECTED_PHYSICAL_ELEMENTS} physical elements, got {physical_elements}")
        if semantic_counts != EXPECTED_COUNTS:
            raise ValueError(f"Semantic count mismatch: {semantic_counts} != {EXPECTED_COUNTS}")

    return {
        "status": "CANDIDATE_INTEGRITY_VERIFIED",
        "candidate_path": str(root),
        "candidate_manifest_sha256": sha256_file(mp),
        "parent_sha256": expected_parent_sha,
        "slot_count": len(seen_slot_ids),
        "expansion_block_count": exp_count,
        "tensor_count": len(actual_keys),
        "physical_elements": physical_elements,
        "quant_scale_metadata": scale_metadata_elements,
        "semantic_counts": semantic_counts,
        "expected_semantic_counts": dict(EXPECTED_COUNTS),
        "router_layers_verified": router_checks,
        "approved_sources_only": True,
        "promoted": False,
    }


def rollback_candidate(candidate_dir: Path, parent_dir: Path, *, expected_parent_sha: str = PARENT_SHA256) -> dict[str, Any]:
    """Safely remove an unpromoted candidate directory and re-verify the immutable parent."""
    cand = Path(candidate_dir).resolve()
    parent = Path(parent_dir).resolve()
    if cand == parent or parent in cand.parents or cand in parent.parents:
        raise ValueError("Refusing rollback: candidate path overlaps immutable parent")
    if cand.exists():
        receipt_path = cand / "migration_receipt.json"
        if not receipt_path.is_file() or receipt_path.is_symlink():
            raise ValueError("Rollback requires a verified candidate receipt")
        rec = json.loads(receipt_path.read_text(encoding="utf-8"))
        if rec.get("promoted") is not False or rec.get("parent_sha256") != expected_parent_sha or rec.get("candidate_manifest_sha256") != sha256_file(cand / "provenance_manifest.json"):
            raise ValueError("Rollback receipt mismatch or promoted candidate")
        verify_parent_checkpoint(parent, expected_parent_sha=expected_parent_sha)
        shutil.rmtree(cand)
    parent_sha = sha256_file(parent / "provenance_manifest.json")
    if parent_sha != expected_parent_sha:
        raise RuntimeError("Parent manifest digest changed after rollback!")
    return {
        "status": "ROLLBACK_COMPLETE",
        "removed_candidate": str(cand),
        "parent_sha256": parent_sha,
        "parent_intact": True,
    }
