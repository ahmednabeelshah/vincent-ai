"""Fail-closed coverage checks shared in semantics with the standalone notebook."""
from __future__ import annotations

import math
import re
from pathlib import Path
from .constants import APPROVED_SOURCES, PRESERVED_SOURCE_REPO
from .codec import sha256_bytes
from .mapping import DisjointSliceAllocator, make_slot_id


def require_disjoint_paths(*paths):
    resolved = [Path(p).resolve() for p in paths]
    for i, a in enumerate(resolved):
        for b in resolved[i + 1:]:
            if a == b or a in b.parents or b in a.parents:
                raise ValueError("Parent, stage and candidate paths must be disjoint")


def validate_stage_coverage(config, shapes, stage, overlays, read_parent, *, strict):
    """Derive expected physical replacement independently from the immutable parent.
    
    Receipts are claims, not authority: check coordinates, exact key sets, shape,
    dtype, actual old/new digests, source provenance and disjoint regions.
    """
    if stage.get("errors") or stage.get("pending_slots", 0) or stage.get("status") != "STAGE_COMPLETE_READY_TO_PUBLISH":
        raise ValueError("Stage incomplete")
    expected_coords = {(l, s): spec for l, specs in enumerate(config["layer_peer_specs"])
                       for s, spec in enumerate(specs)}
    recs = stage.get("slot_receipts", [])
    coords = [(r["layer"], r["slot"]) for r in recs]
    if len(coords) != len(set(coords)) or set(coords) != set(expected_coords):
        raise ValueError("Stage slot coverage mismatch")
    allocator = DisjointSliceAllocator()
    expected_keys = set()
    expected_overlay_files = set()
    replaced_count = preserved_count = 0
    for rec in recs:
        l, s = rec["layer"], rec["slot"]
        spec = expected_coords[l, s]
        repo, rev = rec["target_repo"], rec["target_revision"]
        if rec["original_repo"] != spec["repo"] or APPROVED_SOURCES.get(repo) != rev:
            raise ValueError("Slot source mismatch")
        if rec["slot_id"] != make_slot_id(l, s, repo):
            raise ValueError("Slot identity mismatch")
        prefix = f"layers.{l}.peers.{s}."
        keys = {k for k in shapes if k.startswith(prefix)}
        source_keys = {k for k in keys if k.endswith("_q")}
        scale_keys = {k[:-2] + "_scale" for k in source_keys}
        if not scale_keys <= keys:
            raise ValueError("Missing quantized peer weight/scale coverage")
        native_names = {"in_bridge.weight", "out_bridge.weight", "branch_norm.weight", "branch_scale", "gains"}
        for k in keys - source_keys - scale_keys:
            name = k[len(prefix):]
            if name.startswith("base."):
                name = name[5:]
            elif re.match(r"blocks\.\d+\.", name):
                name = name.split(".", 2)[2]
            if name in native_names:
                continue
            # SSM buffers might be genuinely source-derived. Only exact native
            # default values are safe to retain without a pinned mapping.
            if name in {"decay_logits", "skip_d"}:
                import struct
                sh, dt, raw = read_parent(k)
                default = -1.5 if name == "decay_logits" else 1.0
                if dt == "F32" and raw == struct.pack("<f", default) * math.prod(sh):
                    continue
                raise ValueError(f"Unmapped non-default source state: {k}")
            if name in {"weight", "norm_weight", "gate", "up", "down", "in_proj", "out_proj", "kv_a", "kv_b"}:
                source_keys.add(k)
            else:
                raise ValueError(f"Unclassified peer tensor: {k}")
        if not source_keys:
            raise ValueError("No source weight tensors in peer slot")
        if strict:
            blocks = config.get("peer_expansion", {}).get(spec["repo"], [])
            expected_blocks = set(range(len(blocks)))
            actual_blocks = {int(m.group(1)) for k in source_keys
                             if (m := re.match(r"blocks\.(\d+)\.", k[len(prefix):]))}
            if expected_blocks != actual_blocks or (expected_blocks and not any(k.startswith(prefix + "base.") for k in source_keys)):
                raise ValueError("Expansion/base physical inventory mismatch")
        required = source_keys | scale_keys
        preserve = spec["repo"] == PRESERVED_SOURCE_REPO and spec.get("revision") == APPROVED_SOURCES[PRESERVED_SOURCE_REPO]
        if preserve:
            if rec["action"] != "PRESERVE" or repo != spec["repo"] or rev != spec["revision"] or rec.get("status") != "PRESERVED_COMPATIBLE":
                raise ValueError("Preserved slot modified")
            if rec.get("tensor_records") or rec.get("overlay_file"):
                raise ValueError("Preserved slot has replacement")
            preserved_count += sum(math.prod(shapes[k][0]) for k in source_keys)
            continue
        if rec["action"] != "REPLACE" or rec.get("status") != "STAGED_VERIFIED":
            raise ValueError("Replacement slot incomplete")
        oname = f"overlay_L{l}_P{s}.safetensors"
        if rec.get("overlay_file") != oname or stage["overlays"].get(oname) != rec.get("overlay_sha256"):
            raise ValueError("Overlay/receipt mismatch")
        expected_overlay_files.add(oname)
        records = rec.get("tensor_records", {})
        if set(records) != required or not required <= overlays.keys():
            raise ValueError("Replacement tensor coverage mismatch")
        expected_keys.update(required)
        for k in required:
            tr = records[k]
            old_shape, old_dtype, old_raw = read_parent(k)
            sh, dt, raw = overlays[k]
            if (sh, dt) != (old_shape, old_dtype) or list(tr.get("shape", [])) != sh or tr.get("dtype") != dt:
                raise ValueError("Replacement tensor schema mismatch")
            old_sha, new_sha = sha256_bytes(old_raw), sha256_bytes(raw)
            if tr.get("old_sha256") != old_sha or tr.get("new_sha256") != new_sha:
                raise ValueError("Replacement digest mismatch")
            if k in source_keys:
                if old_sha == new_sha or tr.get("source_repo") != repo or tr.get("source_revision") != rev:
                    raise ValueError("Replacement missing physical change or pinned source")
                hashes = tr.get("source_raw_sha256")
                if not tr.get("source_key") or not isinstance(hashes, list) or not hashes or any(not isinstance(h, str) or not re.fullmatch(r"[a-f0-9]{64}", h) for h in hashes):
                    raise ValueError("Missing raw source evidence")
                rs, rc, cs, cc = (tr.get(x) for x in ("row_start", "row_count", "col_start", "col_count"))
                if (rs is None) != (rc is None) or (rs is None and (cs not in (0, None) or cc is not None)):
                    raise ValueError("Invalid source slice bounds")
                if rs is not None and (rs < 0 or rc <= 0 or cs is None or cs < 0 or (cc is not None and cc <= 0)):
                    raise ValueError("Invalid source slice bounds")
                if rs is not None and (len(sh) != 2 or rc != sh[0] or (cc is not None and cc != sh[1])):
                    raise ValueError("Source slice shape mismatch")
                allocator.reserve(repo, tr["source_key"], row_start=rs, row_count=rc,
                                  col_start=cs or 0, col_count=cc)
        n = sum(math.prod(shapes[k][0]) for k in source_keys)
        if rec.get("replaced_coefficients") != n:
            raise ValueError("Replacement coefficient count mismatch")
        replaced_count += n
    if set(overlays) != expected_keys or set(stage["overlays"]) != expected_overlay_files:
        raise ValueError("Unexpected overlay tensor or file")
    if stage.get("replaced_coefficients") != replaced_count or stage.get("preserved_coefficients") != preserved_count:
        raise ValueError("Stage coefficient accounting mismatch")
    return allocator
