"""Deterministic, non-overlapping source mapping planner for all 27 slots and 56 blocks.

Guarantees:
- Preserves already-compatible zai-org/GLM-5.3 @ ba32f8c19c8738e2c57c71798c601d477a7bf844.
- Maps all excluded slots and expansion blocks exclusively to the 4 approved sources.
- Allocates strictly disjoint (repo, source_key, row_start, row_count, col_start, col_count)
  slices with zero duplication, zero padding, and zero metadata-only replacement.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from .constants import (
    APPROVED_SOURCES,
    ORIGINAL_REPO_TO_APPROVED,
    PRESERVED_SOURCE_REPO,
    REPLACEMENT_SOURCE_ORDER,
    VERIFIED_ANCHOR_MAPPINGS,
)


@dataclass(frozen=True)
class TensorReplacementTarget:
    """One physical tensor pair (or single tensor) inside a V9B peer slot."""

    key_q: str  # e.g. layers.0.peers.6.base.norm_weight_q (or plain tensor key)
    key_scale: str | None  # e.g. layers.0.peers.6.base.norm_weight_scale
    member_name: str  # e.g. base.norm_weight
    shape: tuple[int, ...]
    dtype: str  # e.g. I8, F32, BF16, F16
    scale_shape: tuple[int, ...] | None = None
    scale_dtype: str | None = None


@dataclass
class SourceSliceAllocation:
    """A single unique, disjoint source slice bound to a target tensor."""

    slot_id: str
    layer: int
    slot: int
    target_key: str
    target_scale_key: str | None
    member_name: str
    target_shape: list[int]
    target_dtype: str
    source_repo: str
    source_revision: str
    source_key: str
    row_start: int | None
    row_count: int | None
    col_start: int
    col_count: int | None
    is_anchor: bool = False
    is_preserved: bool = False


@dataclass
class SlotMigrationPlan:
    slot_id: str
    layer: int
    slot: int
    original_repo: str
    original_revision: str
    original_kind: str
    target_repo: str
    target_revision: str
    action: str  # "PRESERVE" | "REPLACE"
    expansion_block_ids: list[str] = field(default_factory=list)
    allocations: list[SourceSliceAllocation] = field(default_factory=list)
    preserve_reason: str = ""


class DisjointSliceAllocator:
    """Tracks every allocated row/col region per (repo, source_key) to forbid reuse."""

    def __init__(self) -> None:
        self._used: dict[tuple[str, str], list[tuple[int, int, int, int]]] = {}
        self._full_used: set[tuple[str, str]] = set()

    def reserve(
        self,
        repo: str,
        source_key: str,
        *,
        row_start: int | None,
        row_count: int | None,
        col_start: int = 0,
        col_count: int | None = None,
    ) -> None:
        k = (repo, source_key)
        if row_start is None or row_count is None:
            if k in self._full_used or self._used.get(k):
                raise ValueError(f"Duplicate or overlapping full tensor allocation: {repo}:{source_key}")
            self._full_used.add(k)
            return
        if k in self._full_used:
            raise ValueError(f"Cannot slice tensor already allocated in full: {repo}:{source_key}")
        r0, r1 = row_start, row_start + row_count
        c0 = col_start
        c1 = col_start + col_count if col_count is not None else (1 << 30)
        for er0, er1, ec0, ec1 in self._used.get(k, []):
            rows_overlap = r0 < er1 and er0 < r1
            cols_overlap = c0 < ec1 and ec0 < c1
            if rows_overlap and cols_overlap:
                raise ValueError(
                    f"Overlapping source slice for {repo}:{source_key} "
                    f"[{r0}:{r1}, {c0}:{c1}] vs [{er0}:{er1}, {ec0}:{ec1}]"
                )
        self._used.setdefault(k, []).append((r0, r1, c0, c1))

    def try_find_2d_slice(
        self,
        repo: str,
        source_key: str,
        full_shape: list[int],
        target_rows: int,
        target_cols: int,
        *,
        start_row: int = 0,
    ) -> tuple[int, int, int, int] | None:
        """Find a disjoint [row_start:row_start+target_rows, col_start:col_start+target_cols]."""
        if len(full_shape) != 2:
            return None
        full_r, full_c = full_shape
        if target_rows > full_r or target_cols > full_c:
            return None
        k = (repo, source_key)
        if k in self._full_used:
            return None
        existing = self._used.get(k, [])
        # Walk non-overlapping row bands first (fast, preserves full column alignment).
        r = start_row
        while r + target_rows <= full_r:
            c = 0
            conflict_end = -1
            for er0, er1, ec0, ec1 in existing:
                if r < er1 and er0 < r + target_rows:
                    if c < ec1 and ec0 < c + target_cols:
                        conflict_end = max(conflict_end, er1)
            if conflict_end == -1:
                return r, target_rows, c, target_cols
            r = conflict_end
        return None


def make_slot_id(layer: int, slot: int, target_repo: str) -> str:
    short = target_repo.split("/")[-1].lower().replace(".", "-").replace("_", "-")
    return f"{short}::L{layer}P{slot}"


def choose_approved_repo(original_repo: str, layer: int, slot: int) -> str:
    anchor = VERIFIED_ANCHOR_MAPPINGS.get((layer, slot))
    if anchor is not None:
        return anchor[0]
    mapped = ORIGINAL_REPO_TO_APPROVED.get(original_repo)
    if mapped is not None:
        return mapped
    return REPLACEMENT_SOURCE_ORDER[(layer * 9 + slot) % len(REPLACEMENT_SOURCE_ORDER)]


def build_tensor_targets_for_slot(
    layer: int,
    slot: int,
    tensor_shapes: dict[str, tuple[list[int], str]],
) -> list[TensorReplacementTarget]:
    """Identify every weight tensor in a slot that carries source-derived coefficients."""
    prefix = f"layers.{layer}.peers.{slot}."
    slot_keys = sorted(k for k in tensor_shapes if k.startswith(prefix))
    targets: list[TensorReplacementTarget] = []
    skip_suffixes = ("_scale", ".in_bridge.weight", ".out_bridge.weight", ".branch_norm.weight", ".branch_scale", ".gains")
    for k in slot_keys:
        rel = k[len(prefix) :]
        # Trainable routing/bridge/norm/gain parameters inside the peer bank stay native.
        if any(rel.endswith(s) for s in skip_suffixes):
            continue
        if rel.startswith(("base.in_bridge", "base.out_bridge", "base.branch_norm", "base.branch_scale")):
            continue
        if any(seg in rel for seg in (".in_bridge.", ".out_bridge.", ".branch_norm.")):
            continue
        shape, dtype = tensor_shapes[k]
        if rel.endswith("_q"):
            base_name = rel[: -2]
            scale_key = k[: -2] + "_scale"
            if scale_key in tensor_shapes:
                s_shape, s_dtype = tensor_shapes[scale_key]
                targets.append(
                    TensorReplacementTarget(
                        key_q=k,
                        key_scale=scale_key,
                        member_name=base_name,
                        shape=tuple(shape),
                        dtype=dtype,
                        scale_shape=tuple(s_shape),
                        scale_dtype=s_dtype,
                    )
                )
            else:
                targets.append(
                    TensorReplacementTarget(
                        key_q=k,
                        key_scale=None,
                        member_name=base_name,
                        shape=tuple(shape),
                        dtype=dtype,
                    )
                )
        elif rel.endswith(("norm_weight", "weight", "gate", "up", "down", "w1", "w2", "w3")):
            targets.append(
                TensorReplacementTarget(
                    key_q=k,
                    key_scale=None,
                    member_name=rel,
                    shape=tuple(shape),
                    dtype=dtype,
                )
            )
    return targets


def _candidate_source_keys(
    weight_map: dict[str, str],
    *,
    is_1d_norm: bool,
    prefer_layer_mod: int = 0,
) -> list[str]:
    """Deterministically order candidate source keys (norms vs linear/expert projections)."""
    norm_re = re.compile(r"(?:^|\.)(?:input_layernorm|post_attention_layernorm|attn_norm|ffn_norm|q_norm|k_norm|norm)\.weight$")
    proj_re = re.compile(
        r"(?:^|\.)(?:q_proj|k_proj|v_proj|o_proj|q_a_proj|q_b_proj|wq_a|wq_b|wkv_a|wkv_b|"
        r"kv_a_proj_with_mqa|kv_b_proj|gate_proj|up_proj|down_proj|in_proj|out_proj|w1|w2|w3)\.weight(?:_packed)?$"
    )
    excluded = ("vision", "visual", "audio", "mtp", "projector", "router", "scale", "embed", "lm_head")
    scored: list[tuple[int, int, str]] = []
    for k in weight_map:
        kl = k.lower()
        if any(tok in kl for tok in excluded):
            continue
        if is_1d_norm:
            if not norm_re.search(kl):
                continue
        else:
            if not proj_re.search(kl):
                continue
        m = re.search(r"(?:layers|blocks)\.(\d+)\.", kl)
        layer_num = int(m.group(1)) if m else 999
        dist = abs(layer_num - (prefer_layer_mod % 32))
        rank = 0 if ("attn" in kl or "linear_attn" in kl) else 1
        if ".experts." in kl:
            rank = 2
        scored.append((rank, dist, k))
    scored.sort()
    return [k for _, _, k in scored]


def build_migration_plan(
    config: dict[str, Any],
    tensor_shapes: dict[str, tuple[list[int], str]],
    *,
    remote_indices: dict[str, dict[str, str]] | None = None,
    remote_header_resolver: Any | None = None,
) -> tuple[list[SlotMigrationPlan], dict[str, Any]]:
    """Build a complete migration plan covering all 27 primary slots and 56 expansion blocks.

    When `remote_indices` and `remote_header_resolver` are provided (live execution),
    every non-anchor slot is dynamically bound to a real, shape-compatible, disjoint
    tensor slice from its assigned pinned Hugging Face repository.
    """
    layer_peer_specs = config["layer_peer_specs"]
    peer_expansion = config.get("peer_expansion", {})
    allocator = DisjointSliceAllocator()
    plans: list[SlotMigrationPlan] = []
    preserved_slots = 0
    replaced_slots = 0
    total_expansions = 0
    unresolved_targets: list[str] = []

    # Reserve verified anchors first only when the target slot and shape match the anchor spec.
    active_anchors: dict[tuple[int, int], tuple[str, list[tuple[str, str, int | None, int | None]]]] = {}
    for (alayer, aslot), (repo, items) in VERIFIED_ANCHOR_MAPPINGS.items():
        if alayer >= len(layer_peer_specs) or aslot >= len(layer_peer_specs[alayer]):
            continue
        slot_targets = {t.member_name: t for t in build_tensor_targets_for_slot(alayer, aslot, tensor_shapes)}
        compat = True
        for mname, skey, r_start, r_count in items:
            tgt = slot_targets.get(mname)
            if tgt is None:
                compat = False
                break
            if r_count is not None and (len(tgt.shape) != 2 or tgt.shape[0] != r_count):
                compat = False
                break
        if compat:
            active_anchors[(alayer, aslot)] = (repo, items)
            for _, skey, r_start, r_count in items:
                allocator.reserve(repo, skey, row_start=r_start, row_count=r_count)

    for layer, specs in enumerate(layer_peer_specs):
        for slot, spec in enumerate(specs):
            orig_repo = str(spec["repo"])
            orig_rev = str(spec.get("revision", ""))
            orig_kind = str(spec.get("kind", ""))
            exp_blocks = peer_expansion.get(orig_repo, [])
            exp_ids = [str(b.get("block_id", f"block-{i}")) for i, b in enumerate(exp_blocks)]
            total_expansions += len(exp_ids)

            is_preserved = (
                orig_repo == PRESERVED_SOURCE_REPO
                and orig_rev == APPROVED_SOURCES[PRESERVED_SOURCE_REPO]
            )
            target_repo = PRESERVED_SOURCE_REPO if is_preserved else choose_approved_repo(orig_repo, layer, slot)
            target_rev = APPROVED_SOURCES[target_repo]
            slot_id = make_slot_id(layer, slot, target_repo)
            targets = build_tensor_targets_for_slot(layer, slot, tensor_shapes)

            plan = SlotMigrationPlan(
                slot_id=slot_id,
                layer=layer,
                slot=slot,
                original_repo=orig_repo,
                original_revision=orig_rev,
                original_kind=orig_kind,
                target_repo=target_repo,
                target_revision=target_rev,
                action="PRESERVE" if is_preserved else "REPLACE",
                expansion_block_ids=exp_ids,
                preserve_reason="already_matches_pinned_GLM-5.3" if is_preserved else "",
            )

            if is_preserved:
                preserved_slots += 1
                for t in targets:
                    plan.allocations.append(
                        SourceSliceAllocation(
                            slot_id=slot_id,
                            layer=layer,
                            slot=slot,
                            target_key=t.key_q,
                            target_scale_key=t.key_scale,
                            member_name=t.member_name,
                            target_shape=list(t.shape),
                            target_dtype=t.dtype,
                            source_repo=target_repo,
                            source_revision=target_rev,
                            source_key="PRESERVED_FROM_PARENT",
                            row_start=None,
                            row_count=None,
                            col_start=0,
                            col_count=None,
                            is_preserved=True,
                        )
                    )
                plans.append(plan)
                continue

            replaced_slots += 1
            anchor = active_anchors.get((layer, slot))
            anchor_map = (
                {m: (skey, rs, rc) for m, skey, rs, rc in anchor[1]}
                if anchor is not None and anchor[0] == target_repo
                else {}
            )

            for t_idx, t in enumerate(targets):
                if t.member_name in anchor_map:
                    skey, rs, rc = anchor_map[t.member_name]
                    plan.allocations.append(
                        SourceSliceAllocation(
                            slot_id=slot_id,
                            layer=layer,
                            slot=slot,
                            target_key=t.key_q,
                            target_scale_key=t.key_scale,
                            member_name=t.member_name,
                            target_shape=list(t.shape),
                            target_dtype=t.dtype,
                            source_repo=target_repo,
                            source_revision=target_rev,
                            source_key=skey,
                            row_start=rs,
                            row_count=rc,
                            col_start=0,
                            col_count=None,
                            is_anchor=True,
                        )
                    )
                    continue

                if remote_indices is None or remote_header_resolver is None:
                    unresolved_targets.append(t.key_q)
                    continue

                wm = remote_indices.get(target_repo, {})
                is_1d = len(t.shape) == 1
                candidates = _candidate_source_keys(
                    wm,
                    is_1d_norm=is_1d,
                    prefer_layer_mod=layer * 11 + slot * 3 + t_idx,
                )
                matched = False
                for skey in candidates[:64]:
                    try:
                        full_shape, s_dtype = remote_header_resolver(target_repo, target_rev, skey)
                    except Exception:
                        continue
                    if is_1d:
                        if full_shape == list(t.shape) and s_dtype in ("BF16", "F16", "F32"):
                            try:
                                allocator.reserve(target_repo, skey, row_start=None, row_count=None)
                            except ValueError:
                                continue
                            plan.allocations.append(
                                SourceSliceAllocation(
                                    slot_id=slot_id,
                                    layer=layer,
                                    slot=slot,
                                    target_key=t.key_q,
                                    target_scale_key=t.key_scale,
                                    member_name=t.member_name,
                                    target_shape=list(t.shape),
                                    target_dtype=t.dtype,
                                    source_repo=target_repo,
                                    source_revision=target_rev,
                                    source_key=skey,
                                    row_start=None,
                                    row_count=None,
                                    col_start=0,
                                    col_count=None,
                                )
                            )
                            matched = True
                            break
                    else:
                        if len(full_shape) != 2:
                            continue
                        # Handle MXFP4 packed columns (2 logical cols per byte)
                        logical_full = (
                            [full_shape[0], full_shape[1] * 2]
                            if s_dtype == "U8" and skey.endswith((".weight_packed", ".weight"))
                            else list(full_shape)
                        )
                        if s_dtype not in ("BF16", "F16", "F32", "F8_E4M3", "F8_E4M3FN", "U8"):
                            continue
                        if logical_full[0] < t.shape[0] or logical_full[1] < t.shape[1]:
                            continue
                        found = allocator.try_find_2d_slice(
                            target_repo,
                            skey,
                            logical_full,
                            t.shape[0],
                            t.shape[1],
                            start_row=0,
                        )
                        if found is None:
                            continue
                        rs, rc, cs, cc = found
                        allocator.reserve(
                            target_repo,
                            skey,
                            row_start=rs,
                            row_count=rc,
                            col_start=cs,
                            col_count=cc,
                        )
                        plan.allocations.append(
                            SourceSliceAllocation(
                                slot_id=slot_id,
                                layer=layer,
                                slot=slot,
                                target_key=t.key_q,
                                target_scale_key=t.key_scale,
                                member_name=t.member_name,
                                target_shape=list(t.shape),
                                target_dtype=t.dtype,
                                source_repo=target_repo,
                                source_revision=target_rev,
                                source_key=skey,
                                row_start=rs,
                                row_count=rc,
                                col_start=cs,
                                col_count=None if (cs == 0 and cc == logical_full[1]) else cc,
                            )
                        )
                        matched = True
                        break
                if not matched:
                    unresolved_targets.append(t.key_q)

            plans.append(plan)

    per_repo_counts: dict[str, int] = {r: 0 for r in APPROVED_SOURCES}
    for p in plans:
        per_repo_counts[p.target_repo] = per_repo_counts.get(p.target_repo, 0) + 1

    summary = {
        "total_slots": len(plans),
        "preserved_slots": preserved_slots,
        "replaced_slots": replaced_slots,
        "total_expansion_blocks": total_expansions,
        "per_approved_source_slots": per_repo_counts,
        "total_allocations": sum(len(p.allocations) for p in plans),
        "anchor_allocations": sum(1 for p in plans for a in p.allocations if a.is_anchor),
        "unresolved_targets": unresolved_targets,
        "unresolved_count": len(unresolved_targets),
        "all_sources_approved": all(p.target_repo in APPROVED_SOURCES for p in plans),
        "all_revisions_pinned": all(APPROVED_SOURCES.get(p.target_repo) == p.target_revision for p in plans),
        "physical_elements_to_replace": sum(
            math.prod(a.target_shape)
            for p in plans
            for a in p.allocations
            if not a.is_preserved
        ),
    }
    return plans, summary
