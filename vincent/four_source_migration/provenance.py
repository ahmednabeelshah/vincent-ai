"""Repair routing metadata, peer identities, expansion specs, and checkpoint provenance."""
from __future__ import annotations

import copy
from typing import Any

from .constants import (
    APPROVED_SOURCES,
    CHECKPOINT_SCHEMA,
    EXPECTED_COUNTS,
    EXPECTED_PHYSICAL_ELEMENTS,
    MIGRATION_SCHEMA,
    PARENT_SHA256,
    SOURCE_LICENSE_NOTICES,
)
from .mapping import SlotMigrationPlan


def repair_config_for_four_sources(
    parent_config: dict[str, Any],
    plans: list[SlotMigrationPlan],
) -> tuple[dict[str, Any], list[str]]:
    """Produce a four-source-clean config.json with unique slot IDs and repaired specs.

    Preserves layer count, peer count per layer, tensor dimensions, and exact
    coefficient topology while physically rewriting every excluded repo/revision
    and expansion ownership record to the four approved pinned sources.
    """
    cfg = copy.deepcopy(parent_config)
    by_coord = {(p.layer, p.slot): p for p in plans}
    old_expansion = cfg.get("peer_expansion", {})
    new_expansion: dict[str, list[dict[str, Any]]] = {}
    slot_ids: list[str] = []

    for layer_idx, specs in enumerate(cfg["layer_peer_specs"]):
        for slot_idx, spec in enumerate(specs):
            plan = by_coord[(layer_idx, slot_idx)]
            if plan.target_repo not in APPROVED_SOURCES:
                raise ValueError(f"Unapproved target repo: {plan.target_repo}")
            if plan.target_revision != APPROVED_SOURCES[plan.target_repo]:
                raise ValueError(f"Unpinned target revision for {plan.target_repo}")
            orig_repo = spec["repo"]
            spec["slot_id"] = plan.slot_id
            spec["repo"] = plan.target_repo
            spec["revision"] = plan.target_revision
            spec["source_license"] = SOURCE_LICENSE_NOTICES[plan.target_repo]["license"]
            spec["migrated_from_repo"] = orig_repo
            spec["migration_action"] = plan.action
            slot_ids.append(plan.slot_id)

            # Rebind expansion blocks cleanly under the unique slot_id while keeping
            # exact approved repo/revision on every block.
            blocks = old_expansion.get(orig_repo, [])
            if blocks:
                rebound: list[dict[str, Any]] = []
                for b in blocks:
                    nb = copy.deepcopy(b)
                    nb["slot_id"] = plan.slot_id
                    nb["repo"] = plan.target_repo
                    nb["revision"] = plan.target_revision
                    nb["migrated_from_repo"] = orig_repo
                    nb["migration_action"] = plan.action
                    rebound.append(nb)
                new_expansion[plan.slot_id] = rebound

    if len(slot_ids) != len(set(slot_ids)):
        raise ValueError("Duplicate slot_id detected in repaired routing configuration")

    cfg["schema"] = CHECKPOINT_SCHEMA
    cfg["source_backbone"] = None
    cfg["peer_expansion"] = new_expansion
    cfg["peer_ids"] = list(slot_ids)
    cfg["four_source_migration"] = {
        "schema": MIGRATION_SCHEMA,
        "parent_sha256": PARENT_SHA256,
        "approved_sources": dict(APPROVED_SOURCES),
        "license_notices": copy.deepcopy(SOURCE_LICENSE_NOTICES),
        "identity_key": "slot_id",
        "excluded_sources_removed": True,
        "expected_counts": dict(EXPECTED_COUNTS),
        "expected_physical_elements": EXPECTED_PHYSICAL_ELEMENTS,
    }
    return cfg, slot_ids


def build_provenance_manifest(
    *,
    parent_manifest: dict[str, Any],
    slot_ids: list[str],
    tensor_count: int,
    payload_bytes: int,
    shard_sha256: dict[str, str],
    index_sha256: str,
    config_sha256: str,
    tokenizer_sha256: str,
    migration_summary: dict[str, Any],
    parent_sha256: str = PARENT_SHA256,
) -> dict[str, Any]:
    return {
        "schema": CHECKPOINT_SCHEMA,
        "migration_schema": MIGRATION_SCHEMA,
        "source_backbone": None,
        "parent_provenance_sha256": parent_sha256,
        "peer_count": len(slot_ids),
        "peer_ids": list(slot_ids),
        "approved_sources": dict(APPROVED_SOURCES),
        "license_notices": copy.deepcopy(SOURCE_LICENSE_NOTICES),
        "tensor_count": tensor_count,
        "payload_bytes": payload_bytes,
        "shard_sha256": dict(shard_sha256),
        "index_sha256": index_sha256,
        "config_sha256": config_sha256,
        "tokenizer_file_sha256": tokenizer_sha256,
        "expected_counts": dict(EXPECTED_COUNTS),
        "expected_physical_elements": EXPECTED_PHYSICAL_ELEMENTS,
        "extra_provenance": {
            "migration_summary": migration_summary,
            "parent_tensor_count": parent_manifest.get("tensor_count"),
            "promoted": False,
        },
    }
