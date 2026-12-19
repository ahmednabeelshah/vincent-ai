"""Read-only native compatibility assertions for a separately reviewed loader.

This is not a loader, a native execution authorization, or a restoration
receipt. The caller must use the pinned expanded graph and native custody
Journal; this module must never read private files in public CI.
"""
from __future__ import annotations

EXPECTED_REGISTERED = 73_586_059
EXPECTED_FULL = 617_426_443
EXPECTED_FROZEN = EXPECTED_FULL - EXPECTED_REGISTERED


def audit_inventory(model, *, classifier, strict=True):
    """Measure semantic coefficients before any inference freeze/promotion.

    classifier is the reviewed native experiments.vincent_b.inventory.classify.
    state_dict exposes persistent tensors only: quantization scales are encoding
    metadata, nonpersistent RoPE caches are excluded. No values are exported.
    """
    import torch
    types = {torch.int8: "I8", torch.float32: "F32"}
    params = list(model.parameters())
    registered = sum(p.numel() for p in params)
    trainable = sum(p.numel() for p in params if p.requires_grad)
    state = {}
    for name, tensor in model.state_dict().items():
        if tensor.dtype not in types:
            raise ValueError("unclassified native persistent dtype")
        state[name] = (types[tensor.dtype], tuple(tensor.shape))
    inventory = classifier(state)
    peers = [peer for layer in model.layers for peer in layer.peers]
    peer_ids = [peer.repo for peer in peers]
    if len(set(peer_ids)) != len(peer_ids) or tuple(peer_ids) != tuple(model.peer_ids):
        raise ValueError("native peer identity mismatch")
    blocks = sum(len(getattr(peer, "blocks", ())) for peer in peers)
    frozen = inventory["int8_neural_elements"] + inventory["frozen_float_coefficients"]
    total = inventory["full_network_elements"]
    if registered != inventory["existing_float_elements"] or registered + frozen != total:
        raise ValueError("persistent inventory differs from registered parameters")
    if strict and (registered, trainable, total, frozen, len(peers), blocks) != (
        EXPECTED_REGISTERED, EXPECTED_REGISTERED, EXPECTED_FULL, EXPECTED_FROZEN, 27, 56
    ):
        raise ValueError("native coefficient/topology invariant mismatch")
    return dict(registered=registered, trainable=trainable, frozen=frozen,
                semantic_total=total, banks=len(peers), expansion_blocks=blocks,
                scale_elements=inventory["quantization_scale_elements"],
                dataset_registrations="UNVERIFIED_SEPARATE_REGISTRY",
                native_execution_receipt=False)


def require_continuity_evidence(receipt):
    """Fail-closed eligibility check; never manufacture an execution receipt.

    Booleans must be produced by actual reviewed native runner tests, not by
    a file listing or fixture. Caller must verify signature and source/custody
    bindings externally before using this check.
    """
    required = (
        "expanded_loader_verified", "external_parent_manifest_verified",
        "all_shards_verified", "optimizer_named_moments_and_clocks_verified",
        "optimizer_hyperparameters_verified", "rng_registry_and_cursor_verified",
        "next_update_bitwise_equal", "candidate_readback_verified",
        "parent_unchanged", "dataset_registry_verified",
    )
    missing = [key for key in required if receipt.get(key) is not True]
    if missing:
        raise ValueError("native continuity evidence incomplete: " + ", ".join(missing))
    for key in ("source_commit", "parent_manifest_sha256", "candidate_manifest_sha256"):
        value = receipt.get(key)
        n = 40 if key == "source_commit" else 64
        if not isinstance(value, str) or len(value) != n or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("invalid external binding: " + key)
    if receipt["parent_manifest_sha256"] == receipt["candidate_manifest_sha256"]:
        raise ValueError("candidate is not independently identified")
    return True
