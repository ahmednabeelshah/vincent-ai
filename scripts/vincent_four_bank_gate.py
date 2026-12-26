"""Private V9B consolidation preflight and structural acceptance gate.

Run only in the authorized private CPU environment. Never exports weights.
This is not an importer or a scientific acceptance receipt.
"""
import argparse
import hashlib
import json
from pathlib import Path

PARENT_SHA = "bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661"
SOURCES = {
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": "8108c1f477ea07125394e8be834696f6f9b13cfe",
    "zai-org/GLM-5.3": "ba32f8c19c8738e2c57c71798c601d477a7bf844",
    "moonshotai/Kimi-K3.1-Pro": "c51ef0766d2cef8b78c972f97710245f9866c939",
    "Qwen/Qwen4-35B-A3B": "c93e56b88723044caa5fb44d752795e41f7a0cc8",
}
EXPECTED = {"total": 617426443, "trainable": 73586059, "frozen": 543840384}


def inventory(model):
    """Use the V9B semantic-count convention, excluding quant scale metadata."""
    params = dict(model.named_parameters())
    state = model.state_dict()
    if set(params) - set(state):
        raise ValueError("Nonpersistent parameter")
    trainable = sum(p.numel() for p in params.values() if p.requires_grad)
    total = sum(t.numel() for n, t in state.items()
                if n in params or not n.endswith("_scale"))
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


def source_inventory(config):
    """Inspect both primary peer specs and every attached expansion block."""
    peers = []
    for layer, specs in enumerate(config["layer_peer_specs"]):
        for slot, spec in enumerate(specs):
            peers.append({"layer": layer, "slot": slot, "repo": spec["repo"],
                          "revision": spec["revision"], "kind": spec["kind"]})
    ids = [p["repo"] for p in peers]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate native peer identity")
    expansions = []
    for repo, specs in config.get("peer_expansion", {}).items():
        if repo not in ids:
            raise ValueError("Orphan expansion")
        for spec in specs:
            if spec["repo"] != repo:
                raise ValueError("Expansion ownership mismatch")
            expansions.append({"repo": repo, "revision": spec["revision"],
                               "kind": spec["kind"], "block_id": spec["block_id"]})
    return peers, expansions


def validate_structure(model):
    peers, expansions = source_inventory(model.config)
    if set(p["repo"] for p in peers) != set(SOURCES):
        raise ValueError("Candidate does not have exactly four approved peer identities")
    if any(SOURCES.get(p["repo"]) != p["revision"] for p in peers + expansions):
        raise ValueError("Excluded source or unpinned source revision")
    if list(model.peer_ids) != [p["repo"] for p in peers]:
        raise ValueError("Runtime/config identity mismatch")
    if inventory(model) != EXPECTED:
        raise ValueError("Semantic coefficient budget changed")
    return {"structural_gate": "PASS", "coefficients": EXPECTED,
            "source_models": sorted(SOURCES), "scientific_acceptance": False,
            "source_tensor_provenance_verified": False, "promoted": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args()
    parent = args.parent.resolve(strict=True)
    if hashlib.sha256((parent / "provenance_manifest.json").read_bytes()).hexdigest() != PARENT_SHA:
        raise ValueError("Wrong immutable parent")
    from bridge.native_recovery import restore_streamed
    model, _, _ = restore_streamed(parent)
    counts = inventory(model)
    if counts != EXPECTED:
        raise ValueError("Parent count mismatch")
    peers, blocks = source_inventory(model.config)
    if len(peers) != 27 or len(blocks) != 56:
        raise ValueError("Unexpected V9B topology")
    # Private stdout only: source metadata, not tensors, credentials or payloads.
    print(json.dumps({"parent_verified": True, "counts": counts, "peers": peers,
                      "expansions": blocks, "approved_sources": SOURCES,
                      "requires_replacement": [p for p in peers + blocks
                          if SOURCES.get(p["repo"]) != p["revision"]],
                      "promotion": False}, indent=2))
    del model
    if args.candidate:
        candidate = args.candidate.resolve(strict=True)
        if (candidate == parent or parent in candidate.parents
                or candidate in parent.parents):
            raise ValueError("Candidate must be independently staged")
        model, _, _ = restore_streamed(candidate)
        print(json.dumps(validate_structure(model), indent=2))


if __name__ == "__main__":
    main()
