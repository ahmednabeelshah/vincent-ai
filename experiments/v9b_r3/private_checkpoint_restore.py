"""Private, read-only V9B checkpoint restore with bounded tensor materialization.

This deliberately avoids install_blocks(), which duplicates the initialized
parameter graph before loading the immutable checkpoint. It performs no
network access, writes, training, or checkpoint mutation.
"""
import hashlib
import json
from pathlib import Path

LIMIT = 1024**3


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def restore_streamed(root, *, max_bytes=LIMIT, phase_hook=None):
    """Restore one verified expanded checkpoint from an already-authorized path."""
    import copy
    import torch
    from safetensors import safe_open
    from vincent.neural_fusion.expanded_fusion import PeerBlockBank
    from vincent.neural_fusion.vincent_native.architecture import VincentNativeLM, CHECKPOINT_SCHEMA
    from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
    from vincent.neural_fusion.kimi_situ_expansion import branch_factory

    def phase(name):
        if phase_hook is not None:
            phase_hook(name)

    root = Path(root)
    phase("manifest_read")
    manifest = json.loads((root / "provenance_manifest.json").read_text())
    phase("manifest_validation")
    if manifest["schema"] != CHECKPOINT_SCHEMA or manifest["source_backbone"] is not None:
        raise ValueError("Invalid expanded checkpoint")

    phase("checkpoint_integrity")
    expected = {
        **manifest["shard_sha256"],
        "config.json": manifest["config_sha256"],
        "model.safetensors.index.json": manifest["index_sha256"],
        "tokenizer.json": manifest["tokenizer_file_sha256"],
    }
    total = 0
    for name, digest in expected.items():
        path = root / name
        if Path(name).name != name or path.is_symlink() or not path.is_file():
            raise ValueError("Invalid checkpoint member")
        total += path.stat().st_size
        if total > max_bytes or sha(path) != digest:
            raise ValueError("Checkpoint size/checksum mismatch")

    phase("config_read")
    config = json.loads((root / "config.json").read_text())
    specs = config.pop("peer_expansion")
    if any(
        spec["kind"] in ("clamped_swiglu_expert", "mamba2_ssm_block", "mla_latent_block")
        for blocks in specs.values() for spec in blocks
    ):
        from vincent.fusion_research.quant_adapters import unified_branch_factory as branch_factory

    # Construct once and install each frozen block without deep-copying the
    # initialized model graph. The original checkpoint remains read-only.
    phase("model_construct")
    model = VincentNativeLM(config)
    phase("peer_inventory")
    locations = {
        peer.repo: (layer, index, peer)
        for layer in model.layers
        for index, peer in enumerate(layer.peers)
    }
    if len(locations) != len(model.peer_ids) or set(specs) - set(locations):
        raise ValueError("Invalid peer inventory")

    phase("expansion_install")
    for repo, blocks in specs.items():
        layer, index, peer = locations[repo]
        if not blocks:
            raise ValueError("Empty expansion")
        seen = set()
        installed = []
        for spec in blocks:
            if (
                spec["repo"] != repo
                or spec["revision"] != peer.revision
                or spec["kind"] not in (
                    "swiglu_expert", "kimi_situ_expert", "linear_projection_slice",
                    "clamped_swiglu_expert", "mamba2_ssm_block", "mla_latent_block",
                )
                or spec["block_id"] in seen
            ):
                raise ValueError("Invalid peer expansion spec")
            seen.add(spec["block_id"])
            phase("expansion_block_build")
            block = branch_factory(spec, model.d_model, use_int8=model.use_int8)
            reference = next(peer.parameters())
            installed.append(block.to(device=reference.device, dtype=reference.dtype))
        phase("expansion_bank_wrap")
        layer.peers[index] = PeerBlockBank(peer, installed).to(next(peer.parameters()).device)

    phase("expansion_config_bind")
    model.config["peer_expansion"] = copy.deepcopy(specs)
    if list(model.peer_ids) != manifest["peer_ids"] or len(model.peer_ids) != manifest["peer_count"]:
        raise ValueError("Peer inventory mismatch")

    phase("tensor_index_read")
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    target = model.state_dict()
    seen = set()
    phase("tensor_inventory")
    if set(target) != set(index) or len(index) != manifest["tensor_count"]:
        raise ValueError("Checkpoint tensor inventory mismatch")

    phase("tensor_alias_check")
    pointers = [value.untyped_storage().data_ptr() for value in target.values() if value.numel()]
    if len(set(pointers)) != len(pointers):
        raise ValueError("Aliased state requires reference restore")

    with torch.no_grad():
        for name in manifest["shard_sha256"]:
            phase("tensor_shard_open")
            with safe_open(str(root / name), framework="pt", device="cpu") as shard:
                for key in shard.keys():
                    if key in seen or index.get(key) != name:
                        raise ValueError("Shard/index mismatch")
                    phase("tensor_materialize")
                    tensor = shard.get_tensor(key)
                    phase("tensor_shape_dtype_check")
                    if tensor.shape != target[key].shape or tensor.dtype != target[key].dtype:
                        raise ValueError("Tensor shape/dtype mismatch")
                    phase("tensor_copy")
                    target[key].copy_(tensor)
                    seen.add(key)
                    del tensor

    phase("tensor_completeness")
    if seen != set(index) or any(sha(root / name) != digest for name, digest in expected.items()):
        raise ValueError("Incomplete or changed checkpoint")

    phase("tokenizer_load")
    tokenizer = VincentNeutralTokenizer.load(root / "tokenizer.json")
    phase("restore_complete")
    return model, tokenizer, manifest
