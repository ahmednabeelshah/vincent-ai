from tests.gptoss_stack import require_gptoss_stack

require_gptoss_stack()

import json

import pytest
import torch

from vincent.fusion.adapters import FusionMember
from vincent.fusion.checkpoint import (MANIFEST, WEIGHTS, CorruptCheckpointError, _manifest_digest, load_fused,
                                       read_manifest, save_fused, verify_sources)
from vincent.fusion.modules import BridgeSpec, FusedModel, FusionSpec, InterleaveSpec, TransplantSpec
from vincent.fusion.tasks import char_tokenizer, chunk_tokenizer, make_tiny_gptoss, make_tiny_qwen3


@pytest.fixture(scope="module")
def fused_and_members():
    ta, tb = char_tokenizer(), chunk_tokenizer()
    members = {"dense": FusionMember("dense", make_tiny_qwen3(len(ta), hidden=48, layers=2, seed=0).eval(), ta),
               "moe": FusionMember("moe", make_tiny_gptoss(len(tb), hidden=32, layers=2, experts=4, seed=1).eval(), tb)}
    spec = FusionSpec("moe", bridges=[BridgeSpec(0, "dense", 1), BridgeSpec(1, "dense", 1, "xattn")],
                      transplants=[TransplantSpec(1, "dense", [0, 1], mode="joint_topk")],
                      interleaves=[InterleaveSpec(0, "dense", 0)])
    fused = FusedModel(members, spec).eval()
    with torch.no_grad():
        for p in fused.parameters():
            p.add_(0.01 * torch.randn_like(p))    # trained-looking, non-init weights everywhere
    return fused, members


def _save(fused, tmp_path):
    d = tmp_path / "ckpt"
    save_fused(fused, d)
    return d


def test_roundtrip_bit_exact(fused_and_members, tmp_path):
    fused, members = fused_and_members
    d = _save(fused, tmp_path)
    assert sorted(p.name for p in d.iterdir()) == sorted([MANIFEST, WEIGHTS])
    re = load_fused(d)
    sd1, sd2 = fused.state_dict(), re.state_dict()
    assert sd1.keys() == sd2.keys()
    assert all(torch.equal(sd1[k], sd2[k]) and sd1[k].dtype == sd2[k].dtype for k in sd1)
    inp = fused.encode(["M47+38=75", "Rabcd|dcba"])
    with torch.no_grad():
        assert torch.equal(fused(inp), re(inp))
    man = read_manifest(d)
    assert man["spec"] == fused.spec.to_dict()
    assert set(man["source_fingerprints"]) == {"dense", "moe"}
    assert any("router_ext" in k for k in man["projection_tensors"])
    assert re.source_fingerprints == fused.source_fingerprints
    assert verify_sources(fused, members) == {"dense": True, "moe": True}


def _rewrite(d, mutate, fix_digest=False):
    p = d / MANIFEST
    m = json.loads(p.read_text())
    mutate(m)
    if fix_digest:
        m["manifest_sha256"] = _manifest_digest(m)
    p.write_text(json.dumps(m))


@pytest.mark.parametrize("case", ["edited_spec", "missing_field", "bad_json", "unknown_format", "tensor_hash",
                                  "tensor_shape", "extra_tensor", "weights_tampered", "malformed_spec"])
def test_corrupt_checkpoint_refused(case, fused_and_members, tmp_path):
    fused, _ = fused_and_members
    d = _save(fused, tmp_path)
    if case == "edited_spec":
        _rewrite(d, lambda m: m["spec"]["bridges"][0].update(donor_layer=0))
    elif case == "missing_field":
        _rewrite(d, lambda m: m.pop("tensors"), fix_digest=True)
    elif case == "bad_json":
        (d / MANIFEST).write_text("{not json")
    elif case == "unknown_format":
        _rewrite(d, lambda m: m.update(format="other/9"), fix_digest=True)
    elif case == "tensor_hash":
        _rewrite(d, lambda m: m["tensors"]["bridges.0.gate"].update(sha256="0" * 64), fix_digest=True)
    elif case == "tensor_shape":
        _rewrite(d, lambda m: m["tensors"]["bridges.0.gate"].update(shape=[2]), fix_digest=True)
    elif case == "extra_tensor":
        _rewrite(d, lambda m: m["tensors"].update({"ghost": {"shape": [1], "dtype": "torch.float32", "sha256": ""}}),
                 fix_digest=True)
    elif case == "weights_tampered":
        raw = bytearray((d / WEIGHTS).read_bytes())
        raw[-5] ^= 0xFF
        (d / WEIGHTS).write_bytes(bytes(raw))
    elif case == "malformed_spec":
        _rewrite(d, lambda m: m["spec"]["bridges"][0].update(bogus=1), fix_digest=True)
    with pytest.raises(CorruptCheckpointError):
        load_fused(d)


def test_spec_edit_with_recomputed_digest_still_caught(fused_and_members, tmp_path):
    """An attacker who re-signs the manifest after changing the architecture still fails: the
    rebuilt network no longer matches the stored tensors (or their hashes)."""
    fused, _ = fused_and_members
    d = _save(fused, tmp_path)
    _rewrite(d, lambda m: m["spec"]["bridges"][1].update(kind="additive"), fix_digest=True)
    with pytest.raises(CorruptCheckpointError):
        load_fused(d)
