"""Independent integration regressions. Tiny CPU fixtures only; no science reruns."""
import json
import math
from pathlib import Path
import tempfile
from unittest.mock import patch
import pytest
import torch

from vincent.cross_system.adapters import CodexAdapter, GeminiAdapter, _import, AdapterUnavailable
from vincent.cross_system.config import IntegrationConfig, Mechanism
from vincent.cross_system.checkpoint import (
    CheckpointState, TensorRecord, OptimizerState, manifest_digest, load_state, save_state,
)
from vincent.cross_system.native_audit import require_continuity_evidence


def cfg(*mechanisms):
    result = IntegrationConfig(hidden_dim=4, native_mode=True)
    result.enable(*mechanisms)
    return result


def test_locked_module_never_falls_back_to_upstream():
    adapter = CodexAdapter.bind(cfg())
    assert "vendor.codex_adaptive" in adapter.fusion.__name__
    with patch("vincent.cross_system.adapters.importlib.import_module", side_effect=ImportError("dependency")) as imp:
        with pytest.raises(AdapterUnavailable):
            _import("vincent.research.codex_adaptive.fusion", "codex_adaptive")
        imp.assert_called_once_with("vincent.cross_system.vendor.codex_adaptive.fusion")


def test_rank3_layer_local_routing_and_certified_dispatch():
    config = cfg(Mechanism.ADAPTIVE_ROUTING)
    config.routing_top_k = 1
    config.routing_sparse = True
    adapter = CodexAdapter.bind(config)
    logits = torch.tensor([[[9., -9.], [-9., 9.]]])
    hidden = torch.ones(1, 2, 4)
    decision = adapter.route_banks(logits, layer_bank_count=2)
    calls = []
    def bank(x):
        calls.append(tuple(x.shape))
        return x * 2
    output = adapter.dispatch_banks(hidden, [bank, bank], decision,
                                    layer_bank_count=2, rowwise=[True, True])
    assert calls == [(1, 4), (1, 4)]
    assert torch.equal(output, hidden * 2)
    with pytest.raises(ValueError):
        adapter.route_banks(logits)  # no silent inference of global native bank count
    config.routing_top_k = 3
    with pytest.raises(ValueError):
        adapter.route_banks(logits, layer_bank_count=2)


def test_disabled_native_layer_delegates_original_topk_and_omission():
    class Layer:
        def __call__(self, x, *, omit_peer=None):
            return (x, omit_peer, "original-top-k")
    hidden = torch.randn(2, 3, 4)
    adapter = CodexAdapter.bind(cfg())
    result = adapter.forward_native_layer(Layer(), hidden, omit_peer="peer")
    assert result[0] is hidden and result[1:] == ("peer", "original-top-k")


def test_alignment_is_real_not_identity_and_strength_is_honored():
    config = cfg(Mechanism.REPRESENTATION_ALIGNMENT)
    config.alignment_anchors = 8
    config.alignment_strength = 0.5
    adapter = CodexAdapter.bind(config)
    source = torch.cat((torch.eye(4), -torch.eye(4)))
    target = -source + 3
    bridge = adapter.fit_alignment(source, target)
    actual = adapter.apply_alignment(source, bridge)
    expected = (source + bridge(source)) / 2
    assert torch.allclose(actual, expected)
    assert not torch.equal(actual, source)
    config.enabled[Mechanism.REPRESENTATION_ALIGNMENT.value] = False
    assert adapter.apply_alignment(source, None) is source


def test_retention_switch_and_utilization_delegate():
    config = cfg()
    adapter = CodexAdapter.bind(config)
    primary = {"x": torch.tensor([1., 0.])}
    retained = {"x": torch.tensor([-1., 0.])}
    groups = {"x": "bank"}
    out, _ = adapter.project_retention_gradients(primary, retained, groups=groups)
    assert out["x"] is primary["x"]
    config.retention_projection = True
    projected, _ = adapter.project_retention_gradients(primary, retained, groups=groups)
    assert torch.equal(projected["x"], torch.zeros(2))
    params = {"x": torch.nn.Parameter(torch.ones(2))}
    assert "bank" in adapter.parameter_utilization(params, groups)


def test_gemini_config_translates_all_owned_fields_and_rejects_orphan_adaptive():
    config = cfg(Mechanism.RECURSIVE_REASONING, Mechanism.ADAPTIVE_COMPUTATION)
    config.experimental_acknowledged = True
    config.recursive_min_steps = 2
    config.recursive_max_steps = 5
    config.halt_prob_threshold = .7
    config.replay_share = .2
    config.seed = 7
    actual = GeminiAdapter.bind(config).recursive_config()
    assert (actual.min_steps, actual.max_steps, actual.halt_prob_threshold,
            actual.retention_replay_ratio, actual.seed) == (2, 5, .7, .2, 7)
    config.enabled[Mechanism.RECURSIVE_REASONING.value] = False
    with pytest.raises(ValueError):
        GeminiAdapter.bind(config).recursive_config()
    with pytest.raises(ValueError):
        IntegrationConfig.from_dict({"enabled": {"adaptive_routing": "false"}})


def state():
    return CheckpointState({"x": TensorRecord("x", [1], "float64", [1.])},
        OptimizerState(3, .001, {"x": [.1]}, {"x": [.01]}, b"abc", ["bank"]),
        {"parameters": 617426443})


def test_interchange_custody_is_nonoverwrite_and_manifest_bound(tmp_path):
    manifest = save_state(state(), tmp_path)
    digest = manifest_digest(manifest)
    assert load_state(tmp_path, expected_manifest_sha256=digest).root_digest() == manifest["root_digest"]
    path = tmp_path / "cross_system_state.json"
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        save_state(state(), tmp_path)
    assert original == path.read_bytes()
    payload = json.loads(original)
    payload["native"]["parameters"] = 1
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="native metadata"):
        load_state(tmp_path)
    payload["manifest"]["native"]["parameters"] = 1
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="external manifest"):
        load_state(tmp_path, expected_manifest_sha256=digest)


@pytest.mark.parametrize("mutation", [
    {"step": 1.25}, {"step": True}, {"learning_rate": float("nan")},
    {"exp_avg_sq": {"x": [-1.]}}, {"exp_avg_sq": {}}, {"digest": None},
])
def test_optimizer_incomplete_or_invalid_state_rejected(mutation):
    payload = state().optimizer.to_dict()
    payload.update(mutation)
    with pytest.raises(ValueError):
        OptimizerState.from_dict(payload)


def test_native_receipt_file_hashes_alone_cannot_pass():
    with pytest.raises(ValueError, match="optimizer_named_moments"):
        require_continuity_evidence({"parent_unchanged": True, "all_shards_verified": True})


def test_retired_notebook_rejects_even_authorized_env_without_private_reads(monkeypatch):
    import importlib.util
    path = Path("notebooks/research/cpu_muse_cross_system_617m_diagnostic.py")
    spec = importlib.util.spec_from_file_location("retired_muse", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("MUSE_617M_DIAGNOSTIC_AUTHORIZED", "1")
    with pytest.raises(SystemExit, match="execution gates failed"):
        module.native_diagnostic(Path("."), Path("/nonexistent-private-parent"))


def _native_fixture(root):
    import hashlib
    from vincent.cross_system.native_parent_preflight import SCHEMA
    data = {"model-00001.safetensors": b"fixture-only", "config.json": b"{}",
            "model.safetensors.index.json": b"{}", "tokenizer.json": b"{}"}
    digests = {}
    for key, val in data.items():
        (root / key).write_bytes(val)
        digests[key] = hashlib.sha256(val).hexdigest()
    manifest = {"schema": SCHEMA, "source_backbone": None,
                "shard_sha256": {"model-00001.safetensors": digests["model-00001.safetensors"]},
                "config_sha256": digests["config.json"],
                "index_sha256": digests["model.safetensors.index.json"],
                "tokenizer_file_sha256": digests["tokenizer.json"]}
    raw = json.dumps(manifest).encode()
    (root / "provenance_manifest.json").write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def test_parent_preflight_requires_external_pin_and_rejects_symlinks(tmp_path):
    from vincent.cross_system.native_parent_preflight import verify_native_parent
    pin = _native_fixture(tmp_path)
    proof = verify_native_parent(tmp_path, expected_manifest_sha256=pin)
    assert proof["declared_members_verified"] == 4
    assert proof["native_execution_receipt"] is False
    assert proof["optimizer_rng_restored"] is False
    with pytest.raises(ValueError, match="external parent"):
        verify_native_parent(tmp_path, expected_manifest_sha256="0" * 64)
    target = tmp_path / "config.json"
    target.unlink()
    other = tmp_path / "other"
    other.write_bytes(b"{}")
    target.symlink_to(other)
    with pytest.raises((OSError, ValueError)):
        verify_native_parent(tmp_path, expected_manifest_sha256=pin)


def test_semantic_inventory_excludes_nonpersistent_cache_and_scales():
    from vincent.cross_system.native_audit import audit_inventory
    class Peer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.repo = "fixture"
            self.weight = torch.nn.Parameter(torch.ones(2))
            self.register_buffer("w_q", torch.ones((2, 3), dtype=torch.int8))
            self.register_buffer("w_scale", torch.ones(2))
            self.register_buffer("rope_cos", torch.ones(10), persistent=False)
            self.blocks = torch.nn.ModuleList([torch.nn.Identity()])
    model = torch.nn.Module()
    layer = torch.nn.Module()
    layer.peers = torch.nn.ModuleList([Peer()])
    model.layers = torch.nn.ModuleList([layer])
    model.peer_ids = ["fixture"]
    def reviewed_classifier_fixture(items):
        assert items == {"layers.0.peers.0.weight": ("F32", (2,)),
                         "layers.0.peers.0.w_q": ("I8", (2, 3)),
                         "layers.0.peers.0.w_scale": ("F32", (2,))}
        return dict(existing_float_elements=2, int8_neural_elements=6,
                    frozen_float_coefficients=0, full_network_elements=8,
                    quantization_scale_elements=2)
    observed = audit_inventory(model, classifier=reviewed_classifier_fixture, strict=False)
    assert observed["semantic_total"] == 8
    assert observed["trainable"] == 2 and observed["expansion_blocks"] == 1
    assert not observed["native_execution_receipt"]
    with pytest.raises(ValueError, match="invariant"):
        audit_inventory(model, classifier=reviewed_classifier_fixture)
