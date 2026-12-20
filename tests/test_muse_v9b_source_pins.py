from __future__ import annotations
import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/muse_cross_system_617m_diagnostic.json"
NOTEBOOK = ROOT / "notebooks/research/cpu_muse_cross_system_617m_diagnostic.py"
EXPECTED_CONFIG_SHA256 = "a3a5b1cbfa18267f0ed597cb2c717399f6fe4ac0e1873a1743c68730ac6a365a"


def git_blob_sha1(path: Path) -> str:
    raw = path.read_bytes()
    return hashlib.sha1(b"blob " + str(len(raw)).encode("ascii") + bytes([0]) + raw).hexdigest()


class ExpandedV9BSourcePinTests(unittest.TestCase):
    def test_pin_manifest_and_native_invariants(self):
        raw = CONFIG.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), EXPECTED_CONFIG_SHA256)
        cfg = json.loads(raw)
        self.assertEqual(cfg["schema"], "vincent-muse-expanded-v9b-source-pins-v1")
        self.assertEqual(cfg["native_invariants"], {
            "parameters": 617426443, "neural_banks": 27,
            "expansion_blocks": 56, "dataset_registrations": 29,
        })
        self.assertGreaterEqual(len(cfg["source_git_blob_sha1"]), 25)

    def test_every_pinned_source_blob_matches(self):
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        for relative, expected in cfg["source_git_blob_sha1"].items():
            with self.subTest(path=relative):
                path = ROOT / relative
                self.assertTrue(path.is_file(), relative)
                self.assertFalse(path.is_symlink(), relative)
                self.assertEqual(git_blob_sha1(path), expected, relative)

    def test_reviewed_notebook_sha256_is_exact(self):
        raw = NOTEBOOK.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         "3d186cff95c09d2862a7faf3bb2a33530f6cef8bc274dc195053fd0c73d16dd3")

    def test_expanded_fusion_imports_with_pinned_cpu_torch(self):
        code = (
            "import torch; "
            "assert torch.__version__ == '2.11.0+cpu', torch.__version__; "
            "import torch.nn; "
            "from vincent.neural_fusion.expanded_fusion import "
            "PeerBlockBank, restore_expanded_checkpoint; "
            "assert PeerBlockBank and restore_expanded_checkpoint"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT,
            capture_output=True, text=True, timeout=90,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-6000:])

    def test_gemini_uniform_loop_allocates_native_shared_backbone_gates(self):
        code = """
from vincent.cross_system.adapters import GeminiAdapter
from vincent.cross_system.config import IntegrationConfig, Mechanism
uniform = IntegrationConfig(hidden_dim=64, num_banks=27, native_mode=True)
uniform.experimental_acknowledged = True
uniform.recursive_max_steps = 2
uniform.enable(Mechanism.RECURSIVE_REASONING)
u = GeminiAdapter.bind(uniform).recursive_config()
assert u.mode == "uniform_loop"
assert u.share_backbone_layers is True
adaptive = IntegrationConfig(hidden_dim=64, num_banks=27, native_mode=True)
adaptive.experimental_acknowledged = True
adaptive.enable(Mechanism.RECURSIVE_REASONING, Mechanism.ADAPTIVE_COMPUTATION)
a = GeminiAdapter.bind(adaptive).recursive_config()
assert a.mode == "adaptive_halting"
assert a.share_backbone_layers is False
"""
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT,
            capture_output=True, text=True, timeout=90,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-6000:])

    def test_all_vendored_adapter_runtime_paths_on_cpu(self):
        code = """
import torch
from torch import nn
from importlib.metadata import version
from vincent.cross_system.adapters import (
    ClaudeAdapter, CodexAdapter, GeminiAdapter, adapter_status,
)
from vincent.cross_system.config import IntegrationConfig, Mechanism
from vincent.cross_system.integration import CrossSystemIntegrator
from vincent.cross_system.validation import ValidationFramework
from vincent.cross_system.vendor.learning_core import tasks

assert torch.__version__ == "2.11.0+cpu"
for name, expected in {
    "numpy": "2.2.6", "numba": "0.61.2",
    "llvmlite": "0.44.0", "safetensors": "0.7.0",
}.items():
    assert version(name) == expected, (name, version(name))

status = adapter_status()
assert all(row["present"] for row in status.values()), status

# Claude: source-pinned task, independent verification and experience schema.
claude = ClaudeAdapter.bind()
task = tasks.task_from_operands("add", 1, (2, 3), 0)
answer = tasks.render_response(task, "direct")
verdict, verifier_ids = claude.verify_answer(
    task, answer, "direct", proposer="cpu-adapter-smoke"
)
assert verdict == "verified", (verdict, verifier_ids)
experience = claude.to_claude_experience(
    kind="answer", task=claude.verification.task_spec(task),
    candidate=answer, origin="greedy", verdict=verdict,
    verifiers=verifier_ids, strict=True, model_lineage="cpu-smoke",
)
experience.validate()

# Codex: verify exact disabled delegation and active 27-bank routing.
class TinyMoELayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.Identity()
        self.attn_norm = nn.Identity()
        self.moe_norm = nn.Identity()
        self.peer_ids = tuple("peer-%02d" % i for i in range(27))
        self.peers = nn.ModuleList([nn.Linear(16, 16, bias=False) for _ in range(27)])
        self.router = nn.Linear(16, 27, bias=False)
        self.top_k = 4
    def forward(self, x, *, omit_peer=None):
        logits = self.router(self.moe_norm(x))
        gates = torch.softmax(logits, dim=-1)
        mixed = torch.zeros_like(x)
        for i, (name, peer) in enumerate(zip(self.peer_ids, self.peers)):
            if name != omit_peer:
                mixed = mixed + gates[..., i:i+1] * peer(x)
        return x + mixed, x.new_zeros(()), {}

torch.manual_seed(314159)
hidden = torch.randn(2, 3, 16)
layer = TinyMoELayer()
off_cfg = IntegrationConfig(hidden_dim=16, num_banks=27, native_mode=True)
off = CodexAdapter.bind(off_cfg)
ref = layer(hidden)
got = off.forward_native_layer(layer, hidden)
assert torch.equal(ref[0], got[0]) and torch.equal(ref[1], got[1])
on_cfg = IntegrationConfig(hidden_dim=16, num_banks=27, native_mode=True)
on_cfg.routing_top_k = 4
on_cfg.enable(Mechanism.ADAPTIVE_ROUTING)
on = CodexAdapter.bind(on_cfg)
routed = on.forward_native_layer(layer, hidden)
assert routed[0].shape == hidden.shape and torch.isfinite(routed[0]).all()
assert len(routed[2]) == 27

# Gemini: exercise the actual vendored RecursiveVincentAdapter forward, not just config.
class TinyBackboneLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(16, 16, bias=False)
    def forward(self, x):
        return torch.tanh(self.proj(x))

class TinyNativeModel(nn.Module):
    d_model = 16
    vocab_size = 31
    max_seq_len = 64
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(self.vocab_size, self.d_model)
        self.layers = nn.ModuleList([TinyBackboneLayer()])
        self.final_norm = nn.LayerNorm(self.d_model)
        self.lm_head = nn.Linear(self.d_model, self.vocab_size, bias=False)
    def forward(self, input_ids, **kwargs):
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        h = self.final_norm(h)
        return {"hidden": h, "logits": self.lm_head(h), "aux_loss": h.new_zeros(())}

base = TinyNativeModel().eval()
before = {k: v.detach().clone() for k, v in base.state_dict().items()}
probe = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

disabled = GeminiAdapter.bind(
    IntegrationConfig(hidden_dim=16, num_banks=27, native_mode=True)
).wrap_native_model(base).eval()
with torch.inference_mode():
    base_logits = base(probe)["logits"]
    disabled_logits = disabled(probe)["logits"]
assert torch.equal(base_logits, disabled_logits)

uniform_cfg = IntegrationConfig(hidden_dim=16, num_banks=27, native_mode=True)
uniform_cfg.experimental_acknowledged = True
uniform_cfg.recursive_max_steps = 2
uniform_cfg.enable(Mechanism.RECURSIVE_REASONING)
uniform_adapter = GeminiAdapter.bind(uniform_cfg)
uniform_native_cfg = uniform_adapter.recursive_config()
assert uniform_native_cfg.mode == "uniform_loop"
assert uniform_native_cfg.share_backbone_layers is True
uniform = uniform_adapter.wrap_native_model(base).eval()
assert uniform.backbone_step_gate is not None
assert uniform.backbone_anchor_mix is not None
with torch.inference_mode():
    uniform_logits = uniform(probe)["logits"]
assert uniform_logits.shape == (1, 4, base.vocab_size)
assert torch.isfinite(uniform_logits).all()

adaptive_cfg = IntegrationConfig(hidden_dim=16, num_banks=27, native_mode=True)
adaptive_cfg.experimental_acknowledged = True
adaptive_cfg.recursive_max_steps = 2
adaptive_cfg.enable(Mechanism.RECURSIVE_REASONING, Mechanism.ADAPTIVE_COMPUTATION)
adaptive_adapter = GeminiAdapter.bind(adaptive_cfg)
adaptive_native_cfg = adaptive_adapter.recursive_config()
assert adaptive_native_cfg.mode == "adaptive_halting"
assert adaptive_native_cfg.share_backbone_layers is False
adaptive = adaptive_adapter.wrap_native_model(base).eval()
assert adaptive.backbone_step_gate is None
assert adaptive.backbone_anchor_mix is None
with torch.inference_mode():
    adaptive_logits = adaptive(probe)["logits"]
assert adaptive_logits.shape == (1, 4, base.vocab_size)
assert torch.isfinite(adaptive_logits).all()

# Muse/config validation: disabled integration remains an exact identity.
muse_input = [[0.0] * 16]
muse = CrossSystemIntegrator(IntegrationConfig())
assert muse.forward(muse_input).output == muse_input
ValidationFramework(IntegrationConfig())

# Wrapper construction and all forward paths leave the shared base weights untouched.
after = base.state_dict()
assert all(torch.equal(before[k], after[k]) for k in before)
"""
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT,
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-10000:])

    def test_diagnostic_uses_expanded_loader_and_no_training(self):
        source = NOTEBOOK.read_text(encoding="utf-8")
        self.assertIn("restore_expanded_checkpoint", source)
        self.assertIn("verified_checkpoint", source)
        self.assertIn("CONFIG_SHA256", source)
        self.assertNotIn("load_vincent_checkpoint", source)
        self.assertIn('"training_performed": False', source)
        self.assertIn('"checkpoint_written": False', source)
        self.assertIn("emit_durable_diagnostic_report", source)
        self.assertIn("VINCENT_DIAGNOSTIC_RESULT_JSON=", source)
        self.assertIn("failed_stage", source)
        self.assertIn("dbutils.notebook.exit(encoded)", source)
        self.assertIn('"quality_gate": {', source)
        self.assertIn('"result": {', source)
        self.assertIn('"failed": [', source)
        self.assertIn("STAGE_CODES", source)
        self.assertIn('"gemini_shared_backbone"', source)
        self.assertIn('"diagnostic_rng_replay"', source)
        self.assertIn('torch.set_rng_state(torch_rng_before)', source)
        self.assertIn('random.setstate(py_rng_before)', source)
        self.assertRegex(
            source,
            r'result\["quality_gate"\]\s*=\s*\{\s*"status": result\["status"\],\s*"result": \{',
        )
        self.assertIn('"failed": sorted(set(problem_stage_codes))', source)
        self.assertIn('"problem_details": list(problems)', source)
        self.assertIn('"metrics": {', source)
        self.assertIn("semantic_model_inventory(model)", source)
        self.assertIn("persistent_state = model.state_dict()", source)
        self.assertIn('"non_persistent_buffer_coefficients"', source)
        self.assertIn("ERROR_CODES", source)
        self.assertIn("import_cross_system_adapters", source)
        self.assertIn("import_vendor_learning_core_tasks", source)
        self.assertIn("REQUIREMENTS_LOCK_GIT_BLOB_SHA1", source)
        self.assertIn("verify_lazy_cross_system_package_init", source)
        self.assertIn("import_torch_nn", source)
        self.assertIn("clear_foreign_vincent_modules", source)
        self.assertIn("clear_preloaded_torch_modules", source)
        self.assertIn("load_expanded_fusion_by_verified_path", source)
        self.assertIn("spec_from_file_location", source)
        self.assertIn("normalize_local_package_resolution", source)
        self.assertIn('"traceback_tail": traceback.format_exc()[-6000:]', source)
        self.assertIn('"torch_version": str(torch.__version__)', source)
        self.assertIn("https://download.pytorch.org/whl/cpu", source)
        lock = (ROOT / "experiments/v9b_next/requirements.lock").read_text(encoding="utf-8")
        self.assertIn("torch==2.11.0+cpu", lock)
        self.assertEqual(git_blob_sha1(ROOT / "vincent/cross_system/__init__.py"),
                         "1d03f465c7f150d4c9cb67fcda7278db00d886ff")
        self.assertIn('"profile": (', source)
        self.assertIn('"expanded_fusion_import"', source)
        self.assertIn('"error_message": str(exc)[:2000]', source)
        self.assertIn('"adapter_status_probe"', source)
        self.assertIn('"claude_native_answer_verification"', source)
        self.assertIn('"load_expanded_fusion_by_verified_path": 21', source)
        self.assertIn('"adapter_status_probe": 22', source)
        self.assertIn('"adapter_status_probe": 22', source)
        self.assertIn('"stage_code": STAGE_CODES.get(CURRENT_STAGE, 99)', source)
        self.assertIn('"error_code": ERROR_CODES.get(type(exc).__name__, 99)', source)
        self.assertIn('"checkpoint_manifest_reverify": 44', source)
        self.assertIn('"optimizer_custody_inventory": 46', source)
        self.assertIn('"checkpoint_immutability_validation": 50', source)
        self.assertIn('measured["dataset_registrations"] = dataset_status["registered"]', source)
        self.assertIn('"traceback": traceback.format_exc()[-10000:]', source)
        self.assertIn('"assemble_gemini_result": 65', source)
        self.assertIn('"assemble_claude_result": 63', source)
        self.assertIn('"assemble_codex_result": 64', source)
        self.assertIn('"assemble_resource_metrics": 69', source)
        self.assertIn('"notebook_exit_handoff": 73', source)
        emit_start = source.index("def emit_durable_diagnostic_report(")
        main_start = source.index('if __name__ == "__main__":', emit_start)
        self.assertNotIn("dbutils.notebook.exit(encoded)", source[emit_start:main_start])
        self.assertGreater(
            source.rfind("dbutils.notebook.exit(encoded)"),
            source.rfind("raise"),
        )


    def test_uniform_loop_core_gate_invariant_and_legacy_overlay_compatibility(self):
        code = """
import torch
import tempfile
from pathlib import Path
from torch import nn
from vincent.cross_system.vendor.gemini_recursive.config import (
    SCHEMA_VERSION, RecursiveAdaptiveConfig,
)
from vincent.cross_system.vendor.gemini_recursive.recursive_core import (
    RecursiveVincentAdapter,
)
from vincent.cross_system.vendor.gemini_recursive.claude_bridge import (
    load_adapter_overlay, save_adapter_overlay,
)

class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(8, 8, bias=False)
    def forward(self, hidden):
        return torch.tanh(self.proj(hidden))

class TinyNativeLM(nn.Module):
    d_model, vocab_size, max_seq_len = 8, 19, 64
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(self.vocab_size, self.d_model)
        self.layers = nn.ModuleList([TinyBlock()])
        self.final_norm = nn.LayerNorm(self.d_model)
        self.lm_head = nn.Linear(self.d_model, self.vocab_size, bias=False)
    def forward(self, input_ids, **kwargs):
        hidden = self.embed(input_ids)
        for layer in self.layers:
            hidden = layer(hidden)
        hidden = self.final_norm(hidden)
        return {
            "hidden": hidden,
            "logits": self.lm_head(hidden),
            "aux_loss": hidden.new_zeros(()),
        }

base = TinyNativeLM().eval()
base_before = {k: v.detach().clone() for k, v in base.state_dict().items()}
cfg = RecursiveAdaptiveConfig(
    enabled=True, mode="uniform_loop", max_steps=2, min_steps=1,
    halt_policy="none", share_backbone_layers=False,
)
adapter = RecursiveVincentAdapter(base, cfg).eval()
assert cfg.share_backbone_layers is False
assert isinstance(adapter.backbone_step_gate, nn.Parameter)
assert isinstance(adapter.backbone_anchor_mix, nn.Parameter)
assert adapter.backbone_step_gate.device == base.embed.weight.device
assert adapter.backbone_anchor_mix.device == base.embed.weight.device
assert adapter.backbone_step_gate.dtype == base.embed.weight.dtype
assert adapter.backbone_anchor_mix.dtype == base.embed.weight.dtype
assert torch.count_nonzero(adapter.backbone_step_gate).item() == 0
assert torch.allclose(adapter.backbone_anchor_mix, torch.full((2,), 0.25))
probe = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
with torch.inference_mode():
    output = adapter(probe)
assert output["logits"].shape == (1, 4, base.vocab_size)
assert torch.isfinite(output["logits"]).all()

# Legacy v1 overlay: prior constructors registered these two parameters as
# None, so the on-disk adapter state omitted both. Only this exact gap migrates.
legacy_state = {
    key: value.detach().cpu().clone()
    for key, value in adapter.state_dict().items()
    if not key.startswith("base_model.")
    and key not in {"backbone_step_gate", "backbone_anchor_mix"}
}
with tempfile.TemporaryDirectory() as temp_dir:
    legacy_path = Path(temp_dir) / "legacy-v1-overlay.pt"
    torch.save({
        "schema": SCHEMA_VERSION,
        "config": cfg.to_dict(),
        "adapter_state": legacy_state,
    }, legacy_path)
    restored = load_adapter_overlay(base, str(legacy_path)).eval()
    assert torch.count_nonzero(restored.backbone_step_gate).item() == 0
    assert torch.allclose(restored.backbone_anchor_mix, torch.full((2,), 0.25))
    with torch.inference_mode():
        restored_output = restored(probe)
    assert torch.isfinite(restored_output["logits"]).all()

    # New v2 overlays preserve learned values and reject partial gate state.
    with torch.no_grad():
        adapter.backbone_step_gate.copy_(torch.tensor([0.125, -0.25]))
        adapter.backbone_anchor_mix.copy_(torch.tensor([0.1, 0.7]))
    new_path = Path(temp_dir) / "current-v2-overlay.pt"
    save_adapter_overlay(adapter, str(new_path))
    payload = torch.load(new_path, map_location="cpu", weights_only=False)
    assert payload["adapter_overlay_format_version"] == 2
    assert "backbone_step_gate" in payload["adapter_state"]
    assert "backbone_anchor_mix" in payload["adapter_state"]
    restored_v2 = load_adapter_overlay(base, str(new_path))
    assert torch.equal(restored_v2.backbone_step_gate, adapter.backbone_step_gate)
    assert torch.equal(restored_v2.backbone_anchor_mix, adapter.backbone_anchor_mix)
    payload["adapter_state"].pop("backbone_anchor_mix")
    torch.save(payload, new_path)
    try:
        load_adapter_overlay(base, str(new_path))
    except ValueError as exc:
        assert "Overlay state mismatch" in str(exc)
    else:
        raise AssertionError("v2 overlay missing a required gate must be rejected")

base_after = base.state_dict()
assert all(torch.equal(base_before[k], base_after[k]) for k in base_before)
"""
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT,
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-10000:])

    def test_semantic_inventory_excludes_non_persistent_rope_buffers(self):
        code = """
import importlib.util
from pathlib import Path
import torch
from torch import nn

notebook = Path("notebooks/research/cpu_muse_cross_system_617m_diagnostic.py")
spec = importlib.util.spec_from_file_location("native_diagnostic", notebook)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

class BufferFixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(3, 4))
        self.register_buffer("peer_q", torch.ones(5, dtype=torch.int8))
        self.register_buffer("peer_scale", torch.ones(2, dtype=torch.float32))
        self.register_buffer("running_mean", torch.ones(3, dtype=torch.float32))
        self.register_buffer("rope_cos", torch.ones(7), persistent=False)
        self.register_buffer("rope_sin", torch.ones(7), persistent=False)

model = BufferFixture()
inventory = module.semantic_model_inventory(model)
assert inventory["semantic_parameter_coefficients"] == 12
assert inventory["semantic_buffer_coefficients"] == 8
assert inventory["semantic_buffer_tensors"] == 2
assert inventory["quantization_scale_coefficients"] == 2
assert inventory["non_persistent_buffer_coefficients"] == 14
assert inventory["non_persistent_buffer_tensors"] == 2
assert inventory["parameters"] == 20
assert [row["name"] for row in inventory["non_persistent_buffer_inventory"]] == [
    "rope_cos", "rope_sin",
]
assert "rope_cos" not in model.state_dict()
"""
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT,
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-10000:])


if __name__ == "__main__":
    unittest.main()

# Vincent-Review target: notebooks/research/cpu_muse_cross_system_617m_diagnostic.py
