# Databricks notebook source
# MAGIC %md
# MAGIC # Expanded V9B native 617M + cross-system read-only admission diagnostic
# MAGIC
# MAGIC This is a read-only diagnostic. It restores the expanded V9B checkpoint through
# MAGIC restore_expanded_checkpoint, verifies source/checkpoint pins, measures topology,
# MAGIC and checks Claude/Codex/Gemini/Muse adapter compatibility. It performs no training,
# MAGIC optimizer step, checkpoint write, candidate creation, promotion, or dataset use.
# MAGIC Only generated in-code probes are used. Free CPU only.
# COMMAND ----------
from __future__ import annotations
import hashlib
import importlib.util
import json
import os
import platform
import random
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from importlib import metadata
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

CONFIG_PATH = "configs/muse_cross_system_617m_diagnostic.json"
CONFIG_SHA256 = "6ddc4651b3f155fd8d5af1f8e6239cab096799cc37b2580ecba22255be785db3"
REQUIREMENTS_LOCK = "experiments/v9b_next/requirements.lock"
REQUIREMENTS_LOCK_GIT_BLOB_SHA1 = "2473160852fc3d304c1e2b9b8d0e30a44a9c4c93"
CHECKPOINT = Path("/Volumes/workspace/default/vincent_checkpoints/native_sampled_recovery_v9b")
CHECKPOINT_MANIFEST = "bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661"
EXPECTED = {"parameters": 617426443, "neural_banks": 27, "expansion_blocks": 56, "dataset_registrations": 29}
CURRENT_STAGE = "bootstrap"
RUNTIME_DIAGNOSTICS = {}
REPORT_MARKER = "VINCENT_DIAGNOSTIC_RESULT_JSON="
STAGE_CODES = {
    "bootstrap": 0, "locate_repository_root": 1,
    "import_runtime_and_native_modules": 2, "checkpoint_mount_preflight": 3,
    "checkpoint_hash_and_restore": 4, "native_topology_inventory": 5,
    "adapter_binding_and_parity": 6,
    "checkpoint_rng_and_optimizer_custody_verification": 7,
    "import_torch": 8, "import_expanded_fusion": 9,
    "import_paired_checkpoint_eval": 10, "import_frontier_datasets": 11,
    "import_cross_system_adapters": 12, "import_cross_system_config": 13,
    "import_cross_system_integration": 14, "import_cross_system_validation": 15,
    "import_vendor_learning_core_tasks": 16,
    "install_pinned_cpu_dependencies": 17,
    "verify_lazy_cross_system_package_init": 18,
    "import_torch_nn": 19,
    "normalize_local_package_resolution": 20,
    "load_expanded_fusion_by_verified_path": 21,
    "adapter_status_probe": 22, "claude_adapter_bind": 23,
    "codex_adapter_bind": 24, "gemini_adapter_bind": 25,
    "muse_integrator_bind": 26, "validation_framework_bind": 27,
    "native_baseline_forward": 28, "gemini_disabled_wrapper_bind": 29,
    "gemini_disabled_forward": 30, "codex_disabled_layer_dispatch": 31,
    "codex_disabled_logits": 32, "codex_active_route_bind": 33,
    "codex_active_route_forward": 34, "gemini_experimental_config": 35,
    "gemini_experimental_bind": 36, "gemini_experimental_forward": 37,
    "claude_task_creation": 38, "native_greedy_generation": 39,
    "claude_native_answer_verification": 40, "claude_experience_validation": 41,
    "muse_disabled_identity": 42,
    "checkpoint_after_hash": 43, "checkpoint_manifest_reverify": 44,
    "torch_rng_readback": 45, "optimizer_custody_inventory": 46,
    "native_invariant_validation": 47, "gemini_parity_validation": 48,
    "codex_parity_validation": 49, "checkpoint_immutability_validation": 50,
    "rng_continuity_validation": 51, "adapter_availability_validation": 52,
    "diagnostic_result_assembly": 53,
    "assemble_status": 54, "assemble_report_schema": 55,
    "assemble_mode": 56, "assemble_commit": 57,
    "assemble_checkpoint_identity": 58, "assemble_source_pin_receipt": 59,
    "assemble_native_topology": 60, "assemble_dataset_admission": 61,
    "assemble_adapter_status": 62, "assemble_claude_result": 63,
    "assemble_codex_result": 64, "assemble_gemini_result": 65,
    "assemble_muse_result": 66, "assemble_checkpoint_custody": 67,
    "assemble_execution_flags": 68, "assemble_resource_metrics": 69,
    "assemble_final_receipt": 70,
    "diagnostic_report_serialization": 71,
    "diagnostic_report_persistence": 72,
    "notebook_exit_handoff": 73,
}
ERROR_CODES = {
    "FileNotFoundError": 1, "RuntimeError": 2, "ValueError": 3,
    "ImportError": 4, "AttributeError": 5, "KeyError": 6,
    "AssertionError": 7, "OSError": 8, "TypeError": 9,
    "SystemExit": 10, "NameError": 11, "ModuleNotFoundError": 12,
    "UnboundLocalError": 13, "SyntaxError": 14,
    "NotImplementedError": 15, "PermissionError": 16,
    "TimeoutExpired": 17, "CalledProcessError": 18,
}

def locate_root() -> Path:
    try:
        candidate = Path(__file__).resolve().parents[2]
        if (candidate / CONFIG_PATH).is_file():
            return candidate
    except NameError:
        pass
    for candidate in (Path.cwd(), *Path.cwd().parents):
        if (candidate / CONFIG_PATH).is_file() and (candidate / "vincent").is_dir():
            return candidate
    raise RuntimeError("Repository root with pinned diagnostic config not found")

def git_blob_sha1(path: Path) -> str:
    raw = path.read_bytes()
    return hashlib.sha1(b"blob " + str(len(raw)).encode("ascii") + bytes([0]) + raw).hexdigest()

def verify_source_pins(root: Path, cfg: dict) -> dict:
    observed, failures = {}, []
    for rel, expected in sorted(cfg["source_git_blob_sha1"].items()):
        path = root / rel
        if not path.is_file() or path.is_symlink():
            failures.append("missing_or_unsafe:" + rel)
            continue
        actual = git_blob_sha1(path)
        observed[rel] = actual
        if actual != expected:
            failures.append("git_blob_mismatch:" + rel)
    return {"count": len(observed), "failures": failures, "observed": observed}

def ensure_pinned_cpu_runtime(root: Path) -> None:
    """Install only the repository-pinned CPU stack into task-local scratch."""
    lock = root / REQUIREMENTS_LOCK
    if not lock.is_file() or git_blob_sha1(lock) != REQUIREMENTS_LOCK_GIT_BLOB_SHA1:
        raise RuntimeError("pinned CPU requirements lock missing or changed")
    try:
        if metadata.version("torch") == "2.11.0+cpu":
            return
    except metadata.PackageNotFoundError:
        pass
    if shutil.disk_usage("/tmp").free < 6 * 1024**3:
        raise RuntimeError("insufficient task-local disk for pinned CPU dependencies")
    target = Path(tempfile.mkdtemp(prefix="vincent-native-cpu-deps-"))
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": "",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "PIP_NO_CACHE_DIR": "1",
    })
    command = [
        sys.executable, "-m", "pip", "install",
        "--disable-pip-version-check", "--no-cache-dir",
        "--target", str(target), "--requirement", str(lock),
        "--extra-index-url", "https://download.pytorch.org/whl/cpu",
    ]
    try:
        result = subprocess.run(
            command, check=False, capture_output=True, text=True,
            timeout=900, env=env,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("pinned CPU dependency installation exceeded 900 seconds") from exc
    if result.returncode:
        raise RuntimeError(
            "pinned CPU dependency installation failed: "
            + (result.stderr or result.stdout)[-3000:]
        )
    sys.path.insert(0, str(target))
    expected = {
        "torch": "2.11.0+cpu", "numpy": "2.2.6", "numba": "0.61.2",
        "llvmlite": "0.44.0", "safetensors": "0.7.0",
    }
    observed = {name: metadata.version(name) for name in expected}
    if observed != expected:
        raise RuntimeError("pinned CPU dependency version mismatch: " + repr(observed))


def load_local_package_module(name: str, source: Path, package_dir: Path):
    """Load an exact repository package file without runtime package-name collisions."""
    spec = importlib.util.spec_from_file_location(
        name, str(source), submodule_search_locations=[str(package_dir)]
    )
    if spec is None or spec.loader is None:
        raise ImportError("cannot create local package spec: " + name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def load_expanded_fusion_by_verified_path(root: Path):
    root = Path(root).resolve()
    load_local_package_module(
        "vincent", root / "vincent/__init__.py", root / "vincent"
    )
    load_local_package_module(
        "vincent.neural_fusion",
        root / "vincent/neural_fusion/__init__.py",
        root / "vincent/neural_fusion",
    )
    spec = importlib.util.spec_from_file_location(
        "vincent.neural_fusion.expanded_fusion",
        str(root / "vincent/neural_fusion/expanded_fusion.py"),
    )
    if spec is None or spec.loader is None:
        raise ImportError("cannot create expanded V9B loader spec")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    return module.PeerBlockBank, module.restore_expanded_checkpoint


def clear_preloaded_torch_modules() -> list[str]:
    """Discard runtime-preloaded torch modules before importing the pinned CPU wheel."""
    names = sorted(
        (name for name in sys.modules if name == "torch" or name.startswith("torch.")),
        key=lambda value: (value.count("."), len(value)),
        reverse=True,
    )
    for name in names:
        sys.modules.pop(name, None)
    importlib.invalidate_caches()
    return sorted(names)


def clear_foreign_vincent_modules(root: Path) -> list[str]:
    """Remove task-process module-cache entries that shadow this exact checkout."""
    root = Path(root).resolve()
    foreign = []
    for name, module in list(sys.modules.items()):
        if name != "vincent" and not name.startswith("vincent."):
            continue
        locations = []
        module_file = getattr(module, "__file__", None)
        if module_file:
            locations.append(Path(module_file).resolve())
        else:
            locations.extend(Path(p).resolve() for p in getattr(module, "__path__", ()))
        if not any(path == root or root in path.parents for path in locations):
            foreign.append(name)
    for name in sorted(foreign, key=lambda value: (value.count("."), len(value)), reverse=True):
        sys.modules.pop(name, None)
    importlib.invalidate_caches()
    return sorted(foreign)


def hash_tree(root: Path) -> dict:
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise RuntimeError("checkpoint symlink rejected: " + str(path))
        if path.is_file():
            h = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    h.update(chunk)
            result[str(path.relative_to(root))] = h.hexdigest()
    return result

def semantic_model_inventory(model: Any) -> dict:
    """Count checkpoint-persisted semantic coefficients, excluding scales.

    state_dict() intentionally excludes persistent=False runtime buffers such
    as RoPE lookup tables. Report those caches separately rather than counting
    them as model coefficients.
    """
    named_parameters = list(model.named_parameters())
    parameter_names = {name for name, _ in named_parameters}
    persistent_state = model.state_dict()
    persistent_semantic_buffers = [
        (name, tensor)
        for name, tensor in persistent_state.items()
        if name not in parameter_names and not name.endswith("_scale")
    ]
    quantization_scales = [
        (name, tensor)
        for name, tensor in persistent_state.items()
        if name.endswith("_scale")
    ]

    non_persistent_buffers = []
    for module_name, module in model.named_modules():
        non_persistent_names = getattr(module, "_non_persistent_buffers_set", set())
        for local_name, tensor in module.named_buffers(recurse=False):
            if local_name in non_persistent_names and not local_name.endswith("_scale"):
                full_name = f"{module_name}.{local_name}" if module_name else local_name
                non_persistent_buffers.append((full_name, tensor))

    parameter_coefficients = sum(tensor.numel() for _, tensor in named_parameters)
    semantic_buffer_coefficients = sum(tensor.numel() for _, tensor in persistent_semantic_buffers)
    non_persistent_coefficients = sum(tensor.numel() for _, tensor in non_persistent_buffers)
    return {
        "parameters": parameter_coefficients + semantic_buffer_coefficients,
        "parameter_tensors": len(named_parameters),
        "semantic_parameter_coefficients": parameter_coefficients,
        "semantic_buffer_coefficients": semantic_buffer_coefficients,
        "semantic_buffer_tensors": len(persistent_semantic_buffers),
        "quantization_scale_coefficients": sum(tensor.numel() for _, tensor in quantization_scales),
        "non_persistent_buffer_coefficients": non_persistent_coefficients,
        "non_persistent_buffer_tensors": len(non_persistent_buffers),
        "non_persistent_buffer_inventory": [
            {"name": name, "shape": list(tensor.shape), "coefficients": tensor.numel()}
            for name, tensor in non_persistent_buffers
        ],
    }


def max_abs(a, b) -> float:
    return float((a - b).abs().max().item())

def main() -> dict:
    global CURRENT_STAGE
    CURRENT_STAGE = "locate_repository_root"
    root = locate_root()
    cfg_path = root / CONFIG_PATH
    if hashlib.sha256(cfg_path.read_bytes()).hexdigest() != CONFIG_SHA256:
        raise RuntimeError("diagnostic pin configuration SHA-256 mismatch")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("schema") != "vincent-muse-expanded-v9b-source-pins-v1":
        raise RuntimeError("unsupported pin configuration")
    source = verify_source_pins(root, cfg)
    if source["failures"]:
        raise RuntimeError("source pin failures: " + "; ".join(source["failures"]))

    sys.path.insert(0, str(root))
    CURRENT_STAGE = "verify_lazy_cross_system_package_init"
    package_init = root / "vincent/cross_system/__init__.py"
    if git_blob_sha1(package_init) != "1d03f465c7f150d4c9cb67fcda7278db00d886ff":
        raise RuntimeError("cross-system lazy package initializer pin mismatch")
    CURRENT_STAGE = "install_pinned_cpu_dependencies"
    ensure_pinned_cpu_runtime(root)
    RUNTIME_DIAGNOSTICS["preloaded_torch_modules_removed"] = clear_preloaded_torch_modules()
    CURRENT_STAGE = "import_torch"
    import torch
    torch.set_num_threads(2)
    cuda_visible = bool(torch.cuda.is_available())
    RUNTIME_DIAGNOSTICS.update({
        "torch_version": str(torch.__version__),
        "torch_file": str(torch.__file__),
        "torch_cuda_available": cuda_visible,
    })
    if cuda_visible:
        raise RuntimeError("CPU-only admission violated: CUDA is visible")
    CURRENT_STAGE = "import_torch_nn"
    import torch.nn as torch_nn
    import torch.nn.functional as torch_functional
    RUNTIME_DIAGNOSTICS["torch_nn_file"] = str(torch_nn.__file__)
    RUNTIME_DIAGNOSTICS["torch_functional_loaded"] = torch_functional is not None

    CURRENT_STAGE = "normalize_local_package_resolution"
    RUNTIME_DIAGNOSTICS["foreign_vincent_modules_removed"] = clear_foreign_vincent_modules(root)
    CURRENT_STAGE = "load_expanded_fusion_by_verified_path"
    try:
        PeerBlockBank, restore_expanded_checkpoint = load_expanded_fusion_by_verified_path(root)
    except BaseException as exc:
        RUNTIME_DIAGNOSTICS["expanded_fusion_import"] = {
            "status": "FAILED", "stage": CURRENT_STAGE,
            "error_type": type(exc).__name__, "error": str(exc)[:3000],
            "traceback": traceback.format_exc()[-10000:],
        }
        raise
    RUNTIME_DIAGNOSTICS["expanded_fusion_import"] = {
        "status": "OK",
        "module_file": str(sys.modules["vincent.neural_fusion.expanded_fusion"].__file__),
        "loader": "verified-local-spec",
    }
    CURRENT_STAGE = "import_paired_checkpoint_eval"
    from vincent.neural_fusion.paired_checkpoint_eval import verified_checkpoint
    CURRENT_STAGE = "import_frontier_datasets"
    from vincent.neural_fusion.frontier_datasets import candidates
    CURRENT_STAGE = "import_cross_system_adapters"
    from vincent.cross_system.adapters import ClaudeAdapter, CodexAdapter, GeminiAdapter, adapter_status
    CURRENT_STAGE = "import_cross_system_config"
    from vincent.cross_system.config import IntegrationConfig, Mechanism
    CURRENT_STAGE = "import_cross_system_integration"
    from vincent.cross_system.integration import CrossSystemIntegrator
    CURRENT_STAGE = "import_cross_system_validation"
    from vincent.cross_system.validation import ValidationFramework
    CURRENT_STAGE = "import_vendor_learning_core_tasks"
    from vincent.cross_system.vendor.learning_core import tasks as learning_tasks

    CURRENT_STAGE = "checkpoint_mount_preflight"
    if not CHECKPOINT.is_dir():
        raise RuntimeError("authorized expanded V9B checkpoint is not mounted at configured path")
    CURRENT_STAGE = "checkpoint_hash_and_restore"
    started_cpu, started_wall = time.process_time(), time.perf_counter()
    checkpoint_before = hash_tree(CHECKPOINT)
    manifest = verified_checkpoint(CHECKPOINT, CHECKPOINT_MANIFEST)
    model, tokenizer, loaded_manifest = restore_expanded_checkpoint(CHECKPOINT)
    if manifest != loaded_manifest:
        raise RuntimeError("expanded loader manifest differs from verified custody manifest")
    model.eval().requires_grad_(False)
    py_rng_before = random.getstate()
    torch_rng_before = torch.get_rng_state().clone()

    CURRENT_STAGE = "native_topology_inventory"
    peer_banks = [peer for _, peer in model.iter_peers() if isinstance(peer, PeerBlockBank)]
    measured = {
        **semantic_model_inventory(model),
        "base_layers": len(model.layers),
        "neural_banks": len(model.peer_ids),
        "expanded_peer_banks": len(peer_banks),
        "expansion_blocks": sum(len(peer.blocks) for peer in peer_banks),
        "tensor_count": len(model.state_dict()),
        "vocab_size": model.vocab_size,
        "d_model": model.d_model,
        "max_seq_len": model.max_seq_len,
    }
    registry = json.loads((root / "vincent/neural_fusion/frontier_dataset_registry.json").read_text())
    registered = registry["datasets"]
    dataset_status = {
        "registered": len(registered),
        "training_approved": sum(bool(row.get("training_approved")) for row in registered),
        "quarantined_or_unapproved": sum(not bool(row.get("training_approved")) for row in registered),
    }
    measured["dataset_registrations"] = dataset_status["registered"]
    if dataset_status["registered"] != EXPECTED["dataset_registrations"]:
        raise RuntimeError("dataset registry count mismatch")

    CURRENT_STAGE = "adapter_status_probe"
    statuses = adapter_status()
    CURRENT_STAGE = "claude_adapter_bind"
    claude = ClaudeAdapter.bind()
    CURRENT_STAGE = "codex_adapter_bind"
    codex_cfg = IntegrationConfig(hidden_dim=model.d_model, num_banks=27, native_mode=True)
    codex = CodexAdapter.bind(codex_cfg)
    CURRENT_STAGE = "gemini_adapter_bind"
    gemini_cfg = IntegrationConfig(hidden_dim=model.d_model, num_banks=27, native_mode=True)
    gemini = GeminiAdapter.bind(gemini_cfg)
    CURRENT_STAGE = "muse_integrator_bind"
    muse = CrossSystemIntegrator(IntegrationConfig())
    CURRENT_STAGE = "validation_framework_bind"
    ValidationFramework(IntegrationConfig())

    CURRENT_STAGE = "native_baseline_forward"
    probe = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long) % model.vocab_size
    with torch.inference_mode():
        baseline_logits = model(probe)["logits"]
        CURRENT_STAGE = "gemini_disabled_wrapper_bind"
        gemini_disabled = gemini.wrap_native_model(model)
        CURRENT_STAGE = "gemini_disabled_forward"
        gemini_disabled_logits = gemini_disabled(probe)["logits"]
        CURRENT_STAGE = "codex_disabled_layer_dispatch"
        h = model.embed(probe)
        for layer in model.layers:
            h, _, _ = codex.forward_native_layer(layer, h)
        CURRENT_STAGE = "codex_disabled_logits"
        codex_disabled_logits = model.lm_head(model.final_norm(h))
    gemini_disabled_diff = max_abs(baseline_logits, gemini_disabled_logits)
    codex_disabled_diff = max_abs(baseline_logits, codex_disabled_logits)

    CURRENT_STAGE = "codex_active_route_bind"
    active_codex_cfg = IntegrationConfig(hidden_dim=model.d_model, num_banks=27, native_mode=True)
    active_codex_cfg.enable(Mechanism.ADAPTIVE_ROUTING)
    active_codex = CodexAdapter.bind(active_codex_cfg)
    CURRENT_STAGE = "codex_active_route_forward"
    with torch.inference_mode():
        h = model.embed(probe)
        active_route_weights = {}
        for index, layer in enumerate(model.layers):
            h, _, weights = active_codex.forward_native_layer(layer, h)
            active_route_weights[str(index)] = weights
        active_codex_logits = model.lm_head(model.final_norm(h))
    if not torch.isfinite(active_codex_logits).all():
        raise RuntimeError("Codex native routing produced non-finite logits")

    CURRENT_STAGE = "gemini_experimental_config"
    experimental_gemini_cfg = IntegrationConfig(hidden_dim=model.d_model, num_banks=27, native_mode=True)
    experimental_gemini_cfg.experimental_acknowledged = True
    experimental_gemini_cfg.recursive_max_steps = 2
    experimental_gemini_cfg.enable(Mechanism.RECURSIVE_REASONING)
    CURRENT_STAGE = "gemini_experimental_bind"
    experimental_gemini = GeminiAdapter.bind(experimental_gemini_cfg)
    CURRENT_STAGE = "gemini_experimental_forward"
    with torch.inference_mode():
        experimental_wrapper = experimental_gemini.wrap_native_model(model)
        recursive_runtime_cfg = experimental_gemini.recursive_config()
        step_gate = experimental_wrapper.backbone_step_gate
        anchor_mix = experimental_wrapper.backbone_anchor_mix
        if (
            recursive_runtime_cfg.mode != "uniform_loop"
            or not recursive_runtime_cfg.share_backbone_layers
            or not isinstance(step_gate, torch.nn.Parameter)
            or not isinstance(anchor_mix, torch.nn.Parameter)
            or tuple(step_gate.shape) != (experimental_gemini_cfg.recursive_max_steps,)
            or tuple(anchor_mix.shape) != (experimental_gemini_cfg.recursive_max_steps,)
        ):
            raise RuntimeError(
                "Gemini uniform_loop requires correctly shaped shared-backbone "
                "step-gate and anchor-mix parameters"
            )
        RUNTIME_DIAGNOSTICS["gemini_shared_backbone"] = {
            "mode": recursive_runtime_cfg.mode,
            "share_backbone_layers": recursive_runtime_cfg.share_backbone_layers,
            "step_gate_shape": list(step_gate.shape),
            "anchor_mix_shape": list(anchor_mix.shape),
            "step_gate_initially_zero": bool(torch.count_nonzero(step_gate).item() == 0),
            "anchor_mix_initial_value": float(anchor_mix[0].item()),
            "gate_device": str(step_gate.device),
            "gate_dtype": str(step_gate.dtype),
        }
        experimental_logits = experimental_wrapper(probe)["logits"]
    if not torch.isfinite(experimental_logits).all():
        raise RuntimeError("Gemini recursive native wrapper produced non-finite logits")

    # Claude verifier binding is exercised against a deterministic in-code task and a native-model reply.
    CURRENT_STAGE = "claude_task_creation"
    task = learning_tasks.task_from_operands("add", 1, (2, 3), 0)
    CURRENT_STAGE = "native_greedy_generation"
    native_reply = model.generate(tokenizer, task.prompt, max_new_tokens=24, temperature=0.0)["generated_text"]
    CURRENT_STAGE = "claude_native_answer_verification"
    verdict, verifier_ids = claude.verify_answer(task, native_reply, "direct", proposer="vincent-native-617m")
    CURRENT_STAGE = "claude_experience_validation"
    experience = claude.to_claude_experience(
        kind="answer", task=claude.verification.task_spec(task),
        candidate=native_reply if native_reply else "[empty native reply]",
        origin="greedy", verdict=verdict, verifiers=verifier_ids,
        strict=(verdict == "verified"), model_lineage=CHECKPOINT_MANIFEST,
        note="read-only diagnostic; never exported for training",
    )
    experience.validate()

    CURRENT_STAGE = "muse_disabled_identity"
    hidden = [[0.0] * model.d_model]
    muse_report = muse.forward(hidden)
    if muse_report.output != hidden:
        raise RuntimeError("Muse disabled baseline identity failed")

    CURRENT_STAGE = "checkpoint_after_hash"
    checkpoint_after = hash_tree(CHECKPOINT)
    CURRENT_STAGE = "checkpoint_manifest_reverify"
    verified_checkpoint(CHECKPOINT, CHECKPOINT_MANIFEST)
    CURRENT_STAGE = "diagnostic_rng_readback"
    torch_rng_diagnostic_after = torch.get_rng_state().clone()
    py_rng_diagnostic_after = random.getstate()
    torch_rng_consumed = not torch.equal(torch_rng_before, torch_rng_diagnostic_after)
    python_rng_consumed = py_rng_before != py_rng_diagnostic_after

    # Adapter constructors allocate temporary nn modules. Restore both global
    # generators so this read-only diagnostic has no lasting RNG side effect.
    CURRENT_STAGE = "diagnostic_rng_restore"
    if torch_rng_consumed:
        torch.set_rng_state(torch_rng_before)
    if python_rng_consumed:
        random.setstate(py_rng_before)
    torch_rng_after = torch.get_rng_state()
    rng_unchanged = torch.equal(torch_rng_before, torch_rng_after) and py_rng_before == random.getstate()
    rng_replay = {
        "torch_state_consumed_by_diagnostic": bool(torch_rng_consumed),
        "python_state_consumed_by_diagnostic": bool(python_rng_consumed),
        "torch_state_restored": bool(torch.equal(torch_rng_before, torch_rng_after)),
        "python_state_restored": bool(py_rng_before == random.getstate()),
    }
    RUNTIME_DIAGNOSTICS["diagnostic_rng_replay"] = rng_replay
    CURRENT_STAGE = "optimizer_custody_inventory"
    optimizer_files = [name for name in checkpoint_before if any(k in name.lower() for k in ("optimizer", "rng", "trainer_state"))]
    problems = []
    problem_stage_codes = []
    CURRENT_STAGE = "native_invariant_validation"
    for key, expected in EXPECTED.items():
        if measured[key] != expected:
            problems.append(f"{key}: expected {expected}, measured {measured[key]}")
            problem_stage_codes.append(STAGE_CODES["native_invariant_validation"])
    CURRENT_STAGE = "gemini_parity_validation"
    if gemini_disabled_diff != 0.0:
        problems.append("Gemini disabled parity is not bitwise exact")
        problem_stage_codes.append(STAGE_CODES["gemini_parity_validation"])
    CURRENT_STAGE = "codex_parity_validation"
    if codex_disabled_diff != 0.0:
        problems.append("Codex disabled parity is not bitwise exact")
        problem_stage_codes.append(STAGE_CODES["codex_parity_validation"])
    CURRENT_STAGE = "checkpoint_immutability_validation"
    if checkpoint_before != checkpoint_after:
        problems.append("parent checkpoint changed during read-only diagnostic")
        problem_stage_codes.append(STAGE_CODES["checkpoint_immutability_validation"])
    if not rng_unchanged:
        problems.append("Python or torch RNG changed during read-only diagnostic")
        problem_stage_codes.append(STAGE_CODES["rng_continuity_validation"])
    CURRENT_STAGE = "adapter_availability_validation"
    missing_adapters = {name: value.get("missing_modules", []) for name, value in statuses.items() if not value.get("present")}
    if missing_adapters:
        problems.append("one or more source-pinned adapters are unavailable")
        problem_stage_codes.append(STAGE_CODES["adapter_availability_validation"])

    result = {}
    CURRENT_STAGE = "assemble_status"
    result["status"] = "PASS" if not problems else "HOLD"
    CURRENT_STAGE = "assemble_report_schema"
    result["report_schema"] = "vincent-native-diagnostic-report-v2"
    result["completed_stage"] = CURRENT_STAGE
    CURRENT_STAGE = "assemble_mode"
    result["mode"] = "expanded_v9b_read_only_native_compatibility"
    CURRENT_STAGE = "assemble_commit"
    result["commit"] = cfg["source_commit"]
    CURRENT_STAGE = "assemble_checkpoint_identity"
    result["checkpoint_manifest_sha256"] = CHECKPOINT_MANIFEST
    CURRENT_STAGE = "assemble_source_pin_receipt"
    result["source_pin_count"] = source["count"]
    result["source_pin_failures"] = source["failures"]
    CURRENT_STAGE = "assemble_native_topology"
    result["measured_native"] = measured
    result["expected_native"] = EXPECTED
    CURRENT_STAGE = "assemble_dataset_admission"
    result["dataset_admission"] = dataset_status
    CURRENT_STAGE = "assemble_adapter_status"
    result["adapter_status"] = statuses
    CURRENT_STAGE = "assemble_claude_result"
    result["claude"] = {
        "bound": True, "native_reply_verdict": verdict,
        "verifier_ids": list(verifier_ids), "experience_valid": True,
        "training_exported": False,
    }
    CURRENT_STAGE = "assemble_codex_result"
    result["codex"] = {
        "bound": True, "disabled_max_abs_logit_diff": codex_disabled_diff,
        "active_route_finite": bool(torch.isfinite(active_codex_logits).all()),
        "active_route_weights": active_route_weights,
    }
    CURRENT_STAGE = "assemble_gemini_result"
    result["gemini"] = {
        "bound": True, "disabled_max_abs_logit_diff": gemini_disabled_diff,
        "experimental_recursive_finite": bool(torch.isfinite(experimental_logits).all()),
        "experimental_recursive_max_abs_logit_diff": max_abs(baseline_logits, experimental_logits),
        "acknowledged": True,
    }
    CURRENT_STAGE = "assemble_muse_result"
    result["muse"] = {
        "bound": True, "disabled_identity": muse_report.output == hidden,
        "validation_framework_imported": True,
    }
    CURRENT_STAGE = "assemble_checkpoint_custody"
    result["parent_checkpoint_unchanged"] = checkpoint_before == checkpoint_after
    result["optimizer_state_present_in_parent_checkpoint"] = bool(optimizer_files)
    result["optimizer_state_files"] = optimizer_files
    result["rng_unchanged"] = rng_unchanged
    CURRENT_STAGE = "assemble_execution_flags"
    result["training_performed"] = False
    result["optimizer_steps"] = 0
    result["checkpoint_written"] = False
    result["candidate_created"] = False
    result["promotion"] = False
    CURRENT_STAGE = "assemble_resource_metrics"
    result["cpu_seconds"] = time.process_time() - started_cpu
    result["wall_seconds"] = time.perf_counter() - started_wall
    result["peak_rss_kb"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    result["diagnostic_rng_replay"] = rng_replay
    result["quality_gate"] = {
        "status": result["status"],
        "result": {
            "failed": sorted(set(problem_stage_codes)),
            "problem_details": list(problems),
            "metrics": {
                "problem_details": list(problems),
                "expected_native": EXPECTED,
                "measured_native": measured,
                "gemini_disabled_max_abs_logit_diff": gemini_disabled_diff,
                "codex_disabled_max_abs_logit_diff": codex_disabled_diff,
                "parent_checkpoint_unchanged": checkpoint_before == checkpoint_after,
                "rng_unchanged": rng_unchanged,
                "diagnostic_rng_replay": rng_replay,
                "missing_adapters": missing_adapters,
            },
            "optimizer_steps": 0,
            "training_performed": False,
            "checkpoint_written": False,
            "candidate_created": False,
            "promotion": False,
        },
    }
    result["problems"] = problems
    CURRENT_STAGE = "assemble_final_receipt"
    return result

def emit_durable_diagnostic_report(payload: dict) -> str:
    """Serialize and persist a machine-readable receipt without exiting the notebook."""
    global CURRENT_STAGE
    CURRENT_STAGE = "diagnostic_report_serialization"
    encoded = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False)
    print(REPORT_MARKER + encoded, flush=True)
    CURRENT_STAGE = "diagnostic_report_persistence"
    # Best-effort task-local persistence; never write into the model/checkpoint tree.
    try:
        report_path = Path("/tmp/vincent-native-617m-diagnostic-report.json")
        report_path.write_text(encoded + "\\n", encoding="utf-8")
    except Exception as report_error:
        print(REPORT_MARKER + json.dumps({
            "report_schema": "vincent-native-diagnostic-report-v2",
            "status": "REPORT_WRITE_FAILED",
            "error_type": type(report_error).__name__,
            "error": str(report_error)[:2000],
        }, sort_keys=True), flush=True)
    return encoded


if __name__ == "__main__":
    try:
        result = main()
        encoded = emit_durable_diagnostic_report(result)
    except BaseException as exc:
        RUNTIME_DIAGNOSTICS["failure"] = {
            "stage": CURRENT_STAGE, "stage_code": STAGE_CODES.get(CURRENT_STAGE, 99),
            "error_type": type(exc).__name__, "error_code": ERROR_CODES.get(type(exc).__name__, 99),
            "error": str(exc)[:4000], "traceback": traceback.format_exc()[-12000:],
        }
        failure_detail = {
            "failed_stage": CURRENT_STAGE,
            "error_type": type(exc).__name__,
            "error": str(exc)[:4000],
            "traceback": traceback.format_exc()[-12000:],
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cwd": str(Path.cwd()),
            "checkpoint_path_exists": CHECKPOINT.is_dir(),
            "config_path_exists_from_cwd": (Path.cwd() / CONFIG_PATH).is_file(),
        }
        failure = {
            "report_schema": "vincent-native-diagnostic-report-v2",
            "status": "FAILED",
            "report_status": "NATIVE_DIAGNOSTIC_FAILED",
            "stopped_reason": (
                CURRENT_STAGE + "|" + type(exc).__name__ + "|" + str(exc)[:1000]
            ),
            "profile": (
                CURRENT_STAGE + "|" + type(exc).__name__ + "|"
                + str(exc)[:1500] + "|traceback=" + traceback.format_exc()[-1500:]
            ),
            "verdict": "HOLD",
            "quality_claim_allowed": False,
            "promotion_allowed": False,
            "diagnostic_metrics": {
                "optimizer_steps": 0,
                "failed_stage": CURRENT_STAGE,
                "error_type": type(exc).__name__,
                "error_message": str(exc)[:2000],
                "traceback_tail": traceback.format_exc()[-6000:],
                "runtime": dict(RUNTIME_DIAGNOSTICS),
            },
            # Match the established Vincent report contract: quality_gate.result.
            "quality_gate": {
                "status": (
                    "NATIVE_DIAGNOSTIC_FAILED|stage=" + CURRENT_STAGE
                    + "|error_type=" + type(exc).__name__
                    + "|error=" + str(exc)[:1000]
                    + "|torch=" + str(RUNTIME_DIAGNOSTICS.get("torch_version", "not-imported"))
                ),
                "result": {
                    **failure_detail,
                    "failed": [
                        STAGE_CODES.get(CURRENT_STAGE, 99),
                        ERROR_CODES.get(type(exc).__name__, 99),
                    ],
                    "optimizer_steps": 0,
                    "training_performed": False,
                    "checkpoint_written": False,
                    "candidate_created": False,
                    "promotion": False,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc)[:2000],
                    "traceback_tail": traceback.format_exc()[-6000:],
                    "runtime": dict(RUNTIME_DIAGNOSTICS),
                },
            },
            "failed_stage": CURRENT_STAGE,
            "error_type": type(exc).__name__,
            "error": str(exc)[:4000],
            "traceback": traceback.format_exc()[-12000:],
            "runtime": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "cwd": str(Path.cwd()),
                "checkpoint_path_exists": CHECKPOINT.is_dir(),
                "config_path_exists_from_cwd": (Path.cwd() / CONFIG_PATH).is_file(),
            },
            "training_performed": False,
            "optimizer_steps": 0,
            "checkpoint_written": False,
            "candidate_created": False,
            "promotion": False,
        }
        emit_durable_diagnostic_report(failure)
        raise

    # Databricks notebook.exit uses a platform control-flow signal. Keep it
    # outside the diagnostic exception handler so a successful receipt is not
    # reclassified as a new diagnostic failure.
    CURRENT_STAGE = "notebook_exit_handoff"
    try:
        dbutils.notebook.exit(encoded)
    except NameError:
        pass
