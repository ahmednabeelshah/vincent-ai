# Vincent Intelligence Factory — Integration Guide

## 1. Reusing Canonical Vincent Native Contracts

Vincent Intelligence Factory is explicitly engineered to **reuse**, never replace, the canonical native architecture, mode contract, optimizer, and checkpoint primitives in `research/vincent-unified`:

| Native Vincent Component | Factory Integration Point |
|---|---|
| `vincent/neural_fusion/vincent_native/architecture.py` (`VincentNativeLM`) | `ArchitectureCompiler.compile(spec)` & `attach_to_native()` / `detach_from_native()` |
| `experiments/vincent_unified/mode_contract.py` (`Tensor`, `scope`) | `FactoryTrainer.switch_mode()` and `NativeUnifiedOrchestrator.switch()` |
| `experiments/vincent_unified/engine.py` (`Unified`, `StreamAdam`) | `NativeUnifiedOrchestrator` in `vincent/factory/orchestrator.py` |
| `experiments/vincent_unified/snapshot.py` (`save`, `restore`) | `NativeUnifiedOrchestrator.save_snapshot()` / `restore_snapshot()` |
| `experiments/v9b_engine/resources.py` (`enter`, `VINCENT_CPU_PROFILE=github-public`) | Public GitHub Actions CPU runner profile |
| `vincent/neural_fusion/frontier_dataset_registry.json` (29 datasets) | `KnowledgeAcquisitionEngine.audit_registry()` |

## 2. Attaching a Cognitive Mechanism to `VincentNativeLM`

Attach zero-initialized trainable modules **before** initializing `Unified` (so `Unified` captures the expanded parameter inventory and `StreamAdam` tracks their moments):

```python
from pathlib import Path
from experiments.v9b_engine.workload import fixture
from vincent.factory.compiler import ArchitectureCompiler, ComponentSpec
from vincent.factory.orchestrator import NativeUnifiedOrchestrator

model, info = fixture(0.03, seed=261218)  # 27 banks, 56 blocks (synthetic)
compiler = ArchitectureCompiler()
receipt = compiler.attach_to_native(
    model,
    ComponentSpec(name="factory_working_memory", kind="working_memory", kwargs={"state_dim": 16}),
    verify_preservation=True,
)
assert receipt["function_preserved"] is True

orch = NativeUnifiedOrchestrator(model, Path("/tmp/vincent-scratch"), lr=3e-4, chunk=4096)
orch.switch("adaptive", [n for n in orch.engine.opt.params if n.startswith("factory_working_memory.")])
```

## 3. Private Actual-Model Execution Gate

Do **not** invoke the public workflow or `VINCENT_CPU_PROFILE=github-public` on private checkpoints. Actual 617.43M checkpoint execution remains strictly governed by:
1. Primary coordinator review on `research/vincent-unified` / Issue #14.
2. Exact-commit `Vincent-Review:` notebook digest verification.
3. Private free-CPU admission and immutable parent custody (`DurableJournal` / `bridge/github_journal.py`).
