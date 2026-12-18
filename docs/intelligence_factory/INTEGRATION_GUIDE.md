# Integration Guide — Vincent Intelligence Factory

## 1. Compatibility with Existing Vincent Native Components

The Intelligence Factory reuses — rather than replaces — Vincent's validated native infrastructure:

- **Native Architecture (`vincent/neural_fusion/vincent_native/architecture.py`):**
  - `ArchitectureCompiler.compile(spec)` supports both `vincent_factory_lm` (synthetic CPU experiments) and `vincent_native_lm` (real 27-bank / 56-block `VincentNativeLM`).
  - `ArchitectureCompiler.attach_to_native(model, ComponentSpec(...))` installs any of the 16 trainable cognitive modules via a pre-`lm_head` forward hook with verified step-0 logit preservation (`max_abs_logit_diff <= 1e-6`).
- **Canonical Training Modes (`experiments/vincent_unified/mode_contract.py` & `engine.py`):**
  - `resolve_parameter_scope()` delegates directly to `experiments.vincent_unified.mode_contract.scope()` for authoritative `fast`, `adaptive`, and `full` mode resolution.
  - `NativeUnifiedBridge` directly invokes `experiments.vincent_unified.engine.Unified` (`StreamAdam`, `GradientSpool`) and `experiments.vincent_unified.snapshot.save`/`restore` on native `VincentNativeLM` graphs.
- **Resource Policy (`experiments/v9b_engine/resources.py`):**
  - Public GitHub CPU jobs call `enter(threads=2)` with `VINCENT_CPU_PROFILE=github-public`, `CUDA_VISIBLE_DEVICES=''`, and `NUMBA_THREADING_LAYER=workqueue` before numerical imports.
- **Dataset Registry (`vincent/neural_fusion/frontier_dataset_registry.json`):**
  - `KnowledgeAcquisitionEngine()` automatically loads all 29 registered datasets and preserves `training_approved=False` fail-closed.

## 2. Adding a Custom Cognitive Module

```python
from vincent.factory import ArchitectureCompiler, CognitiveModuleBase
import torch
from torch import nn

class CustomMemory(CognitiveModuleBase):
    MECHANISM_KIND = "custom_memory"
    def __init__(self, d_model: int, rank: int = 16) -> None:
        super().__init__(d_model)
        self.down = nn.Linear(d_model, rank, bias=False)
        self.up = nn.Linear(rank, d_model, bias=False)
        nn.init.zeros_(self.up.weight)
    def forward(self, h: torch.Tensor):
        return h + self.up(torch.nn.functional.silu(self.down(h))), {}

compiler = ArchitectureCompiler()
compiler.registry.register_component("custom_memory", CustomMemory)
```

## 3. Private-Model Execution Boundary

Private V9B checkpoint training or evaluation is **never** performed by public Intelligence Factory workflows. Any future private run must pass through the existing exclusive primary coordinator, reviewed notebook SHA-256 admission (`Vincent-Review:`), and `DurableJournal` custody controls.
