# Claude Integration Contract — `vincent.recursive_adaptive`

**Source branch:** `research/gemini-recursive-adaptive-intelligence`  
**Claude target branch (untouched):** `research/vincent-unified-intelligence-20261219`

## Non-Overlapping Interface Guarantee

- All code lives cleanly under `vincent/recursive_adaptive/` (zero edits to `vincent/learning_core/`, `vincent/unified/`, `vincent/agents/`, `vincent/neural_fusion/`, or `main`).
- Zero new autonomous schedulers or cron workflows.
- Preserves all 27 neural banks, 56 expansion blocks, 29 registered datasets, and immutable original checkpoints.

## Quick Integration Snippets

```python
from vincent.recursive_adaptive import (
    RecursiveAdaptiveConfig,
    wrap_vincent_model,
    verify_baseline_fallback_and_init_parity,
    save_adapter_overlay,
    load_adapter_overlay,
)

cfg = RecursiveAdaptiveConfig(
    enabled=True,
    mode="adaptive_halting",
    max_steps=4,
    min_steps=1,
    bottleneck_rank=24,
    use_input_injection=True,
    use_antithetic_zero_init=True,
    halt_policy="hybrid_error_aware",
)
adapter = wrap_vincent_model(base_model, cfg)
parity = verify_baseline_fallback_and_init_parity(base_model, cfg)
```

## Checkpoint Compatibility

Use `save_adapter_overlay(adapter, path)` and `load_adapter_overlay(immutable_parent, path)` to store ONLY the lightweight adapter parameters (`<0.01%` of 617M) alongside the SHA-256 config digest, keeping the original `617,426,443`-parameter checkpoint untouched and verifiable via Claude's `CheckpointGuard`.

## Verifier-Backed Error Continuation Hook

Pass any programmatic checker returning a boolean tensor `[B]` (`True` = verified ok, `False` = error detected) as `verifier_fn=` to `adapter(input_ids, verifier_fn=...)` to prevent premature halting on failing reasoning steps.
