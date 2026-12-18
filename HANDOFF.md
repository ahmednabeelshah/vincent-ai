# Vincent Intelligence Factory (Phase 1) — Active Handoff (2026-12-18)

**Branch:** `research/vincent-intelligence-factory`  
**Policy:** Free CPU only (`allow_gpu=false`, `allow_paid_compute=false`, `allow_external_llm_api=false`, `allow_auto_promotion=false`). Canonical `research/vincent-unified` untouched.

## Verified Completed Milestones

- `50220658280` (`e35f420f`) & `50250187383` (`07f1a7e0`): Both jobs SUCCESS (`unit-tests`, `e2e-demo`).
- `d489646e`: Integrated `AntitheticResidualBranch` as opt-in `antithetic_residual` expansion mode in `vincent/factory/expansion.py` (`ProgressiveExpansionEngine.expand_model`), preserving exact step-0 logits while enabling immediate non-zero step-0 inner gradients.

## Exact Next Executable Task

1. Add matched-control regression tests for `antithetic_residual` expansion in `tests/test_intelligence_factory.py` and verify via `vincent-intelligence-factory.yml`.
2. Keep actual-617M checkpoint promotion gated behind Phase 1/2 integrated admission.

## Phase 1 follow-up (2026-12-18)

The push at d43c032c triggered review run 50258777345 only; it did not execute the new expansion regression. This follow-up wires tests/test_antithetic_expansion.py into the existing public CPU workflow and registers the exact antithetic_residual component used by native expansion. A deepcopy-aware native pre-head hook prevents an expanded child's inherited hooks from continuing to call the original parent's extensions. New regressions compare step-0 inner-gradient flow to a trainable-parameter-matched zero-init branch (not a compute-matched learning study), and exercise native fixture expansion, child-only gradients, optimizer update, parent hash and rollback. The existing full CPU regression and demo remain enabled. Exact-commit CI is pending; nothing is validated by this source edit alone. No changes to the antithetic training math or qualification gates. No actual-model run, storage, promotion or deployment authorized by this follow-up.
