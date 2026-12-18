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

## Verified Phase 1 engineering gate

Exact source 40922c90935457e2b23b2a61e6c6a4a505c1178d: [CPU workflow 50292895950](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50292895950) SUCCESS, unit job 155127256650 (15/15 in 4.758 seconds including all three dedicated expansion tests), demo job 155127257019 SUCCESS, review 50292895962 SUCCESS. Both CPU jobs admitted 2 cores, torch 2.11.0+cpu; resource ceilings 13,121,436,672 bytes (unit) and 13,126,039,347 bytes (demo). Verified test assertions: exact step-0 logits, positive inner gradient versus zero-init trainable-parameter matched control, no frozen-ref gradient, isolated native inherited extension, child optimizer update without parent mutation, rollback digest. Demo verified native 27 peers / 56 blocks, fast/adaptive/full modes and exact snapshot restore; total demo wall seconds 4.0696; receipt digest be3a5a679f07fe11162bc3415566b26981f0c4ba9e2c3d384b6c9e54fcac0b6b. Public synthetic fixtures only, not actual 617M accuracy or scientific candidate approval. No rerun required absent material changes. Phase 2 engineering and Phase 3 qualification must remain separate; next is isolated end-to-end cross-phase engineering integration with no automatic promotion or actual-model training.
