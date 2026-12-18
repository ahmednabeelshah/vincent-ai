# Vincent Intelligence Factory (Phase 1) — Active Handoff (2026-12-18)

**Branch:** `research/vincent-intelligence-factory`  
**Policy:** Free CPU only (`allow_gpu=false`, `allow_paid_compute=false`, `allow_external_llm_api=false`, `allow_auto_promotion=false`). Canonical `research/vincent-unified` untouched.

## Verified Completed Milestones

- `50220658280` (`e35f420f`) & `50250187383` (`07f1a7e0`): Both jobs SUCCESS (`unit-tests`, `e2e-demo`).
- `d489646e`: Integrated `AntitheticResidualBranch` as opt-in `antithetic_residual` expansion mode in `vincent/factory/expansion.py` (`ProgressiveExpansionEngine.expand_model`), preserving exact step-0 logits while enabling immediate non-zero step-0 inner gradients.

## Exact Next Executable Task

1. Add matched-control regression tests for `antithetic_residual` expansion in `tests/test_intelligence_factory.py` and verify via `vincent-intelligence-factory.yml`.
2. Keep actual-617M checkpoint promotion gated behind Phase 1/2 integrated admission.
