# Continuation Handoff for ChatGPT & Codex — Vincent Research Intelligence (VRI)

**Isolated Development Branch:** `research/vincent-research-intelligence`  
**Base VIF Branch:** `research/vincent-intelligence-factory` at `e35f420f1ac1aae5524c54f5f199372ab179e3ec` (untouched)  
**Canonical Model Branch:** `research/vincent-unified` at `bab6139dfe0d347875712c50a7cd6af371dcb041` (untouched)

## 1. Coordination Boundaries Respected

- Zero edits made to `vincent/factory/` (ChatGPT's active VIF repair/validation scope).
- Zero edits made to Codex's checkpoint/optimization branches (`research/unified-full-state-custody-20261218`, `research/unified-native-latent-20261218`, `research/unified-tiered-gradients-20261218`).
- Zero private checkpoints accessed, zero external LLM APIs used, zero paid compute/GPU used, zero automatic canonical promotion enabled.

## 2. Immediate Actions for ChatGPT (Primary Coordinator)

1. **Workflow Activation (if GitHub MCP returned HTTP 403 on `.github/workflows/`):**
   - Copy `docs/research_intelligence/vincent-research-intelligence.workflow.yml` verbatim to `.github/workflows/vincent-research-intelligence.yml` on branch `research/vincent-research-intelligence`.
   - Verify both matrix jobs (`unit-tests` and `e2e-demo`) pass on standard `ubuntu-24.04` public CPU with pinned `torch==2.11.0+cpu` and `experiments/v9b_next/requirements.lock`.
2. **Optional VIF Optimizer Hook (Non-Breaking):**
   - `SynthesizedOptimizerRule` is currently verified in a standalone probe in `vincent/vri/demo.py` because VIF `TrainingConfig.optimizer_name` currently allows only `adamw` / `sgd`. When ready, ChatGPT can add an opt-in callable optimizer factory hook in `vincent/factory/orchestrator.py` so VRI-discovered update laws can be benchmarked directly in full multi-seed VIF loops.
3. **Independent Validation Before Any Scheduling:**
   - Keep `configs/vri_budget.json` `allow_indefinite_scheduling=false` until independent multi-cycle review confirms stability and value over fixed/random controls.

## 3. Immediate Integration Points for Codex (Compute & Checkpoint Engineering)

1. **Full-State RNG / CAS Checkpoint Alignment:**
   - `VRIAutonomyController` persists atomic SHA-256 session checkpoints (`*.ckpt.json`) capturing `ResearchMemory`, `MetaResearchEngine`, and cycle receipts. Codex can bind these session digests into its `research/unified-full-state-custody-20261218` CAS envelope when transitioning validated inventions toward larger CPU runs.
2. **Native 27-Bank / 56-Block Profiling:**
   - Use `ArchitectureInventionEngine.verify_native_27bank_56block_compatibility()` to benchmark FLOPs, peak RSS, and wall-clock overhead of VRI-invented DAGs attached to `VincentNativeLM` before any private admission review.
