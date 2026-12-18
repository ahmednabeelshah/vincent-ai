# Research Handoff for ChatGPT and Codex — Vincent Intelligence Factory

**Branch:** `research/vincent-intelligence-factory` (isolated from canonical `research/vincent-unified` at `bab6139dfe0d347875712c50a7cd6af371dcb041`; canonical branch untouched; Issue #14 coordination rules respected).

## What ChatGPT & Codex Can Use Immediately Without Rewriting Infrastructure

1. **Architecture Compilation & Progressive Expansion (`vincent.factory.compiler`, `vincent.factory.expansion`):**
   - Attach any of the 16 zero-init trainable cognitive mechanisms (`vincent.factory.cognitive`) to `VincentNativeLM` or `VincentFactoryLM` with automatic step-0 logit preservation checks and AdamW moment/clock migration.
   - Use `ProgressiveExpansionEngine.check_expansion_gate()` to enforce spectral effective-rank utilization + loss plateau + retention + RAM admission before expanding beyond 617.43M parameters.
2. **Procedural Verifiable Tasks & Sealed Panels (`vincent.factory.curriculum`, `vincent.factory.evaluator`):**
   - Generate unlimited reproducible tasks across 15 domains with OOD structural variants and counterfactual pairs.
   - Build cryptographically sealed `heldout` / `retention` panels (`UniversalEvaluator.create_sealed_panel`) and enforce `assert_not_in_sealed_panels()` before any training loop.
3. **Diagnostic-Driven Search & Autonomous Cycles (`vincent.factory.diagnostics`, `vincent.factory.search`, `vincent.factory.loop`):**
   - Replace ad-hoc trial scripts with `FailureAnalysisEngine` (11 failure hypotheses with hint/distractor/counterfactual interventions) and `BoundedArchitectureSearch` (calibration early rejection + Holm-Bonferroni correction + JSONL deduplication ledger).
   - Qualifying candidates enter `CandidateRegistry` with `status="review_ready"` and `auto_promoted=False` for independent primary review.
4. **Dataset Qualification (`vincent.factory.knowledge`):**
   - Reads the 29-dataset `frontier_dataset_registry.json` fail-closed (0 auto-admitted). Enforces license/provenance/revision verification, quality/dedup/contamination screening, and trading-first Phase 1 gating before unlocking broader specialization.

## Integration Checklist Before Any Port to `research/vincent-unified`

- Exclude branch-specific workflows unless explicitly approved by primary coordinator.
- Reconcile with any newer `VincentNativeLM` hooks (e.g., `research/unified-native-latent-20261218` `memory_enabled` readout) before attaching pre-`lm_head` hooks on private runs.
- Keep private checkpoint runs exclusively under the authorized Databricks coordinator + `DurableJournal` admission flow.
