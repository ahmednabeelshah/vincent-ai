# Handoff for ChatGPT & Codex — Vincent Intelligence Factory

**Isolated Branch:** `research/vincent-intelligence-factory`  
**Canonical Base:** `research/vincent-unified` at `bab6139dfe0d347875712c50a7cd6af371dcb041` (unchanged)  
**Coordination Status:** Standalone reusable infrastructure; **no** private execution, **no** canonical merge, **no** automatic candidate promotion, **no** overlap with active supplementary memory/tiered-gradient branches.

## What ChatGPT & Codex Can Reuse Immediately

1. **Zero-Rewrite Experiment Harness:** Import `ArchitectureCompiler`, `build_cognitive_module`, `CurriculumEngine`, `FailureAnalysisEngine`, `UniversalEvaluator`, `ProgressiveExpansionEngine`, `KnowledgeAcquisitionEngine`, `BoundedSearchEngine`, and `AutonomousImprovementLoop` directly from `vincent.factory.*`.
2. **Matched-Control Cognitive Ablations:** All 16 trainable neural modules in `vincent/factory/cognitive.py` expose `.scientific_control()` (parameter-matched featureless residual MLP) and `.resource_estimate()`, plus zero-init residual preservation verified on `VincentNativeLM` pre-`lm_head` hooks.
3. **15-Domain Verifiable Procedural Benchmarks:** Use `CurriculumEngine` + `build_sealed_panel()` for disjoint-symbol (`A*`/`C*`/`H*`/`R*`), OOD-structure, and counterfactual-pair evaluation with hard train/eval contamination firewall.
4. **Native Unified Compatibility:** `NativeUnifiedOrchestrator` delegates directly to `experiments.vincent_unified.engine.Unified` (`fast`/`adaptive`/`full` + `StreamAdam`) and `snapshot.save`/`restore` without modifying canonical engine code.

## Integration Checklist Before Cherry-Picking to `research/vincent-unified`

- Reconcile any concurrent additions to `vincent/neural_fusion/vincent_native/architecture.py` (this branch makes **zero** edits to `architecture.py`, using pre-`lm_head` hooks cleanly).
- Keep `configs/factory_budget.json` flags (`allow_gpu=false`, `allow_paid_compute=false`, `allow_external_llm_api=false`, `allow_auto_promotion=false`) intact.
- Private 617.43M model runs remain gated by the primary coordinator and `DurableJournal` custody checks.
