# Vincent Intelligence Factory

**Branch:** `research/vincent-intelligence-factory` (isolated from canonical `research/vincent-unified`)  
**Scope:** Reusable neural intelligence development platform for Vincent AI (public free-CPU only; no GPU, no paid compute, no external LLM APIs, no automatic canonical promotion).

## Architecture Overview

| Subsystem | Module | Responsibility |
|---|---|---|
| Core Contracts & Budgets | `vincent/factory/contracts.py` | `ResourceBudget`, `CandidateStatus`, `ResearchHypothesis`, SHA-256 `stable_digest`, bit-exact `tensor_state_digest`, CPU isolation guards |
| Architecture Compiler | `vincent/factory/compiler.py` | `ArchitectureSpec`, `ArchitectureRegistry`, `ArchitectureCompiler`, `VincentFactoryLM`, >617M scaling estimator, function-preserving `VincentNativeLM` hook attach/detach |
| Cognitive Library | `vincent/factory/cognitive.py` | 16 genuinely trainable neural modules (zero-init residuals, gradient flow, resource estimates, matched controls), separated from deterministic utilities |
| Curriculum Engine | `vincent/factory/curriculum.py` | 15 procedural verifiable domains, OOD structures, counterfactual pairs, `ContaminationFirewall`, lazy `iter_tasks()` streaming, calibration-only progression |
| Failure-Analysis Engine | `vincent/factory/diagnostics.py` | 11 failure modes with matched probes, `causal_claim_proven=False` epistemic guard, capability profiles & `ResearchHypothesis` output |
| Universal Evaluator | `vincent/factory/evaluator.py` | 12-axis sealed evaluation (`SealedEvaluationPanel`), Wilson 95% CIs, paired McNemar exact p-values, anti-arbitrary-score guard |
| Progressive Expansion | `vincent/factory/expansion.py` | Function-preserving residual, cognitive, FFN width, and Transformer depth expansion; AdamW moment migration; utilization diagnostics; evidence gate; rollback |
| Knowledge Acquisition | `vincent/factory/knowledge.py` | Fail-closed audit of `vincent/neural_fusion/frontier_dataset_registry.json` (29 registered, 0 auto-admitted), lazy JSONL streaming, dedup, contamination check, trading-first Phase 1 gating |
| Training Orchestration | `vincent/factory/orchestrator.py` | `fast`/`adaptive`/`full` modes via `experiments.vincent_unified.mode_contract`, `NativeUnifiedOrchestrator` wrapping `Unified` + `snapshot`, `FactoryTrainer` + `FactoryCheckpointJournal` for exact interrupt/resume |
| Bounded Search Engine | `vincent/factory/search.py` | Deduplicated, budget-filtered experiment search, early divergence rejection, Holm-Bonferroni correction, efficiency ranking, durable JSONL `ExperimentRegistry` |
| Autonomous Loop | `vincent/factory/loop.py` | 12-step deterministic scientific loop registering qualifying candidates as `review_ready` (never auto-promoted) |
| Demonstration & CLI | `vincent/factory/demo.py`, `vincent/factory/cli.py` | Full 12-milestone public synthetic demo + unified CLI |

## Unified CLI

```bash
python -m vincent.factory.cli inspect
python -m vincent.factory.cli modules
python -m vincent.factory.cli audit-datasets
python -m vincent.factory.cli curriculum --domain trading --count 5 --complexity 2
python -m vincent.factory.cli compile --template vincent-native-expanded-1p2b
python -m vincent.factory.cli demo --out /tmp/vincent-factory-demo
```

## Resource & Safety Restrictions

- Free CPU only (`configs/factory_budget.json`: `allow_gpu=false`, `allow_paid_compute=false`, `allow_external_llm_api=false`, `allow_auto_promotion=false`).
- Sealed evaluation panels cannot be silently consumed by training (`SealedEvaluationPanel.assert_not_training` + `ContaminationFirewall`).
- Immutable parent weights are hashed before and after every expansion and loop cycle.
- All 29 external dataset candidates remain quarantined (`admitted_for_training=0`) until independent rights, provenance, and revision clearance.
