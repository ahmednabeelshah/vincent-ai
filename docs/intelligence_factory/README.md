# Vincent Intelligence Factory

Standalone, reusable neural intelligence development platform for Project Vincent (`vincent/factory/`), isolated on branch `research/vincent-intelligence-factory` (based on canonical `research/vincent-unified` at `bab6139dfe0d347875712c50a7cd6af371dcb041`).

## Core Subsystems

| Module | Path | Purpose |
|---|---|---|
| Contracts & Budgets | `vincent/factory/contracts.py` | Fail-closed `ResourceBudget` (CPU-only, no paid/GPU/LLM API/auto-promotion), SHA-256 lineage digests, memory telemetry |
| Architecture Compiler | `vincent/factory/compiler.py` | Extensible `ArchitectureSpec` & `ArchitectureRegistry` (617M canonical + >1.2B templates, no arbitrary cap), `VincentFactoryLM`, function-preserving `VincentNativeLM` hook attach/detach, FLOP/RAM estimator |
| Cognitive Library | `vincent/factory/cognitive.py` | 16 genuinely trainable neural mechanisms (zero-init residual, gradient-verified, matched controls) explicitly separated from deterministic utilities |
| Curriculum Engine | `vincent/factory/curriculum.py` | 15 procedural domains, independent answer verifiers, OOD structural variants, counterfactual generators, `ContaminationFirewall`, lazy streaming, calibration-only scheduler |
| Failure Diagnostics | `vincent/factory/diagnostics.py` | 11 diagnostic failure modes using hint/distractor/counterfactual interventions (`causal_proof_claimed=False`) |
| Universal Evaluator | `vincent/factory/evaluator.py` | 12-axis scientific evaluator, sealed panels, Wilson 95% CI, exact McNemar paired tests, anti-arbitrary-score guard |
| Progressive Expansion | `vincent/factory/expansion.py` | Function-preserving residual/cognitive/depth/FFN-width expansion, AdamW moment migration, spectral utilization diagnostics, immutable parent + rollback |
| Knowledge Acquisition | `vincent/factory/knowledge.py` | Audits Vincent's 29-dataset `frontier_dataset_registry.json` fail-closed (0 auto-admitted), quality/dedup/contamination filtering, lazy streaming, trading-first gating |
| Unified Orchestration | `vincent/factory/orchestrator.py` | Reuses Vincent's canonical `mode_contract.scope` (`fast`/`adaptive`/`full`) and `NativeUnifiedBridge` (`Unified` + `snapshot`), atomic SHA-256 checkpointing & exact continuation |
| Bounded Search | `vincent/factory/search.py` | Budget-aware candidate screening, calibration early rejection, Holm-Bonferroni multiple-comparison control, JSONL deduplication ledger, efficiency metrics |
| Autonomous Loop | `vincent/factory/loop.py` | 12-step scientific improvement loop + independent review `CandidateRegistry` (`auto_promoted=False`) |
| CLI & Demo | `vincent/factory/cli.py`, `vincent/factory/demo.py` | Unified CLI + full 12-requirement synthetic CPU demonstration |

## Quick CLI Commands

```bash
python -m vincent.factory.cli inspect-registry
python -m vincent.factory.cli list-modules
python -m vincent.factory.cli audit-datasets
python -m vincent.factory.cli estimate-arch --template vincent-native-expanded-1p2b
python -m vincent.factory.cli generate-tasks --domain trading --count 5 --complexity 2
python -m vincent.factory.cli demo --budget configs/factory_budget.json
```

## Non-Negotiable Safety & Resource Policies

- Authorized free CPU only (`VINCENT_CPU_PROFILE=github-public` on public GitHub Actions; `4 GiB` bounded default locally).
- Zero GPU, zero paid compute, zero external LLM APIs, zero production deployments (`vercel.json` disabled).
- Zero private checkpoint exposure and zero mutation of immutable parent checkpoints.
- Zero automatic dataset admission and zero automatic promotion into canonical models.
