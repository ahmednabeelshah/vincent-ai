# Vincent Research Intelligence — Phase 3: Autonomous Scientist

Isolated Phase 3 autonomous scientific research and invention platform (`vincent/scientist/`) on branch `research/vincent-autonomous-scientist`, built on top of verified VRI (`4ab070392fbcffb445f384ab2d3008d1ea7d5444`) and VIF (`e35f420f1ac1aae5524c54f5f199372ab179e3ec`) without modifying canonical `research/vincent-unified` or ChatGPT Work's active branches.

## Problems Solved from Phase 1/2 VRI Receipt (`50222921395`)

1. **Adaptive Overfitting Risk Eliminated:** Strictly separates `exploratory_dev_panel` (search/ranking) from `fresh_confirmation_panel` (minted one-time-use per cycle by `SealedVerificationAuthority`).
2. **Strong-Control Superiority & Retention Gating:** `ImmutableAcceptancePolicy` requires beating the strongest of conventional, parameter-matched, fixed-search, and random-search controls (`min_excess_over_strong_control >= 0.02`) AND preserving retention (`retention_delta >= -0.02`) across >=2 seeds with Holm-Bonferroni correction.
3. **Tamper-Resistant Acceptance Criteria:** The research controller cannot weaken or overwrite `ImmutableAcceptancePolicy` (attempts raise `PermissionError`).
4. **Beyond Fixed Templates & Fixed Primitives:** `AutonomousScientificReasoner` generates dynamic anomaly-driven, contradiction-resolving, cross-finding, and theory-revision hypotheses with Bayesian Expected Information Gain; `DynamicPrimitiveRegistry` invents and registers brand-new composite neural primitives at runtime.
5. **Honest Mathematical Novelty & Compute Engineering:** `AdvancedMathInventor` simplifies ASTs and measures functional L2 distance against predefined baselines (`predefined_equivalent` vs `trivial_recombination` vs `genuinely_distinct_candidate`); `ComputeEngineeringLab` audits and benchmarks CPU algorithms against exact references.

## Package Layout (`vincent/scientist/`)

| Module | Phase 3 Capability |
|---|---|
| `contracts.py` | `ImmutableAcceptancePolicy`, `Phase3Budget`, `WorkIntegrationEnvelope` (`vri-work-phase3-contract-v1`) |
| `knowledge.py` | `ScientificKnowledgeBase` — durable knowledge graph, repeat-failure blocking, justified replications, contradiction resolution, cross-finding synthesis, rollback |
| `reasoning.py` | `AutonomousScientificReasoner` — anomaly detection, discriminating experiments, Bayesian EIG, theory revision |
| `math_invention.py` | `AdvancedMathInventor` — algebraic simplification, functional novelty audit, 6 math discovery families |
| `arch_invention.py` | `DynamicPrimitiveRegistry` + `ExpandableArchitectureInventor` — dynamic primitive discovery, 27-bank/56-block `VincentNativeLM` compatibility, >617M scaling projection |
| `algo_engineering.py` | `ComputeEngineeringLab` — restricted-IR compute algorithm synthesis, AST audit, numerical & CPU speed/memory benchmarks |
| `strategy.py` | `AdaptiveResearchStrategyEngine` — EIG + GP-BO + UCB1 bandit + QD + failure cooldown + adaptive step budgeting + strong-control reward |
| `verification.py` | `SealedVerificationAuthority` — immutable policy enforcement, fresh one-time confirmation panels, multi-seed + Holm-Bonferroni |
| `programmes.py` | Four genuine research programmes (A: Neural Intelligence, B: Architecture Invention, C: Computational Engineering, D: >617M Expansion; trading-first) |
| `orchestrator.py` | `DurableExperimentQueue`, 15-step `AutonomousResearchOrchestrator`, `ContinuousResearchScheduler` |
| `demo.py` & `cli.py` | Mandatory Phase 3 public CPU validation & CLI |

## Quick CLI Commands

```bash
python -m vincent.scientist.cli inspect
python -m vincent.scientist.cli programmes
python -m vincent.scientist.cli benchmark-compute
python -m vincent.scientist.cli invent-math --kind stability
python -m vincent.scientist.cli validate --budget configs/phase3_scientist_budget.json
```
