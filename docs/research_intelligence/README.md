# Vincent Research Intelligence (VRI)

Autonomous scientific invention engine for Project Vincent (`vincent/vri/`), isolated on branch `research/vincent-research-intelligence` (branched from verified VIF commit `e35f420f1ac1aae5524c54f5f199372ab179e3ec` on `research/vincent-intelligence-factory`; canonical `research/vincent-unified` at `bab6139dfe0d347875712c50a7cd6af371dcb041` untouched).

VRI uses the existing Vincent Intelligence Factory (`vincent/factory/`) as its experimental laboratory and runs with **zero external LLM API dependencies**, **free CPU only**, **immutable parent checkpoints**, and **zero automatic canonical promotion**.

## Architecture (7 Interconnected Subsystems + VIF Bridge + Autonomy)

| Subsystem | Module | Responsibility |
|---|---|---|
| Core Contracts & Budgets | `vincent/vri/contracts.py` | Versioned schema (`vincent-research-intelligence-v1`), fail-closed `VRIBudget`, `OperatingMode`, `EpistemicStatus`, `ScientificHypothesis`, `InventionCandidate`, `VerificationVerdict` |
| A. Scientific Reasoning | `vincent/vri/reasoning.py` | Evidence analysis, competing falsifiable hypotheses, correlation-vs-causal tiering, contradiction detection, unexplored-mechanism discovery, Beta-Binomial uncertainty priors |
| B. Mathematical Discovery | `vincent/vri/math_discovery.py` | Typed AST (`ExprNode`), dimensional & extreme-input numerical consistency checks, GP symbolic regression, continuous `DifferentiableMathSearch`, compiled activations, optimizer rules, memory rules, and propagation laws |
| C. Architecture Invention | `vincent/vri/arch_invention.py` | 9-primitive composable DAG grammar (`ARCH_PRIMITIVE_OPS`), graph mutation, evolutionary discovery, zero-init `InventedNeuralModule`, FLOP/RAM/storage/parameter estimation (no arbitrary cap), 27-bank / 56-block `VincentNativeLM` compatibility |
| D. Algorithm Synthesis | `vincent/vri/synthesis.py` | Operator-allowlisted `TypedAlgorithmIR`, auditable Python emission, static AST safety audit, CPU sandbox behavioral/gradient/stability testing, parameter-matched controls |
| E. Research Memory | `vincent/vri/memory.py` | Atomic durable JSON storage (`research_memory.json`), SHA-256 experiment deduplication, negative-result preservation, lineage, cumulative costs, rollback snapshots, audit export |
| F. Meta-Research | `vincent/vri/meta_research.py` | Adaptive hypothesis prioritization, UCB1 bandit allocator, NumPy RBF GP-BO (Expected Improvement), 2D MAP-Elites + kNN novelty search, outcome-driven strategy adaptation, `FixedSearchControl` & `RandomSearchControl` |
| G. Independent Verification | `vincent/vri/verification.py` | Multi-seed validation, matched/random/fixed controls, Wilson 95% CIs, paired bootstrap 95% CIs, McNemar exact p-values, Holm-Bonferroni correction, retention/stability/reproducibility/contamination checks |
| VIF Bridge & 15-Step Loop | `vincent/vri/vif_bridge.py` | Versioned `VIFLaboratoryBridge` (`vri-vif-contract-v1`) and `IntegratedVRIPipeline` executing all 15 integrated VRI↔VIF steps |
| Progressive Autonomy | `vincent/vri/autonomy.py` | `VRIAutonomyController` (`assisted`, `autonomous`, `adaptive`), atomic SHA-256 session checkpointing, exact interruption/continuation, rollback, independent audit, fail-closed `SchedulerEntryPoint` |
| Demo & CLI | `vincent/vri/demo.py`, `vincent/vri/cli.py` | Public synthetic end-to-end demonstration and CLI (`inspect`, `discover-math`, `invent-arch`, `demo`) |

## Quick CLI Commands

```bash
python -m vincent.vri.cli inspect
python -m vincent.vri.cli discover-math --role activation --differentiable
python -m vincent.vri.cli invent-arch --d-model 48 --generations 3
python -m vincent.vri.cli demo --budget configs/vri_budget.json
```

## Scientific & Safety Boundaries

- **Novelty != improvement:** Every synthesized mechanism carries `novelty_implies_improvement=False` and must clear multi-seed held-out, retention, stability, and statistical gates.
- **Synthetic != frontier creativity:** Public synthetic demonstrations verify infrastructure integrity and bounded invention mechanics; they do not claim frontier scientific creativity or actual 617.43M checkpoint improvement.
- **No indefinite scheduling:** `SchedulerEntryPoint` refuses `indefinite=True` until independent human validation approves unattended recurring execution.
- **Trading-first policy preserved:** Trading intelligence remains Vincent's first specialization (`configs/vri_config.json`).
