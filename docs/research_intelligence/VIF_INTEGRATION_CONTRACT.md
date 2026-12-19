# VRI ↔ VIF Versioned Integration Contract (`vri-vif-contract-v1`)

Vincent Research Intelligence (`vincent/vri/`) integrates with Vincent Intelligence Factory (`vincent/factory/`) strictly through a versioned, read-only-parent contract (`VIFLaboratoryBridge`) without modifying canonical `vincent/factory/` source code.

## 1. Contract Primitives

| Artifact | Direction | Guaranteed Fields & Invariants |
|---|---|---|
| `VIFExperimentRequest` | VRI → VIF | `contract_version="vri-vif-contract-v1"`, `request_id`, `invention_id`, `invention_name`, `hypothesis_id`, `arm_role`, `graph_spec`, `training_config`, `seeds`, `target_domain`, `retention_domains` |
| `VIFExperimentResponse` | VIF → VRI | `contract_version="vri-vif-contract-v1"`, `parent_state_digest`, `parent_immutable_verified=True`, `function_preserved_at_step0`, `max_abs_step0_logit_diff`, `added_parameters`, `reproducibility_verified`, `contamination_free`, `eval_reports_by_seed`, `train_receipts_by_seed`, `pre_rejection_reasons`, `wall_seconds`, `tokens_processed`, `peak_rss_bytes` |
| `SealedEvaluationPanel` | VIF Evaluator | Created prior to train-split task generation; `assert_not_in_sealed_panels()` fails closed on any exact or semantic overlap |
| `ReviewCandidateEntry` | VRI → VIF `CandidateRegistry` | Always registered with `auto_promoted=False` and `requires_independent_review=True` |

## 2. 15-Step Integrated Scientific Loop (`IntegratedVRIPipeline.run_15_step_cycle`)

1. Evaluate current baseline model on sealed held-out & retention panels (`VIFLaboratoryBridge.evaluate_model`).
2. Run calibration diagnostic probes (`VIFLaboratoryBridge.diagnose_model`) and identify measurable capability weakness.
3. Generate multiple competing falsifiable hypotheses with uncertainty and competing explanations (`ScientificReasoningEngine`).
4. Invent genuinely new candidate mechanisms (`MathDiscoveryEngine` + `ArchitectureInventionEngine` + `MetaResearchEngine`).
5. Lower to `TypedAlgorithmIR`, audit AST safety, validate in CPU sandbox, and synthesize parameter-matched controls (`AlgorithmSynthesisEngine`).
6. Attach validated zero-init candidates onto isolated parent clones inside VIF (`VIFLaboratoryBridge.execute_experiment`).
7. Generate firewall-checked train-only tasks + retention replay tasks via VIF `CurriculumEngine`.
8. Execute bounded multi-seed CPU experiments via VIF `UnifiedTrainingOrchestrator`.
9. Compare against conventional unexpanded, parameter-matched residual, fixed-search, and random-search controls.
10. Verify multi-seed generalization, retention, stability, reproducibility, Wilson/bootstrap CIs, and Holm-Bonferroni p-values (`IndependentVerificationEngine`).
11. Update durable `ResearchMemory` (deduplicating runs and preserving all negative results).
12. Update `MetaResearchEngine` (UCB1 bandit, RBF GP-BO, MAP-Elites archive) from experimental evidence.
13. Register qualified candidates in VIF `CandidateRegistry` as `review_ready` (`auto_promoted=False`).
14. Generate the subsequent falsifiable research hypothesis from post-cycle evidence.
15. Repeat within `VRIBudget` limits under `VRIAutonomyController` with atomic SHA-256 checkpoints for interruption, exact continuation, and rollback.

## 3. Native 27-Bank / 56-Block Compatibility

`ArchitectureInventionEngine.verify_native_27bank_56block_compatibility()` attaches any `InventedNeuralModule` onto a 27-peer / 56-block `VincentNativeLM` via VIF's `ArchitectureCompiler.attach_to_native()` pre-`lm_head` hook, asserts `max_abs_logit_diff <= 1e-6`, and detaches cleanly without altering `vincent/neural_fusion/vincent_native/architecture.py`.
