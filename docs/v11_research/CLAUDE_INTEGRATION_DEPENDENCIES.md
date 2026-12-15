# Integration Dependencies & Parallel Development Contract with Claude's Core V11

## 1. Branch & Non-Overwrite Boundary

- **Proposed Research Branch**: `dev/ai-studio-v11-research` (pinned base reference: `c035aa83ccd7d80a8814ee602b378b4bbe37cce9`).
- **Zero Overwrite Guarantee**: Every deliverable in this bundle resides exclusively under additive namespaces:
  - `vincent/v11_research/`
  - `configs/v11_research/`
  - `scripts/v11_research/`
  - `notebooks/v11_research/`
  - `tests/v11_research/`
  - `docs/v11_research/`
  - `requirements-v11-research.txt`, `SHA256_MANIFEST.json`, `HANDOFF.md`
- **Untouched Core Surfaces**: Does NOT modify `main`, `vincent/neural_fusion/v11_*.py` (under Claude's active hardening), active V10 experiments, executor, production `api/`, or any saved checkpoints.

## 2. Explicit Dependencies on Claude's Hardened Core V11 Modules

`vincent/v11_research/torch_v11_adapter.py` integrates cleanly with the core V11 modules via the following stable contracts:

| Core Module | Expected Interfaces Consumed by `torch_v11_adapter.py` | Integration Risk / Verification Action |
|---|---|---|
| `vincent/neural_fusion/v11_distillation.py` | `TeacherSpec`, `SparseStepDistribution`, `TeacherSample`, `TeacherArtifact`, `V11DistillationConfig`, `compute_artifact_sha256`, `fuse_multi_teacher_targets`, `evaluate_model_split` | Verify if Claude tightens `TeacherSpec` required fields (e.g., license receipt hash) — `CachedTeacherShard` already carries `verified_license_receipt_sha256` and `lineage_origin`. |
| `vincent/neural_fusion/v11_trainer.py` | `V11TrainerConfig`, `V11UnifiedTrainer` (`fit`, `load_resume_checkpoint`, `save_resume_checkpoint`, `optimizer`, `student`, `global_step`, `distill_cfg`) | Confirm `V11UnifiedTrainer` preserves resumable `.sha256.json` sidecar format after Claude's hardening. |
| `vincent/neural_fusion/vincent_native/architecture.py` | `VincentNativeLM`, `load_vincent_checkpoint`, `save_vincent_checkpoint` | Confirm checkpoint manifest key `index_sha256` matches V10 candidate `482adcf4...`. |
| `vincent/neural_fusion/vincent_native/tokenizer.py` | `VincentNeutralTokenizer` (`encode`, `decode`, `render_chat`, `encode_chat`, `id_to_bytes`, `id_to_special`, `special_to_id`, `sha256`) | `vincent/v11_research/tokenizer_alignment.py` duck-types directly against `VincentNeutralTokenizer`. |

## 3. Missing Legacy V10 Interfaces (Not Bundled in Offline Source Pack)

As documented in Pack 1, the following legacy repository files were supplied by signature reference only and could NOT be imported or executed in this offline environment:

1. `vincent/neural_fusion/vincent_native/training_and_datasets.py`: `build_29_dataset_readiness_ledger`, `load_verified_trading_corpus`, `load_pinned_validation`, `partition_pilot_rows`, `select_pilot_rows`.
2. `vincent/neural_fusion/paired_checkpoint_eval.py`: `verified_checkpoint`, `build_panels`, `batch_greedy`, `verified_generation`, `score_pairs`, `validation_ce`.
3. `vincent/neural_fusion/v10_fresh_eval.py`: `fresh_v10_tasks`, `score`.
4. `vincent/neural_fusion/v10_curriculum.py`: `training_curriculum`.
5. `vincent/neural_fusion/v10_acceptance.py`: `correctness`, `paired`, `majority_report`, `temporary_zero`.
6. `vincent/neural_fusion/v10_resume.py`: `Budget`, `Store`, `resumable_generation`.
7. `vincent/neural_fusion/native_contextual_research.py`: `capture_native_context`, `retention_loss`, `paired_exact_report`, `validated_paired_context`.
8. `vincent/neural_fusion/v10_fusion.py`: `normalize_token_string`, `shared_token_anchors`, `anchor_bridge`, `ReasoningAuxHeads`, `v10_param_groups`, `v10_loss`, `cosine_lr`.

## 4. Repository CI Verification Commands (After Extracting ZIP onto `dev/ai-studio-v11-research`)

```bash
# 1. Verify zero collisions with core modules and run additive V11 research tests
python3 -m unittest discover -s tests/v11_research -p "test_*.py" -v

# 2. Run repository CI alongside Claude's hardened V11 & legacy V10 suites (requires torch/safetensors)
python3 -m pytest -q tests/v11_research/ tests/test_v11_*.py tests/test_v10_fusion.py

# 3. Validate Databricks notebook contract & dry-run preflight
python3 scripts/v11_research/build_databricks_notebooks.py
```
