# Four-Source Neural Weight Migration Guide (2026-12-26)

## Locked Architecture & Invariants

Approved source repositories and pinned Hugging Face revisions:

| Source Model | Hugging Face Repository | Pinned Revision | License Notice |
| :--- | :--- | :--- | :--- |
| DeepSeek V4.1 Flash 1214 | `deepseek-ai/DeepSeek-V4.1-Flash-1214` | `8108c1f477ea07125394e8be834696f6f9b13cfe` | MIT (standard notice) |
| GLM-5.3 | `zai-org/GLM-5.3` | `ba32f8c19c8738e2c57c71798c601d477a7bf844` | Custom (retain notice, review thresholds) |
| Kimi K3.1 Pro | `moonshotai/Kimi-K3.1-Pro` | `c51ef0766d2cef8b78c972f97710245f9866c939` | Custom (retain notice, review thresholds) |
| Qwen4-35B-A3B | `Qwen/Qwen4-35B-A3B` | `c93e56b88723044caa5fb44d752795e41f7a0cc8` | Apache-2.0 (standard notice) |

Locked coefficient and topology invariants:

- Total semantic coefficients: `617,426,443`
- Trainable parameters: `73,586,059`
- Frozen peer weights: `543,840,384`
- Quantization scale metadata: `177,957`
- Physical state elements: `617,604,400`
- Tensors: `645`
- Primary bank slots: `27` (1 preserved GLM-5.3 slot, 26 replaced slots)
- Expansion blocks: `56` (rebound under unique `slot_id` with approved `repo`/`revision`)
- Immutable parent manifest SHA-256: `bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661`

## Migration Coverage Report

| Component | Status | Notes |
| :--- | :--- | :--- |
| Slot `(0, 6)` DeepSeek V4.1 Flash 1214 | Live-verified anchor (run `982547185716019`) | `layers.24.attn_norm.weight` + `wq_b` rows `[2112:2240]` & `[2240:2368]` (332,800 source coeffs) |
| Slot `(1, 1)` Qwen4-35B-A3B | Live-verified anchor (run `982547185716019`) | `linear_attn.out_proj.weight` layers 0/1/2 rows `[0:128]`, `[128:256]`, `[256:384]` (1,572,864 source coeffs) |
| GLM-5.3 slot (1 slot) | Preserved unchanged | Matches pinned revision `ba32f8c19c8738e2c57c71798c601d477a7bf844` |
| Remaining 24 slots + 56 expansion blocks | Implemented in `vincent/four_source_migration/mapping.py` | Dynamic disjoint HF range allocator (`DisjointSliceAllocator`), zero duplication/padding |
| Quantization codecs | Pure-stdlib implemented | `BF16`, `F16`, `F32`, `F64`, `F8_E4M3`/`F8_E4M3FN` + block scales (`F8_E8M0`/`F32`/`BF16`/`F16`), `MXFP4` (`E2M1` low-nibble-first + `E8M0` group-32), per-channel symmetric `I8` |
| Torch-free Databricks executor support | Implemented | Pure Python 3 stdlib; zero `torch`/`numpy` dependency required for extraction/staging/publication |
| Decoupled extraction vs publication | Implemented | Phase A (`extract_to_stage`) writes only to `STAGE_DIR`; Phase B (`assemble_and_publish`) runs under dedicated writer identity |
| Routing, `slot_id`, provenance repair | Implemented | `repair_config_for_four_sources()` assigns unique `slot_id` per bank, rebinds all 56 expansions, rewrites `provenance_manifest.json` |
| Transactional commit, verify, rollback | Implemented | Temp dir + `os.fsync` + readback verify + atomic `os.replace`; `rollback_candidate()` guards promoted checkpoints |
| Native PyTorch validation | Optional adapter ready | `run_native_torch_validation()` runs forward/gradient/count checks when `torch` is installed; reports `TORCH_UNAVAILABLE` otherwise |

## Required Scoped Storage Permissions

For the authorized Databricks **writer identity** executing Phase B (`publish_only`):

- `READ_VOLUME` on `/Volumes/workspace/default/vincent_parent_readonly` (parent remains strictly read-only)
- `READ_VOLUME`, `WRITE_VOLUME` on `/Volumes/workspace/default/vincent_checkpoint_sync` (isolated candidate output only)
- `USE_CATALOG` on `workspace`
- `USE_SCHEMA` on `default`

No permission escalation on the read-only extraction executor is required.

## Exact Execution & Publication Instructions (for ChatGPT)

Notebook path: `notebooks/research/cpu_four_source_migration_complete.py`

1. **Dry-run structural plan (0 downloads, 0 writes):**
   Set widget `mode = dry_run_plan` (CPU only, INR 0).
2. **Phase A — Extract and stage (read-only executor, local ephemeral disk):**
   Set widget `mode = extract_only`, `stage_dir = /local_disk0/tmp/vincent_four_source_stage`, `byte_budget = 268435456`.
   Verifies parent SHA-256, extracts genuine disjoint slices from the 4 pinned HF revisions, writes `stage_manifest.json` + per-slot `overlay_L<l>_P<s>.safetensors`.
3. **Phase B — Assemble and publish (dedicated checkpoint-sync writer identity):**
   Set widget `mode = publish_only`, `stage_dir = /local_disk0/tmp/vincent_four_source_stage`, `publish_dir = /Volumes/workspace/default/vincent_checkpoint_sync/candidate-four-source-<run-id>`.
   Streams parent shards + staged overlays into a temp directory, rewrites `config.json`/`model.safetensors.index.json`/`provenance_manifest.json`/`migration_receipt.json`, verifies SHA-256 + counts + four-source exclusivity, and commits atomically via `os.replace`.
4. **Independent verification & optional PyTorch native checks:**
   Run `mode = verify_only` (stdlib) and, in a PyTorch CPU environment, call `vincent.four_source_migration.run_native_torch_validation(publish_dir)` plus `scripts/vincent_four_bank_gate.py`.
5. **Rollback (if any gate fails):**
   Run `mode = rollback` with `publish_dir` pointing to the unpromoted candidate.

## Remaining Blockers

1. **Live Databricks execution of the 24 remaining slots**: requires ChatGPT to execute the reviewed notebook with network egress to Hugging Face (`huggingface.co`).
2. **Write permission to `/Volumes/workspace/default/vincent_checkpoint_sync`**: previous run `982547185716019` hit `PermissionError (EACCES)`; Phase B must run under the dedicated checkpoint-sync writer identity.
3. **Full PyTorch native inference/training/intelligence regression**: requires a PyTorch-enabled CPU environment (current Databricks executor lacks `torch`).
4. **Commercial license review**: retain custom license notices for `zai-org/GLM-5.3` and `moonshotai/Kimi-K3.1-Pro` before any commercial deployment.
