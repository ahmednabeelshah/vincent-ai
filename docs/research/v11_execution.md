# Vincent V11 execution

The reviewed job reads an immutable Vincent-native parent and offline inputs from a private volume. It runs on an explicit CPU or one named CUDA accelerator. The notebook entrypoint is `notebooks/54_vincent_v11_execution.py`. It does not submit provider jobs. Deployment must pin the Git commit and plan SHA-256 in the existing Vincent executor, verify Free Edition and workspace identity, and reserve a single-writer lease for the exact journal root. Keep provider retries disabled until any prior attempt is reconciled.

## Reviewed inputs

The plan is a JSON object with these fields. A plan identifies one experiment and one treatment. Use independent namespaces for matched controls.

| Field | Value |
|---|---|
| `schema` | `vincent-v11-reviewed-job-v1` |
| `experiment_id`, `journal_root` | Short lowercase ID and a new `/Volumes/…/v11-<ID>` directory |
| `parent` | Private `path` and `manifest_sha256` of the original standalone or expanded checkpoint |
| `device`, `gpu_name` | Explicit `cpu` or `cuda`. CUDA additionally pins the exact device name |
| `distillation` | Keyword arguments for `V11DistillationConfig`, including an explicit seed and a global step target |
| `teachers` | Reviewed sibling JSON filenames and full-file SHA-256 values. Independent provenance and permitted usage must be retained with the approved plan |
| `invocation_seconds`, `reserve_seconds` | Cooperative deadline and final checkpoint reserve. The provider still enforces its outer wall-clock limit |
| `memory_cap_gib`, `checkpoint_max_bytes`, `checkpoint_every` | Training memory estimate ceiling, strict per-snapshot serialization ceiling and step cadence |
| `training_journal`, `evaluation_journal` | Each has `max_bytes` and `max_attempts`, sized for completed and interrupted writes |
| `evaluation` | Reviewed sibling benchmark JSON `file`, `sha256` and `max_new_tokens`. Task objects use the V11 benchmark `id`, `domain`, `prompt`, and `spec` schema |

AI Studio can supply `vincent-v11-offline-teacher-v1` objects containing `spec`, `samples` and `artifact_sha256` from the V11 distillation dataclasses. JSON token-map keys are decimal IDs, optional byte-map values are hex strings and distributions use `token_ids` and `probs`. The plan's whole-file checksum additionally binds the maps, teacher parameters and expected-answer fields. All 29 external datasets remain unadmitted. Card metadata and an artifact flag do not confer permission to train.

Claude's refined core connects through `V11UnifiedTrainer.fit`, `save_resume_checkpoint`, `read_resume_state` and the existing benchmark scorer. Keep the global schedule and per-step sampling stable across invocations. The training identity binds the reviewed plan, fused split hashes, tokenizer, device, PyTorch version, accelerator and autocast. Changes in source or recipe require a separate reviewed plan and experiment namespace. The current runtime assumes one driver and one device. Cross-device exact training continuation requires its own validation.

## Stages and recovery

- `preflight` verifies the parent, offline inputs, splits, training-size estimate and device. The preflight receipt reports that separate provider admission still needs verification.
- `train` starts at the newest complete optimizer snapshot, or at step zero for a new experiment. A committed final step is reusable. Snapshots preserve student tensors, optimizer, projector/auxiliary state, global step and CPU/CUDA RNG. No completed snapshot is replaced. An interrupted invocation can lose the work since its last committed step.
- `evaluate` requires a final snapshot and loads only its student into the validated architecture for inference. It scores missing task IDs, retains bounded per-item results, and can recover at the next missing task. The job reports candidate benchmark measurements. Scientific matched controls, retention, comparative analysis, and acceptance remain with the reviewed evaluation plan.
- Payloads and receipts are checked before publishing a completion directory. Incomplete attempts count against the logical cap and remain visible for investigation. Corrupt committed records fail validation. Journal basenames, plan pins, checkpoints and provider run IDs provide a stable recovery trail independent of chat and temporary CI artifacts.
- The train report distinguishes modeled bytes, available driver/cgroup memory, process peak RSS, current CUDA free/total, invocation allocator peaks, logical journal bytes and elapsed time. These fields neither measure provider storage quota nor establish Free Edition availability. Runtime allowance must include model/source load, CPU checkpoint deserialization and the largest uninterruptible step, serialization and volume readback. Bound the total number of admitted invocations and keep persistent volume admission and checkpoint retention outside the notebook.

## V10 CPU recovery

`notebooks/55_vincent_v10_cached_baseline.py` reads the exact private V10 bounded-v2 cache and returns aggregate metrics only. It checks the known source and candidate manifest, the training/evaluation store identities, the fixed panel hash, six cached parity checks, cached token/text consistency, the fresh panel identity and all four saved paired controls. It loads no model weights and generates no answers. Existing final evaluation output, if present, takes precedence. The slot-1 receipt by itself proves progress, not the scores.

Use a bounded Vincent Free Edition CPU task under the existing scoped private-volume identity to retrieve these metrics. Resume the original evaluation only from the cache and candidate referenced in the [V10 recovery ledger](../results/v10_execution_reconciliation_2026-12-15.json). Final interventions, transfer and peer-audit measurements remain distinct from scoring the saved text.
