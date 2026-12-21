# Low memory exact training step and notebook v3 (2026-12-21)

Branch: research/native-learning-control-20261221. Status: VERIFIED on free GitHub CPU, notebook PREPARED, NOT SUBMITTED. No Databricks execution is running, queued or authorized.

Scope of the evidence: a random weight full size fixture (the real VincentNativeLM class with all 27 banks and 56 expansion blocks, 518,578,176 int8 plus 72,230,283 trainable fp32 coefficients). It proves memory and numerical equivalence of the training step. It says nothing about learning quality on the actual parent (actual_model false everywhere).

## Why v3

The v1 pilot held at LOAD and v2 was found not submittable: a batch 4, 192 token fp32 step peaks at about 5.5 GiB locally (about 6.3 GiB projected on the Databricks host) against about 6 GiB recorded available. The 12 GiB (v1) and 7 GiB (v2) start guards both exceed what the host has. v3 removes the memory bottleneck instead of shrinking the recipe.

## Verified bottleneck (not assumed)

Measured with torch saved_tensors_hooks on the full size fixture, batch 4, sequence 192, unique storages saved for backward:

| mode | dequantized frozen weights (fp32) | everything else | total |
|---|---|---|---|
| off (unmodified step) | 1.9319 GiB in 129 tensors | 1.1864 GiB | 3.1183 GiB |
| recompute | 0.0002 GiB (10 small coincident tensors) | 1.1864 GiB | 1.1866 GiB |
| checkpoint | 0 | 0.0521 GiB | 0.0521 GiB |

So 62 percent of what autograd holds is the fp32 copy of frozen int8 weights that the forward pass dequantizes on every call. The activations are not the problem.

## What was built (reuse, no duplicate machinery)

* vincent/learning_control/lowmem.py. Reuses dequantize_int8_per_channel (alignment_and_compression.py), the SiTU activation (kimi_situ_expansion.py), the block classes and the non-reentrant torch.utils.checkpoint pattern already used in vincent/training/tinylm.py, and subclasses ControlTrainer so AdamW (weight decay 0.01), the cosine schedule with warmup 50, clip 1.0, losses and rotations are inherited, not re-implemented.
* Int8Linear: an autograd.Function that saves only references to the int8 buffer and its scale and re-dequantizes in backward (the weight is frozen, so no input is saved). Forward and backward are bitwise identical to the original math.
* Block coverage: HeterogeneousPeerBranch (swiglu_expert, matrix_proj, norm_spectral), LinearSliceBranch and SiTUBranch. An unknown block class fails closed (ValueError), it is never silently skipped.
* enable and disable are instance level forward overrides: idempotent, state_dict untouched, the model is left exactly as found (tested).
* LowMemTrainer(micro_bs, aux_mode, branch_mode): gradient accumulation with exact weights (token cross entropy by valid token count, choice loss by row count, router aux loss using the global top 1 fraction from one extra no grad pass, skipped when there is a single chunk because the local value is then already exact). aux_mode local is an approximation (relative gradient error about 1e-4) and is not the default. PCGrad is rejected.
* control.py got one refactor only: the full batch loss and backward moved into ControlTrainer._backward so the low memory trainer can override it. Existing tests still pass.
* native_job.py: micro_bs in the config selects LowMemTrainer, records step_seconds_first5, step_seconds_median and peak_rss_gib_so_far per arm and always disables the override in a finally block.

## Verification (free GitHub CPU, workflow vincent-learning-control-lowmem.yml)

CI run 50845674041 at commit 74d73451ec666d892a7bdb9120576199754062ca: tests success, fullsize success. Contracts run 50845673661: success (all learning control, scope and low memory tests). Runner: 4 CPUs, 15983 MB RAM, AMD EPYC 9V74, torch 2.11.0+cpu, 2 torch threads. Full numbers are in experiments/learning_control/results/lowmem_verification_20261221.json.

Parity against the unmodified full batch step on the same weights and batch (batch 4, sequence 192):

| micro | aux | branch | loss abs diff | grad rel L2 | grad max abs diff | param max abs diff after AdamW step |
|---|---|---|---|---|---|---|
| 1 | exact | recompute | 1.19e-07 | 5.74e-08 | 5.59e-09 | 6.33e-08 |
| 2 | exact | recompute | 4.77e-07 | 9.25e-08 | 5.96e-08 | 5.59e-08 |
| 2 | exact | checkpoint | 4.77e-07 | 9.25e-08 | 5.96e-08 | 5.59e-08 |
| 2 | local | recompute | 2.93e-05 | 1.07e-04 | 4.15e-05 | 1.98e-05 |

These are float32 rounding level. With micro_bs equal to the batch (a single chunk) loss, gradients and parameters after the step are bitwise identical (unit tests, including the expanded stand-in with all block classes and a full run_job comparison).

Peak process RSS and step time, batch 4, sequence 192, fresh process each:

| variant | CI peak RSS GiB | CI step s | local peak RSS GiB | local step s |
|---|---|---|---|---|
| unmodified | 5.14 | 11.1 to 11.5 | 5.08 | 5.4 to 5.9 |
| recompute, micro 4 (recommended) | 3.11 | 11.8 to 12.2 | 3.03 | 5.5 to 5.8 |
| recompute, micro 2 | 2.87 | 18.8 to 20.2 | 2.82 | 9.0 to 9.9 |
| recompute, micro 1 | 2.58 | 25.1 to 25.4 | 2.51 | 12.4 to 12.8 |
| checkpoint, micro 4 | 2.62 | 16.3 to 16.4 | 2.57 | 10.2 |
| checkpoint, micro 2 | 2.58 | 22.9 to 24.6 | 2.69 | 11.0 to 11.8 |

Result: about 40 percent lower peak memory (about 2.0 GiB) at about 5 percent step time overhead, with the identical recipe. Model load floor is about 1.16 GiB.

## What is preserved

* The full 72.2M fp32 trainable scope (no scope reduction), the effective batch size 4, the fp32 AdamW reference, learning rate, schedule and clip.
* The original checkpoints and parent: frozen int8 buffers are never modified, the parent is read only, the job restores the trainable state and writes nothing.
* Precision is fp32 only. bf16 and autocast were not used and not validated.

## Notebook v3

notebooks/research/cpu_native_learning_control_v3.py, commit 4f27608807a995d18f8a45e039c0e91bd4a16277, sha256 a895974f57de37a442ce1abcf41a5429336e13aad15a5513569b798d3ea0294f, 68 source pins (adds lowmem.py and kimi_situ_expansion.py to the v1 pins, control.py and native_job.py pins updated). Config: seed 0, 160 steps per arm, batch 4, max_len 192, lr 0.0005, n_train 1600, eval 64, retention 100, micro_bs 4, aux_mode exact, branch_mode recompute, start guard 5 GiB, step guard 1 GiB, final evaluation reserve 1800 s, budget 13500 s. Records node memory facts and the guard message. Request record: LEARNING_CONTROL_DATABRICKS_REQUEST_V3_20261221.json (all submission flags false).

Projected, NOT measured on Databricks: peak about 3.9 GiB (local peak plus the 0.85 GiB offset) against about 6 GiB available, step time about 23.4 s central, total about 2.2 to 2.5 hours for both arms plus evaluations.

## Claim boundaries

* Random weight fixture: no statement about learning on the actual parent.
* Databricks memory is a projection. The first real v3 step will measure it. If the host has less than the start guard, the notebook HOLDs before loading anything big and records the memory facts.
* bf16 would halve some buffers but its effect on quality is unmeasured, so it is not used.

## Next steps (all need the owner)

1. Owner supplies the reviewed-research CI run id for the exact v3 notebook commit (4f276088 or its reviewed descendant). The vincent_general_review_file digest has not been computed.
2. cpu_prepare must return READY (HOLD or DENIED is never bypassed) and no other native execution may be active.
3. Fresh explicit owner authorization naming this exact v3 request. Then one submission only.
