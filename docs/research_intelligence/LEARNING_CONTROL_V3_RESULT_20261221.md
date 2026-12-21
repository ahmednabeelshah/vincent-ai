# Learning control v3 native pilot result, 2026-12-21

Status: ONE authorized free CPU Databricks run of the v3 low memory notebook completed. Descriptive pilot only: one seed, 160 steps per arm, 64 evaluation programs. No quality claim, no promotion, no checkpoint write.

## Qualification chain (all passed before the single submission)

| Check | Result |
|---|---|
| Notebook | notebooks/research/cpu_native_learning_control_v3.py at commit 4f27608807a995d18f8a45e039c0e91bd4a16277 |
| Notebook sha256 | a895974f57de37a442ce1abcf41a5429336e13aad15a5513569b798d3ea0294f (review_file and local cmp agree) |
| Review digest | e2227bf30e5b47357b412bb50bc9c38f3b9545115089dc06693161e273c223ed (review_file, dependencies=[]) |
| Reviewed research CI | run 50850172163, event push, owner actor, success (all 6 steps incl. integrity and executor regression), found by a read only receipt workflow, comment on issue 19 |
| cpu_prepare | READY, accelerator CPU, paid_compute false, no existing job, compute_submitted false |
| Concurrent native runs | none (every registered run terminated, newest was the v1 pilot) |
| Memory and budget | free CPU workload research-cpu-v1, timeout 0, notebook budget 13500 s; the host memory is only observable inside the run, so the notebook guards (start 5 GiB free, step 1 GiB free) were the check, and they passed |
| Submission | exactly one: job 172093900781140, run 597489853552873, task run 995202375789685, request_id e2227bf30e5b47357b412bb50bc9c38f |

## Execution receipt (bounded report as returned by run_status)

* Report status NATIVE_LEARNING_CONTROL_PILOT_V3_COMPLETE, life cycle TERMINATED, result SUCCESS. cpu_only true, a10 false, paid_compute false, quota_signal false.
* Run duration 8938 s (149 min); notebook elapsed 8898.9 s of a 13500 s budget. Not truncated.
* actual_model true, source_pins_verified 68, semantic_coefficients 617,426,443, full_parameters 73,586,059, persistent_coefficients 543,840,384, peer_banks 27, expansion_blocks 56.
* optimizer_steps 320 (160 per arm, two arms), micro_bs 4 (single chunk, exact low memory step), bs 4, lr 0.0005, max_len 192, n_train 1600, eval_tasks 64 (x4 rotations), retention_n 100, seed 0.
* Parent safety: parent_unchanged true, frozen_unchanged true, trainable_restored true, in_memory_restored true, checkpoint_writes 0, remote_bytes_written 0.
* Scope: the real parent reports 73,586,059 trainable fp32 parameters (every fp32 parameter was trained, nothing was frozen). The 72.2M figure in the CI documents is the count of the random weight fixture; the real class has 1,355,776 more fp32 parameters. FP32 AdamW was unchanged.

## Memory (actual, Databricks)

| Quantity | Value |
|---|---|
| Host total memory | 16,017,836 KiB (15.28 GiB) |
| MemAvailable at start | 7,748,328 KiB (7.39 GiB), above the 5 GiB start guard |
| Peak RSS (whole job) | 4,858,298,368 bytes (4.52 GiB) |
| Peak RSS so far after arm 1 / arm 2 | 3.71 GiB (control) / 4.08 GiB (choice_aux) |
| Minimum available during run | 4,505,382,912 bytes (4.20 GiB), above the 1 GiB step guard |

The earlier projection for Databricks was about 3.9 GiB; the measured peak is 4.52 GiB, so the projection was low by about 0.6 GiB (16 percent). It fit with margin. The unmodified step (projected about 6.3 GiB) was not run on this host, so the Databricks reduction is not measured directly; the CI measurement (5.14 to 3.11 GiB) remains the controlled comparison.

## Training speed (actual, Databricks, 4 threads)

| Arm | Median step | Train seconds | First 5 steps (s) |
|---|---|---|---|
| control | 21.87 s | 3499.5 | 22.28, 21.76, 22.55, 26.76, 14.14 |
| choice_aux | 21.19 s | 3450.3 | 21.54, 20.20, 22.37, 26.31, 13.82 |

Training was 6949.8 s of the 8898.9 s; the remaining about 1949 s were checkpoint restore, the step 0 evaluation and the two final evaluations. A step is about 1.8 to 1.9 times slower than the CI runner median (11.2 to 11.8 s), which is a different machine and thread count, so it is a calibration figure and not a like for like speedup.

## Learning and retention (what the returned report contains)

* Training loss, single batch of 4 at the first and last step: control 8.0519 to 1.0813; choice_aux 8.8510 to 2.0337. Both arms fit the training distribution; single batch values are noisy and are not an evaluation.
* Paired response CE on the 64 fresh verified trace programs (4 rotations): choice_aux minus control = +0.1510 nats, i.e. the accepted repair was worse than the control on this metric.
* Retention set (100 older learning core tasks, a different family from the training programs): step 0 response CE 5.8205. choice_aux minus step 0 = -1.7763, choice_aux minus control = -0.0619. Derived absolute values: choice_aux about 4.044, control about 4.106. Both arms fell by more than 1.7 nats; nothing indicates forgetting on this metric, but because the training also teaches the response format, the fall is not proof that prior skills are preserved.
* NOT available: trace_exact, response_token_acc, letter accuracy and the paired trace_exact_gain, token_acc_gain and trace_exact_vs_step0. The run_status report is bounded and returned them as null or omitted them, and the notebook writes nothing else (in memory only), so no learning accuracy number exists for this run. Accuracy is therefore NOT reported and must not be inferred from loss.

## Claim boundary

quality_claim_allowed false and promotion_allowed false in the report. One seed, one arm pair, 64 evaluation programs. The trace metrics are teacher forced lower bounds, never the pre registered v2 generation accuracy. The only supported statements: the low memory step trains the actual parent at the full fp32 scope within about 4.5 GiB on free Databricks CPU, takes about 21.5 s per effective batch of 4, leaves the parent and checkpoints untouched, and gives a descriptive CE comparison in which the accepted repair did not beat the control on response CE.

## Next options (need a new owner authorization naming the exact request)

* A v3.1 notebook that returns the missing accuracy fields in the bounded report keys (trace_exact, token accuracy) for a rerun with the same configuration; the same job costs about 2.5 h of free CPU.
* More seeds for the control versus choice_aux comparison before any decision. Do not resubmit automatically.
