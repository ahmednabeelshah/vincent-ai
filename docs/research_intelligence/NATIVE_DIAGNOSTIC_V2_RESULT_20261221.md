# Native diagnostic v2: result (2026-12-21)

Read-only, free CPU, one submission. The parent checkpoint was loaded and never modified. No training, no GPU, no paid compute, no duplicate submission.

## Provenance
- Source commit: cbd781c3f35d2fdbd0e11200f716587af30e0fa7 on research/native-powered-diagnostic-20261221 (61 source pins verified at run time).
- Reviewed-research CI run: 50752300610 (SUCCESS, supplied and independently verified by the owner).
- Review digest: 30db0168b8208ad477e507e6f5ec27b0ec7a18314a278acb18c1f0b8d45655a9. Request id 30db0168b8208ad477e507e6f5ec27b0.
- Databricks: workload research-cpu-v1, job_id 292002672761629, run_id 429261297639680, task_run_id 588754332352638. cpu_only true, a10 false, paid_compute false.
- Authorization: the owner message "I authorize exactly one read-only powered native diagnostic v2 submission once PREPARE returns READY". PREPARE returned READY, one submission was made, and the authorization is consumed. Do not resubmit.
- Terminal state: TERMINATED / SUCCESS. Report status NATIVE_POWERED_DIAGNOSTIC_COMPLETE.

## Resource use
- Elapsed 660.8 s of workload time (run wall duration 694.3 s). Peak RSS 2,310,389,760 bytes (2.15 GiB). 4 threads. 351 forward calls.
- Remote bytes written 0. Optimizer steps 0. parent_unchanged true.
- Model facts confirmed by the run: actual_model true, semantic_coefficients 617,426,443, peer_banks 27, expansion_blocks 56, persistent_coefficients 543,840,384, full_parameters 73,586,059.

## Measurement
64 Python-trace tasks (8 families x 8), each asked under 4 cyclic option rotations (256 forced-choice items). A constant-letter model scores exactly 0.25.

| Quantity | Value |
|---|---|
| forced_choice_mean | 0.2539 |
| bootstrap CI95 (unit = task) | [0.2500, 0.2617] |
| chance | 0.25 |
| evidence_above_chance (rule: lower bound > 0.25 and mean >= 0.30) | false |
| robust_all_rotations_correct | 0 of 64 |
| content_consistent_tasks | 0 of 64 |
| letter picks over 256 items | A 1, B 23, C 0, D 232 |
| per family | 0.25 in seven families; loop_even 0.2812 |
| generation probe (16 tasks, max_new 6) | exact_correct 0, format_valid 0, ended_within_limit 1 |
| self_correction_measured | false (by design) |

## Interpretation (pre-registered rule)
- The forced-choice score is indistinguishable from chance. The model picks letter D on 90.6 percent of items, regardless of content. That is the signature of a constant-letter bias, not of Python-trace reasoning. The one family above 0.25 (loop_even, 0.2812) is 9 correct of 32 against 8 expected by chance and is not significant.
- Under NATIVE_DIAGNOSTIC_V2.md the decision for "at chance" is: investigate tokenization and the training objective for code and arithmetic, not self-correction. Self-correction cannot be assessed when the first attempt carries no signal.
- Generation probe: 0 of 16 exact, 0 of 16 format valid. The report gives an empty length histogram and ended_within_limit 1; this note does not interpret those two fields further. The probe is a format check only and is not evidence about reasoning.
- Limits of this result: one checkpoint, one prompt format, 64 tasks. It says the current native model has no measurable ability on this task family under this format. It does not say the architecture cannot learn it.

## Claims
- Established: the v1 numbers (1/3, 0/3, 0/3) could not support conclusions; v2 measured chance-level behaviour with a tight CI and a strong letter bias.
- NOT claimed: any native intelligence improvement, any capability, any promotion. quality_claim_allowed false, promotion_allowed false.

## Next permitted step (needs its own owner authorization before any compute)
Design a matched, small learning control on the CPU TinyLM or a CPU copy of the native stack: same tasks, digit-atomic and Python-trace formatted targets, letter-balanced option order in training, evaluated with the same v2 scorer. Only then repeat the native diagnostic. Any checkpoint-mutating run, GPU or paid compute stays gated.
