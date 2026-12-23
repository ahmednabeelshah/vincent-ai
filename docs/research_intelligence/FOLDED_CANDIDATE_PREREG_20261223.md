# Folded native training candidate: pre-registration (2026-12-23, written before any folded segment result)

**Question.** Does the exact folded trainer reproduce the cumulative chain's learning on the actual parent, while training faster, so that the same held out quality and retention are reached in less CPU time?

**Design.** vincent/learning_control/folded_cumulative.py runs cumulative.segment unchanged except for the trainer: FoldedCampaignTrainer (branch_mode off, one fold and one unfold per optimizer step, rehearsal examples included). Own chain directory `cumulative_cpu_v1_fold_<arm>_s<seed>`; it never reads or writes the running chain's states. Parent read only. Nothing is promoted.

**Reference.** The matched control chain, seed 0, already recorded in research/cumulative/segments.jsonl: run 344063711942473 (step 0 to 250, 21.238 s per step) and run 737669299524240 (step 250 to 500, 21.114 s per step). The folded candidate repeats the control arm, seed 0, same configuration.

**Stand-in evidence before any native run.** tests/test_folded_cumulative.py: folded and chain segments give identical held out points (all p0 and p1 metrics equal to 4 decimals, both arms). Actual parent parity run 624421911137904: exact at 768 and 3,072 tokens per update.

**Pass rule per milestone (step 250, then 500).**

| check | rule |
|---|---|
| parent point | every p0 metric equal to the recorded p0 within 0.001 |
| learning | content_acc, copy_acc, derive_acc, template_acc within 0.01 of the recorded control point at the same step; tf_ce within 0.01 |
| retention | ret_ce within 0.05 of the recorded point and at most parent + 0.10 |
| integrity | COMPLETE, source verified, parent unchanged, frozen and marker unchanged, resumed from the verified step |
| speed | step_seconds reported against the recorded 21.2 s; a speed claim needs at least 2x and states that the machine may differ between jobs |
| memory | peak RSS reported against the recorded 4.70 GB |

Differences inside the tolerance are rounding: fp32 associativity changes the trajectory slightly; the recorded chain itself is one sample.

**Decision.** Both milestones pass: the folded trainer is validated on the actual model and may be used by later isolated candidates (larger batches, roadmap F2 and F3), each with its own pre-registration. Any failure: stop folded native runs, keep the chain on the recompute trainer, investigate on the stand-in. The running chain (arms cdr and control, seeds 0 and 1) is never switched mid-way.

**Scheduling.** One Databricks CPU job at a time, interleaved with the chain: parity rerun with flat per batch numbers, folded segment to 250, chain job, folded segment to 500, chain job.

## Result, milestone 1 (step 250): FAIL

Parity rerun with flat per batch numbers, actual parent, run 986995079637521 (commit fcabe318): exact, parent and frozen unchanged, parameters
restored, peak RSS 5.49 GB. Batch 4: recompute 22.93 s, folded 7.57 s per step (3.03x), gradient relative L2 1.2e-6, update 4.9e-5. Batch 16:
131.84 s and 18.04 s (7.31x), gradient 3.0e-6, update 1.4e-4.

Folded candidate, run 980896789588517 (commit beadf0d9): COMPLETE, folded=1, source verified (316 files), parent, frozen and marker unchanged,
parent vault write denied, candidate saved in its own chain directory.

| metric | recorded control (run 344063711942473) | folded | difference | rule | verdict |
|---|---|---|---|---|---|
| every p0 metric | | | 0 | within 0.001 | pass |
| content_acc | 0.3703 | 0.3689 | -0.0014 | within 0.01 | pass |
| copy_acc | 0.2746 | 0.2541 | -0.0205 | within 0.01 | FAIL |
| derive_acc | 0.1164 | 0.1415 | +0.0251 | within 0.01 | FAIL |
| template_acc | 0.9557 | 0.9525 | -0.0032 | within 0.01 | pass |
| tf_ce | 0.6084 | 0.6135 | +0.0051 | within 0.01 | pass |
| ret_ce | 3.3686 | 3.4284 | +0.0598 | within 0.05 and at most parent + 0.10 | FAIL (first part) |
| tf_acc (reported) | 0.7791 | 0.7764 | -0.0027 | | |
| format_exact (reported) | 0.5847 | 0.6048 | +0.0201 | | |
| train loss (reported) | 0.5648 | 0.5630 | -0.0018 | | |
| step_seconds | 21.238 | 7.385 | 2.88x faster | at least 2x for a speed claim | pass (different jobs, the machine may differ) |
| peak RSS | 4.70 GB | 4.81 GB | +0.11 GB | reported | |

Decision as pre-registered: folded native runs stop; the chain stays on the recompute trainer; segment 2 (commit 1b221099, CI 51283668779,
review digest a541bc61...) is prepared but will not be submitted on this pre-registration. The differences go in both directions while the
aggregate metrics agree, which is what float32 trajectory drift would look like, but that is a hypothesis: BF3
(experiments/cpu_folding_noise/PREREG.md) tests it on the stand-in, and only a separately pre-registered native noise floor run could set a
tolerance for any later folded native run.
