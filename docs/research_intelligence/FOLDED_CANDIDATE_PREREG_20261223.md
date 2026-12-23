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
