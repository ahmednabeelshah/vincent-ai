# Native learning control v3.1: result (2026-12-22)

Verdict: the run completed and the reporting is complete (83 of 83 required metrics, 100 percent), but this is NOT an intelligence gain claim. Trace imitation (teacher forced reasoning token accuracy) rose from 7.8 percent to about 72 to 76 percent. End to end exact generation stayed at 0, answer letter accuracy did not meaningfully move, and the repair arm did not beat the matched control. quality_claim_allowed=false and promotion_allowed=false stay in force.

## Receipt (one authorized submission, no retries)

- commit aebb27049df513694f2f67a9a906482c29cacd74, notebooks/research/cpu_native_learning_control_v31.py, digest 63265235c4a9582cfaadd23f4159b4197411680873561512fc5ba5c63db09a73, reviewed CI 50941141096.
- job 212562168185174, run 353650053456587, task run 900482016432738. TERMINATED / SUCCESS, free CPU, a10 false, paid compute false, no GPU. report_status NATIVE_LEARNING_CONTROL_PILOT_V31_COMPLETE.
- Wall 8,878 s (2.47 h) of the 13,500 s budget; in notebook elapsed 8,836.6 s. Evidence fixture: tests/fixtures/learning_control_v31_observed.json; tests: tests/test_learning_control_v31_results.py.

## Reporting verification

All 83 paths of report.required_paths() came back as numbers, report.missing_after_bounded is empty, learning_report is {version 2, states 3, complete 1}, and every delta equals its two states recomputed (tolerance 1e-3). As predicted, learning_*.trace_* and string fields were dropped by the pipeline (progress_tail is all null) and the nested result.arms.*.final values are null by the depth rule; the same numbers are carried by dev_* and retention_*.

## Results (seed 0, 160 steps per arm, 64 eval tasks of which 60 scored, 256 dev examples, 98 scored retention tasks)

Reasoning (dev, teacher forced token accuracy; loss is trace response cross entropy):

| state | token accuracy | loss | exact generation | letter acc | letter nll | tasks with right letter |
|---|---|---|---|---|---|---|
| step0 (untrained parent) | 0.0780 | 7.6428 | 0 | 0.2417 | 1.5989 | 15 of 60 |
| control | 0.7606 | 0.7339 | 0 | 0.2458 | 1.4454 | 15 of 60 |
| repair (choice_aux) | 0.7248 | 0.8849 | 0 | 0.2625 | 1.4248 | 16 of 60 |

Retention (98 tasks):

| state | token accuracy | loss | exact (tasks) |
|---|---|---|---|
| step0 | 0.2117 | 5.8205 | 0.0204 (2) |
| control | 0.2384 | 4.1061 | 0 (0) |
| repair | 0.2377 | 4.0442 | 0 (0) |

Repair minus control: dev token accuracy -0.0358, dev loss +0.151 (worse), letter acc +0.0167 (one task), letter nll -0.0206, retention loss -0.0619, retention token accuracy -0.0008. Training loss first to last: control 8.05 to 1.08, repair 8.85 to 2.03.

## What is and is not established

1. Established: both arms learn the trace format. Dev reasoning token accuracy rose by +0.683 (control) and +0.647 (repair) and dev loss fell by 6.9 and 6.8 over 160 steps. Retention loss also fell (-1.71 and -1.78) and retention token accuracy rose by about +0.026.
2. Not established: generation. Exact generation of a whole response is 0 in all three states on dev and 0 of 98 retention tasks after training (it was 2 of 98 before training, so both arms lost those two). Token accuracy under teacher forcing is not end to end ability.
3. Not established: answer correctness. Letter accuracy moved by +0.004 (control) and +0.021 (repair), which is 0 and 1 task of 60. That is within noise for one seed.
4. Not established: repair advantage. The repair arm is worse on the primary reasoning metric (token accuracy and loss), nominally better on letter metrics and retention loss by amounts that are one task or small cross entropy differences. One seed and 60 tasks cannot separate this from noise. No claim that choice_aux helps.
5. Retention is a mixed signal: cross entropy and token accuracy improved against the untrained parent, exact retention fell from 2 tasks to 0.

## Memory, runtime, safety

- Peak RSS 5,035,347,968 B (4.69 GiB) of 15.28 GiB; minimum available 3.32 GiB, last available 3.52 GiB. The v2 native pilot that held at LOAD is now fully passed by the low memory path.
- 320 optimizer steps (160 per arm), median step 21.5 s (control) and 21.37 s (repair), train 3,450 s and 3,436 s. 73,586,059 trainable parameters of 617,426,443 semantic coefficients, 27 banks, 56 blocks, 4 threads, 69 source pins verified.
- checkpoint_writes 0, remote_bytes_written 0, parent_unchanged true, frozen_unchanged true, no promotion, no GPU, no paid compute.

## Next steps (not started, each needs its own authorization)

More seeds and a larger scored task set before any repair claim; a generation metric that does not rely on teacher forcing; a recipe change aimed at exact generation (the notebooks stop at 160 steps); reuse this report schema unchanged.
