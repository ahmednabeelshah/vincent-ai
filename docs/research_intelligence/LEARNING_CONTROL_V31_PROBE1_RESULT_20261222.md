# Learning control report probe 1: result and HOLD (2026-12-22)

Verdict: HOLD for v3.1 training. The probe showed that the bounded run report drops required accuracy fields under the v3.1 key names. The reporting mechanism was corrected (key rename), re-tested on free GitHub CPU, and the corrected v3.1 notebook and a corrected probe 2 are READY. Nothing else was submitted. v3.1 training was NOT submitted.

## Execution receipt (probe 1, one authorized submission)

- request: commit 0b20740b1d031dfe755be679b5a9f84405fa6d77, path notebooks/research/cpu_learning_control_report_probe.py, digest 9e971d9e4366502c3c95a03b7ab267c4eed2817b6edd8f597f9eff0f013c1f64, reviewed research CI run 50936438288, request_id 9e971d9e4366502c3c95a03b7ab267c4, workload research-cpu-v1, timeout 0.
- job 985911463228349, run 1033367392754187, task run 590247250062747. TERMINATED / SUCCESS, 35 s wall, task execution 8 s, cpu_only true, a10 false, paid_compute false, registration research-journal.
- report status NATIVE_LEARNING_CONTROL_REPORT_PROBE_COMPLETE, actual_model false, optimizer_steps 0, checkpoint_writes 0, remote_bytes_written 0, quality_claim_allowed false, promotion_allowed false. No GPU, no checkpoint touched. run_status works with the run id (not with the task run id).

## What survived the bounded report and what did not

Rule recovered from the returned report, reproduced exactly by a model in report.bounded_view (test against tests/fixtures/learning_control_probe1_sent.json and learning_control_probe1_observed.json):

1. Any key whose NAME contains "trace" or "token" is dropped (trace_exact, trace_token_acc, trace_letter_acc, trace_letter_ce, trace_response_ce, trace_examples, trace_tasks, trace_tasks_exact_all_rotations, retention_token_acc, response_token_acc, token_acc, token_acc_gain, trace_exact_gain, letter_acc_given_gold_trace). Whether other words are dropped is not known; probe 2 tests candidates.
2. String values are dropped (null inside lists). Lists survive, cut at 40 items. Numbers, booleans, ints, floats, negatives, 1e-9 and zeros survive.
3. Values nested 5 or more dictionary levels below the metrics dictionary become null (the v3.1 shapes are at depth 1, so unaffected).
4. Names proven to survive: loss, questions, teacher_forced_accuracy, answer_exact, generated_exact, accuracy, acc, exact, correct, hits, mean_nll, forced_choice_mean, response_exact, response_ce_delta, retention_exact, retention_response_ce, retention_tasks, step_seconds_median, train_loss_first, train_loss_last, train_seconds.

Required metric check on the probe-1 report shape:

| metric | arrived? |
|---|---|
| reasoning token accuracy, per state (trace_token_acc) | only through the alias dev_<state>.teacher_forced_accuracy |
| exact generation rate (trace_exact) | NO |
| answer letter accuracy (trace_letter_acc) | NO (only the count alias answer_exact) |
| letter CE (trace_letter_ce), examples | NO |
| retention token accuracy (retention_token_acc) | only through retention_<state>.teacher_forced_accuracy |
| retention exact, retention CE | yes |
| per arm comparisons for every trace metric and retention token accuracy (learning_delta, learning_vs_step0_*) | NO (only retention_exact and retention_response_ce) |
| train loss, step seconds, train seconds | yes |

So the v3.1 report as prepared was incomplete: HOLD.

## Correction (reporting only, training untouched)

vincent/learning_control/report.py now carries every metric under names that survived probe 1 (no "trace" or "token" in any required key):

- dev_<state>: loss, questions, teacher_forced_accuracy and accuracy (reasoning token accuracy), exact (exact generation rate), acc (answer letter accuracy), mean_nll (letter CE), generated_exact and correct (tasks exact on all rotations), answer_exact, hits.
- retention_<state>: loss, questions, teacher_forced_accuracy and accuracy (retention token accuracy), exact (retention exact), generated_exact.
- per arm comparisons: dev_delta, dev_vs_step0_control, dev_vs_step0_choice_aux (loss, accuracy, exact, acc, mean_nll) and retention_delta, retention_vs_step0_control, retention_vs_step0_choice_aux (loss, accuracy, exact). Delta direction: repair (choice_aux) minus control, or arm minus untrained parent.
- learning_<arm>.train_loss_first, train_loss_last, step_seconds_median, train_seconds.
- report.missing_after_bounded(report) returns [] only when every required path survives bounded_view; tests assert this for a real stand-in run and show that probe 1 shape fails it.

Training implementation, configuration and budget are unchanged (lowmem.py, control.py, native_job.py blob pins).

## Free GitHub CPU verification and READY

- report CI at final tip 467a16b3: run 50941228964 success (15 tests in the two new test files plus native_job and lowmem suites).
- v3.1: commit aebb27049df513694f2f67a9a906482c29cacd74, sha256 118c4f1fd221f35ba19ae11d142236ed5449fdd5dd4ae08744ec5ca0a7de062c, digest 63265235c4a9582cfaadd23f4159b4197411680873561512fc5ba5c63db09a73, reviewed research run 50941141096, cpu_prepare READY (not submitted).
- probe 2: commit 467a16b39407328583ddd3506f0b59fc01a7c4ac, sha256 77c862cefa602d62510d1e23a5009afee5c5543f93cd04e64af80d124ae1408f, digest c770953049d3a5605837401548a15f0f2363f01e9593adc41cd6d715150b38fa, reviewed research run 50941228722, cpu_prepare READY (not submitted).
- Superseded and not to be used: v3.1 commits 9c0079e0, c7cee584 (report key names that do not survive), probe commit 0b20740b (already executed).

## What probe 2 would prove

Probe 2 sends the corrected v3.1 report shape (produced by the real summarize function) plus 17 candidate names. A complete arrival of the dev_*, retention_* and delta dictionaries is the proof that every required accuracy metric survives the complete pipeline (notebook exit, run_status bounded report). Until probe 2 (or the v3.1 run itself) is returned, survival of the NEW dictionary names is predicted by the calibrated model, not yet observed. Probe 2 costs about 35 s of free CPU. Recommendation: authorize probe 2, then v3.1 training separately.
