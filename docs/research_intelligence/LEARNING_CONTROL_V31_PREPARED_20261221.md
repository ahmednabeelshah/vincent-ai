# Learning control v3.1: reporting fix, prepared and NOT submitted (2026-12-22)

Status: PREPARED. Two read-only admissions returned READY. Nothing was submitted to Databricks. Any submission needs a fresh explicit owner authorization naming the exact request (the earlier authorization for one exact v3 submission is consumed).

## 1. Were the missing accuracy metrics recoverable from existing outputs?

No. Recovery is impossible without retraining. Evidence:

- The v3 notebook runs the training in a child process with stdout and stderr sent to DEVNULL. The child writes receipt.json to a temporary directory that is deleted when the notebook ends. Nothing is written to a volume, a table or a file.
- The only output that left the cluster is the notebook exit JSON, as returned by the run_status bounded report (job 172093900781140, run 597489853552873, task run 995202375789685).
- That bounded report kept the numbers it kept (training loss, step time, memory, paired response_ce_delta, retention CE deltas) and dropped everything else: all strings (lists of strings came back as nulls), result.step0.trace, result.arms.*.final.trace (where trace_exact, response_token_acc and the letter metrics lived), retention response_token_acc, and from the paired summary the fields trace_exact_gain, token_acc_gain and trace_exact_vs_step0.
- The trained weights were restored in memory and never saved (checkpoint_writes 0, remote_bytes_written 0 by design), so the accuracy cannot be recomputed from a checkpoint either.
- No other tool returns run output. The server side sanitizer source is not in this repository, so its exact rules are unknown.

Therefore the v3 accuracy numbers do not exist anywhere. v3 results stay as reported (losses, cross entropies, deltas, memory, speed) and the accuracy fields stay "not available".

## 2. What changed (reporting only)

New module vincent/learning_control/report.py:

- retention_full: same cross entropy and token accuracy as learning_core teacher_forced plus response_exact (share of retention tasks whose whole response is reproduced).
- summarize(receipt): builds SHALLOW dictionaries (depth 2) of plain finite numbers and booleans, no strings, no lists, with the same values repeated under several stable names so they survive a bounded report whatever its rules are:
  - learning_step0, learning_control, learning_choice_aux: trace_response_ce, trace_token_acc, trace_exact, trace_letter_acc, trace_letter_ce, trace_examples, trace_tasks, trace_tasks_exact_all_rotations, retention_response_ce, retention_token_acc, retention_exact, retention_tasks, and for the two arms train_loss_first, train_loss_last, step_seconds_median, train_seconds.
  - dev_<state> and retention_<state> alias dictionaries using key names earlier bounded reports are known to have kept (loss, questions, teacher_forced_accuracy, answer_exact, generated_exact).
  - Per arm comparisons: learning_delta (repair minus control), learning_vs_step0_control and learning_vs_step0_choice_aux (arm minus untrained parent), each for all eight metrics.
  - learning_report {version, states, complete}.
- missing(report) lists any absent path; the notebook records report_complete.
- Training implementation is untouched: lowmem.py, control.py and native_job.py are pinned by git blob sha1 in tests and in the notebook (2baf2212..., e8042cff..., 88f4776e...). The v3.1 CFG equals the v3 CFG (micro_bs 4, recompute, exact aux, 160 steps per arm, bs 4, lr 0.0005, 1600 train, 64 eval tasks, 100 retention tasks, budget 13500 s).

Reasoning accuracy and exact generation, precisely:
- reasoning accuracy: trace_token_acc (teacher forced token accuracy on the verified Python trace) and trace_letter_acc (answer letter given the gold trace), plus per task exact over all rotations.
- exact generation: trace_exact, the rate at which the greedy decode reproduces the gold response. A greedy decode equals the gold response if and only if the teacher forced argmax is right at every response position, so one forward pass per example gives the exact rate. A CI test proves this equivalence with a prefix memorizer model and a real greedy decode loop. It is a lower bound of end to end generation accuracy (a wrong trace can still end in the right letter) and is not the pre registered v2 accuracy.
- retention accuracy: retention_token_acc and retention_exact on 100 older learning core tasks, per state.

Known limit: the bounded report rules are unknown, so survival of every field cannot be proven offline. Mitigation: redundant flat encodings plus a no-model probe notebook (section 4) that shows what survives before the 2.5 h run is spent.

## 3. Tests and free GitHub Actions CPU verification

- tests/test_learning_control_report.py (7 tests): training implementation unchanged (blob pins), complete flat numeric JSON safe report from the real run_job on the stand-in model, values equal the receipt and paired_summary, truncated receipts flagged incomplete, shape check rejects strings, lists, NaN and nesting, retention_full parity and oracle, exact generation equivalence.
- tests/test_learning_control_v31_notebooks.py (4 tests): notebook pins equal repository blobs, configuration equals v3, fails closed outside the private job and the child uses the complete report, probe emits exactly the synthetic report and touches nothing.
- Workflow .github/workflows/vincent-learning-control-report.yml runs these together with the existing native_job and lowmem tests on ubuntu-24.04 CPU. Green runs: 50936056791 (commit aa9f6865, reporting module), 50936438429 (commit 0b20740b), 50936995203 (commit 2ac3074f, final tip with all 11 new tests plus existing suites). Receipt comments are on issue 19; the lookup is the comment from .github/workflows/vincent-learning-control-v31-receipt.yml.
- An earlier push of the v3.1 notebook (commit 9c0079e0) carried a transcription error in the source pin check; its reviewed research run 50936683969 failed the integrity check as designed. It was superseded by commit c7cee584 and must not be used.

## 4. Prepared notebooks (both READY, neither submitted)

| item | v3.1 native learning control | report probe |
|---|---|---|
| path | notebooks/research/cpu_native_learning_control_v31.py | notebooks/research/cpu_learning_control_report_probe.py |
| commit | c7cee584883f494155daed219d1e21bcf678a3e9 | 0b20740b1d031dfe755be679b5a9f84405fa6d77 |
| file sha256 | 4553ad7e5f267eb5715123fce755b9b1b14db86b1c22ba819f2a7ff427907243 | 0e6cc6929312253a408fdbcfbdf0a77b334efc03ecc8465a850ab0ff8431ffe9 |
| review digest | 215072cb96790583c74518fcbd5d754002a73972b4bcc6990ea878188fe51b0c | 9e971d9e4366502c3c95a03b7ab267c4eed2817b6edd8f597f9eff0f013c1f64 |
| reviewed research CI run | 50936919335 | 50936438288 |
| cpu_prepare | READY, CPU, paid_compute false | READY, CPU, paid_compute false |
| expected duration | about 2.5 h (v3 took 8899 s of 13500 s) | seconds plus cluster start |
| touches | parent volume read only, in memory training, nothing written | nothing (synthetic sentinel numbers, no model, no data, no volume, no network) |

The probe emits the exact v3.1 report shape with synthetic sentinel values (produced by the real summarize function) and ladders of names, depths, list lengths and value types. One short free CPU run shows which shapes survive the bounded report. If a field class is dropped, the v3.1 notebook can be adjusted offline before the long run. Recommendation: authorize the probe first, then v3.1.

## 5. Not done, by design

No Databricks submission, no GPU, no paid compute, no main merge, no change to the parent checkpoint, the 27 banks, the 56 blocks or the Qwen480 branch. The v3 result document stays as written.
