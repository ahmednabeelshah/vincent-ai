# Learning control report probe 2: result, READY for v3.1 training (2026-12-22)

Verdict: SUCCESS, v3.1 training is READY (admission returned READY, not submitted). 100 percent (83 of 83) of the required accuracy, exact generation, token accuracy, retention accuracy and per arm comparison paths arrived through the real pipeline (notebook exit JSON, run_status bounded report) with exactly the sent values.

## Execution receipt (probe 2, one authorized submission)

- request: commit 467a16b39407328583ddd3506f0b59fc01a7c4ac, notebooks/research/cpu_learning_control_report_probe.py, digest c770953049d3a5605837401548a15f0f2363f01e9593adc41cd6d715150b38fa, reviewed research CI run 50941228722, request_id c770953049d3a5605837401548a15f0f, workload research-cpu-v1.
- job 224493967457362, run 907600433300112, task run 1083623580311141. TERMINATED / SUCCESS, 20 s wall, task execution 7 s, cpu_only true, a10 false, paid_compute false, registration research-journal.
- actual_model false, optimizer_steps 0, checkpoint_writes 0, remote_bytes_written 0, quality_claim_allowed false, promotion_allowed false. No GPU, no checkpoint touched.

## Verification

- Programmatic check (tests/test_learning_control_probe2_survival.py with tests/fixtures/learning_control_probe2_observed.json): every one of the 83 R.required_paths() is present in the returned report with a value equal to the sent value. R.missing_after_bounded(observed) is empty.
- The bounded report model (report.bounded_view) calibrated on probe 1 predicted the whole probe 2 output exactly, so it is validated on a held out run.
- Candidate names: survive letter_acc, letter_accuracy, reasoning_accuracy, retention_accuracy, exact_generation, exact_rate, tok_acc, response_acc, per_task_exact, gain, delta, ce, nll. Dropped: tokens, token_count, trace, traces. The rule is the name substring "token" or "trace".
- Published schema: docs/research_intelligence/LEARNING_CONTROL_REPORT_SCHEMA_V2.json (generated from code, test asserts equality).

## Remaining caveats (not defects of the reporting schema)

1. Probe values are synthetic sentinels. A real v3.1 run puts the same names but real numbers through the same path; the schema is identical. The real notebook also carries the large result and paired dictionaries and 40 progress strings (as v3 did, which the report passed). No size cap was observed, but none was probed above the v3 payload size.
2. exact generation is trace_exact (teacher forced all position match), a lower bound of end to end generation accuracy, and is not the pre registered v2 accuracy.
3. Metrics that stay dropped by name under learning_<state>.trace_* are duplicated under dev_<state> and are not needed.

## READY for v3.1 training

v3.1: commit aebb27049df513694f2f67a9a906482c29cacd74, notebooks/research/cpu_native_learning_control_v31.py, sha256 118c4f1fd221f35ba19ae11d142236ed5449fdd5dd4ae08744ec5ca0a7de062c, review digest 63265235c4a9582cfaadd23f4159b4197411680873561512fc5ba5c63db09a73, reviewed research CI run 50941141096, cpu_prepare READY (CPU, paid_compute false, compute_submitted false), expected about 2.5 h (v3 took 8899 s of 13500 s). Training is NOT submitted. A fresh explicit owner authorization naming this exact request is required; the probe 2 authorization is consumed.
