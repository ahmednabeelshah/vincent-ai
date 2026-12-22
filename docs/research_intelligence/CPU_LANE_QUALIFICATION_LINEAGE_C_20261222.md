# CPU lane enrollment qualification, lineage C (learning control), 2026-12-22

Scope: qualification evidence only. No registry change, no deployment, no job submission, no authorization inferred. Written against the coordinator procedure in branch research/cpu-lane-enrollment-20261222 (docs/research_intelligence/CPU_LANE_ENROLLMENT_20261222.md, helper infra/vincent-general-mcp/cpu-lane-enrollment.mjs at commit 697cc6a9).

## What was run (offline, free CPU)

* Coordinator helper contract tests, node 22, local checkout of the helper branch: 4 of 4 pass (unregistered source falls back to serial, append only proposal, rejection of stale hash or consumed run or missing report or data evidence, no reassignment of digest, cap or history).
* Negative dry run with a synthetic two entry registry (not the live registry): the same evidence bundle for commit aebb27049df513694f2f67a9a906482c29cacd74 (the v3.1 training source, review digest 63265235c4a9582cfaadd23f4159b4197411680873561512fc5ba5c63db09a73, reviewed CI 50941141096) is REJECTED with "review evidence incomplete" when source_already_consumed is true, and only the flag flipped to false would yield PROPOSED_APPEND_ONLY with execution_authorized false. So lineage C must not be enrolled for v3.1: that source ran once (job 212562168185174, run 353650053456587) and is consumed. Enrollment targets the NEXT unconsumed source.

## Audit booleans for a lineage C source built like v3.1 (what is provable now, with evidence)

| audit field | status now | evidence |
|---|---|---|
| parent_read_only | proven for the v3.1 design | v3.1 result: checkpoint_writes 0, parent_unchanged true (verified in tests/fixtures/learning_control_v31_observed.json); pinned control.py, lowmem.py, native_job.py unchanged on the branch (blobs e8042cff, 88f4776e, 2baf2212) |
| unique_job_scratch | proven for the v3.1 design | job local scratch, no shared path; scratch usage was not separately measured, so the scratch_bytes budget of a new entry still needs its own measurement |
| no_remote_writes | proven for the v3.1 design | no remote writes, report returned through the bounded run output only |
| free_only | proven for the v3.1 design | free Databricks CPU, no GPU, no paid compute (run status receipt on issue 19) |
| reporting_complete | proven for schema V2 | 83 of 83 required paths survive sanitization (run 353650053456587); a NEW source must repeat the completeness test on its own fields |
| resource_budget_reviewed | numbers available | v3.1 measured peak RSS 4.69 GiB, minimum available 3.32 GiB of 15.28 GiB, 4 threads, 1 task, median step 21.5 s; a lineage C entry must declare memory_bytes at or above 6 GiB (registry shape) and stay within the measured envelope |
| data_admission_verified | pending per source | v3.1 used generated programs only (no external data); a new source with any external data must pass the quarantined admission (29 registrations stay quarantined) |
| owner_review_verified, reviewed_ci success, review digest, source_already_consumed false | pending, per exact new source | only knowable after the next notebook exists, is reviewed with review_file and passes its pinned CI |

Entry template for the future proposal (values filled only when a real unconsumed source exists): lineage C, commit, source_sha256, notebook_path, scratch_bytes 3 GiB, memory_bytes 6 GiB, read_only_parent true, job_local_scratch true, persistent_writes false, threads 4, tasks 1, per job max_concurrent_runs 1.

## Why no source is ready to enroll today

The gap study (LEARNING_CONTROL_GAP_PREREG_20261222.md) runs on free GitHub CPU and has produced no native notebook. If a mechanism is SUPPORTED there, a native pilot would need a new notebook (new source identity), its own review digest and CI, a fresh owner authorization, and the registry change only after the legacy serial run is drained (it is: run 353650053456587 terminated, cpu_prepare reports READY with active 0).

## Antigravity coordination

Antigravity v1 stays ineligible (still emits keys containing "token"/"trace" which the bounded report drops); it needs schema V2, fresh source pins, exact CI, digest and a calibrated resource budget before a lineage D proposal. The verified schema V2 and the 83 key survival test are the template: tests/test_learning_control_report.py and docs/research_intelligence/LEARNING_CONTROL_REPORT_SCHEMA_V2.json.
