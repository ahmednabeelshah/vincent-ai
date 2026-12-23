## Permanent CPU-first product direction - 2026-12-21 IST

Owner directive: Vincent is intended for affordable CPU-only personal and commercial operation. All agents must read and apply the controlling CPU-first policy at the top of latest main AGENTS.md before working on any branch. Optimize verified task quality and retention against actual latency, RAM, throughput, concurrency, energy and total cost, not coefficient count. Preserve the existing 617M semantic-coefficient reference architecture, 27 neural banks, 56 expansion blocks, checkpoints and Qwen480 research. Reuse ongoing Claude work and existing adapter weighting, learning, custody, verification and self-correction components; investigate reversible selective activation and other CPU-efficient alternatives under matched evaluation rather than restarting or deleting assets. Free research infrastructure is not a commercial hosting entitlement. Production serving requires separate lawful licenses, capacity, security, cost and release admission. This is documentation only: no training, deployment, runtime, checkpoint or provider configuration change.

## Treatment at step 500 (seed 0) verified; control segment to step 500 running (Claude, branch research/native-learning-control-20261221, 2026-12-23)

Job 3 (arm cdr, seed 0, step 250 to 500, commit 10a1c31c, run 267702463179527, 8604 s): COMPLETE; source verified, parent unchanged, frozen buffers and marker unchanged, no quota signal, no regression.

| Held out, cdr seed 0 | step 250 | step 500 |
|---|---|---|
| content_acc | 0.3797 | 0.4098 |
| derive_acc | 0.1509 | 0.2594 |
| copy_acc | 0.2623 | 0.2602 |
| template_acc | 0.8875 | 0.9504 |
| format_exact (teacher forced) | 0 | 0.4476 |
| tf_ce | 0.7599 | 0.5675 |
| retention ce | 0.5684 | 0.7496 |
| full_exact | 0 | 0 |
| letter_gold | 0.2540 | 0.2419 |

No matched comparison at step 500 until the control segment is verified. full_exact is still 0.

Job 4 (arm control, seed 0, step 250 to 500, commit 934e7333, review CI 51225844533, contracts 51225844541, run 737669299524240): submitted on free CPU, result not read. GPU stays on hold.

## Matched control at step 250 (seed 0) verified; treatment segment to step 500 running (Claude, branch research/native-learning-control-20261221, 2026-12-22)

Job 2 (arm control, seed 0, commit b5dabefe, run 344063711942473, 7851 s): COMPLETE; source verified, parent unchanged, frozen buffers and marker unchanged, no quota signal, no regression.

| Held out, step 250, seed 0 | cdr | control | cdr minus control |
|---|---|---|---|
| content_acc | 0.3797 | 0.3703 | +0.0094 |
| copy_acc | 0.2623 | 0.2746 | -0.0123 |
| derive_acc | 0.1509 | 0.1164 | +0.0345 |
| template_acc | 0.8875 | 0.9557 | -0.0682 |
| format_exact (teacher forced) | 0 | 0.5847 | -0.5847 |
| tf_ce | 0.7599 | 0.6084 | +0.1515 |
| retention ce | 0.5684 | 3.3686 | -2.8002 |
| full_exact | 0 | 0 | 0 |
| letter_gold | 0.2540 | 0.2500 | +0.0040 |

At this step the registered criterion is not met for seed 0 (content gain below 0.03, template loss beyond 0.03). Retention is much better with the treatment, which is the arm that rehearses. Not final: one seed, one step.

Job 3 (arm cdr, seed 0, step 250 to 500, commit 10a1c31c, review CI 51193351576, contracts 51193351933, run 267702463179527): submitted on free CPU, result not read. GPU stays on hold.

## Cumulative native CPU learning: segment 1 verified, matched control running (Claude, branch research/native-learning-control-20261221, 2026-12-22)

Pre registration and stop rules: `docs/research_intelligence/NATIVE_CUMULATIVE_CPU_PREREG_20261222.md` (with amendment 1). Records: `research/cumulative/segments.jsonl`. Planner: `python -m vincent.learning_control.chain_plan research/cumulative/segments.jsonl`.

Segment 1 (arm cdr, seed 0, commit 7b9111a7, run 1013599147294018, 9950 s): COMPLETE; source verified, parent read from the read only copy and unchanged, frozen buffers and marker unchanged, no quota signal, candidate saved.

| Held out measure | Step 0 | Step 250 |
|---|---|---|
| content_acc | 0.0052 | 0.3797 |
| copy_acc / derive_acc | 0 / 0 | 0.2623 / 0.1509 |
| template_acc | 0.1111 | 0.8875 |
| tf_ce | 7.4019 | 0.7599 |
| retention ce / acc | 4.9712 / 0.3385 | 0.5684 / 0.7396 |
| full_exact | 0 | 0 |
| letter_gold | 0.2581 | 0.2540 |

No full answer is exact and letter_gold did not improve. These are one seed against the untrained parent; nothing is attributed to the weighting and rehearsal mechanism until the matched control reaches the same step.

Job 2 (arm control, seed 0, commit b5dabefe, review CI 51154484610, contracts 51154484597, run 344063711942473): submitted on free CPU, result not read. GPU stays on hold.

## Parent read only access verified, A10G deadline defect fixed (Claude, branch research/native-learning-control-20261221, 2026-12-22)

The owner ran the parent vault setup. Verified on free CPU: run 260360581324006 (job 846181438003585, commit 5f9e55dcbea348dd9d6b87f7a3bef00ff61aa61e, review CI 51102638283), NATIVE_PARENT_VAULT_VERIFY_V1_COMPLETE.

* Training identity on workspace.default.vincent_parent_readonly: one grant, READ VOLUME. No WRITE VOLUME, ALL PRIVILEGES or MANAGE, no inherited grant row, not the owner. Creating a new file there was refused (errno 13).
* The copy holds exactly 16 files, passes the pinned inventory and matches the original inventory.
* The full model loaded from the copy (617,426,443 semantic coefficients, 27 peer banks, 56 expansion blocks), restored the step 2 state saved by run 209819753350983 (the state binds the parent parameter digest) and trained to step 4: weights, optimizer moments, losses and generator states identical, same parameter digest as before.
* Limit: the original vincent_checkpoints volume stays writable by this identity because other workloads write there. Enforcement covers what training reads. Candidate volume ownership was not re-checked.

This supersedes "read only access to the parent is NOT enforced yet" below.

**A10G defect fixed (that source never executed).** The notebook gave the training child the same deadline as the timeout that kills it, and the guard raised at that deadline before the campaign's own deadline check. A long run would have ended without a final resume state, report or parent readback. The campaign now stops 900 s earlier (finish_reserve_s); the hard limit is unchanged. Commit 5cbed5028a7ece37d09ffff6a6894d8ba53d43c9, notebook sha256 83026a2aaa5eef647a5f6b42185538880c90ffc13f7467c6d77c83da07e39e5f. Whether 900 s is enough on GPU is not measured.

**GPU not retried.** reviewed_gpu_workloads reports provider_capacity_verified false. A submission needs a fresh review digest for the new source.

## Permanent custody hardening: dedicated candidate volume, resumable state, cross-job continuity (Claude, branch research/native-learning-control-20261221, 2026-12-22)

Free Databricks CPU only (research-cpu-v1). No paid compute, no GPU, no production change. The owner's CUSTODY_AUTHORIZED.json marker was only read.

**Permission probe** (run 793543231804680, commit ab1246680c04ba90301478493b5b713541a3d2d4, review CI 51090622725), NATIVE_CUSTODY_PERMISSIONS_V1_COMPLETE:

* Research CPU and A10G jobs run as the same service principal (25bdd244-46f5-4d44-a661-d040d7624235, A10_RUNNER in the controller source). This corrects the earlier "writer identity is inferred" item below.
* It holds READ VOLUME and WRITE VOLUME on vincent_checkpoints by direct volume grant, and does not own it. **Read only access to the parent is therefore NOT enforced yet.**
* It created workspace.default.vincent_candidates (it did not exist before) and owns it. No file was written by the probe.

**What changed in code.**

* Candidates and resume states go to vincent_candidates. The custodian marker is still read from the parent volume. Writes inside the parent volume are refused in code.
* vincent/learning_control/resume.py: trainable tensors, AdamW moments and step counts, torch (and CUDA) RNG state, every Python generator the trainer consumes, and campaign progress. The manifest is written last, so a torn write is ignored. The newest two states are kept. Another configuration or parent is refused.
* vincent/learning_control/parent_vault.py: training reads a parent copy it cannot write (workspace.default.vincent_parent_readonly), proven by a refused test write. The A10G source requires it and stops at PARENT_VAULT until the owner creates it: docs/CHECKPOINT_CUSTODY_OWNER_STEPS.md.
* Trained model inventory (campaign.trained_candidates) admits only meta kind trained_candidate under a campaign arm, so custody probes, continuity probes and resume states are never counted.

**Continuity on the actual parent** (617,426,443 semantic coefficients, 27 peer banks, 56 expansion blocks), two separate jobs, null arm (uses every generator):

* Job 1: run 209819753350983 (commit 1b0f7e72b41b7ac3015e765027f4720bc2b30f40, review CI 51095061152), NATIVE_CONTINUITY_WRITE_V1_COMPLETE. Saved the state after step 2 (adapter stage), trained steps 3 and 4 (all trainable parameters), saved the reference state (883,227,882 bytes).
* Job 2: run 66114424652814 (commit 70a52126b9bd79adfcc67667dc4a3d1735a88250, review CI 51095135397), NATIVE_CONTINUITY_RESUME_V1_COMPLETE. Fresh parent, restored step 2, trained steps 3 and 4: 0 model tensors differ, 0 optimizer moment tensors differ, loss difference 0, generator states equal, same parameter digest.
* Both: 16 pinned parent files unchanged, inventory counted 0 trained models, the earlier custody probe present on disk and not counted.

Offline contracts run 51095135271 success on 70a52126 (stand-in only). The interrupted campaign (crash at three points, and deadline) resumes to the same result as an uninterrupted one there.

**Not verified.** Bit exact resume on GPU (CUDA kernels may not be deterministic). Resume of a whole multi arm campaign on the actual parent. Save time at A10G speed, which the horizon estimate does not include. No trained candidate exists.

**For anyone submitting the A10G campaign:** the source changed, so earlier review digests do not match; take a fresh review_file and prepare. Do not retry GPU training until capacity is verified.

## Candidate checkpoint custody verified on free CPU, campaign report fix, ledger ingestion (Claude, branch research/native-learning-control-20261221, 2026-12-22)

Custody on free Databricks CPU (research-cpu-v1; no paid compute, no GPU, no optimizer steps). The owner's existing CUSTODY_AUTHORIZED.json marker was reused read only and is unchanged.

* Write job: run 661450729383950 (job 203640804404, commit 0f258b46b5a6d08960a6fd2e6d9f8a9f241ff62e, review CI 51086650318), NATIVE_CUSTODY_WRITE_V1_COMPLETE. The campaign's own save_candidate wrote 294,388,948 bytes (395 tensors) to native_progressive_candidates_v1/custody_probe_v1/step_00000; read back equal; file matches its manifest; a second write was refused.
* Restore job, separate from the write job: run 9755420248546 (job 24842118188276, commit 3d9a1430b91e0e8b5487d3b34821dded721bad4f, review CI 51086698180), NATIVE_CUSTODY_RESTORE_V1_COMPLETE. The fresh parent matched the recorded parent digest; restored parameters are bit exact; logit relative difference 0; same file, parameter and marker digests as the write job.
* Both jobs loaded the full model (617,426,443 semantic coefficients, 73,586,059 registered parameters, 27 peer banks, 56 expansion blocks) and found the 16 pinned parent files unchanged.
* The probe is the parent's registered parameters multiplied by 1 + 2^-10. It is NOT a trained candidate: never evaluate or promote it as one. It was not deleted (about 294 MB).

This supersedes the "service write permission, durable persistence and cross-job restoration unverified" items for CPU research jobs. Still not verified:

* Writer identity: these were CPU research jobs. That the A10G training job has the same write access is an inference (the A10G job never executed).
* Unity Catalog grants apply per volume, so an identity that can write the candidate namespace can presumably also write the parent files in the same volume. No such write was attempted. Parent protection rests on code and the before/after inventory, not on permissions. A separate candidate volume with read only access to the parent volume would enforce it (owner decision).
* Candidates hold weights only, with no optimizer or RNG state, so training cannot resume from one.
* Retention was only shown across these two jobs, minutes apart.

cpu_prepare returned HOLD_READINESS (active=0) for the restore job right after the write job, and READY a few minutes later. It was not bypassed.

**A10G campaign reporting defect fixed (source not submitted).** The notebook put its per arm results in quality_gate.report, which the bounded run report does not keep (it keeps quality_gate.result, shown as quality_gate.metrics). A successful GPU run would have lost every per arm result. The report now sits inside result: notebook sha256 f132a7a312d2f6c031686b1cb13f57ab322ee834c204ed0d3a68dd5f5e730ed1, commit 96494f5374c2378fae2b2fe93a7d000dea579d86, review CI 51087853426. The review digest and request_id recorded for the denied attempt belong to the old source; a new submission needs a fresh review_file and prepare. Do not retry GPU training until capacity is verified.

**Research engine.** vincent/research_ledger/ingest.py turns a run status document into ledger records: a run that never executed is infrastructure and never a scientific result, verdicts come only from the pre registered decision, and bottleneck values come from the parent measurement. It submits nothing and touches no live infrastructure.

Offline checks: contracts run 51087853592 success on 96494f53 (stand-in only, no native quality claim).

## Progressive native A10G campaign submitted, provider quota denied, research ledger delivered (2026-12-22)

Supersedes the "nothing submitted" status of the section below. Branch research/native-learning-control-20261221 only.

* Submission: reviewed source commit 987b957475ccb048af5e93f7383a3bfbe9a5da0c (notebook sha256 8e753cee...b718a, review digest 7ccfabac...5159, pinned review CI run 51046616151). Owner authorized the campaign. research-v1 prepare returned READY (the route only accepts timeout 0; the notebook enforces its own 16200 s budget), submit returned SUBMITTED: job 896579677800309, run 1078800397023371, task run 754659009301904, free, paid_compute false.
* Outcome: the run ended INTERNAL_ERROR/FAILED after about 27 minutes with task_execution_ms 0, quota_signal true and provider_quota_denied true (reports: NO_NOTEBOOK_RESULT). The notebook never started, so no startup gate ran, no training happened, no metric exists, the parent checkpoint was not touched and no candidate was written. This is a provider capacity refusal and carries no scientific information. It was not retried and not duplicated. The same source remains the intended campaign; reviewed_gpu_workloads still reports provider_capacity_verified false. The research-v1 route lists prepare_retry and submit_retry (optional prior_run_id), so a retry is possible once capacity is verified or the owner directs it; a retry into the same denial would fail the same way.
* Checkpoint custody is still open: no authorized tool lets this branch create native_progressive_candidates_v1 with CUSTODY_AUTHORIZED.json. The job reports custody_authorized 0 and would save metrics only. A custodian must create that namespace before a rerun if weights are to be kept.
* Owner decision on the autonomous engine request: the coordinator keeps the live Worker, scheduling, quota and Telegram. This branch delivers modules and native experiments only. See docs/research_intelligence/AUTONOMOUS_ENGINE_FEASIBILITY_20261222.md for the audit of the 35 requirements (corrects: deployed cron is */5 while the request says 15 minutes; the V4 coding helper uses a public model, which conflicts with the no external model rule; several requirements are not measurable as worded).
* Delivered: vincent/research_ledger (hash chained append only ledger, bottleneck ranking, mechanism priority, stagnation, never-repeat list, deterministic pre-registered proposals that never submit), research/ledger seed of 19 records rebuilt by build_seed.py from the documented receipts (stand-in and native kept apart, baselines and provider failures are not hypotheses), tests/test_research_ledger.py (12 tests, run in the offline contracts workflow). Stdlib only, no model, no network, nothing live touched. It contains no evidence of native intelligence improvement; the only native test of copy and derive weighting with rehearsal is the campaign, which has not executed.

## Progressive native A10G campaign: one job, source ready for review (nothing submitted)

2026-12-22, Claude. Per the owner request to consolidate A1, A2 and A3 into one progressive native campaign. Full text: docs/research_intelligence/A10G_PROGRESSIVE_CAMPAIGN_20261222.md.

* Source: commit 987b957475ccb048af5e93f7383a3bfbe9a5da0c, notebooks/research/native_progressive_a10g_campaign_v1.py (sha256 8e753ceeaa19d16079289e7a6dc42f75aed8142620aeb957c19be451203b718a), review digest 7ccfabacba2f1b707168ec4fb0787029ea28fc4913b9d85a3ac50ebb17095159, request_id 7ccfabacba2f1b707168ec4fb0787029. Offline contracts run 51046616021 success (stand-in only).
* One job: startup gates (A10G admission, TF32 off, topology 617,426,443 / 73,586,059 / 27 banks / 56 blocks, CPU versus A10G FP32 parity of one real step, memory and throughput, horizon chosen from measured step time) then automatic training: adapter stage (steps 1 to 250) into all 73,586,059 trainable parameters, one optimizer and schedule, matched arms control, cdr, cdr_null, evaluation at 100, 250, 500, 1000 without restart, generated answer accuracy and retention judged, marker gated candidate custody, parent read only.
* Reuses the Codex device boundary byte for byte (device_runtime.py blob 4d0394da, unmodified, branch research/a10g-native-progressive-20261222 untouched). Does not touch the autonomous controller work or lane D.
* Not submitted. Needs one campaign level owner authorization naming request_id 7ccfabacba2f1b707168ec4fb0787029; also needs the reviewed research workflow run id for the exact commit (not readable by me), an optional custodian created candidate namespace, and the owner zero timeout policy or an explicit 18000 s timeout. GPU parity and capacity are unmeasured; a parity HOLD is possible.
* Lane C read only CPU notebook remains READY with pinned run 50990513534 (request_id 7dc34ada38bf7ae8bdf6c15a37a0c5b0), unsubmitted.

## A10G native campaign plan and lane C admission READY (Claude, branch research/native-learning-control-20261221, 2026-12-22, newest)

- Lane C admission resolved with no new commit: cpu_prepare for commit 5a6245f24d7f2ad79a941910e922d23463098660, notebook notebooks/research/cpu_native_bank_contribution_v1.py, review digest 7dc34ada38bf7ae8bdf6c15a37a0c5b028c2eb0f12a7ad7ffee25a4ff6b2b955, pinned Vincent reviewed research CI run 50990513534: READY (CPU, free, compute_submitted false). The earlier HOLD_SOURCE was caused by passing my contracts run 50990513491 instead of the pinned review workflow run. READY only permits a later separately authorized submit naming request_id 7dc34ada38bf7ae8bdf6c15a37a0c5b0; nothing was submitted and lane D was not touched. This supersedes the pending review and prepare statements in the round B section.
- A10G state (read only): one reviewed GPU workload (native-context-bridge-device-v1, another agent, admission_record_current false), provider capacity not verified, no approved plans, standalone lease BUSY_OR_UNRESOLVED. No reviewed A10G source exists for the learning mechanisms. Pre-registered staged campaign (A0 CPU bank diagnostic, A1 CUDA parity and memory, A2 100 to 500 step adapter arms with matched nulls, A3 the 73,586,059 trainable parameters, A4 RTX PRO 6000 for qualified mechanisms only) is in docs/research_intelligence/A10G_NATIVE_CAMPAIGN_PLAN_20261222.md. Plan only: no GPU or Databricks submission, no checkpoint change.
- Owner blockers: authorization naming a request_id for any submission, and the decision on the A10G starting source plus a current admission record and a free standalone lease.

## Learning control gap study round B: content tokens, copy and derive weighting, long horizon, retention, bank contribution, lane C source (Claude, branch research/native-learning-control-20261221, 2026-12-22, newest)

- Pre-registered round B (prereg 8613d53e and code 325c276f committed before any result seed, manifest 48684f95, 106 free GitHub CPU jobs on the stand-in testbed only, about 8.5 CPU hours, records experiments/learning_control/results/gapb_gapB.json, result doc docs/research_intelligence/LEARNING_CONTROL_GAPB_RESULT_20261222.md, tests/test_learning_control_gapb_results.py 5 passed). The native160 control reproduces gapA exactly (max content accuracy difference 0.0). Not repeated: choice_aux, W template 0.2, scheduled sampling, lookup curriculum at the native budget, full batch rehearsal. gap.py, control.py, lowmem.py and native_job.py are unchanged (blob SHAs pinned).
- Format accuracy is reported separately from reasoning accuracy (template_acc, format_exact versus whole number copy_number_acc and derived_number_acc, content_exact, full_exact). Verdicts by the fixed rule, 5 paired seeds at native160, 3 at long horizon: W5 (template weight 0.5) NOT_SUPPORTED, content accuracy +0.0256 over control and +0.0401 over its shuffled null on 5 of 5 seeds but below the 0.03 bar (a near miss); C (copy token weight 3) SUPPORTED, copy_number_acc +0.0535, margin +0.0722; D (derive token weight 3) SUPPORTED, derived_number_acc +0.0771, margin +0.0989; A (answer letter weight 5) NOT_SUPPORTED, the letter stays at chance (+0.0051, margin -0.0020). C and D pass the template guard narrowly (template -0.0287 and -0.0247 against a limit of -0.03), format_exact falls 0.07 to 0.10, and content_exact and full_exact do not move (all arms below 0.006), so the weighting buys partial content at the expense of format and not more correct answers. C raises copying but not deriving and D the reverse.
- Long horizon (48000 examples): K (lookup curriculum) SUPPORTED, letter accuracy given gold +0.0449 over control and +0.0951 over its null on 3 of 3 seeds, content_exact 0.265 vs 0.231; one seed reaches 0.385 (the 0.35 level) and control none, but the absolute letter accuracy is still far from solved and the null sits at chance, so the gain over control is the honest number. W5 does not carry over (+0.009).
- Retention (learn families A then B): without rehearsal earlier families fall from 0.3675 to 0.2547 content accuracy and template accuracy 0.659. True response rehearsal R1 0.3909 and R4 0.4752 are SUPPORTED against response swapped nulls R1null 0.3549 and R4null 0.4026 (margin +0.036 and +0.073, 5 of 5 seeds, new family content cost within noise). Most of what rehearsal keeps is format and program familiarity (the null recovers 0.10 to 0.15 of the 0.14 to 0.22 gain); the response specific part is real and grows with dose. Whole answer exactness stays near zero in this protocol.
- Neural banks (stand-in, descriptive): BANKS_NOT_SHOWN_USEFUL at both horizons. Retraining without banks loses 0.027 (native160) and 0.018 (long) content accuracy, scrambling bank outputs loses 0.0385 and 0.015, but refilling the banks with different random weights is as good as the originals (+0.003, mixed signs), so frozen random banks act as generic features and not as specific computation. Switching the banks off only at test time costs much more (long: content 0.893 to 0.756, full_exact 0.215 to 0.029), so a trained network depends on the banks it saw without them being irreplaceable. This says nothing about the real foreign trained banks of the 617M parent.
- Lane C source (docs/research_intelligence/CPU_LANE_QUALIFICATION_LINEAGE_C_V2_20261222.md): a fresh read only per bank omission diagnostic, notebook notebooks/research/cpu_native_bank_contribution_v1.py, commit 5a6245f24d7f2ad79a941910e922d23463098660, sha256 cac7b36afa0028f6fdb3898b25a0e84afd7920e94add473f8d6989af9004c276, contracts CI run 50990513491 success, never submitted, never consumed. Zero optimizer steps, no checkpoint or remote write; the parent stays read only. Offline coordinator helper dry run: proposal only (execution_authorized false, compute_submitted false, deployed false). Still needed and NOT done: the live read only review_file and cpu_prepare in an authorized Vincent General session (Databricks MCP sign-in is refused in this session, the user must sign it in), owner review, an owner authorized config only registry change, and a separate owner authorization naming the exact request before any submission. Lane D (Antigravity v2 run, job 804309431395877) was not touched or interrupted.
- Owner directives propagated from main (2026-12-22, documentation only, they authorize no job): tiered research compute (CPU for small tests and qualification with up to five eligible parallel lanes; A10G 24 GB for medium to large native training and evaluation after CUDA, parity, memory and capacity checks; RTX PRO 6000 class device reserved for full 617,426,443 coefficient training and extensive evaluation, 543,840,384 persistent coefficients not presently trainable without a reviewed reversible conversion; CPU only product serving unchanged), progressive intelligence research gates (CPU qualification, then A10G small adapter runs of 100 to 500 steps, then the 73,586,059 trainable parameters, then RTX PRO 6000 for promising qualified mechanisms only, then independent validation of held out reasoning, generated answer accuracy, retention and CPU serving efficiency, with preregistered intermediate evaluation, futility criteria and resource budgets) and coordinated modular training (unique tensor ownership, isolated candidate and optimizer state, compatibility checks at reviewed boundaries, no blind delta merges, simpler joint training when it is as good). Free only, exact source approval, custody, no duplicates and separate submission authorization remain. This round used CPU only; no GPU job, no Databricks job, no checkpoint change, no live configuration change, no deployment and no main change.
- Proposed next free CPU round (not run): a combined C plus D plus true response rehearsal arm against matched nulls with a format guard, then the native bank diagnostic once lane C is enrolled. Any native adapter test belongs to the A10G stage and needs its own exact source review and owner authorization.

## Learning control gap study: teacher forced versus generation, diagnosis and corrective mechanisms, none supported (Claude, branch research/native-learning-control-20261221, 2026-12-22, newest)

- Diagnosis from the verified v3.1 result (docs/research_intelligence/LEARNING_CONTROL_GAP_PREREG_20261222.md, LEARNING_CONTROL_GAP_ANALYSIS_20261222.json, tests/test_learning_control_gap.py 14 passed): greedy exact generation equals teacher forced exactness (first divergence is the first teacher forced error, tested), so the gap is token accuracy versus accuracy of every token. 71.25 percent of response tokens are template text, 12.9 percent copied numbers, 12.7 percent derived numbers, 3.1 percent the letter. A format only predictor scores 0.7125, so control 0.7606 and repair 0.7248 are only 0.048 and 0.012 above it: the reported reasoning accuracy was mostly format. Exact 0 of 236 is what the compounding model predicts at content accuracy 0.17 (10 percent exact needs about 0.74). Letter given the gold trace is at chance in all states (0.242, 0.246, 0.263).
- Pre-registered study gapA (manifest commit dc80f590, 48 free GitHub CPU jobs, stand-in testbed only, records experiments/learning_control/results/gap_gapA.json, result doc LEARNING_CONTROL_GAP_RESULT_20261222.md, tests/test_learning_control_gap_results.py 4 passed). The stand-in control at the native budget (batch 4, 160 steps, lr 0.004 calibrated on seed 99) reproduces the native regime: token accuracy 0.762, exact 0.002, letter 0.245. First errors of the control: copied number 66 percent, derived number 23 percent, template 10 percent, letter 0.5 percent.
- Mechanisms against matched nulls, 5 paired seeds, all NOT_SUPPORTED by the pre-registered rule: W (template weight 0.2) content accuracy +0.050 over control and +0.089 over its shuffled null on 5 of 5 seeds but template accuracy -0.116 (guard fails), exact still about 0; S scheduled sampling lowers content accuracy by 0.045; K lookup curriculum leaves the letter at chance (0.2496 vs 0.2453, null 0.2492); R retention rehearsal cuts retention CE 3.57 to 0.50 but its shuffled label null reaches 0.53 (format maintenance only) and costs 0.051 content accuracy. choice_aux was not rerun.
- Emergence with exposure (long control, 3 seeds, up to 48000 examples, 75 times the native 640): template first, then copy and derive, then the letter lookup last (chance until beyond 32000 examples, 0.303 at 48000, exact 0.221), and generation on held out v2 tasks stays near chance (0.305, 0.270, 0.270). Exposure is a bottleneck in addition to mechanism. Proposed next pre-registered round (not run): milder template weight 0.5, a copy token targeted weight with shuffled null, long horizon K and W.
- Coordination: lane C qualification note docs/research_intelligence/CPU_LANE_QUALIFICATION_LINEAGE_C_20261222.md (coordinator helper tests 4 of 4 offline; consumed v3.1 source rejected by the helper; lane C needs a new unconsumed source). Lane D is live and its Antigravity run (job 804309431395877) was submitted by the coordinator; I did not touch it. No Databricks job, GPU or paid compute from me, parent 617,426,443 coefficients, 27 banks and 56 blocks untouched, pinned control.py, lowmem.py and native_job.py unchanged, branch research/native-learning-control-20261221 only, main untouched. A native follow up needs a new notebook, review digest, CI, lane C enrollment and a fresh owner authorization naming the exact request.

## Learning control v3.1 RESULT: completed, 83 of 83 metrics, trace fit up, no generation or repair gain (Claude, branch research/native-learning-control-20261221, 2026-12-22, newest)

- One owner authorized free CPU submission, no retries: commit aebb27049df513694f2f67a9a906482c29cacd74, digest 63265235c4a9582cfaadd23f4159b4197411680873561512fc5ba5c63db09a73, CI 50941141096. Job 212562168185174, run 353650053456587: TERMINATED/SUCCESS, 8,878 s wall of 13,500 s, no GPU, no paid compute.
- Reporting: 83 of 83 required paths arrived (100 percent), missing_after_bounded empty, deltas recompute. Evidence: tests/fixtures/learning_control_v31_observed.json, tests/test_learning_control_v31_results.py, docs/research_intelligence/LEARNING_CONTROL_V31_RESULT_20261222.md.
- Results (seed 0, 160 steps per arm): dev reasoning token accuracy 0.078 (step0) to 0.761 (control) and 0.725 (repair); dev loss 7.64 to 0.73 and 0.88. Exact generation 0 in every state (dev and retention). Answer letter accuracy 0.242 to 0.246 and 0.263 (15, 15, 16 of 60 tasks): no meaningful change. Retention loss 5.82 to 4.11 and 4.04, retention token accuracy 0.212 to 0.238, retention exact 2 of 98 to 0 of 98. Repair minus control: dev token accuracy -0.036, dev loss +0.151, letter acc +0.017 (one task), retention loss -0.062.
- Conclusion: both arms learn the trace format, there is no evidence of generation or answer gain, and the repair arm is not shown to beat the control. One seed. quality_claim_allowed=false, promotion_allowed=false remain.
- Resources: peak RSS 4.69 GiB (min available 3.32 GiB of 15.28), 320 optimizer steps, median step 21.5 s, parent unchanged, checkpoint writes 0.
- Antigravity qualification (read only): review_file digest equals their 01e4b3c6... ; cpu_prepare for 2d1b3f0c returned HOLD_READINESS active=1 while this run was live and READY (compute_submitted false) after it ended. Not submitted; needs a separate owner authorization naming request_id 01e4b3c6a9b9497bcac3117b909ed7e2.
- Not done and not claimed: more seeds, a generation metric without teacher forcing, any promotion.

## Learning control v3.1 probe 2 RESULT: reporting schema VERIFIED, READY for v3.1 training (Claude, branch research/native-learning-control-20261221, 2026-12-22, newest; supersedes the HOLD of the probe 1 section below)

- Probe 2 (owner authorized, one submission, commit 467a16b3): job 224493967457362, run 907600433300112, task run 1083623580311141, TERMINATED/SUCCESS in 20 s, free CPU, no GPU, no checkpoint touched. v3.1 TRAINING WAS NOT SUBMITTED.
- Result: 83 of 83 required paths (reasoning accuracy, exact generation, token accuracy, retention accuracy, per arm comparisons, train metrics) arrived with exactly the sent values: 100 percent. The bounded report model predicted the output exactly (held out validation). Name rule: names containing "token" or "trace" are dropped, nothing else seen dropped. Evidence: tests/fixtures/learning_control_probe2_observed.json, tests/test_learning_control_probe2_survival.py, docs/research_intelligence/LEARNING_CONTROL_V31_PROBE2_RESULT_20261222.md.
- Verified schema (shared with Antigravity on issue 19): docs/research_intelligence/LEARNING_CONTROL_REPORT_SCHEMA_V2.json (version 2, generated from vincent/learning_control/report.py). Consumers read dev_<state>, retention_<state>, dev_delta, dev_vs_step0_*, retention_delta, retention_vs_step0_*, learning_<arm> train metrics. Do not depend on any key containing trace or token.
- READY (cpu_prepare READY, compute_submitted false): v3.1 commit aebb27049df513694f2f67a9a906482c29cacd74, sha256 118c4f1fd221f35ba19ae11d142236ed5449fdd5dd4ae08744ec5ca0a7de062c, digest 63265235c4a9582cfaadd23f4159b4197411680873561512fc5ba5c63db09a73, CI 50941141096, about 2.5 h free CPU.
- Next step belongs to the owner: a fresh explicit authorization naming that exact v3.1 request. The probe authorizations are consumed.

## Learning control v3.1 probe 1 RESULT and HOLD (Claude, branch research/native-learning-control-20261221, 2026-12-22, newest; corrects the v3.1 PREPARED section below: its commits c7cee584 and 0b20740b are superseded)

- One authorized free CPU probe was executed: job 985911463228349, run 1033367392754187, task run 590247250062747, TERMINATED/SUCCESS in 35 s, probe commit 0b20740b. No GPU, no paid compute, no checkpoint touched. v3.1 TRAINING WAS NOT SUBMITTED.
- Finding: the bounded run report drops every key whose name contains "trace" or "token" (so trace_exact, trace_token_acc, trace_letter_acc, retention_token_acc and most per arm trace comparisons never arrived), drops strings, cuts lists at 40 and nulls values 5 or more levels deep. Verdict: HOLD. Details and the model of the rule (tested against fixtures tests/fixtures/learning_control_probe1_*.json): docs/research_intelligence/LEARNING_CONTROL_V31_PROBE1_RESULT_20261222.md.
- Fix (reporting only; training implementation and config unchanged): report.py now carries every metric under names that survived (dev_<state>, retention_<state>, dev_delta, dev_vs_step0_*, retention_delta, retention_vs_step0_*: loss, accuracy, exact, acc, mean_nll, teacher_forced_accuracy, generated_exact ...), and report.missing_after_bounded proves survival under the calibrated model. Free GitHub CPU green: run 50941228964 (tip 467a16b3).
- READY, not submitted: v3.1 commit aebb27049df513694f2f67a9a906482c29cacd74 (sha256 118c4f1fd221f35ba19ae11d142236ed5449fdd5dd4ae08744ec5ca0a7de062c, digest 63265235c4a9582cfaadd23f4159b4197411680873561512fc5ba5c63db09a73, CI 50941141096); probe 2 commit 467a16b39407328583ddd3506f0b59fc01a7c4ac (sha256 77c862cefa602d62510d1e23a5009afee5c5543f93cd04e64af80d124ae1408f, digest c770953049d3a5605837401548a15f0f2363f01e9593adc41cd6d715150b38fa, CI 50941228722).
- Survival of the NEW names is predicted by the model, not yet observed. Next step belongs to the owner: a fresh authorization naming the exact request, recommended probe 2 first (about 35 s), then v3.1 training separately. The authorization used for probe 1 is consumed.

## Learning control v3.1 PREPARED, NOT SUBMITTED (Claude, branch research/native-learning-control-20261221, 2026-12-22, newest; supersedes the "accuracy not available, no resubmission" planning line of the v3 RESULT below, which stays true for v3)

CPU-first directive stays in force (owner, main 2d4f4a6e): free CPU only, no GPU, no paid compute. No Databricks submission was made for v3.1.

- Question: can the accuracy metrics missing from the v3 report be recovered without retraining? NO. The child wrote only a temporary receipt, stdout and stderr went to DEVNULL, weights were restored in memory and never saved, and the bounded run_status report dropped strings, result.step0.trace, result.arms.*.final.trace and token accuracy fields. Evidence in docs/research_intelligence/LEARNING_CONTROL_V31_PREPARED_20261221.md. v3 accuracy stays "not available".
- Fix (reporting only): vincent/learning_control/report.py. retention_full adds retention exact; summarize builds depth 2 dictionaries of plain numbers (reasoning accuracy = trace_token_acc and trace_letter_acc, exact generation = trace_exact (greedy decode reproduces the gold response, a lower bound of end to end accuracy, proven equal to teacher forced all-position argmax by a CI test), retention_token_acc and retention_exact, per arm comparisons learning_delta, learning_vs_step0_control, learning_vs_step0_choice_aux), repeated under several stable names because the report sanitizer rules are unknown.
- Training implementation unchanged and pinned: lowmem.py 2baf2212, control.py e8042cff, native_job.py 88f4776e. v3.1 CFG equals v3 CFG.
- Tests: tests/test_learning_control_report.py (7) and tests/test_learning_control_v31_notebooks.py (4). Free GitHub CPU green: run 50936056791 (aa9f6865), 50936438429 (0b20740b), final tip run 50936995203 (2ac3074f). Receipts on issue 19.
- Prepared and READY (cpu_prepare, CPU, paid_compute false, compute_submitted false):
  - v3.1: commit c7cee584883f494155daed219d1e21bcf678a3e9, notebooks/research/cpu_native_learning_control_v31.py, sha256 4553ad7e5f267eb5715123fce755b9b1b14db86b1c22ba819f2a7ff427907243, review digest 215072cb96790583c74518fcbd5d754002a73972b4bcc6990ea878188fe51b0c, reviewed research CI run 50936919335.
  - report probe (no model, no data, synthetic sentinels): commit 0b20740b1d031dfe755be679b5a9f84405fa6d77, notebooks/research/cpu_learning_control_report_probe.py, sha256 0e6cc6929312253a408fdbcfbdf0a77b334efc03ecc8465a850ab0ff8431ffe9, review digest 9e971d9e4366502c3c95a03b7ab267c4eed2817b6edd8f597f9eff0f013c1f64, reviewed research CI run 50936438288.
  - Do NOT use commit 9c0079e0 (superseded, review run 50936683969 failed integrity as designed).
- Next step belongs to the owner: a FRESH explicit authorization naming the exact request. Recommended order: the probe first (seconds), then v3.1 (about 2.5 h). Any submission through vincent_general_execute_job needs that authorization; the one for v3 is consumed. Do not resubmit v3 or submit v3.1 without it.

## Learning control v3 native pilot RESULT (Claude, branch research/native-learning-control-20261221, 2026-12-21, newest; supersedes every "not submitted" statement below)

State: ONE authorized v3 Databricks CPU run completed on free CPU (workload research-cpu-v1, no GPU, no paid compute). Job 172093900781140, run 597489853552873, task run 995202375789685, report status NATIVE_LEARNING_CONTROL_PILOT_V3_COMPLETE, result SUCCESS, 8899 s of a 13500 s budget. It was not resubmitted and nothing is running now. Full result: docs/research_intelligence/LEARNING_CONTROL_V3_RESULT_20261221.md, raw bounded report: experiments/learning_control/results/v3_native_pilot_report_20261221.json.

* Qualification before the single submission: notebook cpu_native_learning_control_v3.py at commit 4f27608807a995d18f8a45e039c0e91bd4a16277 (sha256 a895974f57de37a442ce1abcf41a5429336e13aad15a5513569b798d3ea0294f), review digest e2227bf30e5b47357b412bb50bc9c38f3b9545115089dc06693161e273c223ed, reviewed research CI run 50850172163 (owner push, success), cpu_prepare READY, no concurrent native run, request_id e2227bf30e5b47357b412bb50bc9c38f.
* Scope and safety: all 73,586,059 fp32 parameters of the real parent were trained (the 72.2M figure was the random fixture count), fp32 AdamW, effective batch 4, 320 optimizer steps (160 per arm). parent_unchanged, frozen_unchanged and trainable_restored true, checkpoint_writes 0, remote_bytes_written 0, 68 source pins verified, 27 banks, 56 blocks, 617,426,443 semantic coefficients.
* Memory (actual): peak RSS 4.52 GiB (projection was 3.9 GiB, low by 0.6 GiB), host 15.28 GiB total, 7.39 GiB available at start, minimum available 4.20 GiB during the run.
* Speed (actual, 4 threads): median step 21.87 s control and 21.19 s choice_aux, 3500 s and 3450 s of training per arm, about 1950 s for restore and evaluations. About 1.8x slower than the CI runner step (different machine).
* Learning: training loss fell 8.05 to 1.08 (control) and 8.85 to 2.03 (choice_aux), single batch values. Paired response CE choice_aux minus control = +0.151 (the repair was worse than control). Retention CE 5.82 at step 0, about 4.04 (choice_aux) and 4.11 (control), choice_aux minus control = -0.062; no sign of forgetting on that metric, but the fall is not proof of preserved skills.
* Accuracy is NOT reported: the bounded run_status report omitted trace_exact, token accuracy and letter accuracy and nothing else was written, so no accuracy number exists. Do not infer it from loss.
* Claim boundary: quality_claim_allowed false, promotion_allowed false, one seed, 64 evaluation programs, descriptive only.
* Next (owner decision, new explicit authorization naming the exact request): a notebook revision that returns the accuracy fields and/or more seeds; never resubmit automatically. Request record LEARNING_CONTROL_DATABRICKS_REQUEST_V3_20261221.json describes the prepared state (flags false) and is historical.

## Learning control low memory v3 (Claude, branch research/native-learning-control-20261221, 2026-12-21)

State: v3 low memory step verified on free GitHub CPU; notebook v3 prepared; nothing submitted; no native Databricks execution active. Full handoff: docs/research_intelligence/LEARNING_CONTROL_HANDOFF_20261221.md, v3 details docs/research_intelligence/LEARNING_CONTROL_LOWMEM_V3_20261221.md, inputs docs/research_intelligence/LEARNING_CONTROL_PREPARE_INPUTS_20261221.md.

* Why: the v1 pilot held at LOAD (about 70 s, no training, parent unchanged, authorization consumed) and the batch 4 fp32 step peaks at about 5.1 GiB locally (about 6.3 GiB projected on the host) against about 6 GiB available. v2 (7 GiB guard) must not be submitted.
* Measured bottleneck (saved_tensors_hooks, full size random weight fixture, batch 4, 192 tokens): 3.118 GiB saved for backward, 1.932 GiB of it (62 percent, 129 tensors) is the fp32 dequantization of frozen int8 weights, 1.186 GiB is activations.
* Fix: vincent/learning_control/lowmem.py re-dequantizes frozen weights in backward (Int8Linear) and, optionally, accumulates micro batches with exact weights; it reuses the existing dequantization, torch checkpoint pattern and ControlTrainer optimizer. Recommended v3 config: micro_bs 4 (single chunk), recompute, aux exact.
* Verification (CI run 50845674041, contracts 50845673661, commit 74d73451, 4 CPU runner): peak RSS 5.14 to 3.11 GiB (minus 39.5 percent), median step 11.2 s to 11.8 s; loss difference at most 4.8e-07, gradient relative L2 at most 9.3e-08, parameters after an AdamW step within 6.3e-08 of the unmodified step; micro_bs equal to batch is bitwise identical (unit tests incl. all block classes and a full run_job comparison). Local sandbox numbers agree (5.08 to 3.03 GiB).
* Preserved: full 72.2M fp32 trainable scope, effective batch 4, fp32 AdamW, lr 0.0005, cosine warmup 50, clip 1.0, original int8 buffers and the parent checkpoint (never written).
* Not verified: any learning effect on the actual parent, bf16, and real Databricks memory (projection about 3.9 GiB).
* Notebook v3: notebooks/research/cpu_native_learning_control_v3.py, commit 4f27608807a995d18f8a45e039c0e91bd4a16277, sha256 a895974f57de37a442ce1abcf41a5429336e13aad15a5513569b798d3ea0294f. Request record LEARNING_CONTROL_DATABRICKS_REQUEST_V3_20261221.json has every submission flag false.
* Next (owner): supply the reviewed-research CI run id for the exact v3 commit; cpu_prepare READY; fresh explicit authorization naming the v3 request; one submission only. Review digest not yet computed.
* Coordination: issue 19 carries the receipts. No overlap with research/neural-adapter-weight-controller-20261221 and no change to shared native files beyond vincent/learning_control.

## Recovery of missing tasks — 2026-12-21

Databricks 482740778556961 terminated SUCCESS with application HOLD. Actual parent loaded, 57 pins, 27 banks, 56 blocks, parent unchanged, zero updates and remote writes. Three recorded traces failed strict format and correctness on both attempts. The filtered receipt omits the stopping cause. Long fourth prompt or retry is a hypothesis. The one-run approval is consumed.

Recovery source 538558710cc36c32cbc71538f98928b2ce1e399c uses the same private parent and resource limits. Only tasks 4–6 are eligible. Wording and feedback are shorter, so report results separately. Success requires three complete records, all failed first attempts retried, unchanged parent, zero training and remote writes. Compare free generation with first-step ranking of four letter tokens separately. Never execute outputs. Stop on safety or resource failure. Review CI 50738441432 and fresh CPU admission plus separate owner approval required before one recovery job. Keep training, promotion and external datasets disabled.

## Authorized submission — 2026-12-21

The owner explicitly approved this exact six-item, read-only diagnostic in chat. Fresh exact source review matched the pinned digest; fresh PREPARE returned READY with CPU and paid_compute=false. The single authorized submit returned SUBMITTED: job 578080836982441, run 482740778556961, task run 1024959122182476, registered=true, settings_verified=true, accelerator=CPU, paid_compute=false, state=RUNNING. Both provider timeout fields are zero; the reviewed notebook retains its bounded 900-second child envelope. **The authorization is consumed. Do not resubmit.** Read the existing registered run for terminal evidence; no training, writes, quality claim, promotion or production mutation was authorized. No actual inference outcome has yet been established.

## Native read-only CPU recovery — 2026-12-21 (newest)

Owner reconnection verified. The exact current native diagnostic branch is research/native-readonly-coding-diagnostic-20261221, source commit cdf3fcfe1da8e21f9d8ca180847d3dc28f4a2ab0, path notebooks/research/cpu_native_readonly_coding_diagnostic.py. Read the preregistered [diagnostic protocol](docs/research_intelligence/NATIVE_READONLY_CODING_DIAGNOSTIC_20261221.md). No repetition of previously completed baseline or training runs.

- Source review SHA-256 daaa3f1886c96cf521bb88f8a96fefe813e7beb4a3e7c62fff209ed7c045e3f7; V2 digest c5dab73f321a18eb5a9ee14813f05b2889b049a98ead8f4ff15dbcc985b1c760.
- Exact push CI 50736999786, job 156563385479, SUCCESS. GitHub checks source and contract regressions only.
- A fresh read-only PREPARE via V2 execute_job (workload research-cpu-v1, timeout_seconds=0, action=prepare, exact digest prefix) returned READY, accelerator=CPU, paid_compute=false, existing_job_id=null, compute_submitted=false. This resolves the missing dedicated prepare-tool issue using the documented equivalent route, without altering permissions. Do not repeat old baseline (HOLD_HISTORY).
- Authenticated owner decision for this exact new six-item coding/debugging microdiagnostic is pending. No training, live backend integration, checkpoint writes or promotion is authorized by READY alone. Do not resubmit once consumed. Preserve existing unified controller branch; no production or other research changes.

# Current native 617M migration handoff — 2026-12-19

**Controlling branch:** `research/native-617m-migration-20261219`.
**Latest branch head:** `356ce3e0272342a9fb40ee7903ca7e35a45becf1`.
**Exact diagnostic source commit:** `c6ee1c72960620b2d82db5d0e2e5edcfcb2127fb`.
**Base:** `main` at `09b4dd1f2e15730c36f46c00bb5d44a8cecd7c0f`; isolated, not merged.

## Verified current state

- Native target: 617,426,443 semantic coefficients; 27 neural banks; 56 expansion blocks; 29 dataset registrations.
- The former Muse diagnostic incorrectly used the generic standalone loader and had no pin config. Both defects are repaired: the new notebook uses the expanded V9B loader and a separate 27-source Git-blob pin manifest.
- Exact notebook SHA-256: `e79112837f72ae04e032b4cb3db358c176472d5901578a32f5124bab652a17cb`.
- Exact reviewed-research CI: `50523249860` — SUCCESS.
- Exact native contract CI: `50523249788` — SUCCESS; job `155893293689` passed, including source-pin tests.
- First Databricks Free CPU read-only diagnostic: run `771770153961364`, task `843007359161815`, job `562072799834629`; terminal FAILED/INTERNAL_ERROR, report unavailable (`NO_NOTEBOOK_RESULT`). No native measurements were returned. No quota denial reported.
- A retry was blocked by `HOLD_RESERVATION / ALREADY_CONSUMED`; no duplicate was submitted.
- 29 datasets remain unapproved/quarantined. No learning experiment, candidate, promotion or autonomous scheduler activation.

## Next execution gates

Resolve the Databricks no-result task failure and secure a fresh legitimate execution reservation. Separately obtain independent data-rights/provenance admission before any training experiment. Persistent autonomy also requires protected private POSIX storage, authoritative CAS root registry and independent lease/checkpoint custody.

## Permanent constraints

Free CPU only. No GPU, paid compute, local laptop, Vercel, production mutation, main merge, checkpoint promotion or authentication changes. Preserve synthetic results and all negative evidence. Gemini recursive/adaptive mechanisms remain experimental and disabled by default.

---




## Final CI and branch-head reconciliation — 2026-12-19

- Latest branch head at this update: `356ce3e0272342a9fb40ee7903ca7e35a45becf1`. The exact diagnostic source commit remains `c6ee1c72960620b2d82db5d0e2e5edcfcb2127fb`; notebook bytes and config were unchanged by the later documentation-only commit.
- Native migration contract workflow run `50523483253`, job `155893788662`, on branch head `356ce3e...`: **SUCCESS**. It reran the native/cross-system contract suite and source-pin regression after the documentation/handoff update.
- Exact diagnostic-source CI remains: reviewed research `50523249860` SUCCESS and native contracts `50523249788` SUCCESS on `c6ee1c7...`.
- The only actual Databricks diagnostic remains run `771770153961364` FAILED with `NO_NOTEBOOK_RESULT`; no native measurements were returned. The source reservation is consumed and a retry was blocked. The green GitHub CI is not native checkpoint validation.


## Execution recovery — 2026-12-20

- Latest source lineage: granular adapter-stage reporting was added in `f0cf00d4742cfeb261e9f9d577f9c3c5d5a0611b`; source-hash/test updates followed in `dcb732beb9fa5a8cb648672532dd7540730820e6`; exact-path expanded V9B module loading was added in `ce021e6e878c04693767664146d95cadcfe00c74`; its exact reviewed hash was pinned in `c6b0d0a7a007a7f2af4ab1fd0d1990a801f492e8`. The current branch head is `1f61bacb4bdbd42b0b7ad88a9b7eab158af4e884` (no main merge).
- Databricks run `57528023738337` is terminal at the Jobs layer (`SUCCESS`), but its diagnostic report is `FAILED`. Compact failure codes `[6, 9]` map to `adapter_binding_and_parity` (stage 6) and `TypeError` (exception code 9). The original message/traceback was not included in the status receipt. This is not an expanded-fusion import exception; stage 9 in the original map is a different stage.
- PyTorch is already fixed by the pinned CPU dependency bootstrap. The diagnostic now records exact expanded-fusion import status, uses an exact local package-spec loader to avoid runtime package-name collisions, and preserves adapter sub-stage/error/traceback details in the durable report.
- Exact notebook SHA-256: `7129459533f22948a1b19412689dc2028e9dde1d396b8347ebd466f52593c67a`.
- Reviewed-research CI `50561833912` — SUCCESS on `c6b0d0a...`. Native contract CI `50561833873` — SUCCESS on `c6b0d0a...`; pinned CPU dependencies and stand-in native/cross-system contract tests passed. Earlier loader-source native CI `50561726311` failed only because the notebook SHA assertion was stale; the assertion was corrected in `c6b0d0a...`.
- Databricks CPU preparation for the exact reviewed source returned `READY` with CPU-only/free compute. One submission produced registered run `671746222900074`, job `1051861422543456`, task run `613387115967915`, on commit `c6b0d0a...`. The controller's immediate response was `HOLD_READINESS`, but the run is registered and reported `RUNNING`; do not submit another copy. No measured result is available yet.
- A prior preparation attempt on earlier commits returned `HOLD_READINESS`; a separate connection probe showed `global_visibility_attested=false` and missing `inventory_scope_attested` in generic standing-policy diagnostics. The current CPU preparation later returned READY. The CPU route does not require the generic standing-policy or dedicated checkpoint permission claim.
- No new native measurement, optimizer step, checkpoint write, candidate, promotion or training experiment is claimed until run `671746222900074` returns a terminal receipt. Existing 27 banks, 56 blocks, 29 dataset registrations and historical negative results remain unchanged.

## Immediate next gate

Reconcile run `671746222900074` to terminal status and inspect its durable report. If it identifies a remaining adapter TypeError, repair that exact call site, update the source-pin/hash test, obtain successful reviewed and native CI, then request a fresh CPU prepare. Never duplicate the active run. Training/A0–A4 and continuous autonomy remain gated by dataset rights/provenance and private persistent CAS/lease/checkpoint custody.


## Follow-up diagnostic execution — 2026-12-20

- The prior free CPU diagnostic run `671746222900074` (job `1051861422543456`, task `613387115967915`) terminated at the Jobs layer with SUCCESS but returned diagnostic FAILED, failure codes `[99, 9]`. This maps to an unmapped granular stage plus `TypeError`; the report's expanded-loader runtime object was empty and the compact receipt omitted the exception text. The run performed zero optimizer steps and wrote no checkpoint/candidate. It is reconciled terminal.
- Source repair `85597abf52b09473171f36963898a8064f4dddc8` adds stage codes for every granular adapter substage, captures expanded-loader import exceptions before re-raising, and stores failure stage/code/type/message/traceback under runtime diagnostics. Exact notebook SHA-256: `1b85d8777b3a0d3dc1ccf31cd337cc2494bb0862b95d698c5954c38f177530ab`.
- Source-pin/test commit `8489b9f6799e8bd231cead51ab1f24cde9c083a2` pins that exact hash and asserts granular-stage/error reporting. Reviewed-research CI `50562158107` — SUCCESS; native contract CI `50562158116` — SUCCESS. The earlier run `50562132047` failed only because its source-hash assertion still pointed to the preceding notebook hash; the later exact-hash test commit fixed that.
- Fresh CPU admission for `8489b9f...` returned READY. One and only one new free CPU diagnostic was submitted: job `448168208788711`, run `436448533970590`, task `75520270634595`. At this update the run is RUNNING; no terminal report or native measurements are available. Do not submit a duplicate.
- No training, optimizer step, checkpoint write, candidate creation, promotion or A0–A4 experiment occurred in the follow-up diagnostic. The 29 datasets remain quarantined/unapproved. Persistent CAS/checkpoint/lease custody remains unavailable for continuous autonomy.

## Next action

Poll and reconcile run `436448533970590` once it reaches terminal state. Use the newly surfaced stage/error/traceback to repair the precise remaining failure if needed. Do not start A0–A4 learning or activate the autonomous scheduler until dataset rights/provenance and private persistent CAS/lease/checkpoint custody are admitted.


## Runtime adapter recovery and native diagnostic handoff — 2026-12-20

### Verified implementation repairs

- **Gemini uniform-loop defect:** the actual vendored `RecursiveVincentAdapter.__init__` registers `backbone_step_gate` and `backbone_anchor_mix` as `None` unless `share_backbone_layers=True`. Its `_run_shared_backbone_step` unconditionally indexes both parameters on the `mode == "uniform_loop"` path. `GeminiAdapter.recursive_config` now sets `share_backbone_layers=True` only for enabled recursive reasoning without adaptive computation; adaptive-halting mode leaves it false and uses the reasoner path. The wrapper adds ephemeral adapter parameters only; it does not mutate or rewrite the native parent checkpoint.
- **Native invariant receipt:** the 29 registered datasets are included in `measured_native["dataset_registrations"]`, matching the final invariant loop. Without this, the diagnostic raised a `KeyError` despite the separate dataset registry count being available.
- **Report/control-flow boundary:** diagnostic JSON serialization and task-local receipt persistence are separated from `dbutils.notebook.exit`. The notebook exit is outside the `BaseException` handler that classifies model/diagnostic failures, preventing a Databricks control-flow signal from being reclassified as a new diagnostic failure.
- All adapter paths are covered in the CPU contract suite: all vendored Claude/Codex/Gemini imports, Claude verification/experience validation, Codex disabled delegation and active 27-bank routing, Gemini disabled/uniform-loop/adaptive-halting forward calls, Muse disabled identity, runtime dependency lock versions and parent-weight immutability in wrapper tests.

### Exact source and CI

- Latest code/test commit: `caea51d76de45e5a9618e61dd724e6e39495eeae`.
- Branch: `research/native-617m-migration-20261219`; no main merge.
- Exact read-only diagnostic SHA-256: `8539c54d2b719b92b042e932ac1cfaf7e9845777c3f52c028a5bc8e9f67a48d7`.
- Reviewed research CI `50564396541`: SUCCESS.
- Native migration contract CI `50564396607`: SUCCESS. Pinned CPU dependencies, source-pin assertions, expanded-loader import and all vendored adapter runtime tests passed.

### Reconciled native diagnostic receipts

All listed runs used Databricks CPU only, with zero optimizer steps, no checkpoint write, no candidate and no promotion:

- `436448533970590` on source `8489b9f...`: stage 37 `gemini_experimental_forward`, `TypeError`. Root cause was the missing shared-backbone gate/anchor-mix parameters on uniform-loop mode. Repair committed in `34613e7...` and exercised by CI.
- `95408451416267` on source `ec50698...`: checkpoint/invariant stage `KeyError`; the measured topology dictionary omitted `dataset_registrations`. Fixed by the dataset-count receipt change in `5ec9e5f...`.
- `476420136059728` on source `f7b1caf...`: granular stage 47 identified the same missing measured dataset key before that repair was included.
- `845848827719363` on source `5ec9e5f...`: report-assembly stage 53, error code not mapped by the compact status receipt. Receipt construction was split field-by-field in `89948dc...` so the failing operation could be isolated.
- `663989324351287` on source `e6ef72a...`: report-handoff stage 70, unknown exception code. The remaining code path at this stage was post-assembly report emission; the notebook exit signal was inside the diagnostic `BaseException` handler. The control-flow boundary was corrected in `633081d...`, with source-hash and regression checks pinned in `caea51d...`.

The last actual native run above is **not** a successful native diagnostic. The latest report-handoff fix is CI-validated, but its native execution remains pending CPU admission.

### Current Databricks gate

- Latest source review digest: `4db95521f45078b41dc823999c591ce7b736621938548c0f3f48f017dd3db0b7`.
- Exact source review and both GitHub CI gates passed.
- Read-only CPU prepare for commit `caea51d...`, CI run `50564396541`, returned `HOLD_READINESS` with `SCOPED_EVIDENCE_VERIFIED` and `active=0`. No new job was submitted.
- Connection probe: Databricks OAuth/read access verified; visible active jobs = 0; global visibility attestation remains false. Generic standing policy is not configured and reports missing attestations, but the capabilities response explicitly says the generic standing-policy/checkpoint-permission claims do not gate the CPU research route. The CPU controller's present `HOLD_READINESS` is nevertheless a hard gate; no available in-chat administrative action can issue the missing controller readiness/inventory attestation. Do not resubmit or bypass until an authorized controller/owner attestation changes the result to `READY`.

### Remaining migration constraints

- Dataset registry: 29 entries, all quarantined/unapproved. No learning/A0–A4 training experiment until independent rights/provenance admission.
- Continuous autonomous scheduling remains dormant pending protected private POSIX persistence, authoritative CAS root registry and independent lease/checkpoint custody.
- Keep free CPU only; no GPU, paid compute, local laptop, production mutation, main merge, checkpoint promotion or duplicate runs.


## Direct Gemini core invariant and overlay backward-compatibility — 2026-12-20

### Implementation details

- The stage-37 run `436448533970590` is terminal and consumed; do not repeat it. Its original source had Gemini `uniform_loop` entering the shared native forward path while the adapter config left `share_backbone_layers=False`. The vendored constructor then registered `backbone_step_gate` and `backbone_anchor_mix` as `None`, and `_run_shared_backbone_step` indexed those missing values.
- Adapter-level correction already present in commit `34613e75509ee2ca66952b5596abb6b6014eb414` sets `share_backbone_layers=True` for enabled uniform-loop mode; the CI stand-in test already executes that full Gemini path.
- This follow-up strengthens the implementation invariant: the vendored core allocates gates for every `uniform_loop` mode even if a direct config still has `share_backbone_layers=False`; gates inherit the base model device/dtype. Adaptive-halting mode remains on its reasoner path.
- Adapter overlay format v2 explicitly persists gate tensors. The reader permits the exact legacy v1 omission of both gates only for `uniform_loop` plus `share_backbone_layers=False`, restores deterministic zero/.25 defaults, and rejects all other missing/unexpected keys plus any incomplete v2 overlay. Parent weights remain immutable.
- Added a pinned CPU regression covering direct uniform-loop forward, gate initialization/device/dtype, v1 migration, v2 learned gate round-trip, corrupted v2 rejection, and parent checkpoint immutability. The native diagnostic records and validates the Gemini gate schema immediately before stage-37 forward.

### Current gate state before this follow-up commit

- Existing latest source commit: `caea51d76de45e5a9618e61dd724e6e39495eeae`; latest branch head before this follow-up: `7d21ceb8cfba75bfb09bfe236cea12a4f6437758`.
- Latest review/contract receipts before this patch: reviewed research `50564396541` SUCCESS; native migration contracts `50564638618` SUCCESS. The comprehensive cross-system adapter CPU tests and locked CPU dependency checks were already green.
- Prior CPU preparation for the reviewed source returned `HOLD_READINESS` with no active runs. This is a provider-side admission hold; a new Databricks submission is prohibited unless an authorized controller/owner attestation changes the result to `READY`. No hold bypass or duplicate job is permitted.

### Remaining external conditions

- All 29 dataset registrations remain quarantined/unapproved. A0–A4 training remains blocked on independent rights/provenance admission.
- Continuous autonomy remains blocked on protected private persistent storage, authoritative CAS root registry, and independent lease/checkpoint custody.
- Keep the model/checkpoint at 617,426,443 semantic coefficients, 27 banks and 56 expansion blocks unchanged; no GPU, paid compute, local model execution, checkpoint writes, candidate or promotion.


## Reconcile diagnostic HOLD and preserve RNG custody — 2026-12-20

- Corrected source commit `b1082261a7c769791a4e2e7eaa4bb41b669efa98` passed reviewed-research CI `50564980628` and native contract CI `50564980656` (85 tests, 27 subtests); exact notebook SHA-256 was `52753bfbffedc8f536cfc2c1942bdeeaa42a3cf02dc18033c56215ced7584559`.
- Free CPU admission returned READY and one exact-source run `95975759440106` / job `157325826437944` / task `827952750868133` was submitted on CPU, unpaid, `a10=false`, zero timeout override. It is terminal with Jobs SUCCESS but native diagnostic report `HOLD`; zero optimizer steps, no candidate and no checkpoint write. It is a terminal read-only HOLD, not a successful native validation and must not be repeated.
- The bounded run receipt omitted the notebook's `problems` array. Source audit isolated a deterministic false-HOLD path: the notebook snapshots Python/Torch RNG immediately before constructing temporary Claude/Codex/Gemini adapters, whose `nn` module constructors can advance Torch's global RNG; the later continuity check treated this diagnostic-only consumption as persistent mutation. This fix records the consumed states, restores Python/Torch RNG before the final check, and includes explicit `quality_gate.failed` plus diagnostic parity/topology/checkpoint/RNG metrics in the durable result.
- The follow-up source must pass both CI gates and fresh exact-source review before a single new free-CPU run. No duplicate run or CPU/GPU/paid compute route is permitted. If the new structured report still returns HOLD, use its explicit failed reasons to repair the exact invariant before another reviewed diagnostic.


## Diagnostic HOLD report-schema reconciliation — 2026-12-20

- Follow-up source commit `1afbfa2df175d0f882b793fd8a1d7d3ba0d7a462` passed reviewed-research CI `50565408253` and native contracts CI `50565408159` (85 tests, 27 subtests). Free CPU admission returned READY. Run `504783074913089` / job `899739306281455` / task `66517462624060` terminated with Jobs SUCCESS and diagnostic `HOLD`; zero optimizer steps, no candidate/checkpoint write; `a10=false`, CPU-only, no quota denial.
- The nested status reader showed `quality_gate.status=HOLD` but still empty `failed`/metrics because the follow-up initially placed those fields beside `status`. The established error receipt contract is `quality_gate.status` plus nested `quality_gate.result`; the success/HOLD report is now aligned with that structure so the next terminal receipt exposes exact failure reasons and invariant metrics.
- RNG restoration remains in place; do not reinterpret either terminal HOLD as success. A further run requires exact notebook review, both CI gates and fresh CPU READY admission.


## Native coefficient-count reconciliation — 2026-12-20

- Final diagnostic run `1097274743911774` / job `817554807815330` / task `992184387583444` on commit `df3bc5cfaf081010618624a12781a99b4a8a155d` terminated with Jobs SUCCESS and diagnostic HOLD. It used free CPU only (`a10=false`, `cpu_only=true`), zero timeout overrides, no quota denial; zero optimizer steps, no checkpoint write, no candidate, no promotion.
- Stage-37 Gemini no longer fails: shared-backbone gates were present with the expected shape, adapter availability had no missing modules, Claude/Codex/Gemini disabled parity was exact (zero max-absolute logit delta), and the parent checkpoint plus Python/Torch RNG were unchanged.
- The only HOLD was native coefficient accounting: expected 617,426,443; the notebook reported 617,475,595, an overcount of 49,152. The 395 FP32 parameter tensors remained 73,586,059 coefficients; the buffer total was 543,889,536 rather than the established 543,840,384. The architecture registers `rope_cos` and `rope_sin` as `persistent=False`; `named_buffers()` includes these runtime caches while checkpoint `state_dict()` excludes them. Quantization `*_scale` buffers are also explicitly excluded from semantic coefficients.
- Do not alter the expected model size or checkpoint. The diagnostic inventory now derives semantic buffers from persistent `state_dict()` entries after excluding parameter names and `*_scale`; it reports non-persistent buffers/cache shapes and quantization-scale coefficients separately. A synthetic regression fixture proves that non-persistent RoPE buffers are excluded and that persistent peer buffers/scales are counted correctly.
- The diagnostic's structured `quality_gate.result.failed` now contains numeric stage codes (not string placeholders); full textual reasons are separately retained in `problem_details`.
- This inventory correction must pass exact-source review plus both CI gates before a fresh CPU prepare. Prior runs `95975759440106`, `504783074913089`, and `1097274743911774` are terminal and must never be duplicated. The 29 datasets remain quarantined; no training or promotion is authorized.


## Final migration state and external CPU admission blocker — 2026-12-20

### Final source and tests

- Current source commit before this documentation-only receipt: `48466eb14a66d1bbed04004153577f2139304880`, branch `research/native-617m-migration-20261219`; resume anchor retained as `8489b9f6799e8bd231cead51ab1f24cde9c083a2`.
- Exact diagnostic notebook SHA-256: `3d186cff95c09d2862a7faf3bb2a33530f6cef8bc274dc195053fd0c73d16dd3`; source-review digest for that exact commit: `8a83263a95416fb491fde94bdc43ceaf4188c9696943583563b5a730333bd917`.
- Reviewed-research CI `50566558884`: SUCCESS. Native contracts CI `50566558859`: SUCCESS. Pinned CPU runtime and all native/cross-system tests passed: 86 tests and 27 subtests.
- The original Gemini stage-37 TypeError is repaired at both adapter mapping and core initialization; legacy v1 overlays have the narrow two-gate migration, and v2 overlays persist/require both gates. Regression coverage includes direct uniform-loop forward, adaptive mode, v1/v2 overlay compatibility, all adapter-family paths, parent immutability and locked CPU dependencies.

### Reconciled native receipts

- `436448533970590`: stage 37 `gemini_experimental_forward` TypeError; missing shared-backbone gate/anchor parameters on uniform-loop configuration. No optimizer steps/candidate/checkpoint write.
- `95975759440106`: terminal diagnostic HOLD due temporary adapter constructors consuming global RNG after the initial snapshot; no training/checkpoint effects. Fixed by explicitly restoring Python/Torch RNG.
- `504783074913089`: terminal diagnostic HOLD because `quality_gate.result` was not nested in the schema expected by the run journal. Report contract corrected.
- `1097274743911774`: terminal diagnostic HOLD after Gemini forward and every adapter probe succeeded. Disabled Gemini/Codex logit parity was exactly 0; adapters had no missing modules; parent checkpoint and RNG remained unchanged; zero optimizer steps and no checkpoint/candidate writes. The only failure was the semantic coefficient count: 617,475,595 measured versus 617,426,443 expected (49,152 excess). The diagnostic counted `persistent=False` RoPE lookup buffers from `named_buffers()`. The latest source now derives persisted semantic buffer coefficients from `state_dict()`, excludes `*_scale`, and separately reports non-persistent runtime buffers. A synthetic CPU regression verifies this rule. Expected 617,426,443 must remain unchanged.

### Final CPU admission

- On exact final commit `48466eb14a66d1bbed04004153577f2139304880`, source review and both CI gates succeeded, but `vincent_general_cpu_prepare` returned `HOLD_READINESS` (`SCOPED_EVIDENCE_VERIFIED`, `active=0`). No Databricks job was submitted for this commit.
- The read-only connection probe confirms Databricks OAuth and read access, with zero visible active jobs, but reports `global_visibility_attested=false` and missing `inventory_scope_attested`; the authorization diagnostic also lists `reviewed`, `cpu_tests_passed`, `runner_acl_verified`, `free_compute_verified`, and `legacy_launches_retired` as missing attestations.
- This is a genuine external owner/controller readiness blocker. Do not infer `READY` from green CI, do not bypass `HOLD_READINESS`, do not use GPU or paid compute, and do not submit through an alternate API. Resume only after an authorized owner/controller supplies the missing visibility/inventory/readiness attestations and the exact-source CPU prepare returns `READY`.
- The last source-level native diagnostic was run `1097274743911774` on free CPU (`a10=false`, no quota denial, zero timeout overrides). All previous run IDs above are terminal; do not duplicate them.
- The checkpoint remains read-only and unchanged. No optimizer step, training, candidate, promotion, or main merge occurred. The 29 dataset registrations remain quarantined/unapproved; A0-A4 and autonomous scheduling remain gated by data rights/provenance and protected private CAS/checkpoint/lease custody.


## Corrected 617M CPU diagnostic — terminal PASS (2026-12-20 IST)

### Admission and execution receipt

- This entry supersedes the earlier `HOLD_READINESS` for the exact final code source; it does not represent a repair of the separate generic standing-policy attestations.
- Exact reviewed source: `48466eb14a66d1bbed04004153577f2139304880`; `notebooks/research/cpu_muse_cross_system_617m_diagnostic.py`; SHA-256 `3d186cff95c09d2862a7faf3bb2a33530f6cef8bc274dc195053fd0c73d16dd3`; review digest `8a83263a95416fb491fde94bdc43ceaf4188c9696943583563b5a730333bd917`. Reviewed-research CI `50566558884` and native-contract CI `50566558859` were SUCCESS (86 tests, 27 subtests).
- Fresh read-only CPU preparation returned `READY` for this exact commit, digest, CI receipt and notebook path. It reported accelerator `CPU`, `paid_compute=false`, job/task timeout overrides `0`, and no existing job.
- Exactly one submission was made to `research-cpu-v1`: job `799822859192435`, run `1000977301944774`, task `521303172184525`. It terminated `SUCCESS`; the task report was retrieved with `report_status=PASS`, `quality_gate.status=PASS`, and an empty failed list. Runtime: 77,521 ms overall / 67,000 ms task execution. Settings verified CPU-only (`a10=false`, `cpu_only=true`), no quota signal/denial, and zero timeout overrides. Terminal reconciliation returned `TERMINAL`, `executable=false`. Do not duplicate this completed run.

### Native invariant and safety checks

- Exact semantic coefficient invariant: expected **617,426,443**, measured **617,426,443**.
  - Semantic parameters: 73,586,059 coefficients across 395 tensors.
  - Persistent semantic buffers: 543,840,384 coefficients across 125 tensors.
  - Runtime-only non-persistent buffers: 49,152 coefficients across 6 tensors, reported separately and excluded.
  - Quantization scales: 178,040 coefficients, reported separately and excluded.
- Native topology also matched: 27 neural banks, 56 expansion blocks, 29 dataset registrations. The canonical count is the state-dict semantic inventory; do not revert to counting `persistent=False` RoPE caches or alter the expected value.
- Gemini and Codex disabled parity were exactly zero max-absolute logit difference; `missing_adapters={}`. Parent checkpoint unchanged; RNG unchanged after restoring the temporary Torch RNG consumption; Python and Torch states were both restored.
- `optimizer_steps=0`, `training_performed=false`, `candidate_created=false`, `checkpoint_written=false`, `promotion=false`, no completed candidates and no problem details. This validates the diagnostic/compatibility invariants only. It does not establish intelligence improvement, candidate eligibility, or permission to promote.

### Remaining workspace governance and data gates

- Post-run connection probe: OAuth and scoped run-read verified; visible active count `0`; `global_visibility_attested=false`; `standing_policy_valid=false`. Generic standing-policy diagnostics still list `reviewed`, `cpu_tests_passed`, `runner_acl_verified`, `free_compute_verified`, `legacy_launches_retired`, and `inventory_scope_attested` as missing. Capabilities show `standing_policy_configured=false` and `shared_lease=BUSY_OR_UNRESOLVED` even though the CPU run is terminal. The CPU capability contract explicitly says generic standing policy and checkpoint permission claims are not required for `research-cpu-v1`; the exact-source CPU prepare returned READY and its run settings confirm free CPU use. Do not equate that scoped admission with a global workspace-owner attestation or claim the missing keys were repaired.
- The installed Vincent General MCP exposed read-only capability/connection/inventory probes, registration/status/reconcile, exact-source review and gated CPU preparation/submission. It exposed no workspace-owner standing-policy, global-visibility, inventory-scope or runner-ACL attestation mutation operation in this session. Do not synthesize those values, bypass controller gates, use alternate APIs, or use GPU/paid compute to work around them. Obtain missing global attestations through the authorized Databricks workspace-owner/controller process, then verify with fresh probes.
- The dataset registry `vincent/neural_fusion/frontier_dataset_registry.json` (blob `e1c3dcbcacc81023a90befb925d38d71aced6a67`) remains `discovery_candidates_not_admitted`: all 29 records are `pending_review`, each with `training_approved=false`, and revision/license/provenance reviews are unset. Admission requires independently verified access, license and commercial-training permission, upstream provenance, schema, contamination/privacy audits, row-verifier readiness, and phase-specific acceptance where applicable. Therefore there are **zero currently eligible dataset-backed A0–A4 learning experiments**. None was started. The next output-head study in `experiments/v9b_r3/cpu_head_research.py` remains blocked until rights and CPU resource admission are documented.
- Protected private POSIX storage, authoritative CAS root registry, and independent lease/checkpoint custody remain absent for continuous autonomous research. No scheduler activation, candidate, checkpoint mutation, promotion or main merge.

### Resume conditions

1. Do not rerun the successful 617M diagnostic or repeat any completed historical run.
2. Have the authorized workspace owner/controller establish the missing global visibility, inventory-scope, runner ACL, free-compute and standing readiness attestations, then verify them using the supported probes. Preserve fail-closed behavior until then.
3. Complete independent rights/provenance/data-quality admission for one or more specific registry entries; only then select a preregistered A0–A4 experiment with an exact source/data/resource pin and matched controls. Current eligible A0–A4 count is zero.
4. Keep GPU and paid compute disabled. Preserve the immutable parent checkpoint and all prior negative results.


## Final governance, dataset and experiment admission reconciliation — 2026-12-20 IST

### Verified execution preserved

- Native diagnostic `1000977301944774` / job `799822859192435` / task `521303172184525` remains the final actual-model diagnostic. Terminal Jobs SUCCESS, report PASS, quality_gate PASS, 617,426,443 semantic coefficients exactly, 27 banks, 56 blocks, 29 registry entries. CPU-only/free, no quota denial, timeout overrides 0; optimizer steps 0, no training, no candidate, no checkpoint write or promotion. Gemini and Codex disabled deltas 0; parent checkpoint and RNG unchanged. Do not rerun.
- Latest exact read-only source review at code commit `f4e4edbd22083e36001b0265a69e40d8ebbec2c9` covered the diagnostic notebook, config and modified dataset-admission dependency: digest `1d22ce9474fdd752326fe5d327ca81f77bbc61cb5a0054567429aaa1d19d2eb2`. Notebook SHA `9d34d8e3435d55724e232e84a272fe0800189a55d5d660a3b589ba80c34306e8`; config SHA `6ddc4651b3f155fd8d5af1f8e6239cab096799cc37b2580ecba22255be785db3`.
- Reviewed research CI `50569050206`: SUCCESS. Native contract CI `50569050212`: SUCCESS, `92 passed, 27 subtests passed`. The contract tests use stand-in fixtures, not actual private model data. These are code/contract receipts, not training evidence.

### Governance resolution status

- Current capability probe: free CPU workload `research-cpu-v1`, CPU accelerator, paid_compute false, job/task timeout zero; shared lease `IDLE`. Latest scoped connection probe: OAuth and read verified, active-visible count 0, inventory check verified. No stale lease to reconcile. No Qwen480 run or permission was changed.
- Generic workspace owner policy remains invalid/unconfigured: `standing_policy_valid=false`, `global_visibility_attested=false`, `workload_count=0`. Missing flags: `reviewed`, `cpu_tests_passed`, `runner_acl_verified`, `free_compute_verified`, `legacy_launches_retired`, `inventory_scope_attested`. The current CPU admission route is separately exempt from generic standing policy and had already returned READY for the successful diagnostic; do not conflate this with permanent global governance resolution.
- No installed Databricks MCP action can write workspace ACLs, sign owner attestations, inventory all jobs/principals across the workspace or retire legacy launches. Databricks Jobs inventory is scoped to the calling principal and active runs; it cannot establish global visibility. Do not fabricate the six flags, synthesize a generic workload or delete/cancel unknown jobs. A Databricks workspace owner/admin must supply signed full inventory, runner ACL, free-compute and legacy-launch cutover evidence, then a valid standing grant. No production Worker or MCP deployment was made.

### Dataset admission outcome

- Registry blob `e1c3dcbcacc81023a90befb925d38d71aced6a67` remains `discovery_candidates_not_admitted`; 29/29 pending review, 29/29 `training_approved=false`.
- Public metadata/card review for each record is captured in `docs/research_intelligence/DATASET_ADMISSION_AUDIT_20261220.md`. It is not a row-level rights/privacy/contamination/correctness certification. Some cards are mixed or non-commercial; others claim permissive rights but lack the complete evidence chain. No archive/row dataset was read into a training runtime and none was approved.
- Code `0622602eb1583570f402fc763e705c7c31648aa5` hardens `frontier_datasets.admission`: exact evidence schema, independent reviewers, fixed revision, per-criterion evidence references and hashes, time bound, phase scope and Ed25519 verification callback. Without an independently provisioned trust root/verifier, default is `HOLD_EVIDENCE_VERIFIER_UNAVAILABLE`. Logic-only test verifier does not confer authority. Tests commit `854df262dbc3a486db8674ce5cf630c117dbe7f3`; dataset audit commit `bbc531a6e813853ecdecb2c4646270f9af535ce0`.

### A0–A4 protocol status

- Full branch tree and protocol documents were inspected. No canonical A0/A1/A2/A3/A4 protocol manifest, run plan or experiment mapping exists in the inspected branch. Do not infer or rename another project phase as A0–A4.
- Existing R3 evidence: `PREREGISTRATION.md`, `NATIVE_CPU.md`, `INDEPENDENT_EVALUATION.md`, `REPLICATION.md`. They record prior A/B negative outcomes and C/D not ready/not run. Preserve the negative evidence.
- `experiments/v9b_next/PROTOCOL.md` describes offline CPU software diagnostics only, with no private weights, training, or model update.
- `experiments/v9b_r3/cpu_head_research.py` is the next actual-native readout study and requires existing private `native_unification_inputs_v2` corpus/validation, pinned parent, rights/provenance clearance and secure private checkpoint/custody. Those prerequisites remain unverified/admission-blocked.
- Current eligible dataset-backed A0–A4 learning experiments: **0**. None submitted. Do not start until data and custody gates pass and the owner supplies the canonical A0–A4 mapping if that label is a separate protocol set.

### Commits on this research branch

- Admission implementation `0622602eb1583570f402fc763e705c7c31648aa5`; tests `854df262dbc3a486db8674ce5cf630c117dbe7f3`; dataset audit `bbc531a6e813853ecdecb2c4646270f9af535ce0`.
- Pin refresh/generated-notebook alignment: `25f90e84b4e591ecfe12203525ce82c6b8d11917`, `e98fbd0ea17c584b098bdc19b743fb9c34f87ec7`, `2bd0bf341bcffb5cad09c68cc21217d3c12942ba`; exact final pin/test commit `f4e4edbd22083e36001b0265a69e40d8ebbec2c9`.
- All updates remain on `research/native-617m-migration-20261219`; no main merge, production deployment, GPU, paid compute, local training, checkpoint mutation or Qwen interference.

### Required external authority

Only a Databricks workspace owner/admin can complete global workspace inventory/ACL/runner/legacy-launch attestations. Dataset admission requires an independent two-reviewer evidence bundle, an external Ed25519 trust root and private custody evidence. Until those are delivered, preserve fail-closed controls and do not run A0–A4 training.


## Adaptive growth controller handoff — 2026-12-20

Isolated branch: `research/native-adaptive-growth-20261220`, base `4d6e1b65bc0eab1a53f75ca0dcef32d4c82cdc18`. Added `experiments/vincent_unified/growth_controller.py` and integrated the post-campaign proposal into `NativeResearch.run` / `propose_growth`. The controller uses the existing zero-initialized residual rank mechanism, requires verified replicated actual-native development receipts, and returns a new bounded confirmation plan or HOLD. No checkpoint mutation, auto-submission, training, promotion, scheduler activation or production deployment. Default HOLD because an independent verifier/trust root is not provisioned. Existing native data/custody/owner gates remain intact. The current branch-only CI checks pure policy and actual native supervisor integration on a synthetic journal; CI receipt pending. See `docs/research_intelligence/NATIVE_ADAPTIVE_GROWTH.md` for the signed receipt contract, limitations and operational requirements.


## Adaptive growth v2 implementation — 2026-12-20

Prior v1 commit `2f8be306190a06dcf81a329d019acc49a2b4783a`: growth contracts 50573630166 and reviewed research 50573630167 both SUCCESS. The v2 successor remains on the isolated growth branch. It expands the authorized native research menu with trainable internal FFN width, causal transformer depth, independently routed new experts, and readout options. Added parameter-count formulas, conservative snapshot/optimizer estimates, live remaining-storage checks, exact initial disabled-path parity, scoped snapshot identity, and concrete dual Ed25519 verifier adapter. New architecture plans remain unsigned/unadmitted until protected review; no actual model experiment, checkpoint write, GPU/paid execution, production change or Qwen interference. V2 CI pending; no actual model improvement claim. Global hidden-width resizing, original-router migration, standalone overlay checkpoint promotion, external trust key provisioning, real dataset/compute/custody/lease admission and live activation remain separate gates.

## Session recovery and execution continuation — 2026-12-20 IST

### Recovered branch state

- Repository default branch is `main`; no changes to main are authorized.
- `research/native-adaptive-growth-20261220` head: `eaef0bb276a2282aef714d3b4db7bec1464c2ea5`. Its immediately preceding commits are `2f8be306190a06dcf81a329d019acc49a2b4783a` (V1) and `4d6e1b65bc0eab1a53f75ca0dcef32d4c82cdc18` (native migration base). No later V3 commit exists on this branch.
- `research/native-617m-migration-20261219` head: `4d6e1b65bc0eab1a53f75ca0dcef32d4c82cdc18`; its final governance reconciliation is `docs/NATIVE_GOVERNANCE_AUDIT_20261220.md`.
- `research/qwen480-lossless-cache-20261220` head: `178837c2ffce44c0fc151dea6490acdb735bc2da`. Preserve independently. Its last documented evidence is synthetic/one-layer only; do not repeat consumed real-weight probes or start full-model work.
- Read this file and branch `AGENTS.md` before every continuation. Do not repeat the three branch scans or the completed run IDs below.

### Recovered V2 implementation and CI

V2 commit `eaef0bb276a2282aef714d3b4db7bec1464c2ea5` adds:
- Readout, internal FFN-width, causal-depth and independently routed expert overlays.
- Formula-based parameter and minimum snapshot/optimizer/gradient accounting.
- Zero-impact initial overlay parity, preserved parent tensor names and scoped snapshot/optimizer/RNG recovery.
- A dual-Ed25519 verifier adapter that requires separately provisioned keys and an independently trusted receipt checker.

Verified workflows on this exact head:
- `50574492860`, “Vincent native adaptive growth contracts”: SUCCESS. Logs show 15 growth-controller tests, 4 architecture-policy tests, 1 synthetic-supervisor integration test and 3 architecture tests passed (4 operator subtests). These use generated fixtures/synthetic journal state.
- `50574492863`, “Vincent reviewed research”: SUCCESS. Integrity, frozen archive and executor regressions passed.

This is not V3, not actual-checkpoint growth, and not evidence of intelligence improvement. The implementation preserves the 617M parent by attaching disposable overlays; it does not implement global `d_model` resizing, original router migration, standalone overlay checkpoint promotion or cumulative growth across a newly admitted parent.

### Actual-model evidence recovered — do not rerun

The existing Databricks free-CPU read-only diagnostic `1000977301944774` is terminal SUCCESS with retrieved report PASS:
- Exact semantic count: 617,426,443 (73,586,059 parameter + 543,840,384 persistent semantic-buffer coefficients).
- Topology: 27 neural banks, 56 expansion blocks, 29 dataset registrations; measured `d_model=128`, 3 base layers.
- CPU-only/free; 0 optimizer steps; no training, candidate, checkpoint write or promotion; parent and RNG unchanged; disabled Codex/Gemini max-absolute logit deltas 0.
This validates the original native model inventory and read-only compatibility diagnostic only. It does not validate any growth overlay against actual checkpoint weights. Historical failed run `57528023738337` is preserved as a failed diagnostic report; do not repeat it.

### Immediate implementation order and hard gates

1. Design and implement a separate global hidden-dimension migration for the native `VincentNativeLM`, not a relabeling of the existing internal-width overlay. Preserve the original immutable parent and 617,426,443 inventory as the baseline; create a disposable candidate lineage. Cover attention head mapping and RoPE, RMSNorm scaling, peer bridges/router, embeddings, final norm and LM head. Require exact initial-logit/aux/routing parity, complete tensor accounting, scoped snapshots and rollback before any actual-model trial.
2. Extend the persistent trust adapter only against externally provisioned owner/evaluator public roots and a protected authoritative receipt/replay/custody service. No production roots, signing authority or receipt service are present in this repository/session; fail closed until provided.
3. Use only the reviewed `research-cpu-v1` route for approved, exact-source, non-GPU free CPU work: source review with dependencies=[], successful owner-push reviewed CI, then read-only CPU prepare. Submit only on READY with owner authorization. The current global Databricks readiness probe remains unresolved: `standing_policy_valid=false`, `global_visibility_attested=false`, workload_count=0, and missing `reviewed`, `cpu_tests_passed`, `runner_acl_verified`, `free_compute_verified`, `legacy_launches_retired`, `inventory_scope_attested`. The installed MCP has no workspace-owner ACL/inventory/attestation mutation tool. Do not synthesize these facts or bypass HOLD.
4. Keep cumulative training/evaluation/rollback disabled until protected private POSIX storage, an authoritative CAS root registry, independent lease/checkpoint custody and rights-cleared training data are available. All 29 dataset records remain pending/unapproved; eligible dataset-backed A0–A4 runs = 0.
5. Keep coding-intelligence/self-correction integrations disabled until actual-native parity and independently evaluated matched-control gains are demonstrated. Existing disabled-path parity is not proof of coding quality uplift. Preserve the negative Gemini recursive/adaptive evidence.
6. Keep Qwen480 separate. No main merge, production deployment, GPU, paid compute, local heavy compute, checkpoint destruction or promotion.

### Current external blockers

- Workspace-owner/admin must deliver signed global principal/job/ACL and legacy-launch inventory, runner identity/ACL and free-compute evidence, and the valid standing-policy registry.
- An independent owner/evaluator trust-root pair and authoritative receipt/custody verifier must be provisioned outside this public repository.
- Dataset rights/provenance/privacy/quality must be independently admitted for the exact data revisions used by any learning experiment.
- Protected persistent POSIX/CAS/lease custody is required before autonomous multi-cycle training or rollback can be activated.

### Exact recovery references

- Current adaptive branch: `research/native-adaptive-growth-20261220@eaef0bb276a2282aef714d3b4db7bec1464c2ea5`.
- Base migration: `research/native-617m-migration-20261219@4d6e1b65bc0eab1a53f75ca0dcef32d4c82cdc18`.
- Qwen480 independent branch: `research/qwen480-lossless-cache-20261220@178837c2ffce44c0fc151dea6490acdb735bc2da`.
- V2 CI: `50574492860`; reviewed CI: `50574492863`.
- Actual-model diagnostic to reuse as evidence, never re-execute: `1000977301944774`.


## V3 implementation state — 2026-12-20

### Current branch and commits

- Branch: `research/native-adaptive-growth-20261220`.
- Recovered V2 commit: `eaef0bb276a2282aef714d3b4db7bec1464c2ea5`.
- V2 native growth contract CI: `50574492860` SUCCESS; reviewed workflow `50574492863` SUCCESS.
- V3 global-width source commit: `e234630c838da6f4380b39c68970c8bb693fdd0e`.
- V3 inventory/import correction + trust/contract suite: `e9c64882eb01903a658bcddd27c0c05fc705ff68`.
- Current growth CI: `50577222311` (in progress at this handoff update); reviewed research CI: `50577222336` (queued).
- Intermediate V3 CI `50576832062` failed at the contract run after the first commit; the import path defect was corrected in `e9c6488`. Treat only terminal current-head CI as validation.

### V3 implemented engineering

- New `vincent/neural_fusion/vincent_native/global_width.py`: repeatable whole-head width segments, old-parameter identity preservation, zero old-output/new-input blocks, segment-local RMSNorm, extended embedding/QKV/KV/O/router/peer/final-norm/LM-head paths, exact graph-derived added-parameter costing, and a forward parity receipt.
- `VincentNativeLM` reconstructs expanded hidden segments from config manifests and deterministic seeds. Expanded peer blocks are rebuilt at base width, extended, then loaded into the same strict state dictionary.
- Unified engine has a global_width architecture operator and migrates old StreamAdam moments/clocks to a new optimizer graph without resetting them. It retains checkpoint-semantic parameter/persistent counts separately from the dequantized optimizer's live parameter count.
- `trust_registry.py` adds root-signed registry verification, distinct owner/evaluator Ed25519 roles, expiry/revocation/version rotation, canonical evidence binding, external receipt-checker callback and durable SQLite nonce replay protection. No signing keys or external registry are provisioned.
- CPU-only GitHub Actions now includes synthetic global-width and trust-registry test modules.

### Explicit engineering limits

- Global width supports the native graph only when V2 root-attached overlays/residual hooks are absent. It rejects overlay composition before mutation. An optional native unified-memory component must implement its own hidden-segment extension interface or the path rejects it.
- Checkpoint reconstruction and parameter/moment migration are contract targets; actual private 617,426,443-coefficient checkpoint reconstruction, expansion and training have not yet been run.
- The 27-bank/56-block tests are synthetic fixtures, not the actual base checkpoint.
- The global-width helper tests parity on a supplied probe; it is not a substitute for independent held-out coding/reasoning/retention panels or matched training budgets.
- The trust adapter needs a separately operated root public key, versioned registry and authoritative receipt/custody/replay service. Local test fixtures are not production attestations.
- The existing autonomous supervisor journals development work, but multi-cycle actual training/promotion/rollback is not operational without protected POSIX/CAS/lease custody and approved datasets.

### External blockers remain active

- Workspace-owner/admin must attest global principal/ACL visibility, exact inventory scope, runner ACL, free-compute authorization and legacy-launch retirement. Latest Databricks global readiness remains HOLD; no MCP writer exists for these owner attestations.
- All 29 dataset registrations remain pending/unapproved; there are zero eligible dataset-backed A0–A4 experiments.
- Protected external trust roots and evidence custody/replay service are absent.
- Do not repeat Databricks diagnostic `1000977301944774`; it is the existing read-only native inventory receipt only.
- No GPU, paid compute, local heavy computation, Qwen480 interference, main merge or production activation.

### Next validation order

1. Resolve the current GitHub run `50577222311` terminal status and fix genuine failures on this branch.
2. Require exact current-head CI SUCCESS for the new synthetic global-width, checkpoint reload, optimizer-state and trust-registry tests.
3. Reconcile any test-reported parameter inventory mismatch before claiming formula correctness.
4. Keep actual-native work blocked until workspace-owner standing policy, runner/free CPU ACL, dataset admission, external trust roots and protected checkpoint custody are independently established.
5. When and only when all external gates are satisfied, use an independently approved disposable checkpoint candidate; retain the immutable 617,426,443 parent and all 27 banks/56 blocks.


## V3 terminal CI and free-CPU synthetic validation — 2026-12-20

Current branch: `research/native-adaptive-growth-20261220`. V3 commits:
- `e234630c838da6f4380b39c68970c8bb693fdd0e` — global-width graph operator.
- `e9c64882eb01903a658bcddd27c0c05fc705ff68` — engine integration correction, tests, trust adapter.
- `afdcd65495d2f255a7962e134aa09f6814d1274c` — implementation handoff documentation.
- `0de2761428620bb43747fcada2e430f315ec18f6` — synthetic CPU test notebook with exact review trailer.

### Terminal verified automation

| Workflow / execution | Exact source | Result |
|---|---|---|
| V2 recovery contracts `50574492860` | `eaef0bb276a2282aef714d3b4db7bec1464c2ea5` | SUCCESS |
| V3 growth contracts `50577222311` | `e9c64882eb01903a658bcddd27c0c05fc705ff68` | SUCCESS |
| V3 reviewed research `50577222336` | `e9c64882eb01903a658bcddd27c0c05fc705ff68` | SUCCESS |
| Synthetic notebook reviewed research `50577508885` | `0de2761428620bb43747fcada2e430f315ec18f6` | SUCCESS |
| Databricks free CPU synthetic contracts | `0de2761428620bb43747fcada2e430f315ec18f6` | `V3_CPU_CONTRACT_PASS` |

The GitHub growth workflow log confirms 3/3 new global-width tests and 2/2 persistent-trust tests passed. Synthetic repeated expansion validated 128→160→192 width and 4→5→6 heads, exact zero logit/old-hidden-prefix deltas, preservation of 27 bank IDs/56 expanded blocks, strict checkpoint reconstruction, and StreamAdam moment/clock preservation. These are synthetic fixture values, not actual 617M before/after measurements.

The Databricks CPU source review returned SHA-256 `d296b2bf65646a53f1326093a3a64e8841e690eb2f9cdfe042df1459cbb41abb`; review digest `e8d43e13c879c50feb69f32529dc1bcd4ed6baf23554ef667d6ede6a550202e7`. CPU preflight returned READY for `research-cpu-v1`, accelerator CPU, paid_compute=false, zero timeout override. Job `821769521373609`, run `990475129695682`, task `175544950382583` completed SUCCESS; report status `V3_CPU_CONTRACT_PASS`, 38,000 ms execution, `cpu_only=true`, `a10=false`, no quota denial. Terminal reconciliation returned `TERMINAL`, `executable=false`. The notebook did not read private model weights or datasets and did not train or promote a candidate.

The intermediate V3 run `50576832062` on first commit `e234630` failed because of an incorrect module import path. The defect was corrected at `e9c6488`, and the exact-source CI above passed. This failure remains in history.

### Actual-model status and external blockers

- Existing read-only diagnostic `1000977301944774`: 617,426,443 semantic coefficients, 27 banks, 56 blocks. Do not repeat it.
- No V3 expansion, actual-model training, actual before/after parameter inventory, coding/reasoning/learning/retention evaluation, or native quality claim exists.
- All 29 datasets remain unapproved; dataset-backed A0–A4 eligibility remains zero.
- Global Databricks workspace standing-policy/ACL/inventory attestations remain HOLD. The dedicated free CPU workload was READY and used only for synthetic tests; this does not establish global visibility or actual checkpoint access.
- External owner/evaluator trust roots and authoritative custody/replay service remain unprovisioned. Protected POSIX/CAS/lease checkpoint custody remains absent.
- V2-overlay composition and optional unified-memory extension are still fail-closed limits.
- No Qwen480 changes, GPU/paid compute, main merge, checkpoint mutation or production activation.

### Workstream verdict snapshot

1. Global hidden-dimension expansion — PARTIAL: implemented for the native standard graph; synthetic repeated-growth/parity/reload tests pass; V2 overlays and unsupported unified memory reject; actual parent untested.
2. Actual native validation — BLOCKED: preserve the existing base diagnostic; actual weights not accessed or trained; no admitted datasets.
3. Cryptographic trust — PARTIAL: external-root registry verification, Ed25519 owner/evaluator separation, rotation/revocation and durable replay tested; production trust-root/custody services absent.
4. Resource admission — PARTIAL: GitHub free CPU CI plus READY and successful free-CPU synthetic Databricks task; no global standing-policy attestations or real-model admission.
5. Adaptive architecture growth — PARTIAL: global-width operator and live graph-derived parameter cost implemented; benefits remain unproven without matched actual-model evidence.
6. Lifecycle integration — PARTIAL: optimizer moment migration and existing research journal/snapshot path extended; protected multi-cycle candidate custody/rollback unavailable.
7. Execution safety — PASS for the exercised synthetic workflows only; actual-model execution and promotion remain BLOCKED.


## V3.1 engineering continuation — 2026-12-20

Commits on research/native-adaptive-growth-20261220:
- 20ebd7ff05ef890fbbb897d9c986c81f2c8500c0 — POSIX CAS checkpoint custody and execution leases.
- e57756656a54809acfec486a8e7cc41f0f125e71 — CAS/lease tests.
- 268be3a8905528b66abd6bfd45a1503555017d2e — dataset provenance, A0-A4 manifests and public CPU admission.
- c88f37f6c22b37fff5116a87b87a25049bfb3b01 — admission tests.
- 4c95ee4b12ada5e691a3187d302f0f8fa988e8bd — global-width overlay adapter dispatch.
- ce6534f6f7848e59b515b6ed9af98c14349a49a8 — V2 Residual hidden-width adapter.
- e40ea43cb2178a2c29dcd971befc8817cee89211 — LatentMemory hidden-width adapter.
- d652eff408ff4fda13ff8f0f9fa81011344f1e7b — trust verifier binding to CAS/lease campaign receipts.
- 99554c60563f45cdf0d845db5c8ee88a1889bda7 — overlay/memory regression tests.
- 5b0476e5693c3d557439ea5ad76023152f0f62e7 — free CPU V3.1 contract workflow.

New tests are queued through GitHub Actions; do not claim they passed until terminal workflow evidence is inspected. POSIX CAS/leases are implemented locally but still require a protected, durable shared mount and independent custody administration for actual native checkpoints. The receipt adapter requires externally provisioned owner/evaluator roots and a trusted campaign ledger. All dataset records remain quarantined pending license/provenance review. A0-A4 manifests are prepared but remain non-promotable and require admitted datasets, owner approval and trust registry version. Public CPU admission applies only to public synthetic CI; it does not grant private-model access or Databricks workspace authorization.

No actual native checkpoint was opened, modified or trained. Preserve 617,426,443 semantic coefficients, 27 banks, 56 blocks, all parent checkpoints and Qwen480 isolation.


## Native engineering and research handoff — 2026-12-20 (terminal verification)

**Research branch:** \`research/native-adaptive-growth-20261220\`  
**Documentation commit immediately before this handoff update:** \`91aa624cba0f3325236bbd96c1c95961d0d057a4\`  
**No merge to main or production deployment was performed.**

### 1. Terminal GitHub Actions evidence

| Workflow | Run | Tested commit | Result |
|---|---:|---|---|
| V3.1 CPU contracts | \`50580776871\` | \`9c05563ff90f7d11f780c3e199889ebe919e11f4\` | **PASS — 32 tests** |
| Native adaptive-growth contracts | \`50580736707\` | \`0e1ac9b9252257731b0ad512a96b6ff5bb3b747d\` | **PASS — 43 tests** |
| Reviewed research | \`50580776916\` | \`9c05563ff90f7d11f780c3e199889ebe919e11f4\` | **PASS** |
| Qwen480 contract/parity | \`50580307839\` | \`5238952e0af29dd5d37c6017471d7bccc869cb7f\` | **PASS** |

V3.1 test breakdown: 24 admission/coding/custody tests; 3 V2 Residual, unified-memory and combined Residual+LatentMemory overlay tests; 3 global-width tests; 2 trust-registry tests. The 24-test group includes CAS checksum/readback, corruption, storage budget, parent lineage, dry-run and authority-guarded garbage collection, execution lease exclusion, renewal, expiry recovery, stale-owner fencing, malformed-token rejection, and hard-link/permissive-bucket checks.

Adaptive-growth test breakdown: 15 growth-policy; 13 native-coding evaluation; 4 architecture-policy; 3 supervisor integration; 3 native-architecture; 3 global-width; 2 Ed25519 trust. All were synthetic or local contract tests. Qwen480 CI used a local tiny-model/cache fixture; original Qwen3-Coder-480B weights were not opened, downloaded, streamed or run.

The failure history is preserved:
- \`50580721838\` / \`50580736899\` exposed a hard-link test expecting the inventory exception from an earlier read path. The reader correctly failed earlier with \`CUSTODY_FILE_PERMISSIONS\`; commit \`9c05563\` corrected the test to cover both read and inventory paths. Exact-source run \`50580776871\` then passed.
- Earlier failures from the first lease implementation and coding dependency setup remain historical. The lease-inode design and pinned dependency set were corrected, then passed in later exact-source workflows.
- Do not treat cancelled/intermediate runs as successful verification.

### 2. New custody engineering

The V3.1 local custody module now provides:
- SHA-256 CAS object addressing, checksum verification, atomic write/fsync publication and idempotent readback;
- parent-manifest lineage and checkpoint-to-manifest verification;
- byte-budget admission and usage accounting;
- dry-run garbage collection by default; destructive collection requires a separate root verifier, invoked under the CAS publication lock, and preserves lineage roots;
- injected protected remote-object callbacks with immutable put/readback verification (no remote provider or credential is configured);
- durable lease state separate from the stable lock inode, TTL/renewal, single-writer exclusion, monotonic fencing generations, stale-owner rejection and expiry recovery;
- owner-only file/directory permissions and hard-link/symlink/type guards.

**Custody is PARTIAL, not production-ready.** This is a local POSIX contract. No protected shared mount, remote bucket, distributed lease service, authoritative live-root registry, independent custody operator or external disaster-recovery drill has been provisioned. Do not put private checkpoints in GitHub or claim immutable external persistence.

### 3. Coding intelligence and native evaluation

The canonical actual-model campaign contract is \`experiments/vincent_unified/native_coding_eval.py\`, with synthetic tests in \`tests/test_native_coding_eval.py\`. It pins source, parent/candidate checkpoint hashes, tokenizer, dataset/contamination manifests, isolated runner, evaluator ID, task hashes, language/type/split, and at least three independent seeds. Core acceptance languages are Python, JavaScript, TypeScript and SQL; Java, Go, Rust, C++ and C# are supported additional languages.

Campaign admission is distinct from manifest creation and requires owner/governance signature evidence. The paired baseline/candidate receipt scorer checks complete task/seed pairs, signatures, checkpoint/source/runner/evaluator binding, native forward passes versus tool/delegated-agent activity, matched resource budgets, functional/reasoning/repair scores, language/task-type breakdowns, retention and security regressions. It cannot execute code, run the model, authorize training, promote a candidate or issue a scientific improvement claim.

\`vincent/benchmarks/native_coding.py\` is the supplementary benchmark/metric layer and reuses the repository's HumanEval, MBPP, LiveCodeBench and Docker-gated SWE-bench adapters. Existing synthetic benchmark investigations were not repeated.

**Native coding capability remains unmeasured.** Synthetic receipt tests validate the evaluation contracts only. No actual private checkpoint, admitted benchmark corpus or independent sandbox execution was used; no native coding or reasoning improvement has been established.

### 4. Architectural growth and native learning

- Whole-head global hidden-width migration has synthetic repeated-growth, parity, optimizer-state migration and standalone checkpoint-reconstruction coverage.
- Explicit V2 Residual and unified-memory adapters preserve existing behavior through zero-initialized new input/output segments. Combined Residual + LatentMemory growth now has a synthetic logit-preservation regression test.
- Growth policy, parameter budgeting, resource estimation, acceptance/retention gates and independent signed evidence are tested by the 43-test adaptive-growth workflow.
- Exact parent semantic inventory remains **617,426,443 coefficients**, comprising 73,586,059 parameter coefficients and 543,840,384 persistent coefficients, with 27 neural banks and 56 expansion blocks. Preserve existing parent assets and lineage.
- Unsupported/missing overlay adapters reject before mutation; no silent fallback is permitted.

**Adaptive growth is PARTIAL.** Synthetic architecture migration is tested, but the full actual-parent composition of every residual/depth/width/expert/combined operator, all optimizer/checkpoint variants, and multi-cycle actual-model acceptance have not been executed on the private 617M checkpoint. No actual capacity-limitation or performance gain is established.

**Native learning/intelligence improvements are BLOCKED for model execution.** Historical negative results must remain unchanged. No actual interference/fusion/routing/LM-head/generalization experiments were executed here.

### 5. Trust and dataset status

The Ed25519 registry contracts exercise distinct owner/evaluator roles, signed registry verification, key rotation/revocation, nonce replay protection, expiry and fail-closed receipt binding. Production owner root, private role keys, independent evaluator root and remote durable replay service are not provisioned. Tests use synthetic keys only.

The 29 registered datasets remain quarantined. A0–A4 manifest and admission code is preparation scaffolding; it does not verify or grant licenses, consent, provenance, privacy, deduplication, contamination clearance or training rights. There are **zero admitted datasets** for actual native training. Do not copy dataset content or private identifiers into manifests or GitHub.

### 6. Controller readiness

The repository has a bounded NativeResearch supervisor, persistent local journal/snapshot logic, ticketed updates, rollback behavior on local integrity failures, growth proposals based on external signed evidence, and independent acceptance gates. The GitHub controller workflow is a bounded repository milestone/issue scan, not a continuously running research agent.

**Autonomous controller is PARTIAL.** Do not describe the implementation as unrestricted recursive self-improvement. A fully integrated, durable, multi-cycle evaluate→diagnose→hypothesize→authorize→train→independently score→accept/rollback→record loop against real native weights still requires private storage, admitted data, owner/evaluator roots and an authorized CPU execution environment. Self-approval and uncontrolled source mutation remain prohibited.

### 7. Free CPU and Databricks

Free public GitHub Actions CPU is verified for the synthetic contract suites above. Workflows pin CPU-only PyTorch and other dependencies; they do not run private datasets or checkpoints. The repository's Vercel deployment setting disables automatic preview deployment.

Databricks MCP was unavailable in this session. No Databricks job, readiness receipt or workspace authorization was fabricated or attempted. The earlier synthetic V3 contract job remains historical evidence only; it does not satisfy generic workspace standing-policy requirements or authorize actual-model execution. Do not repeat diagnostics or jobs whose terminal evidence is already recorded above.

### 8. Qwen480 isolation

Qwen480 offline communication/cache/agent contracts remain on \`research/qwen480-lossless-cache-20261220\`, with corrected ref-safety wording and passing synthetic parity/contract CI. No original BF16 480B weight bytes were accessed, no full-model inference/streaming/quantization/pruning was attempted, and no hosted Qwen model was called. The approximate 960 GB storage/bandwidth prerequisite remains infrastructure-dependent. Native development remains independent of Qwen480.

### 9. Workstream verdicts

| Workstream | Verdict | Evidence / remaining limit |
|---|---|---|
| V3.1 synthetic regression contracts | **PASS** | 32 tests; exact-source run \`50580776871\`. Actual model remains untested. |
| Global hidden-width migration / optimizer / reload | **PASS** for tested synthetic graph | 3 global-width tests; repeated expansion and optimizer-state preservation. Not actual 617M. |
| V2 Residual + unified-memory composition | **PASS** for tested adapters | 3 overlay tests including combined Residual+LatentMemory. Other unsupported combinations remain fail-closed. |
| Checkpoint custody | **PARTIAL** | Local CAS/leases, lineage, GC guard, budget and corruption tests pass; external storage/root registry/independent custody absent. |
| Cryptographic trust | **PARTIAL** | Synthetic Ed25519 owner/evaluator/rotation/replay tests pass; production root/key/replay service absent. |
| Dataset admission | **PARTIAL / BLOCKED externally** | 29 records prepared and quarantined; 0 actual admissions. |
| Native coding evaluation pipeline | **PARTIAL** | Signed multi-language manifests and evaluator contracts pass; no actual model inference or benchmark receipts. |
| Adaptive neural growth | **PARTIAL** | Policy and synthetic growth tests pass; full actual architecture campaign and objective performance comparison not run. |
| Neural learning bottlenecks | **BLOCKED** | No actual private model weights or admitted training/evaluation datasets. |
| Autonomous controller | **PARTIAL** | Bounded supervisor/integration contracts pass; no authorized persistent actual-model loop or auto-promotion. |
| Free GitHub CPU execution | **PASS** for exercised synthetic suites | Public Actions runs succeeded. No GPU, paid resource or private data used. |
| Databricks actual-model compute | **BLOCKED** | MCP unavailable; workspace ACL/standing policy and owner attestations absent. |
| Qwen480 offline integration readiness | **PASS** for synthetic contracts only | Contract/parity run \`50580307839\`; original 480B weights untouched. |
| End-to-end actual native campaign | **BLOCKED** | Real data, checkpoint custody, trust, evaluator and authorized compute prerequisites missing. |

### 10. Exact owner actions required before actual-model campaign

1. **Databricks owner/admin:** restore authorized Databricks access; attest workspace global visibility, runner ACLs, inventory scope, reviewed state, successful CPU self-tests, free-compute entitlement and retirement of legacy launch paths. Authorize only the intended free CPU workload. Do not bypass standing-policy HOLD.
2. **Dataset owner/legal/privacy reviewers:** independently verify rights/license, source provenance, allowed use, personal-data/privacy/security review, deduplication and contamination for each of the 29 datasets; sign separate admission evidence. No dataset becomes eligible before every applicable gate passes.
3. **Checkpoint/custody owner:** provide authorized read-only access to the actual parent checkpoint and its SHA-256, semantic inventory and lineage; provision private protected versioned storage, owner-only ACL, authoritative root registry, immutable CAS semantics, durable fencing/leases, independent verification and recovery/restore test.
4. **Trust owner:** provision the external Ed25519 trust root and distinct owner/evaluator signing keys via a secure secret manager, define rotation/revocation, and provide durable replay/nonce storage. Private keys must never be committed.
5. **Evaluator/security owner:** provision pinned disposable network-isolated sandboxes for each target language, independent scoring/signing, runner image digests, test-data control and auditable receipts. Local rlimits alone are not a network/security boundary.
6. **Compute owner:** attest that free CPU capacity, wall-time, memory and protected storage budgets cover the actual campaign. No GPU/paid fallback without separate explicit authorization.
7. **Research owner:** approve the preregistered A0–A4 manifest and actual baseline/held-out split after dataset and trust admission; provide a signed campaign authorization bound to the immutable manifest. Acceptance criteria must be frozen before running candidate experiments.

### 11. Resume point

Resume from the current branch head after verifying it. The last fully terminal source verifications are V3.1 run \`50580776871\` on \`9c05563...\`, adaptive-growth run \`50580736707\` on \`0e1ac9...\`, and reviewed-research run \`50580776916\` on \`9c05563...\`. Documentation updates followed these source commits; rerun checks if source code changes after the verified commits. Do not repeat the old base-model diagnostic, prior synthetic Databricks job, or completed synthetic benchmarks.


## 2026-12-20 implementation continuation — CI fixes, custody, coding and combined growth

### Verified source changes
- 8babcc7a06a9c6b99192f6298d93e6e55b40380c corrected the original stale global-width regression assertion to require GLOBAL_WIDTH_OVERLAY_ADAPTER_REQUIRED and verified the rejected migration leaves dimensions, parameter inventory and state tensors unchanged.
- 95cd9827e100c8f2e8189112b63a024d5df28681 changed V3.1 CI to install torch 2.6.0+cpu explicitly and assert CUDA is unavailable. Run 50579713114 SUCCESS verified this exact CPU-only path.
- c24e708df3f524a59d3d38e864ba27d074c576c2 and dceaf473726f2840124ff554dccbfa06c662bc89 harden lease token type/hex validation and test malformed values.
- 1a47168f46fb1f4d9f8244e4635bb99a781ecf24, 26f3787e71a483f183fd1a2b2e69a05a20b64a48, and 4394475a16fb8e2eef4dce26156622d4373fef44 harden autonomous controller journal/lock ownership, permissions, no-follow access and nonblocking lock semantics. Symlink and permissive-mode regressions pass.
- d0e091ff952ca9da9bd7b68418b5851c7b737fc, 2e7c06a74e382ac1982471d33ae90a119bc86c11, 324c3808e2af2546856de9b1a6e1679292b9f969, 558738e329a2f343a6fc8fd439bcc81a182fad07, 414535bee449dc1b3f391d6031e38c488422f821 and 0265a7cafb8e902e4e3c7291bfc5874974d11de5 add the native coding campaign, independently signed admission and receipt gates, task-type scorecards, measured repair/pass@k/resource metrics and strict matched CPU/token checks. Synthetic-only contracts do not run generated code or a model.
- ff5976d491b0babd8f59c14a9dae25a05c064c9e, fb38d1aa61b05936ef1c8c83a47de26219224402 and 9c05563ff90f7d11f780c3e199889ebe919e11f4 strengthen CAS permission/hard-link validation and its adversarial tests.
- 86d1c3a7ab261da2cb7c0d958792c630bbb38ddc adds combined Residual + LatentMemory growth parity; 0e1ac9b9252257731b0ad512a96b6ff5bb3b747d removes a scalar tensor conversion warning in finite-range checks.
- f45c235083cc8492a0b2cfd6a5fae2164f448f1e documents the native coding protocol. The branch's native_coding_eval.py is the signed campaign/receipt contract; vincent/benchmarks/native_coding.py is the separate benchmark receipt/evaluation layer. Both are protocol infrastructure, not executed model evidence.

### Terminal GitHub Actions
| Run | Source | Result |
|---|---|---|
| 50579713114 — V3.1 CPU contracts | 95cd9827e100c8f2e8189112b63a024d5df28681 | SUCCESS; CPU-only wheel and corrected global-width test |
| 50580578007 — V3.1 coding/custody contracts | f2fe944af856926326dfc938f82df846cdff4e1b | SUCCESS; 23 coding pipeline tests, 2 overlay, 3 global-width, 2 trust tests |
| 50580663878 — adaptive growth/coding contracts | 0265a7cafb8e902e4e3c7291bfc5874974d11de5 | SUCCESS; 13 native-coding scorecard tests and growth/architecture/supervisor suites |
| 50580736707 — adaptive growth contracts | 0e1ac9b9252257731b0ad512a96b6ff5bb3b747d | SUCCESS; growth controller, coding scorecard, architecture policy, supervisor, global-width and trust suites |
| 50580776871 — V3.1 CPU contracts | 9c05563ff90f7d11f780c3e199889ebe919e11f4 | SUCCESS; CPU-only PyTorch 2.6.0+cpu, 24 custody/admission, 3 combined overlay/memory, 3 global width, 2 trust tests |
| 50580776916 — reviewed research | 9c05563ff90f7d11f780c3e199889ebe919e11f4 | SUCCESS |

Earlier failing runs remain part of the audit trail: original run 50579350786 exposed the stale overlay error assertion; run 50580721838 exposed the first hard-link test's wrong expected layer. Both were corrected, and the exact-source reruns above passed.

### Qwen480 branch
The isolated Qwen branch now has explicit task/result envelope and checkpoint-continuity tests. Run 50580307839 completed SUCCESS at 5238952e0af29dd5d37c6017471d7bccc869cb7f: 12 cache tests, 11 envelope tests, and 101 parity pytest tests plus 29 subtests. AGENTS.md and HANDOFF.md on that branch record the boundary. No Qwen480 weights were accessed or changed.

### What remains external
- Do not mark the coding campaign executable or run model evaluation until the external owner signature/key registry, protected checkpoint store, admitted dataset rights/provenance/privacy/contamination evidence, independent evaluator and a network-isolated code sandbox are provisioned and attested.
- All 29 native dataset records remain quarantined. No actual 617M checkpoint or private data was read, changed or trained. No scientific improvement claim exists.
- The local POSIX CAS and lease contracts are tested but are not a shared authoritative distributed checkpoint service; external protected storage/ACL/retention/recovery operations are still required.
- Databricks global workspace ACL/visibility, inventory scope and free-CPU owner attestations remain external. Repository engineering and public CPU CI completed independently; no Databricks job was submitted.
- Preserve immutable parent lineage, 617,426,443 semantic coefficient inventory, 73,586,059 parameter coefficients, 543,840,384 persistent coefficients, 27 banks, 56 expansion blocks, and Qwen480 isolation. No V4, GPU/paid compute, main merge or production activation.


## Terminal native coding admission and trust custody correction — 2026-12-20

- Campaign-level pipeline `experiments/vincent_unified/native_coding_eval.py` and benchmark receipt pipeline `vincent/benchmarks/native_coding.py` are distinct but complementary. Both require pinned task/checkpoint/dataset/runner identity, independent verifier receipts and a separate owner-signed admission. Neither can run code or authorize promotion by itself.
- The benchmark builder now always emits PREPARED_HOLD/execution_allowed=false. `authorize_campaign_manifest` verifies a signature over the exact prepared manifest digest plus admission flags; `verify_campaign_manifest(..., verify_admission=...)` and `score_campaign_receipts(..., verify_admission=...)` re-check the signature. Three distinct seeds per task/arm are mandatory and paired, resource match checks prompt/completion tokens and CPU, retention regression or security critical finding => HOLD.
- V3.1 coding/custody source CI 50581358919 SUCCESS at e21ad6b25a24d35bcdf18e0b78a8a2238c41f4ea. Job 156075029229 confirms CPU-only PyTorch 2.6.0+cpu and test counts: campaign/custody 29 OK, V2 overlay 3 OK, global-width 3 OK, trust-registry 6 OK. Trust test includes private artifact directory and hardlink rejections. The original 50579350786 global-width assertion was fixed and separately verified in 50579713114.
- A failed intermediate 50581221664 (29 campaign/custody tests and 3 overlay/global suites passed, one trust artifact fixture failed) identified inherited mode on a temporary CAS root. The fixture was corrected in dd72747 by explicitly creating CAS and objects roots mode 0700; exact-source expanded run 50581358919 passed. The V3.1 workflow path filter was expanded in e21ad6b to include trust-registry and benchmark coding code/tests.
- Adaptive growth run 50581297302 SUCCESS at dd72747, with 47 tests across the growth controller, native coding scorecard, architecture policy, autonomous supervisor, architecture, global-width and trust contracts.
- Qwen480 branch remains separate, and its task/result/checkpoint continuity plus cache/tiny-model parity suite passed run 50580307839 (12 cache, 11 handoff, 101 pytest and 29 parameterized subtests). No Qwen480 full weights were touched.
- Workflow-only pip retry/timeout commit f73add54fe264931bd5498f6d387356108e08eb5 passed run 50581425814 (CPU-only PyTorch 2.6.0+cpu; 29 coding/custody, 3 overlay, 3 global-width, 6 trust tests).

### Still genuinely external / actual-model
All 29 dataset records remain quarantined; external owner/data/legal/privacy approvals and trust root/key custody are not provisioned; shared authoritative private checkpoint storage/ACL/retention/restore remain unprovisioned; disposable network-isolated language execution and independent evaluator service remain external; Databricks workspace/controller scope attestations remain external. No actual model inference/training or scientific coding-intelligence delta was measured. Do not merge, deploy, promote, invoke GPU/paid resources, or read Qwen480 full weights.


## A0–A4 manifest and 29-dataset workpack completion — 2026-12-20

### Implementation and test receipt
- `experiments/vincent_unified/a0_a4_manifests.py` and `docs/research_intelligence/A0_A4_EXECUTION_PROTOCOL.md` now define A0 baseline, A1 single-mechanism, A2 matched-compute, A3 retention/regression and A4 independent-replication templates. All templates are non-executable HOLD until complete externally verified evidence is supplied.
- The authorization digest binds stage/design, source commit, parent/candidate checkpoint hashes, dataset/task/tokenizer/runner hashes, evidence bundle hash, evaluator identities, unique seeds, resource limits, admission booleans and validity window. PREPARED manifests require the external verifier again during verification and publication.
- Local manifest publication now writes/fsyncs a private temporary file and atomically publishes the final name through a no-replace hard-link operation, with directory fsync and conflict checking. This is local manifest storage only, not the protected shared checkpoint CAS.
- Final V3.1 CPU run `50582104746` SUCCESS at `ced5c9fab40981a0220ed56850ca878e544c421b`; job `156077319960`. Logs: 46 `test_v31_*.py` tests OK, 3 overlay adapter tests OK, 3 global-width/optimizer/checkpoint tests OK and 6 trust-registry tests OK. CPU-only PyTorch `2.6.0+cpu` verified. Latest branch head `1a95590c454b124ab8ee578e42b00923fa7ea481` subsequently adds the dataset workpack JSON only.
- Earlier A0–A4 run `50581741140` on an intermediate revision failed two tests (template evidence pin expectation and incomplete-admission fixture hash); the source/template/test were corrected. Run `50582011050` passed the atomic-publication test source, and final run `50582104746` passed the complete expanded suite.

### Dataset admission workpack
- `docs/research_intelligence/DATASET_ADMISSION_WORKPACK_29.json` contains exactly 29 registry entries. Top-level status is `ALL_QUARANTINED`; all 29 entries are `QUARANTINED_NOT_REVIEWED`.
- The workpack copies registry identifiers/URLs only. It has no inferred access, rights, licenses, provenance, source revision, source/content hashes, reviewer identities, signatures or approvals. Evidence slots remain null and each record has `execution_allowed=false`, `training_allowed=false`, `evaluation_allowed=false`.
- Its mandatory checks cover license and usage rights (including commercial training), provenance, immutable content integrity, schema, deduplication, contamination, privacy, security, train/evaluation suitability and independent two-reviewer signatures. No data bytes were fetched or used.

### Verified prior CI retained
- Original failed V3.1 run `50579350786` repaired; corrected width adapter test verified by `50579713114`.
- Adaptive/coding/controller run `50581297302` SUCCESS at `dd72747...`; native code-eval and growth/controller suites all pass.
- V3.1 custody/coding run `50581358919` SUCCESS at `e21ad6b...`; 29 campaign/custody, 3 overlay, 3 global-width, 6 trust tests pass.
- CPU-only dependency retry run `50581425814` SUCCESS; 29 coding/custody, 3 overlay, 3 global-width, 6 trust tests pass.
- Qwen480 isolated run `50580307839` SUCCESS at `5238952...`; 12 cache, 11 task/checkpoint envelope tests, 101 parity pytest tests and 29 subtests pass. Branch remains separate and no full model weights were accessed.

### Remaining external gates (not repository defects)
1. Two authorized reviewers plus rights, provenance, privacy/security, integrity, deduplication and contamination evidence for each dataset; none of the 29 sources is admitted.
2. External private Ed25519 root/key custody and signed owner/evaluator admission bundle.
3. Protected shared persistent checkpoint store, ACLs, quotas, leases, retention/restore and independent recovery attestation; tested local CAS is not a distributed authoritative store.
4. Disposable network-isolated code evaluator and independent benchmark receipt signer; synthetic fixtures are not model results.
5. Databricks workspace-wide ACL/inventory scope and owner free-CPU attestations.
6. Actual model execution only after the above gates and explicit owner authorization. No native model inference/training or scientific improvement was measured in this continuation.

Preserve 617,426,443 semantic coefficients, 73,586,059 parameter coefficients, 543,840,384 persistent coefficients, 27 banks and 56 expansion blocks. No main merge, V4, GPU/paid execution or production activation.


## Latest preparation delta — 2026-12-20

### Dataset admission
The registry remains 29 candidate datasets and 0 admitted datasets. Required evidence claims were expanded to include usage rights, content integrity, deduplication, security, training suitability and evaluation suitability separately. Omission returns HOLD. The new \`DATASET_ADMISSION_WORKPACK_29.json\` has one row per current registry entry with all claim values NOT_REVIEWED, evidence pointers null, and execution/training/evaluation false. It does not establish any dataset right or admission. The V3.1 CPU path was extended to run for dataset code and tests; one contract run on the updated claim schema was recorded as passing. Notebook pin refreshes occurred afterward and need fresh source-bound regression verification.

### Actual-model package
\`ACTUAL_NATIVE_CPU_CAMPAIGN.md\` and \`DATABRICKS_CPU_CAMPAIGN_REQUEST_TEMPLATE.json\` describe the guarded A0–A4 campaign, admission sequence, recovery, signed receipts and measured resource-estimation procedure. The request template pins the prepared source commit and actual-parent notebook blobs, but leaves all workspace, cluster, run, receipt, private checkpoint, dataset-manifest, trust-root and measured resource values null. It is intentionally blocked and is not a Jobs API payload. No Databricks job was submitted.

### A0–A4 experiment manifests
The new manifest builder requires exact source/checkpoint/dataset/task/tokenizer/runner/evaluator/seed/limit pins; an authorization-message digest binds those fields and the evidence bundle to the owner/evaluator verifier; approved manifests must be reverified at publication and are time-limited. A0–A4 templates are explicit TEMPLATE_HOLD and prohibit GPU, paid compute and promotion. Treat this as engineering preparation until the latest exact-source V3.1 job is terminal PASS.

### Latest verified test evidence retained
- V3.1 custody/architecture suite: run \`50580776871\` PASS, 32 tests on \`9c05563ff90f7d11f780c3e199889ebe919e11f4\`.
- Adaptive-growth integration: run \`50580736707\` PASS, 43 tests on \`0e1ac9b9252257731b0ad512a96b6ff5bb3b747d\`.
- Trust/custody and native coding growth integration: run \`50581297302\` PASS, 47 tests after private receipt-binding and replay-ledger hardening.
- Coding benchmark contract: run \`50580181444\` PASS after pinning PyYAML for the existing registry.
- Qwen480 offline contract/parity: run \`50580307839\` PASS on \`5238952e0af29dd5d37c6017471d7bccc869cb7f\`; original Qwen480 weights remain untouched.
- A later V3.1 CPU run included the expanded dataset claim schema and was recorded PASS on \`a26a362b2c7b2d7a4f652b5dd37559e98e013e4d\`. Verify the newest head after the subsequent notebook pin/doc changes rather than reusing that result for changed files.

No actual native-model training/inference, dataset admission, checkpoint transfer, Databricks execution or performance improvement has been established.


## Final actual-model notebook source-integrity receipt — 2026-12-20

- The scoped private CPU notebook `notebooks/research/cpu_unified_actual_scoped.py` declares 57 source blob pins. A full audit found three stale entries; `vincent/neural_fusion/expanded_fusion.py` and `vincent/neural_fusion/vincent_native/architecture.py` were refreshed in addition to the earlier `frontier_datasets.py` pin.
- Added `tests/test_actual_scoped_notebook_pins.py`, a standard-library-only test that statically parses the notebook's PINS literal and recomputes Git blob SHA-1 for every pinned source file. It never imports or executes the notebook, loads a checkpoint, or starts training.
- V3.1 workflow now includes the notebook and test in path filters and runs the source-pin integrity test before installing PyTorch. Run `50582563251` SUCCESS at `9d747a40c5f194f32fffe6f155fc099300619147`: all 57 pins verified, CPU-only PyTorch 2.6.0+cpu, 46 manifest/coding/custody tests, 3 overlay tests, 3 global-width tests and 6 trust-registry tests all passed.
- The notebook remains an actual-model execution entrypoint with explicit private-job guard, source pinning, bounded CPU configuration, in-memory only result capture and no checkpoint writes. It was not executed. Actual-model evaluation remains pending external trust/data/storage/evaluator authorization and explicit owner authorization.
- Latest branch at this receipt: `9d747a40c5f194f32fffe6f155fc099300619147`; no merge, production activation, GPU/paid compute or Qwen480 full-weight access.


### Native learning candidate primitives — new preparation

New module \`experiments/vincent_unified/native_learning_candidates.py\` contains generic PyTorch implementations of gradient-conflict measurement/PCGrad, frozen-teacher representation alignment and distillation, top-k expert routing/load balance, EWC retention penalty, LM-head token metrics, retention deltas and resource efficiency. New tests are in \`tests/test_native_learning_candidates.py\`; a dedicated CPU-only read-only workflow is \`.github/workflows/vincent-native-learning-candidates.yml\`.

These are hypotheses and research primitives only. They have not been run against Vincent's actual checkpoint or real data. No claim of reduced interference, better transfer/routing, better reasoning or reduced forgetting is supported. Keep the actual parameter inventory unchanged. A future actual A1/A2/A3/A4 campaign must pin the teacher/Fisher/task-order/epsilon/top-k/hyperparameters, use at least three paired seeds, matched CPU budgets, independent evaluation and a separate retention set. The latest dedicated candidate workflow status must be checked before treating this addition as contract-validated.


## PCGrad validation and actual-notebook pin CI repair — 2026-12-20

Implementation commit: `5ea2ab604f1648f08e1fba2feb660362dd0471eb` on `research/native-adaptive-growth-20261220`.

### Failure diagnosis and correction
- Run `50583159336` failed in `test_pcgrad_rejects_layout_and_nonfinite_values`: `_flatten_task_gradients` validated the first selected gradient as `PCGRAD_REFERENCE` before validating every gradient as `PCGRAD_INPUT`. A NaN in the first task therefore raised `PCGRAD_REFERENCE_NONFINITE`, conflicting with the shared input-gradient contract. Removed the redundant reference-only finite check; every non-`None` gradient, including the selected reference, is now checked uniformly as `PCGRAD_INPUT`. Added regression coverage for both first-task and later-task NaNs through both `gradient_conflict_matrix` and `pcgrad_project`.
- Run `50583155533` failed in the notebook pin test because the regex itself was over-escaped and did not recognize the notebooks' single-line `PINS={...}` assignments. Replaced regex extraction with a direct single-assignment line lookup plus `ast.literal_eval`; the test now also requires baseline/scoped pin maps to be identical before checking file hashes.
- Independently compared all 57 declared pin hashes against the current recursive Git tree before the final run: **57/57 matched**, no stale pin values.

### Final affected CI — same implementation commit
| Workflow | Run | Result | Verified tests |
|---|---:|---|---|
| Vincent Native Learning Candidates (CPU Contracts) | `50584607965` | **SUCCESS** | 19 tests, including the PCGrad error-contract regression |
| Vincent V3.1 CPU contracts | `50584607986` | **SUCCESS** | Notebook pin audit; 46 V3.1 manifest/coding/custody tests; 3 overlay tests; 3 global-width tests; 6 trust-registry tests |
| Vincent reviewed research | `50584607975` | **SUCCESS** | Reviewed-research workflow |

All affected runs used head SHA `5ea2ab604f1648f08e1fba2feb660362dd0471eb`. The V3.1 workflow uses the pinned CPU-only PyTorch wheel; no GPU, paid compute, Databricks job, private checkpoint load, model training, checkpoint write, production merge or activation occurred.

The correction changes only PCGrad validation/error consistency and static notebook-pin test parsing/coverage. Existing checkpoints, research state, dataset quarantine, Qwen480 assets, and production were not modified.


## Native research continuation — custody, dataset and free-CPU gate receipts (2026-12-20)

### Current branch/source and CI

- Branch: `research/native-adaptive-growth-20261220`.
- Implementation/source HEAD before this documentation-only update: `162b61e687460d96e9137475b7e8c02413beddd2` (“Pin actual scoped to full-inventory CPU runtime”).
- Scoped notebook: `notebooks/research/cpu_unified_actual_scoped.py`, Git blob `0f9f3c9bd6ad388286dcb69e2602970634c6efb4`, SHA-256 `e25e80e58dd004700e474425825aeaa6fac7c3c752726a85f2a04af8e58dce1d`, exact review digest `235546195265f9e77517bb63b65ac74202ccfd9e808a2110e04201cb0f3bc442`.
- Baseline notebook: `notebooks/research/cpu_unified_actual_baseline.py`, Git blob `50b48a63234c3869688aeafbf73dc7ef7dcd47d0`, SHA-256 `80bfdae95f4b9de7e0d3516b71bc355eea959c2220f95930180d5ffe4530b8eb`, exact review digest `33c561ea03613a9074c047dbdf79d6592920a30159fa00d32822b6ea66a8e2cd`.
- Exact-head GitHub push receipts: reviewed-research run `50586128608` SUCCESS; V3.1 CPU-contract run `50586128614` SUCCESS. Both head SHA `162b61e687460d96e9137475b7e8c02413beddd2`. The three previously completed implementation workflows on `5ea2ab6...` remain recorded; no duplicate synthetic or contract run was launched.

### Checkpoint custody

- Private custody repo release metadata: tag `v9b-bea9feceb327-4224272fc253c015191cfbe4`; immutable=true, draft=false, prerelease=true; six assets totaling 872,249,716 bytes.
- Receipt asset SHA-256 `4224272fc253c015191cfbe4066bd157938ea57f4fb5ed4fe734990582cc8207`; original checkpoint manifest SHA-256 `bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661`. These are release metadata pins, not local-byte verification.
- Full recursive Library scan exhausted 1,752 entries and found no `Vincent-V9B-1.zip`, `Vincent-V9B-2.zip`, or `Vincent-V9B-3.zip`. No file IDs were available to materialize. Private release binaries cannot be streamed by the available GitHub connector; no alternate data path was used.
- Checkpoint permission diagnostic: `scope_verified=true`, `file_access_attempted=false`; capability state `checkpoint_permission_in_token=false`. Run `685738115387835` ended CANCELED; checkpoint-audit task was Jobs-SUCCESS but returned empty metrics/null verdict, and the training task returned `NO_NOTEBOOK_RESULT`. This does not verify checkpoint custody/readback.
- Historical actual-native inventory run `1000977301944774` remains PASS: 617,426,443 semantic coefficients (=73,586,059 semantic parameters + 543,840,384 semantic buffers), 27 neural banks, 56 expansion blocks and 29 dataset registrations. It recorded zero optimizer steps, parent and RNG unchanged, no candidate and no checkpoint write. The inventory receipt is not a current binary-byte digest or restore drill.
- Current result: immutable release metadata verified; private checkpoint bytes, digest readback and restore custody NOT VERIFIED in this runtime.

### Dataset and A0–A4 admission

- Workpack blob `31f2ee18601b597c562136a1f512847ce7c685f0`; 29 records, status `ALL_QUARANTINED`, all 29 `QUARANTINED_NOT_REVIEWED`, execution/training/evaluation false. Zero admitted.
- Rights/license usage scope, provenance, immutable revisions and content digests, schema, deduplication, contamination, privacy/security, training/evaluation suitability, two independent reviewer identities/signatures remain absent.
- A0–A4 template catalogue blob `14582cd3c3e9c42d663d94e047b7d7e2e0e1e35d`; status `TEMPLATE_HOLD`, execution/training/promotion/GPU/paid flags false. Mandatory gates include signed dataset admission, protected checkpoint custody, external trust registry, owner authorization, independent evaluator, isolated sandbox and free CPU authorization. Approved plan list is empty.

### Free Databricks CPU readiness

- Workload `research-cpu-v1`: CPU, environment v6, paid_compute=false, zero timeout override; route is separate from GPU `research-v1`.
- Exact-source preparation inputs: commit `162b61e687460d96e9137475b7e8c02413beddd2`, path `notebooks/research/cpu_unified_actual_scoped.py`, CI run `50586128608`, review digest `235546195265f9e77517bb63b65ac74202ccfd9e808a2110e04201cb0f3bc442`.
- Read-only `vincent_general_cpu_prepare` returned `HOLD_READINESS`, evidence `SCOPED_EVIDENCE_VERIFIED`, `active=1`. No job submission was attempted. The connection probe verified OAuth/secondary run read but also showed visible_active_count=1 and global_visibility_attested=false. Do not infer active run identity or initiate a duplicate. Obtain authorized workspace/controller reconciliation.
- Generic standing policy is not configured and misses `reviewed`, `cpu_tests_passed`, `runner_acl_verified`, `free_compute_verified`, `legacy_launches_retired`, `inventory_scope_attested`. Capabilities state these generic flags and the dedicated checkpoint-claim do not gate the CPU-specific route; nevertheless, this exact CPU prepare HOLD remains binding. No approved plans exist.

### Preserved actual-model results — no repetition

- Run `815314181418037`: terminal SUCCESS; actual-model CPU train-only, eight optimizer steps, acceptance never opened, zero persistent candidate/checkpoint write, no promotion, generated answers 0/2. No independent coding improvement established.
- Run `1069911621680495`: terminal SUCCESS; 12-step scoped exploratory follow-up, parent unchanged, no persistent candidate, candidate_eligible=false, scientific_admission=false, synthetic_development_only=true. Both arms had zero exact generated answers before and after; retention exact answers zero before and after; no candidate eligibility/promotion. No coding intelligence or retention gain established.
- Run `1000977301944774` is the preserved read-only topology/inventory baseline; do not repeat any of these native or synthetic runs.

### Final disposition and blockers

No A0–A4 experiment, independent coding benchmark, independent retention study, checkpoint load/write, candidate creation, promotion, main merge, production mutation, GPU or paid compute occurred in this continuation.

1. **Checkpoint bytes/custody:** release catalog verified, but expected Library parts unavailable and no byte-level hash/restore receipt exists.
2. **Dataset rights/admission:** 0/29 admitted; independent per-revision rights/provenance/privacy/security/deduplication/contamination/suitability evidence and two signed reviews missing.
3. **CPU authorization:** exact CPU prepare returned HOLD with active=1; the authorized Databricks owner/controller must reconcile readiness/active state. No alternate route or synthetic authorization.
4. **Trust/persistent custody/evaluator:** external Ed25519 trust root/owner/evaluator identities, authoritative protected CAS/root registry, lease/fencing/retention/recovery drill, and network-isolated evaluator plus independent receipt signer are unprovisioned.
5. **A0–A4 signatures:** no approved immutable plans or independent acceptance inventory; all five templates remain HOLD.

Next actions, only after external provisioning: recover and verify exact checkpoint bytes; admit a selected immutable data split through two independent reviewers; provision trust, protected custody and isolated evaluator; reconcile CPU HOLD and obtain a fresh READY; create and sign the exact A0–A4 manifests. Then run bounded CPU-only paired trials with at least three seeds, matched compute/token budgets, separate retention inventory and independent A4 replication. Keep parent immutable and promotion separately disabled.


## Actual-model validation update — 2026-12-20

### Successful actual-parent read-only baseline

A real Databricks free-CPU job now completed the actual private checkpoint baseline, correcting the earlier preflight-only failures.

| Item | Verified value |
|---|---|
| Source notebook commit | \`07c0e376ee9736a517517a829bdb77a066f434f5\` |
| Reviewed owner-push CI | \`50586124329\` PASS |
| V3.1 CPU contract CI | \`50586128614\` PASS on \`162b61e687460d96e9137475b7e8c02413beddd2\` |
| Reviewed-research CI | \`50586128608\` PASS on \`162b61e687460d96e9137475b7e8c02413beddd2\` |
| Databricks workload | \`research-cpu-v1\`, CPU-only, paid=false, A10=false |
| Job / run / task | \`917049224486001\` / \`915824078986314\` / \`16357620935365\` |
| Terminal result | SUCCESS |
| Notebook status | \`UNIFIED_ACTUAL_BASELINE_COMPLETE\` |
| Actual checkpoint read | true |
| Private inventory | 16 pinned entries verified |
| Checkpoint restore integrity | manifest, shard, config, index and tokenizer checksum verification completed |
| Parent unchanged | true |
| Parameter / persistent / semantic coefficients | 73,586,059 / 543,840,384 / **617,426,443** |
| Banks / expansion blocks | 27 / 56 |
| Optimizer steps / remote bytes | 0 / 0 |
| Peak RSS | 2,308,669,440 bytes |
| Wall time | 624.40 seconds notebook elapsed; 646,000 ms reported task execution |

The bridge's private inventory validator checks the pinned provenance manifest, checkpoint marker, file list, per-file SHA-256 digests, total byte count and private readback status. The expanded-checkpoint loader independently checks shard/config/index/tokenizer hashes and strict tensor loading. The child then rechecks the same inventory and reports parent_unchanged=true. This establishes actual read-only checkpoint access and model-load/inventory integrity for this run. The sanitized report intentionally does not expose the private checkpoint digest or tokenizer digest.

The actual baseline evaluation used an internal generated task panel: 84 tasks, six for each of 14 arithmetic/trading-style families. Exact match was 5/84 (0.0595238095); response CE 1.3636882936; one batch-8, sequence-37 forward measurement was 4.69618 seconds. Peak RSS was approximately 2.31 GB. This is a diagnostic baseline, not a code-generation benchmark or independent external evaluation. It does not justify an intelligence improvement claim.

Machine-readable redacted receipt: \`docs/research_intelligence/ACTUAL_NATIVE_BASELINE_RECEIPT_20261220.json\`.

### Corrected preflight

The first two Databricks attempts failed before private checkpoint inventory:
- \`485246043576256\`: child CalledProcessError before actual-model load.
- \`1089642441552334\`: diagnostic identified \`PREFLIGHT/ModuleNotFoundError\`, due the broad legacy Round3 preflight importing the absent \`vincent.fusion_research.quant_adapters\`.

The baseline path now uses a dedicated \`preflight_unified_actual\`, avoiding that retired unused dependency, and checks the pinned CPU-only versions and deterministic thread setup. The child now checks parameter, persistent and semantic coefficient inventories exactly. These changes were covered by the V3.1 CPU suite in run \`50586128614\`.

### Workstreams still blocked

- **Formal A0–A4:** no administrator-approved immutable plans (\`approved_plans=[]\`). This read-only baseline diagnostic was not an A0–A4 manifest execution.
- **Dataset admission:** 29 registered; 0 admitted; every record remains pending/quarantined with unreviewed rights, provenance, content integrity, deduplication, contamination, privacy, security, and training/evaluation suitability evidence.
- **Scoped candidate:** the read-only CPU admission tool returned \`HOLD_READINESS\`, evidence \`SCOPED_EVIDENCE_VERIFIED\`, active=0. No training/candidate job was submitted.
- **Production trust:** external owner/evaluator Ed25519 roots and production keys, signed per-dataset approvals and exact-content experiment authorizations remain unprovisioned.
- **Persistent custody:** the private workspace checkpoint inventory was verified read-only, but independent external CAS/root-registry custody, independent custody operator and disaster-recovery/restore attestation remain outstanding for training/candidate artifacts.
- **Independent evaluator:** no isolated language sandbox, external independent scoring signer or coding/retention evaluation receipts are provisioned.
- **Token permission nuance:** generic Databricks capability diagnostics still show \`checkpoint_permission_in_token=false\`; the CPU-specific route explicitly states that this generic claim is not a CPU admission requirement. The reviewed CPU baseline job nevertheless successfully read and verified the private checkpoint volume. This does not authorize candidate writes or training.

### Final verdict

Actual checkpoint access and read-only integrity baseline: **PASS**. Synthetic engineering CI: **PASS** for tested contracts. Actual coding/reasoning intelligence gain: **NOT ESTABLISHED**. Formal A0–A4 training and independent evaluation: **BLOCKED**. Candidate promotion: **NOT AUTHORIZED**. V3.1 is **not fully complete**.


### Scoped CPU source recheck

A fresh \`cpu_prepare\` for the reviewed scoped notebook on \`162b61e687460d96e9137475b7e8c02413beddd2\` subsequently returned **READY** with \`paid_compute=false\` and \`compute_submitted=false\`. This supersedes the earlier \`HOLD_READINESS/active=0\` response. No scoped job was submitted: this source admission is not an A0–A4 signed plan or training approval. The administrator-approved plan registry remains empty, the 29 datasets remain quarantined, and external owner/evaluator signatures, production trust roots and independent evaluator remain absent. Keep the 600-step candidate path blocked.

## Databricks recovery reconciliation — 2026-12-20 IST

This addendum supersedes older scoped-source `HOLD_READINESS/active=1` snapshots for the exact source identified below. It does not authorize A0–A4 execution.

### Current verified GitHub state and source pins

- Isolated branch: `research/native-adaptive-growth-20261220`; current documentation HEAD before this addendum: `fc3c45766d3584ebf4d1ed8888f6099e9298203d`.
- Exact scoped CPU source commit: `162b61e687460d96e9137475b7e8c02413beddd2`; notebook: `notebooks/research/cpu_unified_actual_scoped.py`; SHA-256: `e25e80e58dd004700e474425825aeaa6fac7c3c752726a85f2a04af8e58dce1d`; review digest: `235546195265f9e77517bb63b65ac74202ccfd9e808a2110e04201cb0f3bc442`.
- Exact-source reviewed CI run `50586128608` PASS (job `156089683553`); V3.1 CPU contracts run `50586128614` PASS (job `156089683966`). Contract logs confirm CPU-only PyTorch `2.6.0+cpu`; 1 notebook-pin test, 50 V3.1 tests, 3 overlay tests, 3 global-width tests and 6 trust-registry tests all passed. These are contract tests, not private-model training or a coding benchmark.
- The code/test delta from `162b61e...` to the pre-addendum branch HEAD is documentation/receipt/template only. Preserve the original model and notebook source pins.

### Databricks terminal receipts — timestamps IST

| Run | Job | Task run | Terminal state and exact report |
|---|---:|---:|---|
| `1000977301944774` | `799822859192435` | `521303172184525` | 2026-12-20 07:22:46–07:24:03; SUCCESS / PASS. Read-only native inventory: 617,426,443 semantic coefficients, 27 banks, 56 expansion blocks, 29 dataset registrations; optimizer steps 0; no candidate or checkpoint write; parent and RNG unchanged. |
| `990475129695682` | `821769521373609` | `175544950382583` | 2026-12-20 09:19:57–09:20:46; SUCCESS / `V3_CPU_CONTRACT_PASS`. CPU-only synthetic growth/trust contract notebook; task 38,000 ms; A10 false, paid compute false, no quota denial. Not actual-model evaluation. |
| `915824078986314` | `917049224486001` | `16357620935365` | 2026-12-20 11:02:11–11:13:07; SUCCESS / `UNIFIED_ACTUAL_BASELINE_COMPLETE`. CPU-only, paid=false, A10=false; 655,738 ms Databricks duration, 646,000 ms reported task execution. Actual read-only checkpoint baseline; details below. |
| `815314181418037` | `753064962364067` | `749698436250501` | 2026-12-17 17:01:14–17:16:34; SUCCESS / `VINCENT_B_ACTUAL_TRAIN_ONLY_LEARNING_COMPLETE`. Eight optimizer steps; acceptance closed; generated exact 0/2; no persistent candidate/checkpoint write; parent unchanged; no promotion or scientific admission. |
| `1069911621680495` | `692181715544845` | `791993236863151` | 2026-12-19 07:17:42–07:20:53; SUCCESS / `EXPLORATORY_ACTUAL_FOLLOWUP_COMPLETE`. Twelve exploratory optimizer steps; both arms and retention panel had zero generated exact answers before/after; candidate ineligible; no persistent candidate/checkpoint write; parent unchanged; no scientific admission or promotion. |
| `771770153961364` | `562072799834629` | `843007359161815` | 2026-12-19 23:53:01–23:53:24; FAILED / `INTERNAL_ERROR`, `NO_NOTEBOOK_RESULT`; 13-second task execution, no quota denial. The consumed-source retry was rejected `ALREADY_CONSUMED`; do not repeat. |
| `685738115387835` | not present in readable receipt | train `1078619891177755`; audit `1025745468228823` | 2026-12-11 10:58:46–20:27:47; CANCELED. Train task canceled with `NO_NOTEBOOK_RESULT`; audit task succeeded but returned empty metrics and null verdict. Not a checkpoint receipt. |

### Actual checkpoint readback

Run `915824078986314` confirms `actual_model_loaded=true`, private-volume read succeeded, 16-entry pinned inventory verification PASS, provenance manifest/marker PASS, expanded checkpoint shard/config/index/tokenizer hash validation PASS, and parent inventory unchanged before/after. Runtime verified 73,586,059 parameter coefficients + 543,840,384 persistent semantic coefficients = **617,426,443**, 27 banks and 56 expansion blocks. Optimizer steps 0; remote bytes written 0; parent unchanged; promotion false. Its internal generated arithmetic/trading-style panel was 84 tasks with 5 exact matches; it is not an admitted coding benchmark or an independent reasoning/retention evaluation.

Canonical private custody metadata remains in `ahmednabeelshah/vincent-checkpoints`: private repo ID `1498863129`; immutable release ID `484448688`; tag `v9b-bea9feceb327-4224272fc253c015191cfbe4`; six assets / 872,249,716 bytes; receipt SHA-256 `4224272fc253c015191cfbe4066bd157938ea57f4fb5ed4fe734990582cc8207`; original manifest SHA-256 `bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661`. The redacted Databricks report intentionally does not disclose runtime checkpoint/tokenizer hashes. Actual private-volume binary readback and loader/hash verification succeeded; independent external custody operator, authoritative CAS/root registry, independent lease/fencing and restore/disaster-recovery attestation are still not evidenced for candidate writes.

### Latest read-only readiness and binding blockers

- Re-reviewed exact scoped source with dependencies=[] and reran CPU PREPARE using reviewed CI `50586128608`. Result: **READY**, workload `research-cpu-v1`, accelerator CPU, paid_compute=false, job/task timeout 0, existing_job_id=null, compute_submitted=false. This supersedes the prior `HOLD_READINESS` for this exact source only.
- Fresh connection probe: OAuth and secondary-run read verified; `visible_active_count=0`; inventory verified; `global_visibility_attested=false`. Generic standing policy remains invalid with missing `reviewed`, `cpu_tests_passed`, `runner_acl_verified`, `free_compute_verified`, `legacy_launches_retired`, and `inventory_scope_attested`. CPU PREPARE READY is not a workspace-wide visibility attestation or execution authorization.
- Dataset admission remains **0/29**; all 29 are `QUARANTINED_NOT_REVIEWED`. A0–A4 templates remain `TEMPLATE_HOLD`; approved plan registry is empty. External owner/evaluator trust roots and signatures, independent evaluator plus network-isolated sandbox, authoritative checkpoint CAS/lease custody, and a separately signed exact-stage execution authorization remain absent.
- No A0–A4 job was submitted in this recovery. Do not submit the 600-step LM-head scoped notebook as a substitute for A0–A4. Preserve all historical runs and do not retry any terminal or consumed run.

### Reproducible resume

Read the current `AGENTS.md` and `HANDOFF.md`; verify the current branch head; retrieve the exact immutable dataset/checkpoint/task/tokenizer/runner/evaluator pins; obtain two independent signed dataset admissions, provisioned trust roots, independent evaluator and private custody/restore receipts; obtain owner-signed A0–A4 manifests; then review the exact immutable source and require a fresh `research-cpu-v1` PREPARE=READY before a separately authorized submission. Keep GPU, paid compute, main merge, production, Qwen Studio and Rupaiyya paths untouched.

## CPU bridge folding (2026-12-23), branch research/cpu-bridge-folding-20261223

Exact bridge folding (vincent/neural_fusion/bridge_fold.py, trainer vincent/learning_control/folded.py): frozen weight times bridge
products formed once per update; bridge gradients rebuilt by the chain rule; state_dict unchanged; unknown block types fail closed.

Measured, session sandbox (4 vCPU Xeon, AVX-512), full size random weight fixture (27 banks, 56 blocks), fp32, median of 5 steps,
against the unmodified dense step. Not a native model result.

| tokens per update | dense step | folded step | speedup | peak RSS dense to folded | gradient relative L2 |
|---|---|---|---|---|---|
| 768 | 6.54 s | 2.17 s | 3.01x | 5.10 to 2.86 GiB | 3.9e-7 |
| 3,072 | 21.98 s | 3.98 s | 5.52x | 5.78 to 3.42 GiB | 3.9e-7 |

- Forward pass at 768 tokens: 12.7x.
- The first version (fresh dequantized tensors) measured 1.90x at 768 and failed the 2x target; block-wise dequantization fixed it.
- bf16 is not exact: dense bf16 autocast alone gives 3.08x and 2.83x with gradient error 5e-3; folded bf16 3.21x and 6.38x with 1.5e-3.
- The production recompute mode was not faster than the dense step (0.94x at 768, 0.78x at 3,072, first run).
- Tests: FP64 outputs, every gradient and a 4 step AdamW trajectory match on the full topology; a broken unfold term fails 6 of 8.
- Pending: clean GitHub runner receipt and stand-in quality arms (workflow vincent-cpu-folding, pre-registration
  experiments/cpu_folding/PREREG.md); actual parent parity (notebooks/research/cpu_bridge_folding_parity_v1.py, not submitted,
  wait for the running Databricks CPU chain job; one CPU job at a time).
- Later phases, including MeZO, data selection, reuse, algorithm selection, consolidation, growth, amortized and incremental folding:
  docs/research_intelligence/CPU_EFFICIENCY_ROADMAP_20261223.md. 10x, 50x and 100x are hypotheses only; the metric is CPU time to
  an equal held-out target with retention, not throughput.

### Addendum 2026-12-23 04:45Z

- Actual parent parity PASSED (Databricks free CPU, run 624421911137904, commit 4372f71c): exact at 768 and 3,072 tokens per update
  (gradient relative L2 at most 1e-4, one AdamW update at most 1e-2, loss at most 1e-4), parent inventory and frozen buffers unchanged,
  parameters restored, 73,586,059 trainable, peak RSS 5.39 GB. Per batch values and speedup were dropped by the bounded report
  (nested fields); a flat rerun is prepared and runs after chain job 5.
- Clean GitHub runner, first code version (run 51243236225, Xeon Platinum 8573C, 4 vCPU): 2.39x at 768, 5.74x at 3,072, gradient
  relative L2 3.9e-7. bf16 was 4x slower than fp32 on that runner for the dense step, so bf16 is hardware dependent.
- Stand-in quality (same run, 3 seeds): fold fp32 identical content accuracy; fold bf16 mean +0.0003. Both non-inferior.
- Chain job 4 (control seed 0, step 500, run 737669299524240) verified and recorded. At step 500 control leads cdr on content accuracy
  (0.4385 vs 0.4098) while cdr keeps retention far better; one seed, not replicated. Job 5 (cdr seed 1, run 508726587682215) running.
- OpenSet run 51229885016, partial (2 of 4 arms): openset-27b-ternary coding 135/160, reasoning 39/40; coder-next-80b-tq1 coding 129/160
  (130 after repair), reasoning 36/40; paired coding: 13 tasks only 27B passed, 7 only 80B. External pretrained models, not Vincent native.

### Addendum 2026-12-23 05:20Z (CPU bridge folding)

- Clean GitHub runner, current block wise code (run 51249819872, Xeon Platinum 8573C, 4 vCPU, random full size weights): training step
  3.21x faster at 768 tokens (7.29 s to 2.27 s) and 6.14x at 3,072 tokens (28.37 s to 4.62 s); forward 11.7x to 12.8x; peak RSS
  5.18 to 2.95 GiB; gradient relative L2 3.9e-7. The production recompute path is 0.95x of the plain step. Stand-in quality: fold fp32
  identical, fold bf16 -0.0001 mean content accuracy, both non-inferior. Pre-registered 2x target: met on random weights.
- Actual parent parity (run 624421911137904): exact, parent and frozen buffers unchanged. Per batch speed on actual weights is pending the
  flat rerun (commit fcabe318, CI 51253986483, review digest 53afbb78...).
- Isolated native candidate prepared, not yet run: vincent/learning_control/folded_cumulative.py (chain segment with only the trainer
  swapped, own directory cumulative_cpu_v1_fold_<arm>_s<seed>), tests/test_folded_cumulative.py (folded and chain segments give identical
  held out points on the stand-in), notebook commit beadf0d9 (CI 51254087859, review digest 7a038498...). Pre-registration:
  docs/research_intelligence/FOLDED_CANDIDATE_PREREG_20261223.md (must match recorded control seed 0 within 0.01 at steps 250 and 500).
- Roadmap F3 (larger folded batches) pre-registered: experiments/cpu_folding_batch/BATCH_PREREG.md, stand-in, 5 seeds, workflow
  "Vincent CPU folding batch curve". Running.
- Order on the single free CPU slot: chain job 5 (running), parity rerun, folded candidate to 250, next chain job, folded candidate to 500.

### Addendum 2026-12-23 07:50Z (CPU efficiency roadmap)

- Clean runner repeat (run 51253986112): folded step 3.15x at 768 tokens and 6.06x at 3,072 tokens, matching run 51249819872 (3.21x and
  6.14x). bf16 speed varies by runner (0.22x to 2.7x of fp32 dense), so fp32 folding stays the default.
- Chain job 5 (cdr seed 1, step 0 to 250, run 508726587682215) verified and recorded (ledger sha256 b24cd27f...): content_acc 0.3869,
  ret_ce 0.6499, 28.4 s per step, parent unchanged. Planner: next is control seed 1, step 0 to 250, prepared as commit 7e52f2c6
  (CI 51276107850, review digest ca3015a0...), not submitted.
- F3 larger folded batches (stand-in, 5 seeds, experiments/cpu_folding_batch): at equal examples batch 16 is worse (-0.07 to -0.11
  content_acc, FAILS); at equal projected CPU time (amendment pre-registered before its run) batch 16 with lr x2 is better, +0.094 mean,
  5 of 5 seeds (PASSES). Projection uses random weight timing; not a native result. The GitHub batch workflow run 51254905698 failed
  without a receipt; the record is the local sandbox run with raw values in results_local.json.
- R1 hard example selection (stand-in, 5 seeds, experiments/cpu_select): +0.090 content_acc at equal examples, but -0.028 at equal
  projected CPU time, so R1 FAILS its rule. Follow-up: selection from losses the training pass already computes (R2), to be
  pre-registered before any run.
- Flat actual parent parity rerun submitted (run 986995079637521); its result could not be read because the Databricks connector sign-in
  expired. Folded native candidate (commit beadf0d9) and chain job 6 wait for the owner to sign in again.

## Claude routine trigger integration (2026-12-23)

Implementation branch: `research/cpu-bridge-folding-20261223`. Reused the existing `.github/workflows/vincent-research-controller.yml`; added `scripts/claude_routine_trigger.py` and `tests/test_claude_routine_trigger.py`. The workflow tests both controller modules and, after result ingestion, reserves and calls the configured Claude Code routine. Persistent dedup ledger: `research/controller/CLAUDE_TRIGGER_STATE.json`. No new cron or competing workflow. The separate 15-minute frontier system and the existing Claude 12-hour backup schedule are unchanged.

The routine-fire API is distinct from Anthropic Messages: authenticated POST to the secret URL, Bearer per-routine token, `anthropic-version: 2026-10-21`, JSON `{"text":"..." }`. The script validates the official Anthropic routine URL and the `routine_fire` response/session fields without printing secrets. Because the endpoint has no idempotency key, the workflow commits a durable reservation before POST; duplicate batch/run keys are suppressed. Cooldown is 300 seconds. One retry is permitted only after explicit HTTP 429 and Retry-After <=30 seconds. Ambiguous transport/response outcomes are recorded UNKNOWN and never retried automatically.

Current Databricks run at the time of implementation: run `715219516282053`, job `791539388474967`, task run `886977148969384`, source commit `8c28288c764f7e7876bd663c1b03bebe057f3e01`; last read showed RUNNING, CPU-only, A10=false, quota_denied=false, and no terminal report. Do not fire the batch-completion trigger until its final report JSON is pushed. Do not submit another Databricks job or repeat this run. CI tests pass; actual Claude routine execution remains unverified because the controlled HTTP 200 response did not yield a validated session receipt.

### Final verification status (2026-12-23)

- Latest CI: workflow `Vincent research controller reports`, workflow ID `465258501`, run `51357480834` completed SUCCESS. Its controller/trigger test step passed 20 tests. The trigger step correctly skipped because this was a code-only push. Marker-removal run `51357289276` also completed SUCCESS with 19 tests and SKIP.
- Controlled API test: run `51356858736`, test key `test:databricks-claude-trigger-20261223d`. Exactly one POST was sent. Anthropic returned HTTP 200, but the response did not satisfy the expected `routine_fire` session-field validation. The persisted ledger records `status=unknown`, `http_status=200`; no session ID/URL was captured and no matching issue #19 marker comment was found. Actual Claude routine execution is NOT VERIFIED. No retry was made because the endpoint has no idempotency key.
- The initial webhook payload did not expose changed paths in the runner. This was corrected by checking out two commits and falling back to the current commit tree diff. CI now verifies both push-payload and Git diff path detection.
- The unknown test entry intentionally blocks all later automatic Claude triggers. The owner must inspect Claude Code > Routines history around 2026-12-23 14:32 UTC and reconcile the entry using the procedure below. Do not delete the key or send another request until this is resolved.
- Databricks run `715219516282053` remains RUNNING (job `791539388474967`, task `886977148969384`), CPU-only, A10=false, no quota denial, no terminal report. The real batch-completion trigger has not fired.
- The one-shot test marker was removed. No Databricks submission, checkpoint write, paid compute, GPU, deployment, 12-hour backup change, or 15-minute frontier-system change occurred.

### Manual reconciliation procedure for the one ambiguous API response

Inspect Claude Code > Routines > the configured routine's recent sessions around 2026-12-23 14:32 UTC. Anthropic's routine-fire API returns when a session is created; it does not wait for the routine to finish. The optional `text` payload is wrapped as untrusted `<routine-fire-payload>` content, and the saved routine prompt must explicitly reference that block to act on the payload. Inspect and correct the saved prompt in Claude Code before considering this integration operational. Do not send another POST for the same test key. If a session exists, edit its entry in `research/controller/CLAUDE_TRIGGER_STATE.json` to `status: fired` and record its session ID. If no session exists, set that entry to `status: reconciled` (keep the key and HTTP status) and commit the state file. The trigger treats `reconciled` as consumed but no longer as a global in-flight lock, so subsequent unique batch events can proceed without replaying the test. Never delete the ambiguous key.

## Claude routine trigger reconciliation (2026-12-23, owner-confirmed)

- Reconciled the existing key `test:databricks-claude-trigger-20261223d` in `research/controller/CLAUDE_TRIGGER_STATE.json` from `unknown` to `fired`. Preserved the original key, controlled-test kind, GitHub run ID `51356858736`, HTTP 200 and reservation metadata.
- Owner confirmed the Claude API-triggered session succeeded at 20:02 IST after the weekly usage reset. Claude observed Databricks run `715219516282053` still running and exited without submitting a duplicate job.
- No session ID or session URL was supplied for the successful retry. Both fields remain null; no identifier was fabricated. Confirmation source and outcome are recorded in the ledger.
- The `fired` state is consumed and duplicate-protected. The trigger implementation's global in-flight guard only blocks `dispatching` and `unknown` entries, so this reconciliation releases the safety lock for a distinct future event. The original test key remains permanently consumed and cannot be replayed.
- No Claude API request, Databricks submission/cancellation, frontier research change, or schedule change was made during reconciliation. The Claude 12-hour backup schedule and separate 15-minute frontier schedule remain untouched.
- Readiness: the trigger ledger no longer blocks a new unique batch-completion event. Actual batch completion is still gated on the terminal result JSON being pushed; the observed run was still running at the time Claude checked it. Do not interpret this reconciliation as a Databricks completion receipt.
- Evidence limitation: the successful retry's session ID/URL and provider-side session record were not available in the supplied evidence. The success and observed Databricks behavior are owner-confirmed, not independently verified against a provider session receipt.


## Databricks completion watcher (2026-12-23)

Implementation on `research/cpu-bridge-folding-20261223`:

- Added `scripts/databricks_completion_watcher.py`, pinned active run config `research/controller/ACTIVE_RUN.json`, mocked tests `tests/test_databricks_completion_watcher.py`, and `.github/workflows/vincent-databricks-completion-watcher.yml` with a 15-minute cron and manual dispatch.
- Pinned run: batch 1, run 715219516282053, job 791539388474967, task 886977148969384, source commit 8c28288c764f7e7876bd663c1b03bebe057f3e01. Latest read-only Databricks connector check: RUNNING, CPU-only, A10=false, quota_denied=false.
- Watcher calls only Jobs API GET endpoints. It does not fetch task output until parent run is TERMINATED/SUCCESS. Non-success terminal states never publish a result. Successful output must pass controller envelope, CPU/safety flags, schema and numeric invariant checks before the notebook JSON is written unchanged to `research/controller/results/1_715219516282053.json`.
- The watcher has no Claude call. Only a successful result-path push reaches the existing controller workflow and its existing durable one-event Claude trigger. A running batch produces no result commit and cannot fire Claude.
- Required GitHub Actions secrets: `DATABRICKS_HOST` and `DATABRICKS_READONLY_TOKEN`. Missing secrets cause BLOCKED_CREDENTIALS without mutation. The repository connection cannot inspect secret presence or verify effective token permissions; no credential availability is claimed.
- GitHub schedule events run only from the default branch. This feature branch's cron is therefore dormant until an owner-authorized promotion makes the workflow available on the default branch. workflow_dispatch can run on this branch after the read-only secrets are configured.
- Tests: mocked RUNNING, TERMINATED/SUCCESS, TERMINATED/FAILED, identity mismatch, malformed output and missing credentials. Initial CI attempts exposed two test-harness defects (unittest did not discover pytest-style tests; then an incorrect tmp_path assertion); both were corrected. Final CI result is recorded below once completed.
- No Databricks submit/cancel, Claude API request, GPU, paid compute, checkpoint access/write, frontier-system modification, or 12-hour backup schedule change.
- Detailed design and owner prerequisites: `docs/research_intelligence/DATABRICKS_COMPLETION_WATCHER_20261223.md`.


### Watcher mocked CI verification receipt

- GitHub Actions run 51363731405 on commit bb1b7f515bd1ec4405abd7e93f16584622498c46 completed successfully. Existing controller and Claude-trigger tests: 20 passed. Completion-watcher mocked tests: 6 passed (RUNNING, TERMINATED/SUCCESS, TERMINATED/FAILED, wrong identity, invalid output, missing credentials).
- Existing Claude step returned SKIP because only `tests/test_databricks_completion_watcher.py` changed. No Claude API request was made. The two earlier CI failures were corrected and the final run is green.
- This verifies mocked state transitions only. It does not verify live Jobs API token availability, real task-output shape, default-branch cron activation, or completion of run 715219516282053.


### Final watcher contract rerun after batch-binding hardening

- Workflow run 51363963408, head commit 9bcfb3a1e9340c91c4e25f880e606529f547ba5a: controller/Claude-trigger tests 20 passed; watcher mocked tests 6 passed. This rerun includes pinned batch-number validation. The existing Claude-trigger step reported SKIP for the tests-only change; no routine was fired.
- The later standalone watcher workflow also installs the pinned pytest runner before executing its tests. It has not been manually dispatched because no Databricks read-only secret availability or permissions have been verified.


## CPU inference FPOC integration, 2026-12-24

- Isolated child branch: `research/cpu-inference-fpoc-20261224`, based on `2582903f174259ca3f57a2761438014d7d0ad8e1` from `research/cpu-bridge-folding-20261223`. The active parent branch and its Databricks job were not modified or resubmitted.
- Integrated a non-mutating inference compilation mode in `vincent/neural_fusion/bridge_fold.py` and an opt-in path in `experiments/v9b_r3/cpu_inference_acceleration.py`. It compiles supported peer bridges once into FP32 operators and routes them through the existing incremental decoder. Reference logits and ambiguity fallback continue to use the untouched unfolded model.
- Default `exact_batch_greedy` behavior remains unchanged. `fold_bridges=True` is explicit; errors and unsupported module graphs fail closed to reference generation. The new test compares every greedy step with the original reference and checks bitwise `state_dict` immutability plus no branch-method monkey-patches.
- Added branch-scoped, read-only CPU synthetic CI only. No schedule, workflow dispatch, credentials, public checkpoint data, main merge, deployment or Databricks call.
- C prototype benchmark numbers remain submitted synthetic results, not independently reproduced. C kernel is not integrated; hardening requirements and the research triage are recorded in `docs/research_intelligence/CPU_INFERENCE_PROGRAMME_20261224.md`.
- Real 617M checkpoint validation remains blocked by the existing private-custody/public-runner boundary. `actual_model: false`; 50-prompt validation not run. Original checkpoint, 27 banks, 56 blocks and Claude's active research controller remain unchanged.


## CPU inference FPOC CI triage, 2026-12-24

- First branch CI `51434582574` verified the new folded-incremental parity test, base decoder audit, fallback and batch-wave tests. The full inherited test module had six import errors in optional mixed Mamba/MLA fixture tests because `vincent.fusion_research.quant_adapters` is not present on this branch; this is a branch-fixture availability issue, not a fold-path assertion failure. `safetensors`/Numba-dependent tests were skipped by their optional-import guards.
- Narrowed the workflow to the supported V9B-shaped native synthetic graph and the existing full-topology `tests/test_bridge_fold.py` regression suite. No source test is disabled or deleted; only the branch's CI invocation is scoped to code present on its declared base.
- New run must pass before this branch is called validated. The failed first run is retained as a failure receipt.


## CPU inference FPOC validation receipt, 2026-12-24

- Branch CI run `51434861763`, commit `b939405a809b061acba43100a47758c11f828429`: success. Five selected incremental decoder tests passed; `tests/test_bridge_fold.py` passed all eleven cases. This is synthetic evidence only.
- Local build validation: GCC 14.2 compiled the attached prototype's `vfold.c` shared library and `roof.c` executable with OpenMP flags; attached Python scripts passed `py_compile`. Neither C binary was run, so no C benchmark or C inference parity is claimed.
- The first broad test run `51434582574` failed in six existing optional mixed Mamba/MLA cases due to the absent `vincent.fusion_research.quant_adapters` module. A compatible custom-module fail-closed test is now selected separately; other optional mixed-module tests remain outside this branch's fixture scope.
- The compiled inference path is not yet performance-accepted. It remains opt-in pending a fair unfolded-vs-folded CPU benchmark, artifact persistence, and secure real-checkpoint validation.


## Unsupported peer fallback test correction, 2026-12-24

- CI run `51435249652` passed the five core decoder checks and bridge-fold tests were not reached because the added unsupported-module fixture selected only direct parent peers; the expanded V9B fixture wraps peers in `PeerBlockBank`, so its candidate list was empty. This was a test-fixture selection error, not a compiler regression.
- Corrected the test to replace `PeerBlockBank.base` with a custom unsupported subclass, exercising the real wrapper path. Re-run pending; do not mark this fail-closed case verified until a passing receipt is recorded.


## CPU inference programme latest verified receipt, 2026-12-24

**Latest research branch:** `research/cpu-inference-fpoc-20261224`  
**Latest branch head at this handoff update:** `9f08ffcef6d43cea8e7c4a252097170937302d87`  
**Base:** `research/cpu-bridge-folding-20261223@2582903f174259ca3f57a2761438014d7d0ad8e1`

Corrections to earlier stage-1 notes:
- The corrected unsupported-peer fallback test passed in run `51435752788`: six selected incremental-decoder tests plus eleven `tests/test_bridge_fold.py` tests.
- The original prototype C runtime was independently compiled and executed on an AVX-512F/BW standard CPU runner in run `51436665462`. E1 random-weight results: FP32 576/576 top-1, max absolute logit error 1.90735e-6, 1.911 ms/token; BF16 576/576, error 0.00122626, 1.195 ms/token; INT8 574/576, error 0.00533891, 0.417 ms/token. Peak RSS 1.471 GB. See `docs/research_intelligence/CPU_INFERENCE_PROGRAMME_20261224.md` for full metrics and scope.
- The C runtime was not ported into the native decoder. Its original AVX-512-only implementation still lacks portable dispatch and production-grade shape/artifact/cache validation.
- The fair dequantized-unfolded-vs-folded incremental benchmark is present. The first run exposed a missing repository-root import path; the script now inserts its checkout root, and the workflow sets `PYTHONPATH`. The corrected fair baseline does not yet have a verified receipt at this handoff and no fair speedup is claimed.
- The initial broad test run `51434582574` and path/harness failures remain preserved as failure receipts. They are not acceptance evidence.
- This programme has **not** loaded or evaluated the actual private 617,426,443-parameter checkpoint. The 50-prompt, held-out and sampling-distribution gates remain blocked by the current private-custody/public-runner boundary. `actual_model: false`.
- No main merge, PR, deployment, checkpoint write, Databricks task, Claude session, or change to Claude's separate research controller occurred. The 15-minute research scheduler is not duplicated and this programme is not yet integrated into its durable queue.
- The active protected parent branch `research/cpu-bridge-folding-20261223` and `main` were re-read unchanged at the time of this handoff: parent `2582903f174259ca3f57a2761438014d7d0ad8e1`, main `687bd0f148e00877b1e6e5a67b707afcfcd1815e`.


## Fair baseline acceptance receipt, 2026-12-24

- GitHub Actions run `51438394449`, code commit `d58fa7f254f4969a26aa5e43b9f51d2fa99d837d`: **success**. Six selected incremental-decoder tests and eleven bridge-fold tests passed. The same job built and ran the prototype E1 harness and the fair Python baseline.
- Fair baseline (synthetic random V9B shape, same runner, two CPU threads, context 64, 32 decode positions, one warm-up + three measured repeats): unfolded median 120.413 ms/token, P95 125.623 ms; folded FP32 median 12.978 ms/token, P95 13.352 ms; **9.278x measured speedup**. FP32 logit max error 5.9605e-7; greedy parity 32/32. Compiler: 73 branches, 68,157,440 bytes, 0.8901 s compile, 8.285-token measured break-even. Unfolded dequantized peer matrices: 2,074,312,704 bytes; dequantize-once 0.3855 s; peak RSS 2.842 GB.
- Latest C E1 run from the same workflow: FP32 576/576 top-1, max logit error 1.90735e-6, 2.214 ms/token; BF16 576/576, max error 0.00122626, 1.194 ms/token; INT8 574/576, max error 0.00533891, 0.636 ms/token; peak RSS 1.471 GB. Random synthetic weights only.
- These results justify continued research on the opt-in FP32 compiler, not production promotion. The comparison omits actual-checkpoint parity, longer contexts, prompt TTFT, batching, energy, load-time and held-out task quality. No claim is made about 617M trained inference quality.
- Latest branch documentation/handoff changes followed the CI-tested code commit. The workflow-only AVX-512 condition relaxation and root-path bootstrap were not separately exercised in that exact run; however, the benchmark itself did execute successfully on an AVX-512 runner in run `51438394449`.
- The public 15-minute autonomy engine is implemented under `vincent/frontier_autonomy/` on `main`, but this isolated child branch is not wired into its persistent queue and is not merged. Do not dispatch a competing cycle or mutate the shared persistent state. Integration requires a separately reviewed change against current `main` with its existing state/lease contracts.
