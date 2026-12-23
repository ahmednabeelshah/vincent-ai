## PERMANENT COMMUNICATION AND TOKEN-EFFICIENCY RULE (owner, 2026-12-22)

Applies to every agent and every future session.

- Keep implementation quality, research depth and testing unchanged.
- Do not narrate intermediate work or provide repetitive progress updates.
- Report each completed task in one concise line.
- Limit final responses to 200 tokens unless explicitly requested otherwise.
- Include only results, verification receipts, blockers and required owner actions.
- Store detailed technical evidence in GitHub documentation and HANDOFF.md instead of chat.
- Avoid repeatedly explaining previous findings.
- Never omit critical failures, security risks or required approvals.
- Continue authorized work without unnecessary confirmation.

ChatGPT is the coordinator and will independently verify results. The owner does not require lengthy explanations.

Writing: never use an em dash.

## Permanent owner directive - CPU-first personal and commercial Vincent AI (2026-12-21 IST)

Vincent's architectural and serving target is affordable CPU-only operation for both personal use and future commercial multi-user use. This is a governing requirement for every coordinator, coding agent (ChatGPT, Codex, Claude, Gemini and successors), research proposal, model choice, implementation, benchmark and release review. Optimize useful verified intelligence per unit of total operating cost, not model size or coefficient count. Keep existing free CPU-only research policy, security, provider terms, data rights, checkpoint custody, exact-source approval and deployment gates in force. This directive is not authorization to spend money, use GPUs, train on unadmitted data, activate providers or deploy.

- Design for real CPU resource constraints from the start: measured peak resident RAM, active compute and memory bandwidth, model load time, time to first token, decode tokens/second, end-to-end task latency, concurrency, energy and cost per independently verified successful task. Define host-specific budgets and quality/retention floors before choosing a candidate; report actual measurements separately from estimates and synthetic contracts.
- Preserve the full current native architecture (617,426,443 semantic coefficients: 73,586,059 parameter coefficients and 543,840,384 persistent coefficients; 27 neural banks and 56 expansion blocks), checkpoints, registered datasets and Qwen480 research as immutable reference assets. These inventory counts are not an inference-time activation requirement or evidence of intelligence. No destructive removal, reset, irreversible replacement or loss of original research.
- Prefer evidence-backed CPU-efficient candidates: selective neural-bank and adapter activation, context-dependent routing, compact pretrained backbones, sparse computation, caching, efficient kernels and memory layout, and measured compression/quantization where warranted. Evaluate each in isolation against the intact reference and simpler baselines under matched budgets, held-out quality, retention and security checks, with rollback. Do not assume any specific method wins or change original precision/checkpoints without separate approval.
- Reuse and reconcile Claude's ongoing integration/repair work, existing adaptive neural-weight controller, learning, evaluation, self-correction, custody and orchestration components. Read branch handoffs and terminal receipts first; do not restart training, duplicate experiments, interrupt active work or discard engineering merely because the serving architecture is being optimized. Distinguish working software from demonstrated native learning and live serving.
- Keep research infrastructure separate from future production serving. Public GitHub Actions and free Databricks CPU are only for eligible bounded research/tests under the existing rules, not assumed persistent commercial inference hosts. Verify provider permission for commercial serving, all upstream model/data licenses, available capacity, resource limits, tenant isolation, privacy, authentication, quotas, reliability and fully loaded cost before any serving decision. A lightweight client may use remote CPU inference without requiring a large local model; verify the actual experience on target devices. CPU-only does not guarantee a lower cost per successful request than other architectures; use measurements within the owner's CPU constraint.
- All new agents and handoffs must read this latest main directive before work and propagate it into their active branch instructions; if a proposal conflicts, stop and reconcile with the owner rather than silently expanding cost or compute requirements. No main application merge, production deployment, paid resource activation, GPU use or changes to Rupaiyya are authorized by this documentation.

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

## Branch research/native-learning-control-20261221: low memory v3, status 2026-12-21 (Claude)

Read this section before touching this branch. It is a branch note and does not override the CPU-first directive above.

* Native lane: no Databricks execution is running, queued or authorized. The one authorized 160 step pilot (job 971774479764683, run 847263692154907, notebook v1) was submitted once and held at LOAD after about 70 s with no training, no write and the parent unchanged. That authorization is consumed. Do not resubmit v1. Do not submit v2 (cpu_native_learning_control_v2.py): its 7 GiB start guard exceeds the about 6 GiB the free host has.
* Verified memory bottleneck: at batch 4 and 192 tokens autograd saves 3.12 GiB for backward, of which 1.93 GiB (62 percent, 129 tensors) is the fp32 dequantized copy of the frozen int8 bank weights and 1.19 GiB is activations.
* v3 fix (vincent/learning_control/lowmem.py, reuses the existing int8 dequantization, checkpoint and ControlTrainer/AdamW code): re-dequantize frozen weights in backward instead of saving them; micro_bs equal to the batch keeps one chunk. Full 72.2M trainable scope, effective batch 4, fp32 AdamW reference, learning rate, schedule, clip and all checkpoints are unchanged and untouched.
* Verified on free GitHub CPU only (random weight full size fixture with all 27 banks and 56 blocks, NOT native evidence): CI run 50845674041 and contracts run 50845673661 at commit 74d73451. Peak RSS 5.14 to 3.11 GiB at about 5 percent more step time; gradient relative L2 versus the unmodified step 5.7e-08 to 9.3e-08; single chunk bitwise identical. Details: docs/research_intelligence/LEARNING_CONTROL_LOWMEM_V3_20261221.md and experiments/learning_control/results/lowmem_verification_20261221.json.
* Prepared, NOT submitted: notebooks/research/cpu_native_learning_control_v3.py at commit 4f27608807a995d18f8a45e039c0e91bd4a16277, sha256 a895974f57de37a442ce1abcf41a5429336e13aad15a5513569b798d3ea0294f, 68 pins, start guard 5 GiB, step guard 1 GiB. Databricks peak (about 3.9 GiB) is a projection, not a measurement.
* Before any submission: the owner supplies a reviewed-research CI run id for the exact v3 commit, the review digest is computed, cpu_prepare returns READY, no other native job is active, and the owner gives a fresh explicit authorization naming the exact v3 request. Then one submission only.
* Boundaries kept: free GitHub Actions and free Databricks CPU only, no GPU, no paid compute, no production change, no main merge, no checkpoint write, 617,426,443-coefficient parent with 27 banks and 56 blocks preserved, 29 datasets stay quarantined, Qwen480 branch untouched, no file of the neural-adapter-weight-controller branch touched, no Vercel deployment (git.deploymentEnabled stays false).

## Recovery of missing tasks — 2026-12-21

Databricks 482740778556961 terminated SUCCESS with application HOLD. Actual parent loaded, 57 pins, 27 banks, 56 blocks, parent unchanged, zero updates and remote writes. Three recorded traces failed strict format and correctness on both attempts. The filtered receipt omits the stopping cause. Long fourth prompt or retry is a hypothesis. The one-run approval is consumed.

Recovery source 538558710cc36c32cbc71538f98928b2ce1e399c uses the same private parent and resource limits. Only tasks 4–6 are eligible. Wording and feedback are shorter, so report results separately. Success requires three complete records, all failed first attempts retried, unchanged parent, zero training and remote writes. Compare free generation with first-step ranking of four letter tokens separately. Never execute outputs. Stop on safety or resource failure. Review CI 50738441432 and fresh CPU admission plus separate owner approval required before one recovery job. Keep training, promotion and external datasets disabled.

## Authorized submission — 2026-12-21

The owner explicitly approved this exact six-item, read-only diagnostic in chat. Fresh exact source review matched the pinned digest; fresh PREPARE returned READY with CPU and paid_compute=false. The single authorized submit returned SUBMITTED: job 578080836982441, run 482740778556961, task run 1024959122182476, registered=true, settings_verified=true, accelerator=CPU, paid_compute=false, state=RUNNING. Both provider timeout fields are zero; the reviewed notebook retains its bounded 900-second child envelope. **The authorization is consumed. Do not resubmit.** Read the existing registered run for terminal evidence; no training, writes, quality claim, promotion or production mutation was authorized. No actual inference outcome has yet been established.

## Native-first read-only diagnostic — 2026-12-21

Continue the current unified-intelligence direction: no new synthetic cycles, no standalone coding-model work, no GPU or paid compute, no main merge. The new native diagnostic is strictly read-only and uses the existing expanded V9B loader in the private free CPU workspace. Read [the exact diagnostic protocol](docs/research_intelligence/NATIVE_READONLY_CODING_DIAGNOSTIC_20261221.md). Existing actual runs remain consumed. Only submit the exact new source after successful exact-head reviewed CI, fresh CPU READY, and owner authorization. No custody, dataset, training or promotion policy is changed.

## Native 617M research migration — 2026-12-19

This section governs native-model research on `research/native-617m-migration-20261219` and supersedes any instruction that treats the 41K synthetic model as the research target. Preserve all completed 41K synthetic ledgers and results; use that model only for lightweight contract/preliminary validation. Do not repeat completed synthetic or native experiments merely to create activity.

- Research target: the immutable expanded V9B native model, **617,426,443** semantic coefficients, **27** neural banks, **56** expansion blocks. The separate dataset registry has **29** entries; all remain quarantined/unapproved until an explicit rights/provenance admission.
- Always restore through the reviewed expanded V9B loader and verify manifest, topology, parent immutability, checkpoint readback, optimizer moments/clocks and RNG continuity. Never use the plain native loader as a substitute for expanded V9B validation.
- Keep private weights/checkpoints, private corpora and sealed acceptance data out of GitHub and public Actions. GitHub Actions may run pinned CPU contract tests and stand-in fixtures only; a green CI run is not actual-model validation.
- Actual-model research is Databricks Free Edition CPU only. No GPU, paid compute, local laptop execution, Vercel deployment, production mutation or MCP authentication changes. Serialize native jobs; preserve the five-task coordination cap and do not interfere with another agent's lease.
- Preserve every experiment and negative result. The actual CPU receipts already show an inventory, an eight-step full-graph engineering run and a 12-step scoped exploratory run. The latter had zero exact generated answers in both arms and no eligible candidate. Do not repeat these runs.
- Autonomous research must use the bounded native supervisor, explicit plan/source/data pins, matched controls, development-only selection, retention evaluation, durable receipts and recoverable scoped snapshots. Do not enable an unbounded scheduler until private persistent storage, authoritative CAS root registry, independent lease/custody and data rights are admitted.
- All cross-system mechanisms are disabled by default. Codex routing/alignment/retention require native parity evidence before activation. Gemini recursive/adaptive computation remains disabled because its matched-compute evidence was negative. Muse is a compatibility reference only; no combined mechanism is promoted.
- No candidate promotion or main merge without independent acceptance, retention checks and statistically supported improvement. Keep the production parent immutable and require owner approval for any promotion or release.
- Current integration status and exact receipts are in `docs/research_intelligence/NATIVE_617M_MIGRATION.md`.

## Owner directive — initial phase bounded cycles (2026-12-19 IST)

Supersedes only the prior removal of the public research-cycle time boundary: external cron owner-set to 15 minutes; public research target 10–12 minutes (11-minute cooperative research deadline), 15-minute GitHub cycle job timeout including setup and finalization. Save each completed trial, preserve optimizer/checkpoint continuity, serialize runs, defer longer research. No daily experiment or native attempt cap reinstated. Native Databricks execution unchanged. Runtime verification pending.

## Owner directive — remove artificial research throughput caps (2026-12-19 IST)

No artificial daily public experiment or training-time cap, fixed experiments-per-run count, custom research-cycle time boundary, or native CPU daily attempt cap. Preserve actual provider quotas/terms, free-only cost admission, scientifically justified individual experiment definitions, exact source reviews and time-limited owner authorization, one active native CPU execution lease, duplicate prevention, unknown-submission holds, private checkpoint/optimizer custody, and production/promotion isolation. A completed eligible native job may be followed on the next controller tick by a distinct eligible reviewed translation; never force a failed or unqualified result into native training. Public Actions remain repository-related non-sensitive research and not unrestricted paid or private training; stop on provider quota or owner pause. No artificial limit additions without owner approval. Provider limits, safety gates and authorization expiry are not throughput caps.

# Vincent AI operating rules

## Permanent GitHub CPU memory profile — 2026-12-16

For eligible public standard GitHub-hosted Linux CPU jobs use `VINCENT_CPU_PROFILE=github-public` with the native resource admission implementation in Round 5 commit [aaa5a47](https://github.com/ahmednabeelshah/vincent-ai/commit/aaa5a4787d5a80e222296c9be4973e85b35de8ea) or a reviewed descendant. Round 4 contains the identical native resource and regression-test blobs. Up to four CPU cores and up to 13 GiB address space, bounded by 85% of measured available memory, available memory minus 2 GiB, cgroup and OS limits; preserve the 4 GiB local default. Adopt the reviewed public CPU workflow and record actual runner memory admission, not nominal specifications. Private model and data access remains prohibited from public jobs. No model accuracy or throughput gain is implied. Do not change production application resources.

## Permanent GitHub-first CPU testing and research execution policy — 2026-12-16

Owner directive: all Vincent agents (normal ChatGPT, Codex, Claude, Gemini and future coordinators) MUST read the latest main AGENTS.md and current branch AGENTS.md/HANDOFF.md before execution. This policy supersedes older instructions that default to agent-local training, evaluation, parity checks or tests, including older "no new Actions" instructions for public, non-sensitive, bounded CPU engineering jobs. It does not supersede private checkpoint, cost, provider usage, deployment or scientific safety gates.

- Agents design research, implement code, review diffs, commit and push; GitHub Actions standard Linux CPU runners are the default execution environment for eligible repository-related tests, regression, numerical parity, synthetic fixtures, performance benchmarks and bounded non-sensitive research. Do not run these compute-heavy tests inside ChatGPT/Codex local environments merely because they are available. Agent-local work is limited to source inspection, editing, lightweight static validation and essential transport/diagnostics; actual local compute is an exception only with explicit owner authorization.
- Use a reviewed, isolated research branch and exact commit, pinned dependencies/action revisions, least-privilege permissions, no credential persistence, explicit time/resource/concurrency bounds and no deployment. Prefer small independent jobs and durable, sanitized machine-readable receipts. Record run ID, head SHA, conclusion, configuration, timings, resource use, data/fixture identity and parity/accuracy evidence; verify logs and receipts before claiming success. Commit sanitized results and handoffs incrementally. Do not keep the agent session open doing the compute or repeatedly poll it. Resume from GitHub evidence in the next turn.
- Public repository and standard public runners are for PUBLIC/NON-SENSITIVE inputs only. NEVER access private V9B weights, private candidate states, private corpus/acceptance data or checkpoint credentials from a public workflow, public artifact, log, cache or source tree. Do not attach a sensitive self-hosted runner to this public repository. Genuine private-model training/evaluation requires a separately admitted private execution environment (private repository/runner or other authorized dedicated compute), verified zero-cost/authorized budget and private checkpoint custody. Existing private Actions quota exhaustion and binary access limitations remain unresolved until verified. If private execution is unavailable, report the exact blocker and ask for explicit authorization before any local execution exception; never substitute synthetic results for actual weights.
- Public standard runner minutes are free subject to GitHub terms, service limits and fair use, not an entitlement to unlimited sustained compute. Use bounded repository-related development/testing only; do not use public Actions as an unrestricted training cluster, circumvent quotas, run paid/larger runners or generate excessive workloads. No GPU, paid compute, Databricks jobs, Vercel deployments or production changes without separate explicit authorization. Preserve git.deploymentEnabled=false and all release guards.
- Prefer an existing reviewed test workflow or a narrowly scoped push-triggered/manual workflow for eligible tests. If the current connector cannot dispatch, use a reviewed normal push trigger where appropriate or provide the exact manual dispatch link; never claim a workflow ran without a run ID and verified result. Do not rerun completed jobs or experiments unnecessarily. Respect current research ownership; do not reset or overwrite active branches.
- Every future execution prompt and handoff must explicitly distinguish agent code/research work from GitHub CPU execution, public/synthetic versus private/actual-model evidence, and approved exceptions. The coordinator verifies GitHub results. GitHub compute does not consume the agent's local compute, but coding, tool calls and review still consume agent usage. Existing immutable checkpoint recovery procedures are preserved for explicitly authorized private execution, not a reason to default to agent-local training.

## Permanent Vercel quota and deployment isolation policy — 2026-12-16

Owner explicitly authorizes this deployment-quota repair only. Vincent and Rupaiyya share one Vercel Hobby deployment allowance. Research, notebooks, tests, training jobs, checkpoint receipts, MCP development, monitoring, documentation, GitHub pushes and handoff synchronization must NEVER trigger Vercel deployments. Maintain project-level preview suppression and `git.deploymentEnabled: false` in every branch's effective vercel.json, including main and any new branch before first push; preserve runtime settings and the existing production aliases. Do not enable automatic deployment, add deploy hooks, schedule redeployments, or use ignored-build commands as a quota workaround. Leave existing live services, MCPs and native training/monitoring untouched. GitHub Actions may run offline tests only; they must not deploy as a side effect.

Only a materially changed, explicitly owner-approved application release from exact reviewed main HEAD is eligible. Use scripts/vercel_release_guard.py on main, in a full updated checkout with existing authorized read access, before ANY manual Vincent release. The guard compares canonical runtime-input fingerprints (not commit SHA alone), validates the actual production alias and complete recent team deployment history, blocks identical source, unknown source, unreviewed build layout, duplicate recent production inputs, concurrent deployment, and missing evidence. Re-review and extend the runtime-input dependency closure when application imports/build layout change. No release at 80 or more shared deployment attempts in a rolling 24 hours, or two or more Vincent attempts; count failures/cancellations, reserve capacity for Rupaiyya. These are conservative local caps, not a promise of provider quota availability. Require fresh passing guard output, exact SHA, current CI and explicit owner authorization; serialize releases and refresh quota/alias evidence immediately before a single submission. No force-redeploy, blind retry, quota bypass, plan upgrade or test deployment. The guard is read-only and cannot itself deploy; no credential changes or automatic release workflow are authorized. If the connected read interface omits project settings or quota evidence, record uncertainty and fail closed for release. Offline guard tests must pass before modifications to this policy. Do not claim live quota reset or post-reset suppression from an empty history while quota is exhausted.


## Permanent local checkpoint recovery (2026-12-16)

For every normal ChatGPT Vincent research/training task, automatically read the current owner-authorized private checkpoint repository's [README](https://github.com/ahmednabeelshah/vincent-checkpoints/blob/main/README.md) through the GitHub connector before requesting any files. It is the controlling version/custody and runtime-recovery handoff, superseding old pending-transfer instructions. The current trained checkpoint is already published privately and its ZIP copies are already in the owner's ChatGPT Library. Discover the existing native Library files by name, materialize them with actual returned file IDs into the local runtime, and verify against the pinned immutable release before reconstruction. Never ask the owner to upload the same files again, use Termux again, return to Drive or repeat OAuth consent. No private data, account-specific file identifiers, signed URLs or credentials belong in this public repo. If Library access is unavailable, report the exact limitation rather than pretending direct binary retrieval works. Preserve existing source pins, native architecture, resource/cost gates, deployment isolation and test requirements. Do not start GitHub Actions or Databricks jobs merely to retrieve the existing checkpoint. Library recovery was demonstrated at expected file sizes; recheck checksums in each fresh runtime. This is an automatic agent procedure, not a guarantee of persistent filesystem or provider tool availability.



## Expanded V9B diagnostic correction — 2026-12-19

- The read-only cross-system diagnostic is `notebooks/research/cpu_muse_cross_system_617m_diagnostic.py`. It restores only through `vincent.neural_fusion.expanded_fusion.restore_expanded_checkpoint` after `verified_checkpoint` checks the pinned manifest and every shard. The generic standalone loader is not used.
- Its separate source pin manifest is `configs/muse_cross_system_617m_diagnostic.json`. It independently verifies Git blob identities for the expanded V9B loader, architecture/tokenizer, Claude, Codex, Gemini, Muse and their vendored dependencies before importing native code.
- It measures semantic coefficients as named parameters plus non-scale buffers; checks 27 native peers, 56 expansion blocks and all 29 registry entries; and verifies checkpoint file hashes before/after, no optimizer state mutation and RNG continuity. The parent checkpoint is inference-only; absence of optimizer files is reported, not fabricated.
- Claude, Codex, Gemini and Muse are checked against the actual expanded model using disabled parity and bounded read-only probes. Gemini recursive reasoning remains explicitly acknowledged experimental; no weights or optimizer are updated.
- The 29 registered datasets remain unapproved. The diagnostic uses no registered dataset and performs no training. It cannot authorize a learning experiment or autonomous scheduler.


## Execution update — 2026-12-19, exact reviewed diagnostic

- Current verified source commit: `c6ee1c72960620b2d82db5d0e2e5edcfcb2127fb` (branch remains isolated; no main merge).
- Corrected read-only diagnostic: `notebooks/research/cpu_muse_cross_system_617m_diagnostic.py`; SHA-256 `e79112837f72ae04e032b4cb3db358c176472d5901578a32f5124bab652a17cb`. It uses `verified_checkpoint` and the expanded `restore_expanded_checkpoint` loader, not the generic standalone loader.
- Restored config: `configs/muse_cross_system_617m_diagnostic.json`; SHA-256 `8a7e8d8f1d15b7cc0e3fb1e9eee4d3b0be1281adeed678ef42d95d6d487a4610`; 27 immutable source Git-blob pins. Config and notebook are independently checked by `tests/test_muse_v9b_source_pins.py`.
- CI: native contract run `50523249788` **SUCCESS** on exact commit `c6ee1c7...`; reviewed research run `50523249860` **SUCCESS** on the same commit. Native test job `155893293689` passed, including source-pin tests. Earlier failures were repaired: retired-notebook test now targets the expanded loader, and the workflow test command continuation is valid.
- Databricks CPU read-only diagnostic submission: job `562072799834629`, run `771770153961364`, task run `843007359161815`; exact reviewed source commit `6a32f451b680ffda0820182c75797dce4dbb0a7d`. Run terminated `INTERNAL_ERROR/FAILED`, report `NO_NOTEBOOK_RESULT`, task execution 13,000 ms, no quota denial. No measured native topology/checkpoint/adapters results are available from this run. Do not infer checkpoint access or claim the diagnostic passed.
- The failed source was terminal and reconciled. A second submission attempt was rejected `HOLD_RESERVATION / ALREADY_CONSUMED`; no duplicate run was created.
- The 29 datasets remain unapproved. No training, A0–A4 experiment, candidate creation, promotion or continuous scheduler activation occurred. The CPU route itself is available and does not require the generic checkpoint permission claim; actual private checkpoint file access remains unverified because the diagnostic produced no result.
- Existing historical receipts remain unchanged: inventory `923476147549780`; full-graph `815314181418037`; scoped follow-up `1069911621680495`. Do not repeat them.

## Current blockers

1. Diagnose the Databricks task's `NO_NOTEBOOK_RESULT` failure and re-establish a valid read-only execution reservation; do not resubmit the consumed source blindly.
2. Obtain independent rights/provenance clearance for any dataset split before training or paired baseline/integration learning experiments.
3. For persistent autonomous research, provision protected private POSIX storage, authoritative CAS root registry and independent lease/checkpoint custody. No scheduler activation until these gates pass.
4. Native cross-system quality remains unproven. Claude/Codex/Gemini/Muse adapters are source-pinned and statically/contract tested, not yet accepted on actual native outputs.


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


## Gemini shared-backbone core and adapter-overlay compatibility — 2026-12-20

- The stage-37 report from run `436448533970590` was fixed at the adapter mapping in commit `34613e75509ee2ca66952b5596abb6b6014eb414`: Gemini `uniform_loop` must set `share_backbone_layers=True`, because its forward dispatch always calls the shared backbone and indexes `backbone_step_gate` plus `backbone_anchor_mix`. Keep adaptive-halting mode on the separate reasoner path.
- Core hardening now keeps the invariant local to the vendored implementation too: allocate both gates when `mode == "uniform_loop"` OR `share_backbone_layers` is true; initialize to zero and 0.25; match the native model's device/dtype. Direct configs no longer rely on an adapter-specific flag to avoid `None` indexing.
- Adapter overlay v2 writes an explicit format version and both gates. The reader migrates only v1 `uniform_loop` payloads with `share_backbone_layers=False` whose exact missing non-parent keys are those two gates. This restores their deterministic initial values; every other omission, unexpected key, or incomplete v2 overlay fails closed. The immutable parent checkpoint is never rewritten.
- Keep source pins, notebook config digest, and regression checks synchronized whenever vendored code changes. The public CPU suite must cover actual Gemini uniform/adaptive forwards, legacy overlay restore, current overlay roundtrip, v2 corruption rejection, and parent-weight immutability.
- Free Databricks CPU remains conditional on the CPU controller returning `READY`; `HOLD_READINESS` is an external attestation gate and must never be bypassed. No GPU/paid compute; no training, checkpoint mutation, promotion, or autonomy activation without the separate rights/provenance and private custody admissions.


## Native diagnostic RNG custody and explicit HOLD reporting — 2026-12-20

- Temporary adapter construction allocates PyTorch modules and may consume global RNG state even though the native model/checkpoint is read-only. Save Python and CPU Torch RNG before adapter probes; capture the diagnostic's consumption; restore both states before the final continuity assertion. Do not count ephemeral adapter initialization as persistent parent-state mutation.
- The durable diagnostic receipt must include `diagnostic_rng_replay` and a structured `quality_gate` with failed reasons and bounded parity/topology/checkpoint/RNG metrics. A generic `HOLD` without those fields is not sufficient for troubleshooting.
- CPU-only policy remains unchanged. This RNG restoration only rolls back diagnostic-process global generators; it does not load, mutate or rewrite checkpoint/optimizer/RNG files.


## Durable quality-gate result schema — 2026-12-20

- Keep native diagnostic success/HOLD reports aligned with the established failure-report schema: `quality_gate.status` plus nested `quality_gate.result.failed`, `quality_gate.result.metrics`, optimizer/training/checkpoint/candidate/promotion flags. Do not put `failed` and `metrics` beside `status`; the registered run-status reader reads the nested result contract.
- A terminal Databricks `SUCCESS` means the job executed; it does not establish native diagnostic PASS. Read the nested quality-gate result and require an empty `failed` list, unchanged parent checkpoint/RNG and zero training effects.


## Persistent native-coefficient inventory correction — 2026-12-20

- Reconciled the final CPU-only diagnostic run `1097274743911774` (commit `df3bc5c...`): Gemini stage 37 executed successfully; Gemini/Codex disabled parity were exactly zero; all adapter availability probes passed; parent checkpoint and Python/Torch RNG custody were unchanged; optimizer steps remained zero. Its only HOLD was a 49,152 coefficient overcount in the native inventory calculation.
- Exact counting defect: `model.named_buffers()` includes runtime lookup buffers registered with `persistent=False`. The native architecture's `VincentLatentAttention` registers `rope_cos` and `rope_sin` as non-persistent buffers; they are not in the checkpoint `state_dict` and are not part of the 617,426,443 persisted model coefficients. Quantization buffers ending in `_scale` are also accounted separately, not included in semantic coefficient totals.
- The canonical inventory now sums all model parameters plus persistent, non-scale buffers from `model.state_dict()`; non-persistent runtime buffers and quantization-scale coefficients are separately reported. This preserves the established checkpoint count and reports the runtime cache tensors explicitly.
- Quality-gate `failed` entries must be numeric `STAGE_CODES`, with human-readable causes in `problem_details`. Do not emit string reasons in the integer field; the journal reader normalizes nonnumeric entries to null.
- Preserve the expected invariant `617426443`; never change the expected value to match a diagnostic overcount. No checkpoint content, optimizer state, RNG file, dataset, or model parameter was changed by this inventory-only repair.


## Final native diagnostic readiness receipt — 2026-12-20

- Latest source/test commit: `48466eb14a66d1bbed04004153577f2139304880` on `research/native-617m-migration-20261219`. The notebook SHA-256 is `3d186cff95c09d2862a7faf3bb2a33530f6cef8bc274dc195053fd0c73d16dd3`; exact notebook review succeeded (review digest `8a83263a95416fb491fde94bdc43ceaf4188c9696943583563b5a730333bd917`).
- Both final CI gates passed: reviewed-research run `50566558884` and native migration contracts run `50566558859`; native suite `86 passed, 27 subtests passed`. The regression now validates persistent `state_dict()` buffer accounting, separately records non-persistent runtime buffers and quantization scales, and emits numeric stage codes plus textual problem details.
- The final read-only free CPU admission returned `HOLD_READINESS` with `SCOPED_EVIDENCE_VERIFIED` and `active=0`. No job was submitted for this revision.
- The connection probe confirms OAuth/read access and zero visible active runs, but `global_visibility_attested=false`; authorization diagnostics list missing `reviewed`, `cpu_tests_passed`, `runner_acl_verified`, `free_compute_verified`, `legacy_launches_retired`, and `inventory_scope_attested`. The CPU controller's own `HOLD_READINESS` is authoritative; do not bypass it, use GPU/paid workloads, or call execute_job until an authorized owner/controller attestation changes CPU preparation to `READY`.
- No current in-chat Databricks tool can issue the missing owner/global inventory/readiness attestation. The remaining blocker is external controller governance, not an unresolved source or CI failure.


## Latest corrected 617M native CPU diagnostic — 2026-12-20 IST

This entry supersedes the earlier CPU `HOLD_READINESS` for the exact reviewed source below. It does not clear the separate generic workspace-owner standing-policy or dataset-rights gates.

- Exact source: commit `48466eb14a66d1bbed04004153577f2139304880`; notebook `notebooks/research/cpu_muse_cross_system_617m_diagnostic.py`; SHA-256 `3d186cff95c09d2862a7faf3bb2a33530f6cef8bc274dc195053fd0c73d16dd3`; review digest `8a83263a95416fb491fde94bdc43ceaf4188c9696943583563b5a730333bd917`. Reviewed-research CI `50566558884` and native-contract CI `50566558859` both passed (86 tests and 27 subtests).
- A fresh read-only `vincent_general_cpu_prepare` returned `READY` for that exact source, with accelerator CPU, `paid_compute=false`, and both job/task timeout overrides set to zero. One user-authorized submission was made through `research-cpu-v1`: job `799822859192435`, run `1000977301944774`, task `521303172184525`. It terminated `SUCCESS` and was reconciled `TERMINAL`; no duplicate submission.
- Native report: `report_status=PASS`, `quality_gate.status=PASS`, `quality_gate.failed=[]`. Expected and measured semantic coefficients both equal **617,426,443**: 73,586,059 semantic parameter coefficients (395 tensors) + 543,840,384 persistent semantic-buffer coefficients (125 tensors). Six non-persistent runtime buffers account for 49,152 coefficients and are reported separately; quantization scales account for 178,040 and are excluded. The expected invariant is unchanged.
- Gemini and Codex disabled max-absolute logit deltas were both zero; no adapters were missing. Parent checkpoint and RNG were unchanged (Torch RNG was consumed by temporary diagnostic construction, then restored). Zero optimizer steps; no training, candidate, checkpoint write, or promotion. This is actual-model diagnostic evidence only, not an intelligence-improvement claim.
- Post-run scoped probe verified Databricks OAuth/read access and `visible_active_count=0`, but `global_visibility_attested=false` and `standing_policy_valid=false` remain. Missing generic attestations: `reviewed`, `cpu_tests_passed`, `runner_acl_verified`, `free_compute_verified`, `legacy_launches_retired`, `inventory_scope_attested`. Capabilities explicitly say generic standing-policy and checkpoint-permission claims do not gate the separate CPU research route; the exact CPU preparation independently returned READY. Do not claim these generic owner attestations were repaired. The installed Vincent General surface provided read-only probes and gated CPU actions, but no workspace-owner attestation/runner-ACL mutation action; obtain those through the authorized workspace-owner/controller process before treating global governance as cleared.
- Registry `vincent/neural_fusion/frontier_dataset_registry.json` remains `discovery_candidates_not_admitted`: 29/29 entries `pending_review`, all `training_approved=false`. No A0–A4 training experiment is currently data-eligible. Do not run learning on these sources until access, license/commercial-training permission, upstream provenance, schema, contamination, privacy, row-verifier, and phase-specific acceptance evidence is independently admitted.

Do not rerun this completed diagnostic. Keep GPU/paid compute, candidate/promotion, checkpoint mutation, autonomous scheduling and A0–A4 training blocked until their separate gates pass.


## Native governance and dataset admission — 2026-12-20 IST

- Latest completed native diagnostic remains run `1000977301944774` (job `799822859192435`, task `521303172184525`), report PASS, exact 617,426,443 semantic coefficients, CPU-only/free, zero timeout overrides, no training or checkpoint effect. Do not repeat it.
- The live Vincent General probe reports OAuth/read verified, scoped visible-active count 0, and the shared CPU lease `IDLE`. No active run was cancelled, no stale lease was retired, and no Qwen480 state was changed.
- The global workspace policy is still unresolved: `standing_policy_valid=false`, `global_visibility_attested=false`, workload count 0, and missing `reviewed`, `cpu_tests_passed`, `runner_acl_verified`, `free_compute_verified`, `legacy_launches_retired`, `inventory_scope_attested`. The free CPU route is separately admitted by its exact-source CPU prepare and is explicitly exempt from the generic standing-policy/checkpoint-claim requirement. This does not grant global workspace visibility.
- The installed Databricks MCP has no workspace-owner ACL, global inventory, standing-policy grant/signing, runner ACL or legacy-launch retirement mutation operation. Do not change policy flags or simulate owner evidence. Only a Databricks workspace owner/admin can provide the complete workspace-wide inventory, ACL/runner evidence, legacy launch cutover evidence and signed standing-policy record. Scoped Jobs visibility is not proof of global inventory. Lease is IDLE; no cleanup is required.
- Dataset admission is now fail-closed in `vincent/neural_fusion/frontier_datasets.py`: requires two independent reviewers, exact revision, bounded signed evidence for all rights/provenance/privacy/contamination/schema/row-verifier claims, and a verifier connected to an independently managed Ed25519 trust root. No production trust root is present; default remains HOLD. All 29 registry records remain pending/quarantined/unapproved; see `docs/research_intelligence/DATASET_ADMISSION_AUDIT_20261220.md`. Never approve on a license badge or caller-provided booleans.
- Final reviewed-research CI `50569050206`: SUCCESS. Native contracts CI `50569050212`: SUCCESS, 92 passed and 27 subtests passed. Exact diagnostic/config/dependency review digest `1d22ce9474fdd752326fe5d327ca81f77bbc61cb5a0054567429aaa1d19d2eb2`; notebook SHA-256 `9d34d8e3435d55724e232e84a272fe0800189a55d5d660a3b589ba80c34306e8`; config SHA-256 `6ddc4651b3f155fd8d5af1f8e6239cab096799cc37b2580ecba22255be785db3`.
- No canonical A0–A4 protocol exists in the inspected branch. Use the actual R3 files and preserve their A/B negative outcomes and C/D not-ready state; do not relabel them. `v9b_next/PROTOCOL.md` is offline software diagnostics only. The actual native `cpu_head_research.py` requires admitted private `native_unification_inputs_v2` data and durable custody. No A0–A4 training experiment is currently eligible; none was run.
- Keep all prior native model protections: no GPU/paid/local compute, no checkpoint mutation, no candidate/promotion, no main merge or production deployment, no scheduler activation, and no duplicate diagnostic.

### Owner action required for global governance

A Databricks workspace owner/admin must produce a signed workspace-wide principal/job/permission inventory, exact runner ACL/identity proof, complete legacy launch-path inventory and retirement proof, free-compute evidence, and a standing-policy grant with a non-empty exact workload registry. The current agent/MCP scope cannot obtain or sign these facts. Dataset approval additionally requires independent signed per-revision/per-criterion evidence and an external Ed25519 trust root. Until then fail closed.


## Adaptive native growth proposal — 2026-12-20

- On `research/native-adaptive-growth-20261220`, the bounded native supervisor evaluates signed, independently verified replicated actual-native development evidence and may propose a larger reviewed residual-rank confirmation plan. The original 617,426,443 semantic-coefficient invariant (73,586,059 parameters plus 543,840,384 persistent buffers) stays unchanged. No parameter-size target alone authorizes growth.
- The gate requires paired coding improvement, reasoning/retention non-regression, matched training/compute, measured resource limits, fresh evidence and independent source, data, execution and custody admission. Default HOLD without the external verifier. The new plan requires separate review, private root, lease and free CPU admission and never authorizes promotion or automatic production changes. No actual native or Qwen job is launched by this code.
- See `docs/research_intelligence/NATIVE_ADAPTIVE_GROWTH.md`. Branch-only synthetic CPU contract CI is required before integration; no claim of verified learning or actual model expansion.


## Native adaptive growth v2 — 2026-12-20

- Prior growth commit `2f8be306190a06dcf81a329d019acc49a2b4783a` passed exact CI 50573630166 and 50573630167. Successor adds versioned readout/internal feed-forward width/causal transformer-depth/routed-expert overlays on the same disposable native graph, pre-allocation estimates and remaining snapshot-budget checks, exact initial parity and a two-independent-key Ed25519 verifier adapter.
- Preserve the 617,426,443 parent semantic-coefficient invariant and 27 banks/56 blocks. New module descriptors are scoped-snapshot lineage, not a standalone V9B checkpoint rewrite. Global hidden-width resizing and original peer-router migration are not implemented. Any future parent inventory requires independently verified checkpoint custody and existing owner-authorized acceptance/promotion. Do not claim full architecture migration or production activation.
- No verifier trust roots, data admission, free provider guarantees or execution authority are provisioned by this change. Real jobs remain gated, no paid/GPU compute, main merge or deployment. See `docs/research_intelligence/NATIVE_ADAPTIVE_GROWTH.md` for exact behavior and v2 CI pending.

## Adaptive growth recovery and execution gates — 2026-12-20

Controlling recovery references for this branch:
- Base native migration: `4d6e1b65bc0eab1a53f75ca0dcef32d4c82cdc18`.
- V1 controller: `2f8be306190a06dcf81a329d019acc49a2b4783a`.
- V2 controller/current recovered head: `eaef0bb276a2282aef714d3b4db7bec1464c2ea5`.
- V2 contract CI: `50574492860` SUCCESS; reviewed-research CI: `50574492863` SUCCESS.
- Exact actual-model base diagnostic (do not repeat): commit `48466eb14a66d1bbed04004153577f2139304880`, Databricks run `1000977301944774`, job `799822859192435`, task `521303172184525`.

V2 supplies disposable-graph overlays for readout, internal FFN width, causal depth and routed experts. These retain original parent tensors and graph identity; they do not resize global `d_model`, replace original routers, migrate the standalone checkpoint schema, or implement cumulative promoted-parent expansion. V2 CI is synthetic fixture/contract evidence only. Never describe it as actual-checkpoint growth or intelligence improvement. The actual-model diagnostic verifies the pre-growth 617,426,443 invariant and topology only; it did not train or mutate the checkpoint.

The actual native baseline is 617,426,443 semantic coefficients, 27 banks and 56 blocks. Preserve the existing parent and lineage. A future global-dimension migration must be a separate disposable candidate with exact initial-output parity, explicit mapping for attention/RoPE/RMSNorm, peer bridges/routers, embedding and LM head, source/checkpoint pins, resource accounting and reversible snapshots. No in-place parent rewrite.

Trust infrastructure remains fail-closed until an externally administered owner/evaluator Ed25519 trust-root pair and authoritative receipt/replay/custody checker are provisioned. The repository adapter is verification plumbing, not a trust-root deployment. Never generate or embed production signing keys in this public repository.

The reviewed free CPU route is `research-cpu-v1`; its admission is exact-source and CI-bound. Use `vincent_general_review_file` then read-only `vincent_general_cpu_prepare`; submit only after exact-source READY and owner authorization. This scoped CPU route is distinct from global workspace standing-policy readiness. The current connection probe reports global visibility/standing policy false and missing `reviewed`, `cpu_tests_passed`, `runner_acl_verified`, `free_compute_verified`, `legacy_launches_retired`, and `inventory_scope_attested`. No installed MCP operation can create those workspace-owner attestations. Do not fabricate flags, use alternate APIs, or bypass HOLD.

The checkpoint authorization diagnostic reports `scope_verified=true` but `file_access_attempted=false`; it does not prove a new checkpoint file read. The successful base diagnostic is an existing receipt, not authorization to repeat it.

All 29 registered datasets remain quarantined/unapproved; eligible dataset-backed A0–A4 experiments: zero. Do not train on them. Continuous autonomous execution remains disabled until protected private POSIX storage, authoritative CAS root registry, independent lease/checkpoint custody and valid data admission exist. Preserve Qwen480 on its separate branch and never merge these research changes to main.


## V3 global-width implementation — 2026-12-20 (research only)

The recovered V2 parent remains `eaef0bb276a2282aef714d3b4db7bec1464c2ea5`; its original contract CI remains `50574492860` SUCCESS. The V3 branch now contains commits `e234630c838da6f4380b39c68970c8bb693fdd0e` and `e9c64882eb01903a658bcddd27c0c05fc705ff68`. The first commit introduced append-only native global-width segments; the second fixes the engine import/inventory path, adds synthetic repeated-expansion and reload tests, and adds an external-root trust verifier with durable nonce replay storage. Current exact-source CI `50577222311` is in progress; do not call it passed until GitHub reports a terminal conclusion. The intermediate run `50576832062` failed before integration due to the incorrect V3 module import; the import was corrected in `e9c6488`.

`vincent/neural_fusion/vincent_native/global_width.py` implements whole-head append-only hidden growth. Original embedding/linear/norm Parameters retain their object identities and shapes. New-input to legacy-output connections are zero initialized; appended output subspaces are trainable. RMSNorm is computed per hidden segment; per-head RoPE dimensions remain unchanged. It migrates q/k/v/o projections, normalization, router input, peer bridges and peer normalization, final norm, LM-head input and embedding columns. A disposable FP32 CPU graph must pass logits, old-hidden-prefix, auxiliary-loss and routing parity before a receipt is returned. Checkpoint reconstruction replays segment sizes and deterministic seeds; engine expansion migrates the existing paged Adam moments and clocks.

The V3.1 global-width migration now supports the tested V2 Residual/root-readout and LatentMemory compositions through explicit `extend_hidden_segment` adapters. CPU parity tests cover V2 Residual, LatentMemory adapter shapes, and combined Residual+LatentMemory growth. Unknown overlays or memory modules without an explicit adapter still fail closed before mutation. The parameter estimate derives its cost from the live graph and requires a checkpoint-semantic coefficient split so dequantized RAM tensors are not double-counted. No actual 617M model was expanded or trained by V3.

`experiments/vincent_unified/trust_registry.py` is a verification adapter, not a deployed trust service. It verifies a root-signed, versioned public-key registry; distinct owner and evaluator Ed25519 signatures; key validity, expiration, rotation and revocation; canonical payload binding; external receipt-checker approval; and one-use nonces in an owner-only SQLite ledger with FULL synchronous durability. The root key and registry loader must be provisioned outside the repository. No private keys or production approvals are generated here.

The new global-width and trust tests use synthetic fixtures only. They must remain clearly labelled as contract/engineering validation, not actual-model intelligence gains. The exact actual-native base receipt `1000977301944774` must not be repeated. The base semantic inventory remains 617,426,443 coefficients, 27 banks and 56 blocks. All 29 data registrations remain unapproved, so actual dataset-backed A0–A4 training is still prohibited.

Resource policy remains CPU-only and free. GitHub's standard hosted CPU workflow is the only runner actually exercised by the current contract run. The Databricks global standing policy remains unattested (global visibility, ACL, inventory-scope, free-compute and readiness attestations are missing); the installed MCP cannot author workspace-owner attestations. Do not submit a Databricks job, synthesize readiness or initiate paid/GPU compute. Preserve Qwen480, immutable parent checkpoints and production/main isolation.


## V3 terminal verification — 2026-12-20

Correction to the earlier V3 recovery note: growth CI `50577222311` completed SUCCESS on `e9c64882eb01903a658bcddd27c0c05fc705ff68`; reviewed-research CI `50577222336` also completed SUCCESS on that commit. Retrieved logs confirm all three new global-width tests and both trust-registry tests passed, alongside the existing growth-integration and architecture suites. Reviewed-research CI `50577508885` completed SUCCESS on notebook commit `0de2761428620bb43747fcada2e430f315ec18f6`; exact review-hash trailer, frozen-feature regression and authorization/executor regression passed.

The exact immutable CPU source review for `notebooks/research/cpu_adaptive_growth_v3_contracts.py` returned source SHA-256 `d296b2bf65646a53f1326093a3a64e8841e690eb2f9cdfe042df1459cbb41abb`, review digest `e8d43e13c879c50feb69f32529dc1bcd4ed6baf23554ef667d6ede6a550202e7`. Read-only admission `vincent_general_cpu_prepare` returned READY for `research-cpu-v1` (CPU, paid_compute=false, zero timeout override, no prior job). The approved synthetic-only contract task was submitted within the user-authorized free CPU boundary: job `821769521373609`, run `990475129695682`, task `175544950382583`. Databricks status is TERMINATED/SUCCESS; report status `V3_CPU_CONTRACT_PASS`; task execution 38,000 ms; `cpu_only=true`, `a10=false`, `paid_compute=false`, no quota denial. The run was reconciled to terminal (executable=false). The notebook explicitly opens no private checkpoint/data and makes no candidate, quality or promotion claim.

This is scoped free-CPU admission and synthetic contract execution only. It does not clear the separate generic workspace standing-policy HOLD, establish checkpoint file access, approve any of the 29 datasets, or authorize actual native training or promotion. Keep actual 617M model execution disabled until independent owner/data/custody/trust gates are satisfied.


## V3.1 engineering additions — 2026-12-20

- Global-width expansion now composes with V2 residual/growth overlays only through an explicit extend_hidden_segment adapter. Missing adapters or mismatched root pre-hooks fail closed before mutation.
- Unified Residual adapters preserve the old function: new hidden input columns and new output rows are zero-initialized. LatentMemory provides a corresponding input/output segment adapter.
- experiments/vincent_unified/v31_custody.py supplies atomic fsync-backed POSIX CAS objects and process-exclusive flock leases. It is a local protected-filesystem contract, not proof of a provisioned shared authoritative custody service.
- experiments/vincent_unified/v31_admission.py emits dataset provenance records in QUARANTINED state, pinned A0-A4 manifests, and fail-closed GitHub public CPU resource admission. It cannot approve datasets or create owner authorization.
- Cryptographic receipt verification can now bind an externally signed payload to CAS bytes and a terminal owner-authorized campaign ledger row. External root keys and the authoritative ledger remain externally provisioned.
- Public GitHub Actions are restricted to synthetic/non-sensitive regression tests. Actual private checkpoint/data execution remains Databricks Free Edition CPU only; no GPU, paid compute, production mutation or Qwen480 changes.


## 2026-12-20 continuation — custody, coding evaluation and CPU verification

Current research branch: \`research/native-adaptive-growth-20261220\`. Latest observed head at handoff update: \`9c05563ff90f7d11f780c3e199889ebe919e11f4\`. Do not assume this head remains current; check the branch before every write.

Verified engineering and CI:
- V3.1 exact-source run \`50580578007\` PASS on \`f2fe944af856926326dfc938f82df846cdff4e1b\`: 30 unit tests (23 admission/coding/custody, 2 V2 overlay, 3 global width, 2 Ed25519 trust). This includes CAS lineage, budget, GC dry-run, root-verifier-under-lock, lease expiry/fencing and concurrent exclusion. It predates the later permissions/hard-link additions.
- Adaptive-growth run \`50580736707\` PASS on \`0e1ac9b9252257731b0ad512a96b6ff5bb3b747d\`: 43 unit tests across growth policy, native coding scorecards, architecture policy, supervisor integration, native architecture, global width and trust. Synthetic contracts only.
- Reviewed-research run \`50580776916\` PASS on \`9c05563ff90f7d11f780c3e199889ebe919e11f4\`.
- Qwen480 contract/parity run \`50580307839\` PASS on \`5238952e0af29dd5d37c6017471d7bccc869cb7f\`; it remains local tiny-model/cache contract validation, not execution of original 480B weights.

Recent custody changes:
- \`ff5976d491b0babd8f59c14a9dae25a05c064c9e\` rejects unsafe CAS bucket/object permissions and hard-linked objects during reads and inventory walks.
- \`fb38d1aa61b05936ef1c8c83a47de26219224402\` added hard-link/permissive-bucket adversarial coverage; its first V3.1 run failed because the test expected the inventory exception from the earlier read path.
- \`9c05563ff90f7d11f780c3e199889ebe919e11f4\` corrected the test to assert the lower-level read rejection and separately assert inventory rejection.
- \`0e1ac9b9252257731b0ad512a96b6ff5bb3b747d\` detaches scalar results before Python finite-range checks to avoid tensor scalar handling problems.
- The latest exact-source V3.1 run on \`9c05563...\` is \`50580776871\` and was still in progress at the time of this update. The prior \`50580736899\` failure must remain in history; do not claim the latest hard-link tests passed until \`50580776871\` or a later exact-head run reaches terminal PASS.

Coding evaluation:
- Canonical signed multi-language campaign and receipt contract: \`experiments/vincent_unified/native_coding_eval.py\`.
- Its owner-signature admission, task/source digest binding, at-least-three-seed paired baseline/candidate protocol, Python/JavaScript/TypeScript/SQL acceptance requirements, tool/delegation exclusion, CPU/token/memory budgets, retention and security gates are exercised by \`tests/test_native_coding_eval.py\`.
- \`vincent/benchmarks/native_coding.py\` is the supplementary benchmark/metric adapter; it does not execute generated code.
- Existing HumanEval, MBPP, LiveCodeBench and SWE-bench adapters are reused; do not rerun completed synthetic experiments without a clear need.
- No actual private native checkpoint or benchmark corpus has been run. No coding-intelligence improvement claim is allowed.

Permanent safety constraints:
- Keep all 29 native dataset registrations quarantined until independently verified rights, provenance, privacy/security, deduplication and contamination evidence is signed and admitted.
- Do not run training or actual model evaluation until Databricks workspace ACL/visibility, free-CPU scope, dataset admission, protected checkpoint custody and owner/evaluator trust roots are attested.
- Never put private checkpoint bytes, private datasets, production private signing keys, or fabricated receipts/approvals in GitHub.
- The local POSIX CAS/lease code is not a provisioned distributed custody service. External storage, authoritative root registry and independent verifier remain owner-provisioning requirements.
- Keep Qwen480 and Native isolated. Do not read or stream original Qwen480 weights, run full inference, quantize, prune, merge to main, deploy, or trigger paid/GPU compute.


### Terminal correction — exact-source V3.1 and adaptive-growth CI

Correction to the pending status above: the corrected exact-source V3.1 run \`50580776871\` completed SUCCESS on code/test commit \`9c05563ff90f7d11f780c3e199889ebe919e11f4\`. Retrieved logs show 32 tests: 24 admission/coding/custody, 3 V2 Residual/unified-memory/combined Residual+LatentMemory overlay, 3 global-width, and 2 trust-registry tests. The added adversarial tests verify private bucket permissions, hard-link rejection on read and inventory paths, GC root-verifier locking, concurrent lease exclusion, expiry/fencing and parent lineage. The intermediate run \`50580736899\` failed on an incorrectly expected hard-link exception; the test was corrected in \`9c05563\` and the exact-source run passed.

Adaptive-growth CI \`50580736707\` completed SUCCESS on \`0e1ac9b9252257731b0ad512a96b6ff5bb3b747d\`, with 43 tests across growth policy, signed native-coding evaluation, architecture policy, supervisor integration, native architecture, global width and trust. Reviewed-research \`50580776916\` passed on \`9c05563\`. The current branch head at this documentation update is \`980229d016d262775506f5a51d3e6bf187a13d9c\`; the head commit only updates this guidance and handoff, not model code.

These are CPU-only synthetic contract passes. They do not prove actual 617M training, intelligence improvement, persistent external custody, data admission or Databricks authorization.


## V3.1 terminal custody and combined-growth verification — 2026-12-20

Correction to the prior in-progress note: V3.1 rerun 50580776871 completed SUCCESS on source commit 9c05563ff90f7d11f780c3e199889ebe919e11f4. Job 156073365382 confirms CPU-only PyTorch 2.6.0+cpu; 24 V3.1 custody/admission tests, 3 combined V2 Residual + LatentMemory growth tests, 3 repeated global-width/optimizer/checkpoint tests, and 2 Ed25519 trust-registry tests passed. The hard-link test checks both direct read rejection and inventory rejection. The preceding run 50580721838 failed one assertion because its expected error label did not account for the lower-level reader guard; commit 9c05563 corrected the test and the later exact-source run passed.

Adaptive-growth run 50580736707 completed SUCCESS on source 0e1ac9b9252257731b0ad512a96b6ff5bb3b747d. Logs confirm 13 coding-scorecard unit tests and the growth controller, architecture policy, autonomous supervisor, global-width and trust contracts passed. Run 50580663878 also passed on the expanded coding scorecard code and tests. The finite-range helper now detaches scalar tensor results before Python numeric checks, eliminating the requires_grad scalar-conversion warning without changing the validation predicate.

The final native branch head subsequently advanced to 980229d016d262775506f5a51d3e6bf187a13d9c for this handoff metadata update; the V3.1 tested source is 9c05563..., and the adaptive-tested source is 0e1ac9b.... No new model execution occurred. Keep all actual-model and promotion gates closed.


## Terminal repository-engineering continuation — 2026-12-20

- Original V3.1 CPU contract failure 50579350786 was repaired (the test expected a retired generic overlay error; the implementation correctly requires an explicit adapter and remains non-mutating on rejection). CPU-only PyTorch is pinned and verified.
- Adaptive growth/controller/coding-evaluation CI 50581297302 completed SUCCESS on commit dd72747e3a9dbfff2ee37537f05a78cb285f2a3d. Logs: growth-controller 15 tests, native-coding evaluation 13, architecture policy 4, supervisor integration 3, architecture 3, global width 3, trust registry 6; all OK.
- V3.1 CPU contract CI 50581358919 completed SUCCESS on commit e21ad6b25a24d35bcdf18e0b78a8a2238c41f4ea. Logs: CPU-only PyTorch 2.6.0+cpu; campaign/custody 29 tests (including exact owner-signed manifest admission, 3 distinct paired seeds, scorecard retention/security holds, and V3.1 custody); overlay 3 tests; global width 3; trust registry 6. The test fixture now creates CAS and objects directories with explicit 0700 modes. V3.1 workflow path filters now include tests/test_vincent_trust_registry.py and vincent/benchmarks/native_coding.py.
- The first rerun 50581221664 failed because the temporary CAS root inherited non-private permissions; commit dd72747 creates both fixture directories explicitly private. The following exact expanded suite 50581358919 passed.
- Benchmark-facing native coding now requires a separate owner signature over the exact prepared manifest digest, re-verifies it in campaign validation and scoring, requires at least three distinct paired seeds, matches prompt/completion-token and CPU resource use, and keeps scorecards on HOLD for retention regressions or critical security findings. Execution authorization is no longer inferred from boolean admission flags.
- The independent task-manifest pipeline at experiments/vincent_unified/native_coding_eval.py remains complementary; both pipelines are protocol/contract layers. All tests are synthetic; no model, private benchmark content, or checkpoint was executed.
- V3.1 dependency-retry workflow update `f73add54fe264931bd5498f6d387356108e08eb5` is in the current branch head and triggers run 50581425814; this changes pip retry/timeout only. Await its terminal status before treating that latest workflow-only commit as CI-verified. Code/test source at e21ad6b is already verified by 50581358919.


## Final A0–A4 and dataset workpack verification — 2026-12-20

- A0–A4 manifest constructor, authorization digest and verifier, stage contracts, expiry, and local atomic no-replace publication are implemented in `experiments/vincent_unified/a0_a4_manifests.py`. Five templates remain TEMPLATE_HOLD. All signatures must be verified against the exact source/checkpoint/dataset/task/tokenizer/runner/evaluator/seeds/limits/stage/admission evidence digest; the same verifier is required again for validation and publication.
- Current V3.1 CPU CI run `50582104746` SUCCESS on commit `ced5c9fab40981a0220ed56850ca878e544c421b`. Job `156077319960` confirms CPU-only PyTorch 2.6.0+cpu. Logs: 46 `test_v31_*.py` tests OK, 3 V2 Residual/LatentMemory overlay tests OK, 3 global-width/optimizer/checkpoint tests OK, 6 Ed25519 trust-registry tests OK. This includes strict admission schema, exact manifest auth digest, expiry/boolean-float time rejection and atomic immutable publication. No model execution.
- Latest branch head `1a95590c454b124ab8ee578e42b00923fa7ea481` adds only the 29-record admission workpack JSON after the tested code commit. Workpack records 29/29 `QUARANTINED_NOT_REVIEWED`, with null immutable revisions, source hashes, licenses, provenance, privacy/security/dedup/contamination reports, reviewer identities and signatures. Execution/training/evaluation flags are false on every record. It grants no dataset rights or admission.
- Run `50581741140` (intermediate A0–A4 commit) failed two assertions: the template assertion preceded the admission-evidence pin addition, and a hand-mutated incomplete-admission fixture failed its authorization-message recomputation. Both conditions were corrected in subsequent source/template/test commits. Run `50582011050` then passed on the expanded atomic-publication source/test set, and the final workflow run `50582104746` passed at the timeout-adjusted head.
- The A0–A4 manifest publication adapter is local and owner-only; it is not a substitute for the externally provisioned persistent checkpoint custody service. Dataset review, owner/evaluator keys, signed admission, isolated evaluator sandbox and actual-model execution remain pending external authorization/provisioning.


## Further preparation update — 2026-12-20

- Dataset evidence gates now explicitly require usage-rights scope, immutable content integrity, deduplication, security review, training suitability and evaluation suitability in addition to license, provenance, schema, contamination, privacy and row-verifier claims. Missing any required claim is a fail-closed hold.
- \`docs/research_intelligence/DATASET_ADMISSION_WORKPACK_29.json\` contains exactly the 29 registry entries. Every evidence result remains NOT_REVIEWED/null; all are quarantined; execution/training/evaluation are false. No source bytes or license terms were fetched.
- Actual-parent baseline and scoped CPU notebooks have their dataset-admission source pin refreshed. Re-run source-bound notebook contracts after these notebook blob changes before any execution.
- A0–A4 immutable manifest builder, authorization-message digest, expiry check, three-seed minimum, stage-specific constraints and write-once local publication are prepared. All static templates remain TEMPLATE_HOLD. Confirm the current V3.1 workflow's terminal result for the latest A0–A4 source before marking that part validated.
- \`docs/research_intelligence/DATABRICKS_CPU_CAMPAIGN_REQUEST_TEMPLATE.json\` and \`ACTUAL_NATIVE_CPU_CAMPAIGN.md\` are blocked operator artifacts with null workspace/cluster/job/receipt and resource measurements. They are not a Databricks Job API submission or authorization.
- Do not infer resource sizes from semantic coefficient counts. Actual CPU/RAM/wall-time/storage figures must be measured on the authorized workspace after data/custody/compute approval.


## Final actual-model notebook source-integrity receipt — 2026-12-20

- The scoped private CPU notebook `notebooks/research/cpu_unified_actual_scoped.py` declares 57 source blob pins. A full audit found three stale entries; `vincent/neural_fusion/expanded_fusion.py` and `vincent/neural_fusion/vincent_native/architecture.py` were refreshed in addition to the earlier `frontier_datasets.py` pin.
- Added `tests/test_actual_scoped_notebook_pins.py`, a standard-library-only test that statically parses the notebook's PINS literal and recomputes Git blob SHA-1 for every pinned source file. It never imports or executes the notebook, loads a checkpoint, or starts training.
- V3.1 workflow now includes the notebook and test in path filters and runs the source-pin integrity test before installing PyTorch. Run `50582563251` SUCCESS at `9d747a40c5f194f32fffe6f155fc099300619147`: all 57 pins verified, CPU-only PyTorch 2.6.0+cpu, 46 manifest/coding/custody tests, 3 overlay tests, 3 global-width tests and 6 trust-registry tests all passed.
- The notebook remains an actual-model execution entrypoint with explicit private-job guard, source pinning, bounded CPU configuration, in-memory only result capture and no checkpoint writes. It was not executed. Actual-model evaluation remains pending external trust/data/storage/evaluator authorization and explicit owner authorization.
- Latest branch at this receipt: `9d747a40c5f194f32fffe6f155fc099300619147`; no merge, production activation, GPU/paid compute or Qwen480 full-weight access.


## Native learning candidates — preparation delta

Added \`experiments/vincent_unified/native_learning_candidates.py\` with isolated, synthetic-testable research primitives: pairwise gradient-conflict diagnostics, deterministic PCGrad projection, frozen-teacher representation alignment, KL/CE distillation, top-k expert routing/load-balance diagnostics, diagonal-Fisher EWC retention penalty, causal LM-head token-loss/perplexity diagnostics, per-task retention deltas and measured CPU token efficiency.

Added \`tests/test_native_learning_candidates.py\` and a dedicated, read-only, CPU-only Actions workflow \`.github/workflows/vincent-native-learning-candidates.yml\` using pinned \`torch==2.6.0+cpu\`, explicit test discovery, a 15-minute timeout and no write permission. The functions are not wired to the private 617M weights, do not mutate the parent, do not autonomously choose a promotion, and are not scientific evidence. Verify the latest workflow reaches terminal PASS before marking them validated. PCGrad task order, eps, EWC Fisher source, top-k settings, teacher hashes and matched compute must be recorded in future A1–A4 manifests.


## 2026-12-20 continuation — native custody, data admission and CPU readiness

This current-state section supersedes older preparation notes on this branch where later receipts differ. Branch `research/native-adaptive-growth-20261220`; implementation/source HEAD before this documentation-only update: `162b61e687460d96e9137475b7e8c02413beddd2`.

- Exact scoped CPU source is `notebooks/research/cpu_unified_actual_scoped.py`, SHA-256 `e25e80e58dd004700e474425825aeaa6fac7c3c752726a85f2a04af8e58dce1d`, review digest `235546195265f9e77517bb63b65ac74202ccfd9e808a2110e04201cb0f3bc442`. Exact-head reviewed-research CI `50586128608` and V3.1 CPU-contract CI `50586128614` both completed SUCCESS on the same source HEAD. Do not rerun completed synthetic/contract work absent a new defect.
- Free Databricks CPU workload `research-cpu-v1` is listed as CPU-only, paid_compute=false, zero timeout override. The exact-source read-only CPU prepare returned `HOLD_READINESS`, `SCOPED_EVIDENCE_VERIFIED`, `active=1`. No job was submitted. The connection probe separately reports one visible active item and no global visibility attestation; do not infer the active item identity. Resolve through the authorized workspace/controller owner. No alternate execution route, retry, synthetic readiness flag or GPU workload is allowed.
- The generic workspace standing-policy diagnostic remains invalid with missing `reviewed`, `cpu_tests_passed`, `runner_acl_verified`, `free_compute_verified`, `legacy_launches_retired`, and `inventory_scope_attested`. These generic claims do not gate the separately reviewed CPU route; however, the current CPU prepare HOLD is binding. Checkpoint permission claims are also not a substitute for a verified file read.
- Private checkpoint release metadata is verified: immutable V9B tag `v9b-bea9feceb327-4224272fc253c015191cfbe4`, six assets, 872249716 bytes, receipt SHA-256 `4224272fc253c015191cfbe4066bd157938ea57f4fb5ed4fe734990582cc8207`, original manifest SHA-256 `bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661`. A recursive Library scan of 1,752 entries found none of the three required V9B ZIP copies. No checkpoint bytes were materialized or hashed. Checkpoint authorization reports `file_access_attempted=false`; prior checkpoint audit run `685738115387835` returned an empty report/null verdict. Binary custody/readback is NOT VERIFIED.
- Dataset workpack remains `ALL_QUARANTINED`, 29/29 unreviewed, 0 admitted. Execution/training/evaluation remain false for every dataset. A0–A4 templates remain `TEMPLATE_HOLD`; approved plan list is empty. No missing rights, provenance, data integrity, privacy/security, deduplication, contamination, suitability, reviewer signature or trust evidence may be inferred.
- Preserve the measured native inventory receipt `1000977301944774`: 617426443 semantic coefficients, 73586059 semantic parameter coefficients, 543840384 semantic buffer coefficients, 27 banks, 56 blocks; CPU-only, zero optimizer steps, parent and RNG unchanged, no candidate or checkpoint write. This is an architecture/inventory baseline, not byte-level checkpoint custody or a coding-quality score.
- Preserve prior bounded results without repetition: run `815314181418037` completed 8 optimizer steps, acceptance closed, no persistent candidate/checkpoint write and 0/2 generated answers; run `1069911621680495` completed 12 exploratory steps, no eligible candidate, no promotion, zero exact generated answers before/after in both arms and zero retention exact answers before/after. This is not an admitted independent coding-intelligence or retention result.
- No actual-model experiment was started in this continuation. No checkpoint write, promotion, main merge, production change, GPU or paid compute. Continuous autonomous scheduling stays disabled.

Do not execute A0–A4 until exact checkpoint bytes/lineage are independently verified, a selected immutable dataset split is admitted by two independent signed reviewers, external owner/evaluator trust roots and protected custody/lease/recovery are provisioned, an isolated independent evaluator is ready, CPU prepare is freshly READY, and separate owner execution authorization is present. All source/data/checkpoint/task/tokenizer/runner/evaluator/seed/resource pins must be bound into the signed immutable stage manifests.


## Actual-model read-only baseline — 2026-12-20 (terminal Databricks receipt)

Latest actual-parent validation supersedes earlier statements that actual checkpoint access had not been achieved:

- Source notebook commit: \`07c0e376ee9736a517517a829bdb77a066f434f5\`
- Reviewed push CI: \`50586124329\` PASS; review digest \`d9b63955f02f9a8351354a79cf63a4e82978de2f04f9cd623b4bff2f9902a84d\`
- V3.1 regression CI: \`50586128614\` PASS on \`162b61e687460d96e9137475b7e8c02413beddd2\`; reviewed-research CI \`50586128608\` PASS same commit.
- Databricks free CPU: job \`917049224486001\`, run \`915824078986314\`, task run \`16357620935365\`, terminal SUCCESS; CPU only, A10 false, paid compute false, quota denied false.
- The child reached the actual private volume, verified its 16-entry pinned checkpoint inventory/manifest/marker, loaded the expanded checkpoint with shard/config/index/tokenizer checksum checks, and found the parent inventory unchanged after read-only inference.
- Runtime inventory verified: 73,586,059 parameter coefficients + 543,840,384 persistent coefficients = **617,426,443 semantic coefficients**, with 27 neural banks and 56 expansion blocks.
- Zero optimizer steps, zero remote bytes written, parent_unchanged=true, promotion_allowed=false. This is an actual checkpoint-access/integrity and read-only baseline success.
- Actual report: 84 generated internal tasks (6 for each of 14 arithmetic/trading-style families), exact match 5/84 = 0.0595238095, response CE 1.3636882936, batch-8/sequence-37 forward latency 4.69618 s, peak RSS 2,308,669,440 bytes. This panel is not a coding benchmark, not an independently admitted dataset, and not an A0–A4 signed experiment. No coding/intelligence improvement claim is permitted.
- Reproducible redacted receipt: \`docs/research_intelligence/ACTUAL_NATIVE_BASELINE_RECEIPT_20261220.json\`. It deliberately does not expose private checkpoint or tokenizer hashes.

The prior two baseline attempts remain historical:
- run \`485246043576256\`: failed before model access due to broad preflight child ModuleNotFoundError.
- run \`1089642441552334\`: failed at PREFLIGHT; diagnostic surfaced the missing legacy \`vincent.fusion_research.quant_adapters\` import. The actual baseline now uses \`preflight_unified_actual\`, which avoids this unused retired package. Do not repeat the failed investigation.

Scoped candidate admission: \`cpu_prepare\` on reviewed scoped source commit \`162b61e...\` returned \`HOLD_READINESS\`, evidence \`SCOPED_EVIDENCE_VERIFIED\`, active=0. No candidate/training job was submitted. \`approved_plans\` remains empty and all 29 dataset records remain pending/quarantined. The general Databricks token diagnostic still says \`checkpoint_permission_in_token=false\`; the CPU-specific admission route explicitly says this generic claim is not required, and this particular read-only CPU run did successfully read/verify the checkpoint volume. This result does not authorize checkpoint writes or training.

Do not call this V3.1 fully complete. A0–A4, independent coding/reasoning/debugging/retention evaluation, and any promotion remain blocked until dataset admission, signed exact-content owner/evaluator plans, production trust roots, protected custody/independent verifier, isolated evaluator and a fresh READY training-source gate are available.


### Scoped CPU readiness correction — read-only prepare recheck

After the A0 baseline run terminated, a fresh read-only \`cpu_prepare\` on scoped source commit \`162b61e687460d96e9137475b7e8c02413beddd2\` returned **READY** (review digest \`235546195265f9e77517bb63b65ac74202ccfd9e808a2110e04201cb0f3bc442\`, CI run \`50586128608\`). The earlier \`HOLD_READINESS/active=0\` observation is superseded. READY is a source/resource admission result only; no approved plan is registered, 0/29 datasets are admitted, and owner/evaluator signed training authorization is absent. Do not submit the 600-step scoped candidate. The only actual-model job completed so far is the zero-step read-only baseline.

## Databricks recovery reconciliation — 2026-12-20 IST

This addendum supersedes older scoped-source `HOLD_READINESS/active=1` snapshots for the exact source identified below. It does not authorize A0–A4 execution.

### Current verified GitHub state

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

## Claude Code routine API trigger (2026-12-23)

- Extend the existing `.github/workflows/vincent-research-controller.yml`; do not create a competing scheduler. A push containing a new `research/controller/results/<batch>_<run_id>.json` is ingested into REPORT.md and STATE.json, then triggers the existing Claude Code routine. `attention=1` is an intervention event; otherwise it is a completed-batch event. The isolated `.github/claude-routine-test.json` marker is only for the one controlled test and only fires when that path changes.
- API request is the official Claude Code routine-fire endpoint, not the Messages API: POST to the configured URL, `Authorization: Bearer` with the per-routine token, `anthropic-version: 2026-10-21`, JSON body `{"text":"..."}`. Never print or commit either secret. Accept success only when the response is `type=routine_fire` and contains a valid session ID and Claude session URL.
- The API has no idempotency key. Persist `research/controller/CLAUDE_TRIGGER_STATE.json` reservation before POST. The existing workflow concurrency group serializes triggers; deduplicate permanently by batch/run key; 5-minute cooldown. Only one bounded retry is allowed after an explicit 429 with Retry-After <=30 seconds. Never retry a timeout, connection loss, malformed response or 5xx because creation may have succeeded; record UNKNOWN and stop for reconciliation.
- Keep the Claude 12-hour backup schedule unchanged. This workflow does not call Databricks or submit jobs; the routine must read current AGENTS.md, HANDOFF.md and RESEARCH_CONTROLLER.md, collect the terminal result, update the registry, and submit the next batch only under the exact existing review, CI, CPU PREPARE and owner authorization gates.
- Do not edit or schedule the separate 15-minute frontier workflow or its state. No Vercel deployment, paid API, GPU, checkpoint mutation or Databricks resource change is permitted.
- CI contract tests pass; actual Claude routine execution remains unverified until the single ambiguous HTTP 200 test is reconciled by the owner.

### Final verification status (2026-12-23)

- Latest CI: workflow `Vincent research controller reports`, workflow ID `465258501`, run `51357480834` completed SUCCESS. The controller/trigger test step passed 20 tests; the trigger step skipped correctly on a code-only push. Marker-removal run `51357289276` completed SUCCESS with 19 tests and SKIP.
- Controlled API test: run `51356858736`, test key `test:databricks-claude-trigger-20261223d`. Exactly one POST was sent. Anthropic returned HTTP 200, but the response did not satisfy the expected `routine_fire` session-field validation. The persisted ledger records `status=unknown`, `http_status=200`; no session ID/URL was captured and no matching issue #19 marker comment was found. Actual Claude routine execution is NOT VERIFIED. No retry was made because the endpoint has no idempotency key.
- Initial webhook payloads omitted changed-file arrays. This was corrected with checkout depth 2 and a current-commit tree-diff fallback; CI covers both webhook and fallback paths.
- The unknown test entry intentionally blocks all later automatic Claude triggers. The owner must inspect Claude Code > Routines history around 2026-12-23 14:32 UTC and reconcile the entry using the procedure below. Do not delete the key or send another request until resolved.
- Databricks run `715219516282053` remains RUNNING (job `791539388474967`, task `886977148969384`), CPU-only, A10=false, no quota denial, no terminal report. The real batch-completion trigger has not fired.
- The one-shot test marker was removed. No Databricks submission, checkpoint write, paid compute, GPU, deployment, 12-hour backup change, or 15-minute frontier-system change occurred.

### Manual reconciliation procedure for the one ambiguous API response

Inspect Claude Code > Routines > the configured routine's recent sessions around 2026-12-23 14:32 UTC. Anthropic's routine-fire API returns when a session is created; it does not wait for the routine to finish. The optional `text` payload is wrapped as untrusted `<routine-fire-payload>` content, and the saved routine prompt must explicitly reference that block to act on the payload. Inspect and correct the saved prompt in Claude Code before considering this integration operational. Do not send another POST for the same test key. If a session exists, edit its entry in `research/controller/CLAUDE_TRIGGER_STATE.json` to `status: fired` and record its session ID. If no session exists, set that entry to `status: reconciled` (keep the key and HTTP status) and commit the state file. The trigger treats `reconciled` as consumed but no longer as a global in-flight lock, so subsequent unique batch events can proceed without replaying the test. Never delete the ambiguous key.


## CPU inference FPOC branch constraints and verified state (2026-12-24)

This section applies to the isolated research branch `research/cpu-inference-fpoc-20261224`. It does not override broader repository, checkpoint-custody, deployment, or active-controller restrictions above.

- Public GitHub Actions execution for this work is synthetic/random-weight only. Do not fetch, materialize, cache, or transmit private checkpoint bytes or credentials in public runners. The 50-prompt trained-checkpoint gate is not authorized on the public path; keep receipts marked `actual_model: false`.
- The native decoder integration is opt-in: `exact_batch_greedy(..., fold_bridges=True)`. Default decoding is unchanged. `BridgeFolder(install=False)` must remain non-mutating; audit and ambiguity fallback must continue to use the untouched reference model. Unsupported module graphs fail closed to reference inference.
- The current accepted research candidate is exact bridge composition in real arithmetic and numerically equivalent within the tested FP32 synthetic tolerance. Do not promote BF16/INT8 as exact; the C INT8 prototype differed at 2/576 random-weight token positions.
- Synthetic receipts: run `51438394449` passed six selected decoder tests, eleven bridge-fold tests, C E1 parity and the fair unfolded-versus-folded incremental benchmark. On that two-thread AVX-512 runner, the benchmark measured 9.278x at context 64, max absolute logit error 5.9605e-7 over 32/32 greedy positions, 0.8901 s compilation, 8.285 decode-token break-even, and 2.842 GB peak RSS. These are single-run synthetic results, not trained-model or production guarantees.
- The prototype C runtime remains AVX-512-specific and is not a production serving backend. Do not route it to CPUs without the advertised ISA; do not remove runtime shape validation, portable fallback, artifact manifest/hash, or cache-lifetime requirements from future hardening.
- Do not alter or resubmit the protected `research/cpu-bridge-folding-20261223` job, Claude's Databricks CPU research controller, any checkpoint, `main`, production aliases, or the existing 15-minute research scheduler. This branch has not been wired into the persistent autonomy queue. No competing scheduler is permitted.
- Current branch work is not merged or deployed. A separately reviewed integration against the current `main` frontier-autonomy implementation is required before scheduler admission. Databricks external coding remains blocked on documented service-principal/federation and job-level permissions.
