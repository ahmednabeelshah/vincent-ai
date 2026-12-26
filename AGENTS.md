## Autonomous Research Recovery Status (2026-12-25 UTC)

## Permanent AIM: hardware-independent extreme optimization (owner directive, 2026-12-25)

Maximize verified intelligence and learning quality while minimizing end-to-end training time, inference latency, resource consumption and cost across CPU and GPU hardware. This is a permanent research and commercial objective regardless of whether any particular method has been experimented with or proven; unverified targets must never be presented as achieved. CPU-first remains the current execution strategy, including the Dec 25–26 training focus, not a permanent prohibition on GPU use. Pursue transferable mathematical optimizations plus separately tuned CPU/GPU kernels, precision, memory, batching and parallelism. Validate each on its target hardware with matched quality, retention, numerical stability, wall time, resource usage and cost per successful task. Do not extrapolate CPU speedups to GPU or multiply overlapping gains without evidence.

For large-scale training, enable efficient GPU execution where authorized and advantageous, including A10G evaluation when permitted; for inference, select CPU or GPU according to measured quality, latency, throughput, availability and total cost. Preserve the 10–50x training research ambitions and progressive capacity roadmap toward 1T, with no guaranteed speedup or scale. Commercial hosting may use the most cost-effective compliant hardware; no paid resources or new GPU execution are authorized by this documentation change. Preserve current Batch 3, immutable checkpoints, quota, security, custody and existing execution gates. This directive supersedes any earlier CPU-only wording as a long-term architectural objective, not current execution restrictions.


PR [#112](https://github.com/ahmednabeelshah/vincent-ai/pull/112) (`fa93008`), PR [#114](https://github.com/ahmednabeelshah/vincent-ai/pull/114) (`f5bc237`), PR [#122](https://github.com/ahmednabeelshah/vincent-ai/pull/122) (`0a13eff`), PR [#125](https://github.com/ahmednabeelshah/vincent-ai/pull/125) (`d3e80fa`), PR [#128](https://github.com/ahmednabeelshah/vincent-ai/pull/128) (`af7113d`), PR [#131](https://github.com/ahmednabeelshah/vincent-ai/pull/131) (`5206770`), PR [#133](https://github.com/ahmednabeelshah/vincent-ai/pull/133) (`6914f4b`), and PR [#135](https://github.com/ahmednabeelshah/vincent-ai/pull/135) (`b4e7430`, deferred `acceptance_test`, 12s Inferaft pacing, `openrouter/free` `allow_continuations=False`, `stage=generation` checkpoint recovery) merged to `main`. Docker baseline/candidate validation (`docker-network-none-read-only`) and stage-level resume are live-verified. On `auto-research-45861b2a7a85c1583c995ad3c1c94cb4` (`vincent/research/arch/models.py:DecoderLM`, `score=157.4`): pre-PR #135 run `51778114524` hit `acceptance_test` failure + `TIMEOUT` + `openrouter/free` `NO_FINAL_TEXT_CONTINUATION` (`CYCLE_DEADLINE`); post-PR #135 live run `51783366326` (`556f279`) verified **zero HTTP 429s**, `analysis` COMPLETED FIRST on Inferaft (`8,136/3,274`), `openrouter/free` completed without continuation loop (`8,802/6,178`), hit `CYCLE_BUDGET_REACHED` during `correction` (`PATCH_TRUNCATED_RESPONSE`/`PATCH_EMPTY`), and **persisted `pending/auto-research-45861b2a7a85c1583c995ad3c1c94cb4_stage.json` (`resumable_stage: generation`)** in `PROVIDER_COOLDOWN` (`next_attempt_at: 1798202217`, `12:36:57Z`). Quota: `63,507` rolling 5h / `296,209` daily (`1,936,493` safe remaining of `2M/5h`). Productive promoted cycles remain **0/3**. Unified Continuous Research remains 3/3 `COMPLETED_MEANINGFUL`. Full receipts in `HANDOFF.md`.

## Permanent cross-account working protocol (owner, 2026-12-25)

## Locked owner priority: extreme CPU training acceleration (2026-12-25)

Training is the immediate operational focus for today and tomorrow (2026-12-25 to 2026-12-26, India time), not an exclusive permanent priority. Continue maintaining and updating inference and commercialization roadmaps in GitHub. The permanent AIM includes maximum intelligence, extreme CPU training AND inference optimization, minimum resource usage, affordable continuous hosting, and a commercially viable scalable AI product. Commercial objectives include licensing audits, secure multi-user APIs, tenant isolation, concurrent inference, availability, cost per million tokens and successful task, sustainable margins, and commercially permitted infrastructure. Commercial launch need not wait for 1T parameters. Preserve existing service maintenance and security. Maximize verified intelligence gained per CPU-hour and minimize time to equivalent or superior held-out quality. Research 10x, 20x, 30x, 40x and 50x training acceleration as ambitious targets, not demonstrated results or guarantees. Existing 3.029x and 7.307x short native folding parity results are not sustained learning speedups; the earlier 2.88x sustained candidate failed trajectory tolerance.

Investigate exact computational folding, selective backward/gradient computation, hardware-supported low precision, valid activation reuse, optimized matrix operations and CPU parallelism concurrently as isolated hypotheses. Screen numerical/gradient/update parity, then matched native learning and retention; compose only compatible validated methods and measure end-to-end gains rather than multiplying overlapping speedups. Track CPU-hours to quality, wall time, peak RSS, checkpoint overhead, trainable/total/active coefficients, and per-domain intelligence. No silent quality loss. Once optimization is validated, progressively increase simultaneously trainable parameter groups and capacity toward 1B and 2B, subject to memory, compute, retention and learning gates; distinguish parallel training from simply increasing parameter count. Preserve Batch 3 run 421849029666980 unchanged and recover terminal receipts before next eligible batch. Existing immutable custody, quota, CPU-only, INR 0 additional spend and authorization gates remain binding. Continue discovering new methods and recording rejected/inconclusive results. This temporary operational focus does not cancel, freeze documentation of, or supersede the permanent inference and commercial AIM. Reassess priorities after the two-day focus window using verified research results.


Every new agent session must read AGENTS.md, HANDOFF.md and [the shared operating protocol](docs/AGENT_OPERATING_PROTOCOL.md) before work. A request to read Agent and Handoff documents includes this linked protocol. Follow its execution, research, verification and continuity rules, preserving existing security and owner approval gates. Accept Hindi instructions and report concisely in English. Complete all authorized unblocked work before reporting; record evidence in GitHub. Account-specific tool and usage limits still apply.

## Owner-approved independent verdict synthesis and execution roadmap (2026-12-25)

Read [CPU optimization roadmap](docs/research/CPU_OPTIMIZATION_ROADMAP.md) and [independent AI verdicts](docs/research/INDEPENDENT_AI_VERDICTS.md) in every new session alongside the permanent AIM. These documents govern future research prioritization: frozen-bank audit, real profiling, isolated optimization parity, matched native learning validation, quality-preserving inference, sparse capacity, evidence-gated scaling and affordable hosting. Maximize intelligence per CPU-hour and output quality per rupee without silent quality loss. Continue discovering new methods, but preregister falsifiers and distinguish measured evidence from hypotheses. Batch 3 remains unchanged; recover its receipts before the next eligible batch. No new execution, paid compute or checkpoint mutation authorized by this documentation update.

## Permanent owner AIM: maximum intelligence, minimum inference and training resources (2026-12-25)

This is Vincent's governing research objective across all agents and sessions. Build a JARVIS-like autonomous intelligence with maximum verified output quality, reasoning, coding, learning, memory and self-correction; extreme CPU optimization for both training and inference; and minimum total resources and cost. Quality is a hard acceptance gate, not a trade-off to silently sacrifice for speed. CPU-first, progressively scale toward 1 trillion parameters as evidence permits, not as a guaranteed capacity or substitute for intelligence. Prefer INR 0; any paid hosting or compute requires separate explicit owner approval and measured cost efficiency. Existing security, custody, quota and execution gates remain binding.

### Unified native training and optimization
- Discover and validate CPU optimization while actually training native weights, not merely in disconnected synthetic benchmarks. Use the existing research lanes, no duplicate schedulers or jobs.
- Preserve Batch 3 (run 421849029666980) and its immutable scientific protocol. Recover its latest verified receipts before planning the next eligible batch; never interrupt or duplicate it.
- For subsequent authorized native batches, pair an optimized training candidate with a matched conventional control from the same immutable parent, seeds, data order, objective, token/step budget and evaluation panel. Screen numerical/gradient/update parity and checkpoint restoration before expensive runs. Where an optimization changes learning dynamics, preregister matched quality and retention tests rather than claiming exact parity.
- Measure wall time, CPU-hours, steps/sec, tokens/sec, peak RSS, storage/I/O, checkpoint overhead, learning per CPU-hour, held-out reasoning/coding accuracy and retention. Report measured energy/cost where available, otherwise explicitly unknown. Optimize time to equivalent or better quality, not just step speed. Use bounded screening, early rejection and resumable isolated candidates to avoid wasting compute.
- Continue training with validated optimizations only after predeclared quality, retention, reproducibility and custody gates pass. Reject or repair regressions; never promote on speed alone. Preserve immutable parent and frozen banks, isolated candidate checkpoints and CAS promotion/rollback. Distinguish synthetic, native parity, sustained native training and actual intelligence evidence.
- For inference, measure end-to-end prefill/decode, TTFT, tokens/sec, p95 latency, RAM, storage bandwidth, long-context behavior, quality and cost per useful completed task. Explore exact folding, optimized kernels, caching, sparse activation, selective expert streaming, prefetching, quantization and speculative decoding only with appropriate quality/parity gates. Prefer lossless methods; approximate methods require demonstrated non-degradation on preregistered tests and must not be described as universally lossless.
- Prioritize bottlenecks by measured impact; reuse existing research archive and rejected-method receipts, repair and retest rather than repeat unchanged experiments. Use free authorized CPU infrastructure first; target affordable all-day hosting and on-demand inference. No guarantee of trillion-scale feasibility or zero-cost continuous hosting.
- Every handoff must record actual checkpoint/source digests, baseline and candidate metrics, accepted/rejected/inconclusive verdicts, resource usage, next eligible experiment and blockers. No fabricated improvements or promotion claims.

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

## Autonomous Intelligence and Controlled Self-Modification (owner, 2026-12-24)

Permanent owner authorization activates Inferaft DeepSeek V4.1 Flash (`deepseek-v4.1-flash`) as Vincent AI's primary external intelligence engine and authorizes controlled autonomous source-code modification on non-protected public Python under `vincent/` via the existing `vincent-autonomous-controller.yml` scheduler (zero new schedulers, zero GPU, zero paid inference, zero additional Databricks jobs, zero Vercel deployment).

- PR [#102](https://github.com/ahmednabeelshah/vincent-ai/pull/102) (`98bd71e`, CI `51624521781`) merged at `ee2ddaa`; PR [#104](https://github.com/ahmednabeelshah/vincent-ai/pull/104) (`086d12e`, CI `51636460964`) merged at `18679d4`; live-run fixes merged at `c30c3e6` and `411578d`.
- Auto-merge requires standing policy v3 (`auto_merge_low_risk: true`), zero protected paths, `review_verdict == "PASS"`, exact digests, OS-isolated `docker-network-none-read-only` baseline and candidate receipts, safe quota snapshot, and measurable improvement (blind acceptance test baseline FAIL -> candidate PASS, `REPRODUCIBLE_REGRESSION_FIXED`, `MEASURED_TEST_WORKLOAD_SPEEDUP`, or benchmark speedup >= 2%). Post-merge regressions trigger automatic `git revert` rollback and block re-merging the same `patch_sha256`.
- Human approval remains mandatory for credentials, `.github/`, `vincent/external_coding/`, `vincent/security/`, `vincent/neural_fusion/`, `vincent/checkpoint_sync.py`, `vincent/native_expansion.py`, `vincent/progressive_unfreeze.py`, `scripts/vincent_native_v9b*`, `scripts/vercel_release_guard.py`, `scripts/vincent_autonomy.py`, `scripts/vincent_controller.py`, `tests/`, `configs/`, `data/`, `deploy/`, `AGENTS.md`, `CLAUDE.md`, `HANDOFF.md`, `vercel.json`, `owner-policy.json`, `inferaft-quota.json`, `requirements*.txt`, and model weights/checkpoints.
- Cost and quota protection: strict INR 0 additional spend, 5M/day free allowance (UTC `00:00` reset), 3M daily Vincent cap, 2M personal reserve, schema v2 exact per-run `run_usage` ledger (`inferaft-quota.json`), fail-closed claim/record guards, and unverified fallback providers (`gemini`, `groq`, unconfirmed `databricks`) strictly disabled. Only `inferaft` and `openrouter/free` are wired into `external-coding-propose`.
- Details and live receipts: [AUTONOMOUS_SELF_IMPROVEMENT_20261224.md](docs/research_intelligence/AUTONOMOUS_SELF_IMPROVEMENT_20261224.md) and `HANDOFF.md`.

## Autonomous Native Expansion and Shared Checkpoint Protocol (2026-12-24 IST)

- `vincent/native_expansion.py`, `vincent/progressive_unfreeze.py`, `vincent/checkpoint_sync.py`, and `vincent/frontier_autonomy/native_coordinator.py` implement autonomous 617.43M weight expansion, reversible INT8 <-> FP32 progressive unfreezing, and incremental delta checkpoint synchronization (protocol `1.0.0`: `CANDIDATE` -> `PROMOTED` / `ROLLED_BACK` via atomic CAS).
- Remaining Databricks integration requirements for ChatGPT: Unity Catalog Volume (`/Volumes/<catalog>/<schema>/vincent_checkpoints`) with `READ_VOLUME`, `WRITE_VOLUME`, `USE_CATALOG`, `USE_SCHEMA`, plus `DATABRICKS_HOST` and OAuth M2M (`DATABRICKS_CLIENT_ID` + `DATABRICKS_CLIENT_SECRET`) or scoped `DATABRICKS_TOKEN` in protected environments only.



## Temporary owner-authorized V9B native CPU checkpoint-read exception (2026-12-24 IST)

The owner explicitly authorizes the exact immutable V9B checkpoint release in `ahmednabeelshah/vincent-checkpoints` to be read by the existing Vincent native workflow on standard GitHub-hosted `ubuntu-24.04` CPU runners only. This exception expires at **2027-01-01 00:00 IST** and applies to no other checkpoint, repository, data source or workflow.

- Zero-cost public CPU only. No GPU, paid compute, Databricks execution, paid inference, new scheduler or external fallback.
- Read-only checkpoint access. Preserve all original checkpoint assets and manifests; checkpoint writes remain zero.
- Checkpoint and validation data stay in a dedicated ephemeral runner-temp directory with restrictive permissions and are deleted on success or failure. Never place checkpoint contents, tensor names, corpus/validation records or raw prompts/outputs in logs, caches, artifacts, commits, public state or dashboards.
- The native workflow publishes only sanitized aggregate verification and experiment metrics. No cache or artifact upload is permitted for this workflow.
- Keep the checkpoint repository visibility unchanged. Do not alter Claude's controller, Databricks workflows, credentials, or existing checkpoint security gates.
- At expiry, fail closed and keep native activation disabled until the owner grants a new explicit authorization.

This is a narrow time-limited exception to the default rule below, not a general authorization to run private weights or data on public runners.

## Native 617M Activation Blocker and Legacy Nextgen Retirement, 2026-12-23 UTC

Verified post-fix frontier autonomy runs on `main`: `51336913543` (`08c939f`, `93.66s`, `H-007`/`H-008` REJECTED, `H-009` INCONCLUSIVE, [comment 7993359898](https://github.com/ahmednabeelshah/vincent-ai/issues/19#issuecomment-7993359898)), `51336986542` (`8fe4a15`, `123.70s`, non-recursion test passed, `H-005-CONF`/`H-009-CONF` REJECTED, `H-010` INCONCLUSIVE, [comment 7993461082](https://github.com/ahmednabeelshah/vincent-ai/issues/19#issuecomment-7993461082)), and external 15-min Cycle 7 `51338376641` (`f8d956d`, `100.23s`, `H-010-CONF`/`H-011-CONF` REJECTED, `H-011` INCONCLUSIVE, [comment 7993576987](https://github.com/ahmednabeelshah/vincent-ai/issues/19#issuecomment-7993576987)). End of Cycle 7 (`76c08986`): 29 generated, 21 completed (6 accepted, 7 inconclusive, 8 rejected), 4 queued (`H-012`..`H-015`), 7/7 consecutive meaningful cycles, 31 fingerprints (10 historical), 3 exact duplicates prevented, 0.144201 CPU-h, peak RSS 835.1 MiB. Redundant GitHub CPU workflow `Vincent next-generation research` (`464849328`, `.github/workflows/vincent-nextgen-research.yml`, run `51330144200`) paused via `disabled_manually`; zero run fired after Cycle 7 (last `51338073263` at `12:58:51Z`); source, `research/vincent-nextgen-state` (30 records), and history preserved. **Native 617M weights BLOCKED (`actual_model: false` retained):** `vincent-ai` is public (`AGENTS.md` line 130 forbids private weights/creds on public runners), `ahmednabeelshah/vincent-checkpoints` returns `HTTP 403` to this integration, and zero checkpoint/storage secrets exist on `vincent-ai`. Ready specs (`NAT-H004-MUON-ORTHO`, `NAT-H006-INT8-ADAMW`, `NAT-H003-MMAP-OPT`) and owner options (private runner/repo, Databricks CPU lane, or local exception) documented in [NATIVE_ACTIVATION_BLOCKER_20261223.md](https://github.com/ahmednabeelshah/vincent-ai/blob/main/docs/research_intelligence/NATIVE_ACTIVATION_BLOCKER_20261223.md). Claude Databricks controller untouched.


## Frontier Autonomy GitHub CPU Activation, 2026-12-23 UTC

Original 15-minute autonomous system active and verified on `main` (`e91a126`, activated at `6437e23bea9133385e625607c23e93922e540908`, PR #35) via `.github/workflows/vincent-unified-experiment-queue.yml`, running `vincent/frontier_autonomy/` on free GitHub CPU only (INR 0, zero Databricks calls, zero GPU, zero paid AI APIs). Legacy 41K MLP stays gated (`STAGNANT`); closing issue #17 halts all cycles (`OWNER_PAUSED`); `EVIDENCE_HOLD` fails closed; `vercel.json` remains `git.deploymentEnabled: false`. Claude's Databricks controller, `vincent-nextgen-research.yml`, `research/vincent-nextgen-state`, `research/vincent-public-evolution-state`, Cloudflare Worker, and private checkpoints remain untouched. Four consecutive `COMPLETED_MEANINGFUL` live cycles verified: Cycle 1 `51327200522` (`push`, `126.84s`, nextgen `51327854550` OK, [comment 7991864364](https://github.com/ahmednabeelshah/vincent-ai/issues/19#issuecomment-7991864364)), Cycle 2 `51329733896` (`workflow_dispatch` `12:15Z`, `86.80s`, `H-004` Muon ACCEPTED +5.54pp `[+2.06, +9.03]`, auto `REP-OOD` +0.58pp, nextgen `51330144200` OK, [comment 7992221680](https://github.com/ahmednabeelshah/vincent-ai/issues/19#issuecomment-7992221680)), Cycle 3 `51332631253` (`12:30Z`, `67.07s`, `H-006` Int8AdamW parity ACCEPTED -0.22pp, `duplicates_prevented: 1`, nextgen `51332971289` OK, [comment 7992662132](https://github.com/ahmednabeelshah/vincent-ai/issues/19#issuecomment-7992662132)), Cycle 4 `51335491903` (`12:45Z`, `97.62s`, `duplicates_prevented: 3`, nextgen `51335958622` OK, [comment 7993130382](https://github.com/ahmednabeelshah/vincent-ai/issues/19#issuecomment-7993130382)). End of Cycle 4: 26 generated, 12 completed (6 accepted, 4 inconclusive, 2 rejected), 22 permanent fingerprints (10 historical imports), 0.074898 CPU-h, peak RSS 835.1 MiB, 12.46 seeds/CPU-min. Post-Cycle-4 fix: pruned 4 runaway recursive `-REP-OOD`/`COMBO` queue entries on `research/vincent-frontier-autonomy-state` (`87c7313e`; next head `H-007`, `H-008`, `H-009`), and pushed non-recursion guard (`08c939f`) + regression test on `main`. Dashboard: [DASHBOARD.md](https://github.com/ahmednabeelshah/vincent-ai/blob/research/vincent-frontier-autonomy-state/frontier_state/DASHBOARD.md), report: [FRONTIER_AUTONOMY_ACTIVATION_20261223.md](https://github.com/ahmednabeelshah/vincent-ai/blob/main/docs/research_intelligence/FRONTIER_AUTONOMY_ACTIVATION_20261223.md). All public CI experiments use synthetic/random weights (`actual_model: false`); 543.84M persistent coefficients remain frozen.


## OpenCode CPU admission HOLD, 2026-12-23 IST

Owner confirms OpenCode OAuth and Databricks read connectivity; independent MCP probe verified Databricks OAuth and secondary run read. All six standing attestations remain unproven for an exact OpenCode workload: no candidate review/CI, prior ACL evidence is scope-specific, remote quota unverified, legacy paths still active, global inventory unverified (visible active 1; shared lease busy/unresolved). Candidate dedicated CPU scope, immutable workload and six proof receipts, fresh quota/inventory/lease checks and checkpoint safeguards staged on [infra/opencode-cpu-admission-20261223](https://github.com/ahmednabeelshah/vincent-ai/tree/infra/opencode-cpu-admission-20261223); 8/8 offline tests passed. [Evidence and release blockers](https://github.com/ahmednabeelshah/vincent-ai/blob/infra/opencode-cpu-admission-20261223/docs/OPENCODE_CPU_ADMISSION_20261223.md) (f3667f532faf9d33e78b9cae79f83295e24de3da). Missing real trusted evidence adapter, workload and provider receipts. Keep OpenCode read-only; no CPU scope grant, enable flag, production deployment, provider mutation or competing job. Existing Claude research and legacy client permissions unchanged. No owner action presently required. Issue #19 remains workflow-receipt-only; no synthetic attestation. This supersedes the previous phone verification pending note.

## OpenCode OAuth repair deployment, 2026-12-23 IST

Auth0 dedicated Native client read-only grant verified, authorization code only, public auth None, existing resource profile enabled and DCR disabled. Worker v137 (69dafa95-6260-46d9-bd3c-41ab80af5918) deployed 100%, deployment 402f949d-d75f-41a5-9213-676f50d350a6; 41 modules, only general-worker.mjs changed, all 54 prior bindings/runtime/handlers identical; rollback v136 2fe4f709-c1e2-408f-a8dd-cd7130b43921. Byte-pinned patch 30accb0b765dd17f5454e7252d10d122d32fc4ad, 3/3 local tests passed, existing MCP Databricks OAuth and run read verified post-deployment. No training submission or mutation. Owner phone OpenCode auth/discovery/probe still pending. [Runbook](https://github.com/ahmednabeelshah/vincent-ai/blob/infra/opencode-oauth-pkce-20261222/docs/OPENCODE_MCP_OAUTH_REPAIR_20261222.md). This supersedes the prior staging/blocker note.

## OpenCode OAuth repair staging, 2026-12-22 IST

Owner-authorized dedicated public client PKCE repair isolated on [infra/opencode-oauth-pkce-20261222](https://github.com/ahmednabeelshah/vincent-ai/tree/infra/opencode-oauth-pkce-20261222). [Runbook and evidence](https://github.com/ahmednabeelshah/vincent-ai/blob/infra/opencode-oauth-pkce-20261222/docs/OPENCODE_MCP_OAUTH_REPAIR_20261222.md). Node offline tests: 3 passed (real RSA, mocked JWKS/probe), existing client discovery preserved; new client admits only read-only connection probe and denies all execution/exports. Existing authenticated Databricks OAuth and secondary run read verified; scoped active inventory 1, not global. OpenCode end-to-end NOT verified. Auth0 administrator sign-in completed; dedicated first-party Native Vincent OpenCode client created and exact callback saved, with callback confirmation retained. Read-only API grant activation remains blocked by permission action review; no API grant or Worker deployment yet. Current Worker version differs from archived GitHub source, so rebase only reviewed delta on deployment-matched source, test, preserve existing bindings/clients, and deploy only after owner client provisioning; no production change, DCR enablement, secret disclosure, compute submission or Claude interference. Exact Termux commands in runbook. This is a staged change, not an authentication repair completion.

## V4 model-backed coding route — 2026-12-22 IST

Free, CPU-only review-source generation is added to the existing GitHub scheduler. Pinned official public Apache-2.0 Qwen/Qwen2.5-Coder-1.5B-Instruct revision 2e1fd397ee46e1388853d2af2c993145b0f1098a (1,543,714,304 BF16 coefficients, safetensors; local float32 CPU inference only). This is a temporary engineering tool, not a Vincent neural bank, no mandatory native serving dependency, no model API or paid inference. The single initial public task is independent CPU-serving latency comparison, not Claude's existing training campaign. No private model, checkpoint, data, or secrets sent to it. The model gets a fixed public task description and no tools. Generated text is parsed, compiled for syntax, filtered, and retained as a review-only proposal; never executed, committed to active source or automatically deployed. Semantic correctness still requires independent evaluation. Reuse the task fingerprint/receipt in issue #8 to avoid blind repeated inference; closed/malformed queue stops the job. Existing V3 training routing, exact campaign approval and protected executor remain unchanged; no standing policy. No claim of successful live generation until a scheduled/dispatch receipt is observed. Existing 617M, Claude and production untouched.

## V3 bounded campaign supervisor — 2026-12-22 IST

Owner requested the existing controller be extended with research, coding, training coordination and evaluation, without a standing execution policy. This change adds deterministic evidence-based campaign planning, a generated reviewable Python evaluator, protected-training routing and strict matched numerical evaluation. It uses the existing scheduled GitHub workflow and issue #8. It does not call external LLM APIs, grant credentials, change Cloudflare, execute generated code in the scheduled workflow, submit Databricks, or alter the parent. Existing Claude campaign is explicitly reused, not duplicated; Lane C is deferred per owner discussion. All data presented by the public controller is public-safe. No arbitrary research/coding model or private execution bridge is claimed.

The V3 proposal is a new conservative independent numeric screening layer (three paired seeds, generated whole-answer gain at least 3 percentage points over matched control and mechanism null, retention CE increase at most 0.10 and template accuracy loss at most 0.03). It is not a change to Claude's own preregistration or authorization; use only after exact campaign-level agreement, with protected source/run identity, admitted splits and independent statistical validation. Numeric pass is not knowledge transfer, promotion or execution permission. Template-generated evaluation source and its digest are published in the existing issue snapshot. Training routing remains advisory until protected exact-scope owner-approved execution is connected and reconciled; no generic standing policy. Free CPU-first serving, preserved original weights and no paid resources remain mandatory.

## Live V2 research supervisor and protected read recovery — 2026-12-22 IST

Owner-authorized research infrastructure activation completed, not an application release or compute authorization. GitHub [PR #31](https://github.com/ahmednabeelshah/vincent-ai/pull/31) merged exact reviewed head into main at `7438438fd8b17dc1c414a932c4aaef46aafa5275`. Main [controller CI 51007366330](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51007366330) passed all 27 previous/new tests and read-only preview. Existing [continuous cycle 51007366271](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51007366271) SUCCESS: gate ran, environment preparation and proxy training skipped, protected numeric feedback synced. No second cron or paid compute. Issue #8 scheduled publisher not yet observed on V2 at verification time; main code and cycle are confirmed live.

Cloudflare protected `vincent-general-mcp` version 133 deployed 100%: `912974ff-5f58-4013-a424-ca9fae9dec32`, deployment `d0eb3392-0038-4d1f-99f1-0e5228369ea4`. Source `research/protected-connection-recovery-20261222` at `3aebfe4d0eb5720c5d66a57eb1b8140b3478ec66`; [CI 51007768245](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51007768245) passed 12 frozen Python, 15 executor and 77 MCP tests, including five new protected recovery tests. Earlier CI 51007643186 failed because Node cannot import Cloudflare runtime base classes; fixed solely in test shim. The live baseline transport exactly matched its repository blob; new deployed transport independently byte-matched tested source. All 40 modules retained, only transport changed; all 52 bindings, runtime configuration, named handlers, exports and five-minute cron verified identical. Prior version `5cb8cc87-4609-4442-959c-a877f62e171c` remains rollback target. No secret rotations or disclosures; no journal or checkpoint writes, job cancellation, new job, or Vercel deployment.

Protected Databricks reads retry transient availability failures at most three attempts; a 401 after token acquisition triggers one same-scope OAuth client-credential renewal. No retries of job creation/start/update/cancel or other mutations, no quota/permission bypass, no new credential grants. Post-deployment authenticated MCP probe confirms existing Databricks OAuth and run read, scoped active inventory zero, shared standalone lease IDLE; scope is not global inventory attestation. Public protected feedback still reports RUNNING_OR_UNKNOWN; do not clear or assume stale journal lease from scoped list. Reconcile existing exact registered run before any new training. Generic standing policy still not valid/configured; all six required attestations remain missing. Exact-scope owner authorization, source admission, free-only compute, private custody and separate candidate promotion remain mandatory. Self-renewal is proven by mocked fault tests, healthy live read by actual probe, not a forced live credential revocation. Deterministic supervisor is operational, not autonomous experiment design/coding or demonstrated native intelligence.

## Staged consolidated autonomy supervisor — 2026-12-22 IST

Branch `research/unified-autonomy-v2-20261222`, implementation commit `ec6cea9b989124a0acd27d6165748b8611082555`, [free GitHub CPU CI 51006102834](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51006102834) completed successfully: existing controller and 12 new autonomy contract tests plus read-only live evidence preview succeeded; scheduled publisher skipped on research branch. Source, tests and both workflow files were independently fetched and compared byte-for-byte.

- Extend the existing controller, not a second competing cron. `scripts/vincent_autonomy.py` wraps existing exact-source scanner and bounded public numerical feedback. It retries transient reads up to three attempts, supports one already-authorized refresh callback, never retries mutations, never generates credentials, and holds on stale/invalid/unknown evidence. GitHub Actions receives only existing repository permissions; it cannot attest or repair private Databricks authentication. Direct private renewal/repair remains a separate protected integration task.
- Exact owner-reviewed CI recovery verifies matching source SHA, branch, push actor, workflow and result; no arbitrary CI substitution. Reconciles private active/unknown state before further research, recognizes provider quota/admission holds. The decision is an auditable recommendation, not a grant of compute authorization.
- Existing legacy CPU evolution workflow gets a gate before environment setup/training. Observation: issue #17 reported 3,428 completed public proxy trials and 65,794,800 optimizer steps; eight proxy acceptances and no eligible native translation. Most recent archived 50 trials accepted zero. Pause further blind legacy cycling on that condition; this is an operational stagnation heuristic, not a retrospective scientific proof or new global quota. Owner pause and missing/invalid evidence hold; existing evidence remains preserved.
- Native lane D terminal receipt is independently pinned and checks the 399 required numeric fields; actual 617,426,443 semantic coefficients, 73,586,059 registered parameters, 300 steps, no persistent writes. No exact outputs and contextual controller underperforms matched native control. Do not scale that mechanism merely due to synthetic success. Prefer new matched A10G actual-model campaign only after exact review, legitimate free capacity, separate owner authorization and independent evaluation; full semantic-coefficient RTX PRO 6000 experiments require reversible trainability. CPU-first serving remains permanent.
- No live controller cutover, main merge, production or Cloudflare change, provider job submission, checkpoint write, credential change or agent replacement occurred. Old controller remains live. Cutover must preserve existing scheduler identities, verify main/source diff, confirm in-flight work and existing authority, and retain prior code/workflow commits for rollback. Later protected self-healing must use existing scoped credentials, reconcile uncertain submissions before retries, and explicitly surface expired/revoked grants requiring owner action.
- This deterministic supervisor does not yet autonomously design or code arbitrary experiments, train the model, or replace independent evaluation or human ownership. Keep advancing toward automated planning, bounded execution, evidence-based early stopping and recovery without duplicating Claude or other agents' work. No self-issued approvals.

## Permanent owner directive — coordinated modular training without avoidable interference (2026-12-22 IST)

Use the simplest evidence-backed progressive workflow to minimize time to reliable intelligence improvement. Parallel modular GPU research is optional when free capacity and exact-source authorization permit; never assume simultaneous GPU availability or guaranteed absence of neural interference.

- Coordinator assigns unique experiment IDs, exact immutable parent/checkpoint and tokenizer/data hashes, nonoverlapping trainable tensor ownership, frozen dependency boundaries, matched controls, evaluation splits and resource budgets before submission. Each job has isolated scratch, optimizer/RNG state, candidate namespace and durable receipt; no shared mutable weights or optimizer, duplicate runs, or overwrite of active work.
- CPU qualifies mechanics, gradient connectivity, numerical parity and rollback. A10G validates independent native adapters and promising 73.6M trainable-parameter experiments. Candidate sections may include routing/bank adapters, attention/body and LM head; partition only after dependency/gradient audit. Do not require three GPUs or force every section to train independently. Use sequential A10G or CPU qualification when free parallel capacity is unavailable.
- Prefer independent reversible overlays on a common parent, with evaluation at preregistered milestones. At synchronization boundaries compare each overlay alone and combined against parent and matched joint-training baseline. Check tensor overlap, output/activation drift, gradient conflict, held-out generated-answer quality, reasoning and retention. Disjoint tensors alone do not guarantee functional compatibility. Do not average unrelated optimizer states or blindly merge deltas; reject or isolate incompatible candidates. Gradient surgery is experimental, not mandatory (prior failures must be respected).
- Use RTX PRO 6000 for justified full-weight integration/joint optimization after compatibility, reversible trainability and memory admission. Where needed use a small joint calibration phase with retention constraints; do not force full-weight retraining for every successful adapter. Synchronize only at reviewed boundaries, not asynchronous writes to a shared model. If modular training fails to outperform simpler joint training in quality/time, use the simpler method.
- Independent validation before promotion: matched budgets, held-out reasoning/generated accuracy, retention, reproducibility, CPU serving efficiency and measured end-to-end time including allocation, transfer and integration. Early-stop only by preregistered evidence; preserve delayed-learning opportunities. Keep the original parent immutable; use atomic compare-and-swap promotion with separate owner approval and rollback. No candidate promotion merely from training loss.
- All agents read latest main AGENTS.md and HANDOFF.md and coordinate through issue #19; record owner, scope, dependencies, status and terminal evidence, avoid duplicate or overlapping work. Existing active jobs remain untouched. Free-only, provider terms, exact-source review, separate execution authorization, data rights, custody and CPU-only serving remain in force. This policy is documentation, not implementation or evidence of zero interference, GPU concurrency or speedup; no live configuration change or submission authorized.

## Permanent owner directive — progressive intelligence research gates (2026-12-22 IST)

Owner-approved workflow: CPU → A10G → RTX PRO 6000 → independent validation. Minimize time to reliable intelligence evidence, not merely training loss or runtime. This supplements the tiered research compute directive below.

1. CPU: qualify mechanisms with small synthetic tests, debugging, numerical parity and matched controls.
2. A10G: validate promising mechanisms on actual native weights with small adapter runs (initial planning range 100–500 optimizer steps, not a mandatory cap).
3. A10G: advance qualified mechanisms to the existing 73,586,059 trainable parameters when justified by native evidence and measured resource admission.
4. RTX PRO 6000: reserve full 617,426,443 semantic-coefficient experiments for promising mechanisms requiring full-weight optimization; first qualify reversible trainability of persistent coefficients and memory/device parity.
5. Independently validate held-out reasoning, generated-answer accuracy, retention and CPU serving efficiency against intact parent and matched simpler controls before promotion.

Preregister intermediate evaluations, scientifically justified early-stop/futility criteria and resource budgets; avoid tuning on final held-out tests. Reject ineffective mechanisms early; do not infer intelligence from lower training loss alone. Parallelize independent eligible experiments with isolated state, no duplicates or interference. Preserve existing research and immutable checkpoints. Step ranges are planning defaults, not artificial throughput caps. Free-only research, exact-source admission, separate submission authorization, data rights, checkpoint custody and CPU-only production serving remain unchanged. No runtime changes, GPU submissions or deployment authorized by this documentation.

## Permanent owner directive — tiered research compute (2026-12-22 IST)

Owner's latest instruction supersedes prior CPU-only research hardware selection, but NOT the CPU-only personal/commercial serving target. All chats and agents must read this latest main directive before planning or execution and propagate it into active branch handoffs.

- CPU (GitHub public/non-sensitive CI and authorized private Databricks CPU): small tests, synthetic experiments, debugging, regression, numerical parity, small adapter qualification; use up to five eligible parallel CPU lanes subject to actual provider limits and isolated leases.
- NVIDIA A10G (24 GB): medium-to-large native training and evaluation after CUDA compatibility, numerical parity, memory and free-capacity checks.
- RTX PRO 6000 (96 GB class, verify actual allocated device): reserve for full 617,426,443 semantic-coefficient weight training/tests and extensive intelligence evaluation, because allocation can take longer. Plan allocation lead time; do not assume availability or start idle reservations. The 543,840,384 persistent coefficients are not presently trainable parameters; full-weight training requires reviewed reversible conversion, optimizer/memory qualification and preservation of the immutable parent.
- Intelligence quality and knowledge retention take precedence over speed. Preserve all 27 banks, 56 blocks, checkpoints, research and active jobs. No automatic fallback to paid compute, no quota circumvention, no duplicate submissions. Existing free-only, exact-source review, separate owner authorization for actual submissions, checkpoint custody, data rights, promotion and deployment gates remain in force.
- This is a permanent research routing policy, not an authorization to submit a GPU job, change live MCP/provider configuration, modify checkpoints or deploy. GPU workload enrollment and capacity remain to be verified per workload. Do not interrupt the current Antigravity lane D CPU run.

## Permanent owner directive — CPU-first personal and commercial Vincent AI (2026-12-21 IST)

Vincent's architectural and serving target is affordable CPU-only operation for both personal use and future commercial multi-user use. This is a governing requirement for every coordinator, coding agent (ChatGPT, Codex, Claude, Gemini and successors), research proposal, model choice, implementation, benchmark and release review. Optimize useful verified intelligence per unit of total operating cost, not model size or coefficient count. Keep existing free CPU-only research policy, security, provider terms, data rights, checkpoint custody, exact-source approval and deployment gates in force. This directive is not authorization to spend money, use GPUs, train on unadmitted data, activate providers or deploy.

- Design for real CPU resource constraints from the start: measured peak resident RAM, active compute and memory bandwidth, model load time, time to first token, decode tokens/second, end-to-end task latency, concurrency, energy and cost per independently verified successful task. Define host-specific budgets and quality/retention floors before choosing a candidate; report actual measurements separately from estimates and synthetic contracts.
- Preserve the full current native architecture (617,426,443 semantic coefficients: 73,586,059 parameter coefficients and 543,840,384 persistent coefficients; 27 neural banks and 56 expansion blocks), checkpoints, registered datasets and Qwen480 research as immutable reference assets. These inventory counts are not an inference-time activation requirement or evidence of intelligence. No destructive removal, reset, irreversible replacement or loss of original research.
- Prefer evidence-backed CPU-efficient candidates: selective neural-bank and adapter activation, context-dependent routing, compact pretrained backbones, sparse computation, caching, efficient kernels and memory layout, and measured compression/quantization where warranted. Evaluate each in isolation against the intact reference and simpler baselines under matched budgets, held-out quality, retention and security checks, with rollback. Do not assume any specific method wins or change original precision/checkpoints without separate approval.
- Reuse and reconcile Claude's ongoing integration/repair work, existing adaptive neural-weight controller, learning, evaluation, self-correction, custody and orchestration components. Read branch handoffs and terminal receipts first; do not restart training, duplicate experiments, interrupt active work or discard engineering merely because the serving architecture is being optimized. Distinguish working software from demonstrated native learning and live serving.
- Keep research infrastructure separate from future production serving. Public GitHub Actions and free Databricks CPU are only for eligible bounded research/tests under the existing rules, not assumed persistent commercial inference hosts. Verify provider permission for commercial serving, all upstream model/data licenses, available capacity, resource limits, tenant isolation, privacy, authentication, quotas, reliability and fully loaded cost before any serving decision. A lightweight client may use remote CPU inference without requiring a large local model; verify the actual experience on target devices. CPU-only does not guarantee a lower cost per successful request than other architectures; use measurements within the owner's CPU constraint.
- All new agents and handoffs must read this latest main directive before work and propagate it into their active branch instructions; if a proposal conflicts, stop and reconcile with the owner rather than silently expanding cost or compute requirements. No main application merge, production deployment, paid resource activation, GPU use or changes to Rupaiyya are authorized by this documentation.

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


## Scheduler repair, next-generation research and local self code correction (2026-12-23)

Scheduler. Cause of the skipped research: `scripts/vincent_autonomy.py` read the per-run flag `campaign_finished` as campaign exhaustion. Fixed (commit 2279bd9c). Legacy evolution stays off on evidence (3,438 trials, last 50 accepted 0). Audited run 51221384606 succeeded but skipped the campaign steps (receipt: research/scheduler-audit/ on research/continuous-nextgen-20261223).

Research cycle. `.github/workflows/vincent-nextgen-research.yml` chains to the unified cycle, runs pre-registered stand-in units on free CPU with per-unit persistence, and lets verdicts pick the next one. Source pinned at 0545aa58 (research/native-learning-control-20261221), state on research/vincent-nextgen-state. Verified runs: 51233847273 (branch, 20 units), 51235871897 (main, chained trigger), 51237361630 (main, 10 units). Verdicts on content_acc, all NOT_SUPPORTED: cdr -0.030; cd +0.053 (template guard failed, -0.053); cd2 follow-up +0.027 (below 0.03). No native or 617M claim. The registry is now exhausted: the cycle idles until a new pre-registration.

Self code correction. `.github/workflows/vincent-self-correct.yml` runs two stdlib test modules in a container sandbox; only on failure the local 27B backend proposes a diff (artifact, never applied). Main run 51237024750: both pass, propose skipped. Live repair of one seeded one-line bug: run 51235311312, PROPOSED_FIX, 334 s (one data point). Tool source: research/openset-cpu-backend-20261223 at f36cf284.

Databricks. CPU segment job 4 (run 737669299524240, commit 934e7333, no paid compute) was still RUNNING at 70 minutes; record it before preparing job 5. Do not submit a duplicate.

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

## Standing complementary external coding research (owner, 2026-12-24)

Use the existing external-only lane of the autonomous controller, with durable owner policy on `research/vincent-external-coding-state/owner-policy.json`. Standing admission requires exact genuine isolated CPU-tested candidate publication evidence for the fresh validation task. UNVERIFIED billing is explicitly cost-risk-accepted, not verified free. Do not replay consumed cycles, weaken protected paths or accept generated authorization/test edits. The owner can revoke by setting enabled=false. All candidates remain isolated for human review. See `docs/research_intelligence/DATABRICKS_STANDING_RESEARCH_20261224.md`.

## Dynamic complementary research scope (owner, 2026-12-24)

Standing scope is evidence-driven public policy-admissible research Python, not a fixed opportunity catalogue. Preserve all protected paths and immutable independent CPU gates. Exact source/test evidence identities prevent repeat inference from unrelated commits. Standing policy schema 2 remains gated on fresh genuine live validation; no generated test/authorization edits, checkpoint modifications, GPU, paid fallback, or auto-merge. See `docs/research_intelligence/DATABRICKS_DYNAMIC_DISCOVERY_20261224.md`.


## Owner amendment: dedicated Vincent checkpoint Volume (2026-12-24 IST)

The owner has now authorized a narrowly scoped shared-checkpoint synchronization path in addition to the earlier read-only native checkpoint workflow. This amendment supersedes the earlier blanket "checkpoint writes remain zero" rule **only for incremental objects in the dedicated Vincent Volume** `/Volumes/workspace/default/vincent_checkpoint_sync`, using the configured least-privilege service principal `vincent-checkpoint-sync` and the verified Files API 2.0 M2M adapter. It does not authorize writes to the original private checkpoint repository, any Claude-owned Volume/path, public artifacts, or any other checkpoint location.

Permitted future objects, only after all gates below pass: changed trainable tensors, newly expanded weights, optimizer state, RNG state, architecture/lineage metadata and integrity manifests. The immutable base must already be established and independently verified in the dedicated Volume before any delta write. Do not upload or overwrite the original base as part of an incremental update. The base-presence and controller-integration contract are not yet verified; therefore **no native checkpoint bytes or deltas may be uploaded yet**.

Hard gates before first native delta:
- AntiGravity must confirm the exact existing native-controller call site, adapter/schema compatibility, architecture/optimizer/RNG manifest mapping, and sole-writer/lease ownership through issue #86.
- Verify the immutable base and its lineage in the dedicated Volume without touching Claude's Volume.
- Verify a zero-additional-cost transfer/storage route. Databricks Files API 2.0 and 3.0 documentation warns data-transfer charges may apply; ₹0 is mandatory. Do not proceed on an assumption that Free Edition makes transfer free.
- Use create-only immutable object writes and the verified Delta transaction-log pointer fallback. Preserve transactional CAS/concurrent-writer protection. Never mutate the production pointer or enable live promotion until independent scientific acceptance and owner revocation remain intact.
- Do not use Files API 3.0 until its availability in this Free Edition workspace is explicitly verified. No Databricks CPU job may be submitted while Claude's Batch 2/shared lease is active or unresolved.

This amendment does not authorize Databricks compute, GPU, paid services, a new scheduler, inference, or any extension of the temporary read-only V9B GitHub workflow exception beyond its 2027-01-01 00:00 IST expiry. The original checkpoint remains immutable and private.


## Selective DeepSeek/Qwen model-ingestion implementation (owner-directed, 2026-12-25)

- Cross-cutting implementation is isolated on `research/model-ingestion-selective-adapters-20261225`; see `docs/research_intelligence/SELECTIVE_MODEL_INGESTION_IMPLEMENTATION_20261225.md`.
- The new `vincent.model_ingestion` package provides bounded HTTP 206 Safetensors range reads, strict header/offset checks, one-expert Qwen4 fused-projection extraction, DeepSeek E2M1 FP4 decoding with explicit scale formats, paired activation bridge fitting, isolated non-promotable candidate overlays and matched experiment gates.
- The code does not access credentials, change existing runtime routing, write checkpoints, submit training, or enable promotion. Synthetic CPU tests are not evidence of real-model tensor import or intelligence improvement.
- Keep 27-bank reference (617,426,443 semantic coefficients), Qwen480 protected assets, optimizer/RNG state, Batch 3 and all existing checkpoint bytes immutable. No source-derived bank may be counted until exact source bytes, tensor hashes, parent manifest and candidate checkpoint receipts are verified.
- Exact V9B read authorization is limited to immutable release 484448688, read-only on free GitHub-hosted CPU runners, expiring 2027-01-01 00:00 IST. Do not read other releases or infer manifest contents from release metadata. Independent scientific acceptance and existing CAS promotion gates remain mandatory.


### Cross-shard extraction correction and CI provenance (2026-12-25 UTC)

- Qwen4 gate/up and down projections can reside in separate Safetensors shards; DeepSeek packed weights and scale tensors can also be independently mapped. The implementation now resolves each named tensor through the official `weight_map` and its own range source/index handle. The updated Qwen4 fixture verifies extraction across two shard sources.
- Post-correction local synthetic CPU tests: 10/10 passed; compileall passed.
- CI run 51748162999 succeeded at earlier head `6bdeac2df6b49bee78e1fb79b700609bd51eff9f`, before the cross-shard correction. Latest source head at this handoff: `91eb6fc31d9e5db5b1fd886f675c807505a45c05` plus report/handoff commits. No CI result is yet available for the cross-shard code. Do not conflate the earlier CI pass with latest-head validation.
- Real source acquisition/import and candidate counts remain zero. The V9B parent bundle asset remains unreadable through the current connector, and no DeepSeek bank mapping is verified.


### CI receipts (2026-12-25 UTC)

- Selective ingestion workflow run [51748162999](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51748162999) completed SUCCESS at head `6bdeac2df6b49bee78e1fb79b700609bd51eff9f`; its CPU test job and compileall passed. This predates the cross-shard resolver correction, so it is not the CI receipt for the latest source.
- Existing unified PR workflow [51748162989](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51748162989) completed SUCCESS. Contract/offline CPU-only jobs passed; live Inferaft verification, native continuation admission, live claim/cycle/propose/test/publish jobs were skipped. No native checkpoint access or paid inference was initiated by these jobs.
- Latest cross-shard implementation was independently re-run locally: 10/10 synthetic CPU tests passed and compileall passed. Latest-head CI remains pending/unavailable and must not be claimed as green.


### DeepSeek cross-shard test extension (2026-12-25 UTC)

- Added a fixture verifying DeepSeek packed `w1.weight` and `weight_scale_inv` may resolve from separate Safetensors shard handles. Qwen gate/up and down split-shard extraction is also covered.
- Latest local CPU verification: 11/11 synthetic tests passed; compileall passed. Latest CI is still the earlier successful run 51748162999 and does not include the cross-shard changes/new test. Do not claim current-head CI green.
- No real source tensors or hashes imported; parent manifest and existing DeepSeek bank mapping remain unresolved.


### Matched experiment metric contract extension (2026-12-25 UTC)

The matched comparison now explicitly requires native-intelligence score, task accuracy, retention score, routing agreement, routing-load skew, interference score, CPU-hours, wall time and peak RSS. Missing metrics fail closed; all quality/retention/routing/interference gates must pass, CPU-hours must improve, and wall/RSS must not regress. Promotion remains disabled. Latest local synthetic suite remains 11/11 passed; this does not replace real paired evaluation.


### CI failure and correction (2026-12-25 UTC)

- Latest metric-contract CI run 51748923013 failed during Python import because the required-metric list was inserted with literal escaped newline characters. This was a source syntax error, not a numerical test failure.
- Corrected the source line breaks in commit `9d1587a46cd9f5790208c12550cfa3c79f59f8c6`; added an assertion that the experiment spec includes routing metrics in `afc15b57d9250804a3132dd0e4eb87b8d3abbf77`.
- After correction, local CPU suite: 11/11 synthetic tests passed; compileall passed. A latest-head CI run has not yet been observed. The failed run must remain recorded as failed; do not overwrite it with the earlier green run.


### Latest-head CI recovery receipt (2026-12-25 UTC)

- Corrected implementation head `90da2697b6c09a20c32fd3af3a1b231d0d222831` passed selective ingestion GitHub Actions run [51749155148](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51749155148): SUCCESS. The `synthetic-cpu-contracts` job completed successfully, including pinned CPU-only PyTorch/NumPy installation, all 11 synthetic unit tests and compileall.
- The earlier failed run 51748923013 remains recorded as a syntax failure on the pre-fix head. The correction is covered by the later green run.
- Unified PR workflow 51749155204 is still running at handoff; native-continuation admission and live Inferaft verification are skipped. No live model/checkpoint job was started.


### Unified PR workflow completion (2026-12-25 UTC)

- Unified PR workflow [51749155204](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51749155204) completed SUCCESS. Contract checks and all offline CPU-only external-coding isolation/admission/publication checks passed.
- The workflow explicitly skipped `inferaft-live-verification`, `native-continuation-admission`, live cycle/claim/propose/test/publish jobs. Therefore it did not acquire checkpoint data, execute model inference, submit native continuation, or validate real DeepSeek/Qwen weights.


### HTTP transport fixture extension (2026-12-25 UTC)

- Added local HTTP-server tests proving exact HTTP 206/Content-Range byte reads work and HTTP 200 full-object fallback is rejected.
- Latest local CPU suite: 13/13 synthetic/local-HTTP tests passed; compileall passed. These are not real model shard tests.
- Latest green CI run 51749155148 covers the preceding 11-test version; a new latest-head CI run is required for the two added HTTP transport tests.


### Latest 13-test CI receipt (2026-12-25 UTC)

- The latest selective ingestion workflow [51749556190](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51749556190) completed SUCCESS at head `692cb641f1ec09014287473d6d2f37352cb19b5b`. It installed pinned CPU-only PyTorch/NumPy, passed all 13 tests (including local HTTP 206 success and HTTP 200 fallback rejection), and passed compileall.
- This validates the ingestion primitives against synthetic Safetensors fixtures and a local HTTP server only. It does not validate actual Qwen/DeepSeek model shard payloads or checkpoint custody.


### Actual public-model extraction and candidate staging receipt (owner task, 2026-12-25 UTC)

- GitHub Actions run [51757199033](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51757199033) passed 20 CPU tests, compileall and real public-model range extraction at code head `e20e746bffbc66032df113f686e1241f93359d0b`.
- DeepSeek V4.1 Flash 1214 pinned revision `8108c1f477ea07125394e8be834696f6f9b13cfe`; config SHA `8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879`; index SHA `defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e`. Actual layer-0/expert-0 w1/w2/w3 FP4 tensors and UE8M0 scales were range-extracted from shard 03: 19,059,760 bytes read, 3 decoded BF16 candidate tensors, 35,389,440 logical coefficients. Full raw/scale/decoded/candidate hashes are in `docs/research_intelligence/SELECTIVE_MODEL_INGESTION_IMPLEMENTATION_20261225.md`.
- Qwen4-35B-A3B pinned revision `c93e56b88723044caa5fb44d752795e41f7a0cc8`; config SHA `14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba`; index SHA `0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947`. Actual layer-0/expert-0 fused gate/up and down tensors were range-extracted from separate shards 11 and 12: 6,294,704 bytes read, split into 3 BF16 candidate tensors, 3,145,728 logical coefficients.
- Combined: 6 real candidate tensors, 38,535,168 logical coefficients, 25,354,464 total shard bytes read. No complete shard/model download. Two in-memory `CandidateBank` objects were bound to pinned parent-manifest digest `bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661`, hard non-promotable and discarded at job end. No checkpoint persisted.
- Corrected the DeepSeek official source naming: flat `layers.{L}.ffn.experts.{E}.{w1,w2,w3}.weight` plus `.scale`, not `model.layers...mlp...weight_scale_inv`.
- Added paired-calibrated expert branch with source SwiGLU clamp and separate bridge offsets, tokenizer byte-span alignment for differing token boundaries, and dual ridge calibration to avoid a feature-dimension-squared solve when samples are fewer than features. These latest changes are on this branch; latest-head CI run 51757321711 was pending when this note was written.
- Earlier run 51756935052 failed on an incorrect E8M0 test assertion shape; corrected. Run 51757199033 then passed. An earlier public extraction attempt failed on wrong DeepSeek key names; corrected against the official index and the subsequent run passed.
- V9B ZIP parts and parent manifest content are still absent from current Library; Databricks checkpoint token has no file-read permission. Exact existing DeepSeek peer mapping remains unrecovered. Do not replace any existing peer or create/persist a 28th bank until the parent graph and real paired activations are recovered.
- No existing 27-bank mutation, no Batch 3 mutation/submission, no checkpoint writes, no GPU, no paid compute, no promotion. 27-bank reference remains 617,426,443 semantic coefficients.
- The separate `Vincent reviewed research` workflow currently fails because its broad `**/*.py` / `**/*.ipynb` path filters run a notebook-only trailer check for ordinary source-code changes. Root cause identified; scope correction and workflow self-check remain to be applied.


### Latest native ingestion completion receipt (owner task, 2026-12-25 UTC)

- Latest source-ingestion run [51758305854](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51758305854) passed 23/23 CPU tests, compileall, real DeepSeek/Qwen Safetensors range extraction, and both official tokenizer byte-span checks at code head `0d1ae0e868c2ae0ec441317782ed77348179e5da`.
- Source payloads: 8 extracted; candidate tensors: 6 staged in two ephemeral in-memory CandidateBank objects; logical coefficients: DeepSeek 35,389,440 + Qwen 3,145,728 = 38,535,168. Selected model-shard ranges read: 25,354,464 bytes. Full shard/model downloads: zero.
- Exact source revisions, config/index/tokenizer hashes, packed/scale/decoded/candidate tensor SHA-256 values and byte-range receipts are recorded in `docs/research_intelligence/NATIVE_BANK_CANDIDATE_INVENTORY_20261225.json` and the detailed implementation report.
- The official DeepSeek tokenizer JSON and Qwen4 tiktoken model both byte-align to Vincent's byte-level fallback on fixed samples. The actual checkpoint-owned Vincent merge table and special/control-token mapping are not available; do not claim full tokenizer integration.
- Paired expert branch now uses explicit paired activation calibration and byte-overlap weights; dual ridge chooses the sample-space solve when sample count < feature dimension. DeepSeek source SwiGLU clamp is applied. Existing legacy peer state_dict keys remain unchanged.
- Notebook review workflow repair verified by [run 51758233049](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51758233049): self-check and authorization/executor regression passed. Private V9B archive integrity was skipped because the archive is absent from this repository checkout.
- No parent manifest bytes or existing DeepSeek mapping recovered; Databricks token still lacks file permission. No candidate checkpoint was persisted, no 28th bank added to runtime, no existing peer replaced, no Batch 3 change, no checkpoint write, no GPU/paid compute. Promotion remains disabled. Existing reference remains 27 banks / 617,426,443 semantic coefficients.


### Final workflow receipts (2026-12-25 UTC)

- Unified workflow [51758313103](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51758313103) SUCCESS: contracts and offline coding isolation/admission/output/publication/receipt passed. Native continuation admission, live Inferaft and live claim/cycle/propose/test/publish were skipped; no native checkpoint workflow ran.
- Compiled artifact cache CPU workflow [51758312984](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51758312984) SUCCESS.
- Selective model ingestion [51758305854 push](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51758305854) and [51758313033 PR](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51758313033) SUCCESS at code head `0d1ae0e868c2ae0ec441317782ed77348179e5da`.
- Candidate inventory manifest added at `docs/research_intelligence/NATIVE_BANK_CANDIDATE_INVENTORY_20261225.json`.
- PRs #120, #121 and #123 remain draft/open; no merge or promotion.


### Exact V9B custody asset manifest (2026-12-25 UTC)

- Private release metadata: `ahmednabeelshah/vincent-checkpoints`, tag `v9b-bea9feceb327-4224272fc253c015191cfbe4`.
- Parent manifest: `native_sampled_recovery_v9b/provenance_manifest.json`, SHA-256 `bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661`; original checkpoint file bytes 839,101,658.
- Release assets and hashes are in `docs/research_intelligence/NATIVE_BANK_CANDIDATE_INVENTORY_20261225.json`: `v9b-bundle.json` (3,654 bytes), `v9b-part-000.bin` through `v9b-part-003.bin` (209,715,200 bytes each), and `v9b-part-004.bin` (33,385,262 bytes).
- Current Library listing has eight items; only `Handoff.zip` is an archive and it is not the V9B checkpoint. All six expected bundle assets are absent. GitHub release metadata is accessible but binary bytes were not returned. Databricks connected token reports no checkpoint-file permission.
- Minimum owner action: restore visibility of the six existing Library assets or reauthorize the existing Databricks MCP connector with read-only checkpoint-file access. Then run existing `bridge/private_v9b_bundle.py unpack` integrity verification. No manual reconstruction or permission bypass.


### Actual-weight adapter smoke result (2026-12-25 UTC)

- CI [51759073182](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51759073182) loaded both real extracted candidate tensor sets into `HeterogeneousPeerBranch(kind="swiglu_expert_paired")`, computed source expert outputs from the actual weights, calibrated deterministic synthetic bridges, and measured output against a zeroed-expert control.
- DeepSeek output contribution L2: 0.51175636; Qwen4: 0.28994787. Both outputs finite. INT8 per-channel relative L2 error: DeepSeek gate/up/down 0.00915/0.00916/0.00824; Qwen4 0.01149/0.01056/0.00841. Output hashes and full receipts are in the candidate inventory JSON.
- Calibration used a d_model=16 synthetic fixture, not parent checkpoint activations. Held-out output cosine was weak (DeepSeek 0.286; Qwen4 0.432), so this is a mechanical adapter smoke test only, not accepted calibration, full model integration, or intelligence evidence. No source router was loaded.
- Candidate tensors remain ephemeral and non-promotable. Parent manifest bytes, actual Vincent merge table, source-control-token mapping and real paired activations remain blocked by checkpoint custody.


### Latest CI closure (2026-12-25 UTC)

- Selective model ingestion [push run 51759073182](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51759073182) and [PR run 51759078634](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51759078634): SUCCESS at code head `5655d43f47a15728ab86529c6d0c135decd7851e`; 23 CPU tests, compileall, real source range extraction, tokenizer byte alignment and real-weight adapter smoke all passed.
- Compiled artifact cache [51759078667](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51759078667): SUCCESS.
- Unified workflow [51759078633](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51759078633): SUCCESS for contracts/offline checks. Native continuation and live Inferaft/claim/cycle/propose/test/publish stages skipped.
- Review gate [51758233049](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51758233049): SUCCESS; private archive absent and its integrity step was skipped.
- Implementation code head `5655d43f47a15728ab86529c6d0c135decd7851e`; current documentation branch head `5bebfac0525c693f63300ae3572c700014257ae7`. PRs #120/#121/#123 remain draft/open.


### Final branch head correction

- Latest code/test head: `5655d43f47a15728ab86529c6d0c135decd7851e`.
- Subsequent documentation-only commits are recorded in the same draft branch; use the live PR head for the current reference.
