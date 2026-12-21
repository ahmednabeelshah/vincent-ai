## Native diagnostic execution — 2026-12-21 (latest)

Owner approved the exact reviewed native read-only coding diagnostic; fresh PREPARE returned READY on free CPU and a single submit was accepted. Registered Databricks run 482740778556961, job 578080836982441, task run 1024959122182476, settings_verified=true, status RUNNING at submission. Authorization consumed; never resubmit this source. Read the existing terminal run and reconcile the [diagnostic branch](https://github.com/ahmednabeelshah/vincent-ai/tree/research/native-readonly-coding-diagnostic-20261221). No training, checkpoint write, promotion, live backend activation or production change is authorized. Actual coding and correction metrics remain pending.

## Native CPU access recovery — 2026-12-21 (latest)

Connection and source-review access are verified. Use the documented CPU envelope on Vincent General MCP V2 even when the separate cpu_prepare alias is missing. The exact historical baseline returns HOLD_HISTORY and must not be repeated. The new isolated [native read-only coding diagnostic](https://github.com/ahmednabeelshah/vincent-ai/blob/research/native-readonly-coding-diagnostic-20261221/docs/research_intelligence/NATIVE_READONLY_CODING_DIAGNOSTIC_20261221.md) has exact reviewed source commit cdf3fcfe1da8e21f9d8ca180847d3dc28f4a2ab0, successful CI 50736999786 and PREPARE READY (CPU, paid_compute=false, no compute submitted). Await separately authorized single actual-model read-only submission and its terminal receipt. Keep training, writes, promotion and controller activation disabled. No OAuth reconnect, policy weakening, repeated baseline or synthetic cycle is needed for this diagnostic.

## Native execution access check — 2026-12-21

- Read-only Vincent MCP connection probe confirms OAuth and registered-run read access, but standing policy is invalid and reports missing reviewed, CPU-tests-passed, runner-ACL, free-compute, retired-legacy-launch and inventory attestations. The approved-plan list was empty.
- Checkpoint authorization diagnostic reported scope verified and execute scope preserved, but no file access was attempted. A subsequent capabilities read still showed checkpoint_permission_in_token=false. This does not establish whether the dedicated CPU route can access the protected checkpoint: the connector says CPU route does not require that token claim, while custody, exact source review, CI, free lease and prepare READY still apply.
- No native inference or training was submitted. No model backend connection or checkpoint file access was verified. Do not infer either from OAuth status. The advertised CPU prepare tool was not present in the available tool inventory at this check; reconcile access and reviewed source before any submission.
- Main proxy workflow run 50733781463 was observed in progress. Existing draft PR #30 is unmerged and does not pause main. This turn did not launch or cancel it.
- DeepSeek Harness official source identifies it as an MIT-licensed developer preview. No identical-task Harness versus Aider run has been performed; no performance conclusion is supported. Existing Aider fixture results must not be presented as a head-to-head comparison.

## 2026-12-21 — unified native intelligence loop implementation

### Branch and implementation

- Branch research/native-intelligence-loop-20261221 is based on the native intelligence course-correction branch. Latest implementation source at this handoff: 8dfff0ee6234477a18cedf64c9bc426a0fb68373.
- scripts/vincent_controller.py exposes create_intelligence_controller(solver, verifier, router, memory, coding_runner, state_dir). It composes the existing IntelligenceEngine and UnifiedIntelligenceController; the public milestone scan still does not start inference.
- vincent/engine/engine.py accepts the controller's route hint/confidence. The unified controller supports general, coding and trading routes, using existing adaptive reasoning, verification/correction, HierarchicalMemory and NeuralRouter feedback. It only writes a reasoning answer to memory after verification; explicit domain labels update routing.
- The existing Aider CodingEngine package was copied unchanged from research/coding-diagnostic-receipts-20261221 into vincent/autonomous_coding. It is optional and uses its existing run(repo, task) contract. A coding outcome is accepted only after at least one independent test run and the existing pass status. No Aider/Ollama dependency was installed or invoked.
- Private controller state is opt-in and must be outside the repository. Memory/router files are permission-restricted and hash-checked; event receipts contain hashes, not raw prompts or answers. Existing router save/load does not retain Adam moments, so routed feedback is not an exact optimizer continuation across process restarts.

### Verification

- GitHub Actions run 50729005148 completed successfully on exact commit 8dfff0ee6234477a18cedf64c9bc426a0fb68373: coding package compile check and 17 tests passed. This covered the existing tests/test_engine.py plus seven new controller tests: self-correction/verification/memory, coding runner dispatch, isolation requirement, adaptive routing persistence, trading route without live action, default general route, and symlink rejection.
- The first integration CI run 50728398231 failed because the package export omitted memory/router types. That interface defect was fixed; final run 50729005148 is green.
- No native inference, training, external-model request, benchmark, checkpoint write, private weight transfer or deployment was run. Tests used deterministic fake backends and a fake coding runner.

### Native baselines recovered

Vincent MCP run 1056838032818079 terminated successfully with a retrieved supervised-pair report for an actual 617,426,443-parameter model. The 64-item mixed challenge records 39 correct after the candidate phase: instruction 16, arithmetic 8, logic 8, trading 7; 8/32 pairs were both correct, all in the instruction group. Before that candidate phase, the report records 0/64. The candidate was ineligible, quality_claim_allowed=false, promotion_allowed=false and parent_unchanged=true; no checkpoint was promoted.

The report provides no per-domain denominators, individual failed-task records or coding tasks. Treat these as historical counts in a mixed challenge, not per-domain accuracies or a deployed-model baseline. General assistance is represented only by the report's instruction category; native coding baseline is absent. The earlier external Qwen2.5-Coder 7B + Aider fixture score of 3/5 is not Vincent-native evidence. Retention's per-split overall/skill fields are null, so interference and knowledge retention are not diagnosed. No native intelligence gain is claimed.

Read-only Vincent MCP reported no approved plans and no checkpoint permission. Native execution remains held behind the existing authorization, resource-admission and custody gates.

### Proxy pause proposal

Draft PR [#30](https://github.com/ahmednabeelshah/vincent-ai/pull/30) changes only the cycle-job condition in .github/workflows/vincent-unified-experiment-queue.yml to false. Contract tests remain on the existing push path. The draft is unmerged and inactive; main remains at 09b4dd1f2e15730c36f46c00bb5d44a8cecd7c0f.

The latest public proxy state remains run 239 / 2,092 synthetic trials at state-branch commit ee403143c61e94077ac7ca99be203f601323864e. Run 50724971167 failed at Store.save with HTTP 500, produced no artifact, and did not advance that state branch. Do not repeat the unreceipted work unchanged.

## 2026-12-21 — native intelligence architectural course correction

This is the newest governing handoff section. It redirects the core work to Vincent's own native learning, reasoning, memory, routing and self-correction. It pauses new standalone coding-agent development, adapter expansion, repetitive model comparisons and proxy-only cycles until a measured native capability gap is tied to an admitted experiment. It preserves all prior coding and native research. Full audit and capability map: docs/research_intelligence/ARCHITECTURAL_COURSE_CORRECTION_20261221.md.

### Recovered authoritative state

- Main is unchanged at 09b4dd1f2e15730c36f46c00bb5d44a8cecd7c0f. This work is on research/native-intelligence-course-correction-20261221, based on research/autonomous-intelligence-repair-20261221 at e3f34a678dc2017abaacdcd891c7037af00b8cea.
- Native persistence repair remains verified: run 50716064110 passed 13 evolution tests and 1 native-feedback contract test at d316de95fdcf56f4fbd1e13ec1db465b7a8a06b5.
- Coding research remains on its isolated branches: run 50716270347 completed successfully; adapter diagnostic run 50721448215 passed 19 tests. These results do not establish a successful real Vincent coding task or draft PR. Do not repeat these runs or expand the model campaign under this direction.
- The latest authoritative public-state read is state-branch commit ee403143c61e94077ac7ca99be203f601323864e, blob d582f97feb506315552a1a772af415d174cdcbc7, run 239 / 50723319688: 2,092 PUBLIC_SYNTHETIC_ONLY experiments, 8 accepted proxies, 40,954,800 optimizer steps, 41,937,715,200 examples. Run 50724971167 later failed at Store.save with HTTP 500; it produced no artifact and the state branch still points to run 239. Native-feedback logged RUNNING_OR_UNKNOWN. Do not infer a persisted trial count or rerun the unreceipted work unchanged; first reconcile authoritative state if this failure is revisited.
- Native remains 617,426,443 parameters; 39/64 correct; 8/32 pairs both-correct; no promoted checkpoint. No measurable native intelligence improvement has been established. Public proxy counts are not native evidence.

### Audit findings and current work

The current public controller scans public milestone and CI evidence and may publish issue 8; it cannot invoke a private executor or native model. Vincent already has reasoning/verification, memory with save/load, a trainable router, simulation tools, and isolated coding/execution/testing components. Their existence does not prove controller integration or native learning: the agent benchmark uses noisy oracle policies in a simulated world, and continual-learning tests use an 81K-parameter TinyLM. Per-task native interference/retention evidence and an integrated, provenance-bound controller memory/router loop remain unestablished. See the linked audit.

This turn made documentation-only changes to AGENTS.md, HANDOFF.md and the audit. It ran no benchmark, model inference, training, test suite, weight transfer or checkpoint operation. No checkpoint, neural bank, dataset, Qwen480 asset, main branch or production system was changed. The existing main-branch schedule was not edited; this isolated branch does not pause or alter workflows on main.

### Next permitted action

First reconcile run 50724971167 and inspect existing native receipts for task-level diagnostics. Do not rerun the 39/64 evaluation just to recreate its aggregate. If historical receipts cannot diagnose the native bottleneck, write a no-write diagnostic proposal with a measured objective, matched controls, exact data/checkpoint identity, free CPU resource budget, authorization/custody path and stop criteria. Hold execution until all existing gates permit it. Integrate existing tools through Vincent's controller only after evidence shows the wiring is necessary; keep external-model support optional and disabled by default.

## 2026-12-21 — public evolution persistence repair (isolated)

- Base: `main` at `09b4dd1f2e15730c36f46c00bb5d44a8cecd7c0f`.
- Work branch: `research/autonomous-intelligence-repair-20261221`; do not merge or activate on main.
- Confirmed reference failure: [run 50714713222](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50714713222) completed trial 2,047, then the public state Contents API returned HTTP 502 during `Store.save()`. The authoritative state branch and issue #17 already contain trial 2,047; the cycle summary remains `finished=false`. Latest recovered public state: 2,047 trials, 8 accepted proxy candidates, 40,126,800 optimizer steps, 41,089,843,200 example exposures. Native evaluation remains 39/64; no checkpoint promoted.
- Root cause: a write outcome was ambiguous to the client, but the runner neither reconciled the authoritative branch nor retried safely.
- Implemented on this branch: bounded transient GET retry; branch blob reconciliation; immutable commit lookup and byte-for-byte verification after ambiguous PUT; retry only if the original compare-and-swap base is still current; fail closed on unexpected branch movement. Added focused unit tests for both sides of the ambiguous 502, unexpected state movement and readback retry.
- Added `docs/research_intelligence/PROBLEM_REGISTRY_20261221.md`. It records the narrow synthetic benchmark scope, proxy/native scale gap, known safeguards, evidence gaps and external native-execution gates. Stale research-budget statements in older research docs are being superseded by dated current-status notes.
- Validation: [GitHub Actions run 50716064110](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50716064110) passed on exact code commit `d316de95fdcf56f4fbd1e13ec1db465b7a8a06b5`: 13/13 evolution tests and 1/1 native-feedback contract test. The cycle job was skipped because the ref is not `main`. Initial run 50715895270 caught an incorrect NUL encoding in the checksum helper; that was corrected before the successful run. The workflow branch filter runs contracts on this branch; the cycle job remains guarded by `github.ref == refs/heads/main`.
- No native training, private data access, paid/GPU compute, deployment, production change, state-branch mutation or main-branch change was performed.

## Owner directive — initial phase bounded cycles (2026-12-19 IST)

Supersedes only the prior removal of the public research-cycle time boundary: external cron owner-set to 15 minutes; public research target 10–12 minutes (11-minute cooperative research deadline), 15-minute GitHub cycle job timeout including setup and finalization. Save each completed trial, preserve optimizer/checkpoint continuity, serialize runs, defer longer research. No daily experiment or native attempt cap reinstated. Native Databricks execution unchanged. Runtime verification pending.

## Uncapped throughput controller — 2026-12-19 IST

Live Cloudflare v126 deployed at 100%: version b0056b80-ce5f-43e8-bdd1-81a3383f39b1, deployment 91bc9a1b-5cda-4472-877a-df0a0c67c07b. Native controller commit 16942aaddf14896dca6aeb4dda0f936730d0e01c; [contract CI 50451243362](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50451243362) and [review CI 50451243107](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50451243107) passed. Policy max_per_24h absent; both scheduling and atomic claim cap removed, telemetry counter retained. All 52 bindings (except the policy field removed), named handlers, DO exports and runtime config identical; five-minute cron unchanged. Protected GitHub read credential used only for its fixed evidence endpoint. Latest post-deployment direct feedback: NO_QUALIFIED_REVIEWED_TRANSLATION, attempts_24h=0, paid_compute=false, native params 617426443, observed_at_ms=1797660027269. Two post-deploy scheduler invocations succeeded. MCP capabilities live free CPU, timeout_seconds=0/task_timeout_seconds=0 and shared lease IDLE. Authorization expiry and one exact reviewed curriculum translation unchanged. Do not submit an unqualified or duplicate native run to demonstrate throughput; fifth same-day attempt and next eligible run after terminal were verified with mocked provider contracts, not actual five jobs. Private storage probes remain prior evidence; no new native weights/checkpoint modifications.

Public repair main source 7a65e5603d4a695171ba7221d6413b692215c9ff: immutable Git commit checkpoint readback, preserve optimistic CAS/readback, nonblocking native feedback heartbeat during long research, remove stale daily cap from route and validator. [Isolated contracts 50451926296](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50451926296) passed 8 evolution and 1 feedback tests (branch 76f78fd8b1f0d7076671b4a741f6a40c3764b626, identical Python sources); only contracts executed. Run 50450530891 had saved trial 81 then failed moving-ref checkpoint readback; old-revision run 50450973576 exited SUCCESS at 114 trials after a one-time 24-second issue #17 pause/reopen (GitHub UI initially accepted cancellation but job did not terminate). Updated-revision run 50451854698 is IN_PROGRESS and has durably completed trials 115–116, cumulative 2,194,800 public proxy optimizer updates, 7 accepted and zero failed trials, unchanged champion SHA-256 0765d93c6be8fd75c23f53e3a01767f6f549bd90e65dfa48592f21fca4a2abcc. #17 is open and current route no longer contains the stale 3-attempt field; #18 automatically synced the live NO_QUALIFIED_REVIEWED_TRANSLATION receipt. Exact revised GitHub runner works; next eligible native source not yet evidenced. No new paid resources, GPU, production deployment or promotion. Recheck #17/#18 for latest state; no actual native training gain claimed.

## Continuous autonomous public research — 2026-12-19 IST

Owner requests every-five-minute research, 50-experiment evidence summaries, Databricks only for substantial reviewed learning (no artificial daily native attempt cap), durable resume. Replace exhausted finite public queue with adaptive matched-counterfactual proxy learning, issue 16 for durable results, archive batches and stagnation diagnosis. Latest native pair run 1056838032818079 COMPLETED, 39/64 exact and 8/32 both-correct pairs, 23/32 same-label pairs, 16/16 instruction; model candidate rejected and scratch removed. Native upstream representation hypothesis next; no private data in GitHub. Public proxy results cannot establish actual-model generalization. Existing milestone scanner preserved, private automatic submission not yet admitted (authenticated broker and checkpoint custody required). See docs/research_intelligence/CONTINUOUS_RESEARCH.md. Branch-only contracts before main scheduler activation; Vercel disabled.

## Permanent GitHub CPU memory profile — 2026-12-16

For eligible public standard GitHub-hosted Linux CPU jobs use `VINCENT_CPU_PROFILE=github-public` with the native resource admission implementation in Round 5 commit [aaa5a47](https://github.com/ahmednabeelshah/vincent-ai/commit/aaa5a4787d5a80e222296c9be4973e85b35de8ea) or a reviewed descendant. Round 4 contains the identical native resource and regression-test blobs. Up to four CPU cores and up to 13 GiB address space, bounded by 85% of measured available memory, available memory minus 2 GiB, cgroup and OS limits; preserve the 4 GiB local default. Adopt the reviewed public CPU workflow and record actual runner memory admission, not nominal specifications. Private model and data access remains prohibited from public jobs. No model accuracy or throughput gain is implied. Do not change production application resources.

## 2026-12-16 — Permanent GitHub-first CPU execution

Owner changed the default for all ChatGPT/Codex/other Vincent agents: code and research design in agent sessions; eligible non-sensitive CPU tests and bounded research execute in GitHub Actions. Read the latest main AGENTS.md for the controlling policy; older local-first instructions are superseded for eligible public tests. Private weights/corpus stay out of public jobs; private-model execution remains gated by secure private compute and cost admission. No new workflow or test run is claimed by this documentation-only update. Vercel and production isolation remain mandatory.

## 2026-12-16 — Vercel shared deployment quota repair

Latest 100 Vercel deployment records: Vincent AI 94 (all preview), Rupaiyya MCP 4, Rupaiyya MCP QAFD 2. Three recent Vincent records independently report source=git and research/documentation commit metadata; checked CPU review/contract workflows have no deploy steps. Last pre-repair Vincent preview dpl_MTBBxp6jZAxLmrcQMMK2qnbfSUUu at 03:19:34 UTC. Project-level previewDeploymentsDisabled=true update accepted at 03:21:02 UTC (timestamp 1797391262599); connector project read omits that property, so independent flag readback unavailable. Repo-level git.deploymentEnabled=false verified on main and all 17 distinct non-production branches in recent history; original builds/routes preserved. Main config commit 48299c166f5e7b78a1a6493fd912426909b59c12; read-only guard d6a4dbcd27e9f60919cf14f11375a3098626a44d; offline tests 5b1a81f837ba159864f033fc431830c17f8dbb36; CI workflow fd43dcb90cc5ad67823d68947628f248f7d5726f. GitHub guard CI run 49709770069 SUCCESS, 8 tests passed; inspected main diff against production SHA, only vercel.json and guard infrastructure changed before rules. No deployment submission made. No new deployment records observed after repair in subsequent history reads, but the exhausted quota may mask attempted pushes, so post-reset observation remains necessary. Existing production dpl_3281KyUDnkicytipT4PB7muZJsRk is READY with original commit 9c49dbec5aa509264c4ae5f7374f6761a444c37f and all three aliases unchanged, including vincent-ai-henna.vercel.app. Native CPU run 1079540832992874 remains RUNNING with CPU-only settings and automatic monitor active; task_execution_ms was 0, so no scientific completion claim. No MCP or training changes, plan upgrade, or interruption. Guard tests used fixtures; authenticated live guard admission has not been exercised because no app release is requested. Project-level and source-level locks plus permanent policy prevent ordinary deployment paths; manual admin actions still require adherence to gate.

## Permanent Vercel quota and deployment isolation policy — 2026-12-16

Owner explicitly authorizes this deployment-quota repair only. Vincent and Rupaiyya share one Vercel Hobby deployment allowance. Research, notebooks, tests, training jobs, checkpoint receipts, MCP development, monitoring, documentation, GitHub pushes and handoff synchronization must NEVER trigger Vercel deployments. Maintain project-level preview suppression and `git.deploymentEnabled: false` in every branch's effective vercel.json, including main and any new branch before first push; preserve runtime settings and the existing production aliases. Do not enable automatic deployment, add deploy hooks, schedule redeployments, or use ignored-build commands as a quota workaround. Leave existing live services, MCPs and native training/monitoring untouched. GitHub Actions may run offline tests only; they must not deploy as a side effect.

Only a materially changed, explicitly owner-approved application release from exact reviewed main HEAD is eligible. Use scripts/vercel_release_guard.py on main, in a full updated checkout with existing authorized read access, before ANY manual Vincent release. The guard compares canonical runtime-input fingerprints (not commit SHA alone), validates the actual production alias and complete recent team deployment history, blocks identical source, unknown source, unreviewed build layout, duplicate recent production inputs, concurrent deployment, and missing evidence. Re-review and extend the runtime-input dependency closure when application imports/build layout change. No release at 80 or more shared deployment attempts in a rolling 24 hours, or two or more Vincent attempts; count failures/cancellations, reserve capacity for Rupaiyya. These are conservative local caps, not a promise of provider quota availability. Require fresh passing guard output, exact SHA, current CI and explicit owner authorization; serialize releases and refresh quota/alias evidence immediately before a single submission. No force-redeploy, blind retry, quota bypass, plan upgrade or test deployment. The guard is read-only and cannot itself deploy; no credential changes or automatic release workflow are authorized. If the connected read interface omits project settings or quota evidence, record uncertainty and fail closed for release. Offline guard tests must pass before modifications to this policy. Do not claim live quota reset or post-reset suppression from an empty history while quota is exhausted.

# HANDOFF: Vincent AI parallel R&D (resume guide for any agent, e.g. Codex)

_Reconciled 2026-12-07 ~15:00 UTC with the second account's work (branch `ccr-2bd0e8fd-y3acpr` merged; `docs/HANDOFF_LATEST.md` is its notes). Integration branch: 461 tests pass, 9 skipped. Never merge into main; no paid API/GPU/AWS/frontend._

## NEXT: read `docs/ROADMAP_NEXT.md` (planned, not started): Code Agent, extended context, usage optimisation, self-improvement, with a reuse map of existing modules. Final results/roadmap: `docs/FINAL_REPORT.md`. All 18 workstreams merged; 539 tests pass; no agents running.

## Reconciled status of all 18 workstreams
| WS | State | Where / notes |
|---|---|---|
| ws_arch | **done** | 3-seed results; no architecture beats dense (docs/research/ws_arch.md) |
| ws_collab | **TODO** (nothing built) | **done** (12 tests, 3 seeds; all methods null vs equal-compute baselines; correction rounds suggestive only) |
| ws_reasoning | **TODO** (nothing built) | **done** (7 tests; simulated generator; trained PRM near chance AUC 0.40-0.54; best-of-N ties/beats tree search when a goal test exists) |
| ws_algolab | **done** | merged, 33 tests, results+doc |
| ws_improve | **done (negative result)** | autoexp/trials (Part B) never recovered; re-implement if wanted |
| ws_merge | **done** | merged, 15 tests |
| ws_autoarch | **TODO** (nothing built) | **done** (7 tests; GP-BO beats random on synthetic fns; TinyLM search differences within noise) |
| ws_data | **partial** | **done** (11 tests, 38k-record benchmark, sample, doc; contamination misses word-substitution paraphrase; synthetic diversity low for tool_use/logic) |
| ws_bench | **done (fixtures only)** | 15 adapters, 30 tests, SWE-bench skipped (no docker) |
| ws_memory | **done** | **done** (store/conflict/guard + extras: graph, extractor, compression, procedural; graph adds no accuracy over store) |
| ws_routing | **done** | regex baseline evaluated (0.403); logreg 0.866 best |
| ws_gpu | **TODO** (nothing built) | **done** (12 tests, 18 configs; ESTIMATES only, nothing measured on GPU; param counts exact vs meta-device HF) |
| ws_infer | **partial** | **done** (26 tests, results JSON; CPU mechanics only, vLLM/SGLang configs never run) |
| ws_knowledge | **done** | 17 tests, 3-seed results + doc |
| ws_agents | **TODO** (nothing built) | **done** (23 tests, 5 seeds; mock noisy-oracle policies, ceiling effect; not real LLM agent capability) |
| ws_security | **partial** | **done** (25+9 stress tests, results JSON; fixed pipeline checkpoint crash-consistency; open: serve/auth._fails unbounded, no sandbox fs namespace, training-data poisoning experiment not run) |
| ws_mathaudit | **done** | our audit kept; second account's test-run saved as `*_testrun` |
| ws_review | **TODO** (nothing built) | **done** (survey + licence notes; citations/licences UNVERIFIED, web unreachable; verified_on untouched) |

(Superseded: see table above; integration at 527 tests pass, 9 skipped. ALL 18 WORKSTREAMS MERGED. Final regression: 539 passed, 9 skipped. Final report + roadmap: docs/FINAL_REPORT.md. Results DB: `python -m vincent.improve.resultsdb import`. No agents running. Remaining work = roadmap in FINAL_REPORT.md section 4 (needs human authorisation for GPU/paid use) and open defects in section 3.) Genuinely unfinished: ws_collab, ws_reasoning, ws_autoarch, ws_gpu, ws_agents, ws_review (from scratch); ws_data tests/experiment/doc; ws_infer results JSON; ws_security results + stress tests. Then: final regression, architecture comparison report, roadmap. All agents were stopped; none are running.

## 1. Where things are
- **Integration branch:** `claude/admiring-hypatia-iloc4j`: all completed, tested work lands here (merged from workstream branches).
- **Workstream backup branches:** `claude/wip-<agentid>` on GitHub (snapshots of each worktree; may be partial, see status table).
- **Local worktrees (ephemeral container):** `.claude/worktrees/agent-<agentid>` on branch `worktree-agent-<agentid>`.
- **Rules every workstream follows:** `docs/AGENT_BRIEF.md` (env `/opt/vvenv/bin/python`, CPU etiquette, file ownership, deliverables, honesty rules).

## 2. Completed work (on the integration branch)
Phases 1-8 of the original mission: audit (`docs/00_AUDIT_AND_PLAN.md`), API auth fixes, verifiers, eval lab, data factory, intelligence engine (routing, adaptive self-consistency, calibration, memory), training framework (SFT/LoRA/QLoRA/KD/DML/DPO/GRPO/RLVR/rejection sampling/merging/curriculum/HPO/resumable trainer/estimator/HF path), OpenAI-compatible serving, license gate, Databricks notebooks 00-09, CPU experiments E1-E13. Measured results: `docs/RESULTS.md`; math: `docs/CONCEPTS.md`; GPU plan: `docs/PLAN_7DAY_VINCENT1.md`, `docs/GPU_ESTIMATES.md`. Test suite: 170 passing before the parallel phase (`/opt/vvenv/bin/python -m pytest tests -q`).

## 3. Parallel workstreams (status)
Status values: `active` (agent running), `pending` (not resumed yet; partial WIP may exist), `merged` (integrated + tests pass), `partial` (some modules merged, deliverables missing, see notes).

| WS | Topic | Owned paths | Agent id | Backup branch | Status |
|---|---|---|---|---|---|
| ws_arch | Neural architecture prototypes | `vincent/research/arch/` | a936a05b636ffbcc9 | claude/wip-a936a05b636ffbcc9 | pending (partial backup, 27KB) |
| ws_collab | Collaborative learning | `vincent/research/collab/` | a1a84342e868a964b | claude/wip-a1a84342e868a964b | **done** (12 tests, 3 seeds; all methods null vs equal-compute baselines; correction rounds suggestive only) |
| ws_reasoning | ToT/GoT/MCTS/PRM | `vincent/reasoning/` | aaa9e2db4cf31b008 | none | **done** (7 tests; simulated generator; trained PRM near chance AUC 0.40-0.54; best-of-N ties/beats tree search when a goal test exists) |
| ws_algolab | IPO/ORPO/KTO/PPO/continual/active/... | `vincent/training/algolab/` | a50202e28e093b7e7 | claude/wip-a50202e28e093b7e7 | **merged** (code, 33 tests, experiment, results, doc; see 3b) |
| ws_improve | Compounding loop + results DB | `vincent/improve/` | a3a21d90b9c1c8fef | claude/wip-a3a21d90b9c1c8fef | **merged** (code, 21 tests, experiment, results, doc; negative result, see 3b) |
| ws_merge | Fisher/RegMean/merge search | `vincent/training/merge_lab/` | afd3e1f519d56ae17 | claude/wip-afd3e1f519d56ae17 | **merged** (re-implemented from scratch, 15 tests, experiment, results, doc; see 3b) |
| ws_autoarch | NAS/BO/PBT/Pareto | `vincent/research/autoarch/` | a656c5dd055e4e119 | none | **done** (7 tests; GP-BO beats random on synthetic fns; TinyLM search differences within noise) |
| ws_data | Scaled data factory + generators | `vincent/datafactory/scale/`, `generators/` | a47345007f4ae4d8a | claude/wip-a47345007f4ae4d8a | **done** (11 tests, 38k-record benchmark, sample, doc; contamination misses word-substitution paraphrase; synthetic diversity low for tool_use/logic) |
| ws_bench | Benchmark adapters (fixtures only) | `vincent/benchmarks/` | a89e1832622450386 | claude/wip-a89e1832622450386 | **merged** (15 adapters, fixtures only, 30 tests; SWE-bench skipped w/o docker) |
| ws_memory | Memory systems | `vincent/memory/` | a2b4a74811bd44aad | claude/wip-a2b4a74811bd44aad | **done** (store/conflict/guard + extras: graph, extractor, compression, procedural; graph adds no accuracy over store) |
| ws_routing | Routing + held-out dataset | `vincent/routing/`, `data/routing/` | a161cef14bfee50d0 | claude/wip-a161cef14bfee50d0 | pending (code fetched to a scratch tree, 405-row dataset not yet pushed; tests, experiment, doc missing) |
| ws_gpu | GPU estimates/configs | `vincent/training/gpu/`, `configs/gpu/` | a0bff975901f68193 | none | **done** (12 tests, 18 configs; ESTIMATES only, nothing measured on GPU; param counts exact vs meta-device HF) |
| ws_infer | Inference infra | `vincent/serve/infra/`, `configs/serve/` | a9a58fa493f47c547 | claude/wip-a9a58fa493f47c547 | **done** (26 tests, results JSON; CPU mechanics only, vLLM/SGLang configs never run) |
| ws_knowledge | Symbolic/scientific reasoning | `vincent/knowledge/` | a7375e8760c9f8f34 | claude/wip-a7375e8760c9f8f34 | stopped; backup @1c1487f (modules merged; tests/experiment/doc to verify) |
| ws_agents | Agent runtime + sim env | `vincent/agents/` | ae00bd2a40832a800 | none | **done** (23 tests, 5 seeds; mock noisy-oracle policies, ceiling effect; not real LLM agent capability) |
| ws_security | Security + stress tests | `vincent/security/`, `tests/stress/` | a3a6b520387a5e4d8 | claude/wip-a3a6b520387a5e4d8 (branch not found 404 on 2026-12-07) | **done** (25+9 stress tests, results JSON; fixed pipeline checkpoint crash-consistency; open: serve/auth._fails unbounded, no sandbox fs namespace, training-data poisoning experiment not run) |
| ws_mathaudit | Math correctness audit (may fix existing algos) | existing modules + `tests/test_ws_mathaudit.py` | acb9698be88762b55 | claude/wip-acb9698be88762b55 | **merged** (code + tests; doc/experiment/results still missing, see 3a) |
| ws_review | Research review + license verification | `docs/research/ws_review*.md`, `licenses.yaml` notes | a70c026718bd9605b | none | **done** (survey + licence notes; citations/licences UNVERIFIED, web unreachable; verified_on untouched) |

Full assignment text for each workstream is in the coordinator transcript; the essential spec is: implement in owned dir, tests in `tests/test_<ws>.py`, experiment `experiments/<ws>.py` -> `docs/results/<ws>.json`, doc `docs/research/<ws>.md` (math, results with >=3 seeds mean+-std, limitations, GPU migration).

### 3a. ws_mathaudit integration notes (2026-12-07)
Integrated from `claude/wip-acb9698be88762b55@722b447` onto the integration branch (commits 92f5479, 2d86e24, a39ffdc, 45df53b, 8fcd902, cdacf94). Files: `vincent/training/{hpo,trainer,algos,estimator,lora,tinylm}.py`, `vincent/datafactory/dedupe.py`, `vincent/engine/reasoning.py`, `tests/test_ws_mathaudit.py`. Note the first commit message (92f5479) says everything was integrated but it carried only `hpo.py`; the remaining files arrived in the later commits.
Fixes: GradScaler overflow path (`scaler.update()` on a non-finite grad norm), early-stop best-weight restore without `ckpt_dir` (`_best_mem`), HPO NaN trial never promoted, `generate` max_len overflow guard, `upcast` never downcasts fp64, LoRA estimator optimizer double count, MinHash 2^64 multiply-add-shift with xor-shift, Calibrator doc corrections, GRPO token-level normalisation documented, `fuse_adapters` scale caveat documented.
Known gaps: `docs/research/ws_mathaudit.md` and `experiments/ws_mathaudit.py` / `docs/results/ws_mathaudit.json` were NOT on the backup branch (code comments reference the doc). Still to write. Documented-not-fixed finding: MoE aux loss is averaged over padded positions, so the total MoE loss depends on padding (CE does not).

### 3b. Integration notes for ws_improve, ws_algolab, ws_merge, ws_memory (2026-12-07)
All CPU only, 3 seeds, mean +- sample std. Full write-ups are in `docs/research/<ws>.md`; raw numbers in `docs/results/<ws>.json`. Every pushed file was verified byte-identical to the tested local copy by comparing git blob SHAs (list the directory with `fields=["name","sha"]` and compare with `git hash-object`).

- **ws_improve** (engine, skills, stats, verifiers; tests `test_ws_improve.py`, `test_ws_improve_engine.py`, 21 pass). **Negative result.** The clean targeted candidate was rejected 12 of 12 times (it forgets mastered skills by 0.15 to 0.24). The whole +2.1 point macro gain over the uniform baseline (0.276 vs 0.254) comes from a candidate labelled sabotage (`sabotage_corrupted_labels`) passing the gate in 2 of 3 seeds. The gate rejected the forgetful sabotage (no replay, 5x lr) 12 of 12 and the systematic-bias sabotage 12 of 12, but does NOT catch symmetric label noise (it is an outcome test). The verifier layer rejects 100 percent of corrupted labels when not bypassed. The pooled-item bootstrap CI is optimistic (item noise only). Part B (`autoexp`, `trials`) was missing from the backup and not re-implemented. Next engine fixes: stronger replay (`replay_min_acc` had no effect in this run), mandatory verification precondition for promotion, 5+ seeds.
- **ws_algolab** (8 modules, `test_ws_algolab.py`, 33 pass). Preference methods (DPO, IPO, KTO, SimPO) were at or below plain SFT and DPO/KTO/SimPO fell below the starting model (likelihood displacement, untuned beta/lr). RL algorithms are indistinguishable and none beat the base (budget too small). Experience replay significantly reduces forgetting (bwt -0.135 vs -0.268, p=0.025); EWC does not. Curriculum equals random order; entropy active learning +4.3 points, p=0.055. Continual part sits near the accuracy floor.
- **ws_merge** (`merge_lab/{data,training,methods}.py`, `test_ws_merge.py`, 15 pass). Fisher merge, RegMean and dev-searched coefficients do not beat uniform task arithmetic (best +0.3 points, p=0.55); lambda=1 task arithmetic is much worse (-10 points). Specialist ceiling 0.417, base 0.316, uniform merge 0.335. The backup contained only a partial dir; methods were implemented from the module doc and verified by tests.
- **ws_memory** (`text.py`, `records.py`, `retrieval.py`, `test_ws_memory.py`, 16 pass). Bug found and fixed in the backup code: tombstoned documents could be returned by dense and hybrid search when `k` exceeded the number of live documents (dense sentinel score -1 was not filtered). Regression test added. `vincent.engine.embed.HashEmbedder` is a real dependency (already on the branch). `records.py` mentions `security.WriteGuard`, which does not exist yet.

## 4. How to resume a workstream (without the original agent)
```bash
git fetch origin claude/wip-<agentid> claude/admiring-hypatia-iloc4j
git checkout -b ws-resume origin/claude/wip-<agentid>      # or origin/claude/admiring-hypatia-iloc4j if no backup
# read docs/AGENT_BRIEF.md + the WS row above; finish code/tests/experiment/doc
/opt/vvenv/bin/python -m pytest tests/test_<ws>.py -q
```
## 5. How to integrate
```bash
git checkout claude/admiring-hypatia-iloc4j
git merge --no-ff ws-resume            # owned paths are disjoint; conflicts should be rare
/opt/vvenv/bin/python -m pytest tests -q -x
git push origin claude/admiring-hypatia-iloc4j
```
Then update the status table above and `docs/RESULTS.md`.

No-clone variant (used in the 2026-12-07 recovery session, GitHub connector only): fetch files from the backup branch, run the workstream tests in a scratch venv with only the needed modules plus stubs, then `push_files` the verified files to the integration branch. The connector's token cannot open pull requests (403), so integration is by direct push to the integration branch only, never `main`.

Lessons for the no-clone variant:
- `get_file_contents` on a single file returns the content twice (a text copy and a JSON copy), which doubles token cost. Prefer listing with `fields` to get names, sizes and SHAs, and fetch single files only when you must read them.
- The signed `download_url` values from a directory listing may stop working (404) minutes later, so do not rely on `curl` of those URLs.
- Retyping data files into `push_files` can introduce transcription errors (one p-value was mistyped in `ws_algolab.json` and caught only by the SHA comparison). Always verify SHAs after a push.
- Teacher-forced accuracy equals greedy exact match in the arithmetic tasks (unit-tested), but float noise makes an exact 1e-9 equality flag false; compare to 1e-6.

## 6. Remaining coordinator tasks (after all workstreams merge)
1. Run `vincent/improve/resultsdb.py` importer over `docs/results/*.json` -> experiment results DB.
2. Architecture comparison report, consolidated docs, prioritized roadmap based on measured results.
3. Final full regression run; record counts here.
4. Write the missing ws_mathaudit deliverables (research doc, experiment, results JSON).
5. Finish ws_memory (store, consolidation, conflict resolution, security guard, experiment, doc), ws_routing, ws_bench, ws_arch, ws_data, ws_knowledge, ws_infer, ws_collab; implement ws_reasoning, ws_autoarch, ws_gpu, ws_agents, ws_security, ws_review (no backups exist).

## 7. Test log
| Date | Branch@commit | Result |
|---|---|---|
| 2026-12-07 | claude/admiring-hypatia-iloc4j@e811974 | 170 passed |
| 2026-12-07 | scratch reconstruction of cdacf94 sources (torch 2.15 CPU, scipy, sympy) | `tests/test_ws_mathaudit.py`: 32 passed, 1 warning (float() on a requires_grad tensor in `dml_loss`). Only the audited modules were present; `vincent.verifiers` and `vincent.evalab.tasks` were stubbed. |
| 2026-12-07 | scratch trees with the real training dependencies (torch CPU) | `test_ws_improve.py` + `test_ws_improve_engine.py`: 21 passed. `test_ws_algolab.py`: 33 passed. `test_ws_merge.py`: 15 passed. `test_ws_memory.py`: 16 passed. |
| 2026-12-07 | claude/admiring-hypatia-iloc4j (full suite) | NOT yet run on a complete checkout of the integration branch. |


## Latest state reconciliation — 2026-12-21

- Experiment 2,047 was not lost: run [50714713222](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50714713222) wrote it to the authoritative `research/vincent-public-evolution-state/research_state/public_evolution.json` before the Contents API returned an ambiguous 502. Run [50716064110](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50716064110) verified the recovery/retry code with 13/13 evolution tests and 1/1 feedback contract test; no cycle ran.
- Read-only reconciliation on 2026-12-21 found the later public state at 2,088 total trials, including run [50721607681](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50721607681) (12 trials, success). The exact current state blob SHA is `0c5a408b3561c4b8315b72445ca183d5cca74528`. Issue [#17](https://github.com/ahmednabeelshah/vincent-ai/issues/17) agrees on run ID, total, 8 accepted proxy candidates, and current native summary.
- The 2,088 / 8 / optimizer steps 40,870,800 / 41,851,699,200 examples seen values describe public synthetic proxy research. The separate native evaluation is still 39/64, with 8/32 pairs both-correct and no promoted checkpoint. No native learning gain has been established.
- Next action: keep native experiments/checkpoints untouched. If adding science diagnostics, do so first in isolated synthetic/proxy contract tests and update evidence only after exact-run verification. The ambiguous-502 fix is already implemented and tested; do not rerun trial 2,047.


## Active public cycle — read-only status 2026-12-21

- Latest public state branch commit: `0b2425fed0e27e52e65d3503e26e3e7d1b5e4576`; state blob: `0c5a408b3561c4b8315b72445ca183d5cca74528`. Snapshot: 2,088 synthetic trials, 8 accepted proxy candidates, 40,870,800 optimizer steps, 41,851,699,200 example exposures. Issue #17 says campaign not finished.
- Existing workflow run [50721607681](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50721607681) was observed in progress in the bounded public campaign step. Preserve it. No cancel/rerun or state-branch mutation was made.
- Native evaluation remains 39/64 with 8/32 pairs both-correct and no promoted checkpoint. The current public synthetic count is not native learning evidence.


## Latest public research checkpoint — 2026-12-21

- The prior bounded public cycle 50719841400 completed successfully. Current state branch tip: `0b2425fed0e27e52e65d3503e26e3e7d1b5e4576`; current state blob: `0c5a408b3561c4b8315b72445ca183d5cca74528`; total 2,088 synthetic experiments, 8 accepted proxies, 40,870,800 optimizer steps, 41,851,699,200 examples seen.
- Issue #17 now identifies active run 50721607681 (run 238) with `campaign_finished=true`; job 156514930473 is in the public research step. Preserve it. This is public synthetic proxy research, not native intelligence evidence.
- Native summary remains 39/64, 8/32 both-correct pairs, no promoted checkpoint. No native improvement is established.


## Last read-only checkpoint — 2026-12-21

- Active public run 50721607681 advanced the state branch to commit `0b2425fed0e27e52e65d3503e26e3e7d1b5e4576`; file blob `0c5a408b3561c4b8315b72445ca183d5cca74528`; 2,088 public synthetic experiments. Issue #17 confirms run 238, 40,870,800 optimizer steps, 41,851,699,200 examples, `campaign_finished=true`. Workflow cycle job 156514930473 remains in progress; leave it alone.
- Native evaluation remains 39/64, 8/32 pairs both-correct, and no checkpoint promotion. This public state does not provide native learning evidence.


## Latest read-only state confirmation

- State branch commit `0b2425fed0e27e52e65d3503e26e3e7d1b5e4576`; public state blob `0c5a408b3561c4b8315b72445ca183d5cca74528`; total 2,088 public synthetic trials, 40,870,800 optimizer steps, 41,851,699,200 examples. Issue #17 reports the same run 238 / workflow 50721607681 and `campaign_finished=true`.
- Workflow 50721607681 completed successfully. Do not rerun. Native evaluation is still 39/64; no checkpoint promoted or native improvement demonstrated.


## Experiment 2,047 and completed run 238 reconciliation

- Historical state commit `cb598377a471e56502ab38e4422c5c5cbe5d99c7` records `total=2047`; exact blob SHA `147c1475191f9d5e3ff8685c31439a1e4f26b9d5`. Its commit message is `Public neural research: 2047 trials, run 232`, confirming experiment 2,047 was persisted before the ambiguous HTTP 502 in workflow 50714713222. Do not rerun it.
- Public run 50721607681 / run 238 is now terminal success. Latest state branch commit `0b2425fed0e27e52e65d3503e26e3e7d1b5e4576`, blob `0c5a408b3561c4b8315b72445ca183d5cca74528`, total 2,088, campaign finished, 40,870,800 optimizer steps and 41,851,699,200 examples. Issue #17 matches. These remain proxy results.
- Native evaluation remains 39/64, 8/32 both-correct, no checkpoint promoted. No measurable native learning gain has been established.
