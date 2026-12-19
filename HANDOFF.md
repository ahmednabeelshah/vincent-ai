## External smoke verification — 2026-12-19 IST

- GitHub Actions run **#58 / 50503874511** passed: **13/13** contract tests.
- External HTTPS `GET /health`: **200**, valid JSON, service `vincent-task-controller`, status `ready`.
- External MCP `POST /mcp` `initialize`: **200**; JSON-RPC response ID, protocol version `2025-11-25`, and server name all validated.
- External unauthenticated `tools/list`: **401 unauthorized**, confirming tool calls remain protected after public initialization.
- The prior external 403 was avoided by using curl with a browser-like User-Agent; the health check now passes from GitHub-hosted runners. The precise reason the earlier Python urllib request was blocked is not conclusively established.
- This is a protocol/auth-boundary smoke test, **not** an authenticated agent login. Auth0 API registration/client grants and per-agent authenticated tool calls remain pending.
- A subsequent run **#60 / 50503916971** was queued after the GitHub fallback docs update; inspect its result before finalizing the branch state.

## Task Controller Worker deployment — 2026-12-19 IST

- Deployed the reviewed branch source to `vincent-task-controller` only. Cloudflare upload succeeded at 2026-12-19T15:16:33.869582Z; deployed version `83cf9e7a-d96e-44b8-a709-0e53a39e7f6b` is serving 100% under deployment `2ab3c6b6-1cdd-49bf-8162-03f520315c7e`.
- Preserved the dedicated D1 binding, standard usage model, compatibility date, logs enabled and traces disabled. No Auth0 task audience/client mapping was configured, so the deployed Worker remains in legacy bearer mode for tool calls; all five previously exposed bearer tokens are revoked. Unauthenticated `initialize` now works for protocol negotiation; authenticated tool access remains unavailable until Auth0 setup.
- This is an isolated Task Controller deployment. Vincent General MCP, Databricks, scheduler, Vercel, Rupaiyya, production routes and paid compute were not changed.
- A push-triggered contract + external smoke workflow should now run against the deployed version. Confirm Cloudflare request logs and a workflow result before marking external health/MCP initialize verification complete.

## Latest Task Controller state — 2026-12-19 IST

- D1 rotation independently rechecked: zero of the five old token hashes match any agent row; five enabled agents still have five unique 64-character SHA-256 hashes. Replacement bearer plaintext was not retained or shared. Do not re-enable the previous hashes.
- Branch source includes Auth0 JWT/JWKS validation, per-client agent mapping, exact resource audience, token scope ∩ D1 scope enforcement, protected-resource metadata and 401 OAuth challenge. Syntax-only parse checks passed for `index.js` and the test file. No real Auth0 token test or Node test suite run has occurred.
- Added `docs/VINCENT_TASK_CONTROLLER_AUTH0_SETUP.md` with the new API identifier, scope matrix, client-ID mapping, callback URIs and owner checklist. README includes Claude and Antigravity connection steps.
- Free Gemini CLI service was retired for individual/free users on 2026-06-18; use Antigravity CLI/App for the Google free-tier path. Antigravity supports remote Streamable HTTP and OAuth 2.0 PKCE; its configuration uses `serverUrl`.
- GitHub fallback issue template and manual reporting protocol are available. It remains separate from D1 and is not an atomic or fully synchronized queue.
- Live Task Controller Worker is still deployed at version `c3e178c7-eaba-4d45-b968-5837678b4e4a`; no Worker deployment was made. It does not yet have the branch's unauthenticated initialize or Auth0 verifier code. No Auth0 environment bindings have been added.
- The external health/MCP smoke workflow uses curl with a browser-like User-Agent and checks health, initialize and unauthorized tool access. No new Actions run is visible through the available GitHub interface. The workflow file is absent from `main`, so manual dispatch is not available from the default branch; external HTTP health and MCP handshake remain unverified. Do not mark them passed.
- Owner must complete Auth0 API registration and distinct client grants, then the reviewed branch can be deployed to the Task Controller only. A user-authenticated push to this branch is needed to trigger its push workflow; do not change Vincent General MCP or merge main.

## Task Controller OAuth and verification source update — 2026-12-19 IST

- Added branch-only Auth0 authentication in `cloudflare/vincent-task-controller/src/index.js`: RS256/JWKS signature validation; exact issuer, subject, separate audience and `azp/client_id` mapping; expiry/not-before checks; per-agent token scope intersection with D1 scopes; protected-resource metadata; OAuth `WWW-Authenticate` challenge. When Auth0 env is configured, the Worker rejects the legacy bearer mode. Required non-secret Worker vars: `AUTH0_TASK_AUDIENCE`, `AUTH0_TASK_CLIENTS` (JSON client-ID → agent-ID map), reusing existing `AUTH0_ISSUER` and `AUTH0_ALLOWED_SUB`.
- Auth0 code is source-only and untested against a real Auth0 token. The live Task Controller Worker has not been deployed with this source and has no Task Controller Auth0 bindings. The Auth0 API resource, scopes and distinct per-agent client grants remain owner-side configuration; no Auth0 Management API connector is available.
- Source branch now permits unauthenticated MCP `initialize` only; tool calls remain authenticated. Live deployment still has the previous authentication-before-initialize code.
- Workflow includes a browser-like User-Agent HTTPS health test, external MCP initialize test and unauthenticated tool-denial test. No new workflow run was observed through the available GitHub interface; do not claim external health or handshake success. The prior Python urllib request received HTTP 403; cause remains unknown.
- Added Auth0 contract assertions to the test file, but the latest test suite has not been executed after these changes. A user-authenticated push to this branch is required to trigger the push workflow after the Worker deployment is updated; the GitHub connector commits have not produced a visible run.
- Google ended free Gemini CLI request service on 2026-06-18; the supported free-tier successor is Antigravity CLI, which supports remote Streamable HTTP MCP and OAuth 2.0 PKCE/DCR/CIMD. Update free Gemini instructions to Antigravity rather than the retired Gemini CLI flow.

## Vincent Task Controller integration follow-up — 2026-12-19 IST

Branch: `research/vincent-central-task-controller-20261219`. No merge to main.

- **Credential rotation:** all five enabled D1 agent rows (`coordinator`, `claude`, `gemini`, `chatgpt_free`, `muse`) received new independently generated 256-bit bearer secrets; only SHA-256 hashes were written to D1. Readback verified five enabled agents, five unique 64-character hashes. Previously exposed tokens are invalid. Replacement plaintext values were not retained or disclosed; the bearer path is therefore not available to clients pending Auth0 cutover. Do not attempt to restore old hashes.
- **Auth0 reuse:** inspected deployed `vincent-general-mcp` settings and source. Its existing tenant issuer, allowed owner subject, OAuth client IDs, RS256/JWKS verification and exact audience/scope checks provide the pattern. Task Controller has no Auth0 bindings/secrets yet. Auth0 API audience/client grants cannot be created because no Auth0 Management API connection is available. Owner must register separate API identifier `https://vincent-task-controller.shahnabeel9210.workers.dev/mcp`, define scopes, create/authorize distinct per-agent OAuth clients, and provide public client IDs. Do not modify Vincent General MCP.
- **GitHub fallback:** added `.github/ISSUE_TEMPLATE/vincent-task.md` and `docs/VINCENT_TASK_CONTROLLER_GITHUB_FALLBACK.md`. Issues are a separate manual queue; not synchronized with D1 and do not enforce atomic claims, dedupe, dependency gates or the global five-active cap.
- **MCP handshake:** source now permits unauthenticated `initialize` only; all tool operations remain behind bearer authentication. The isolated workflow now tests external HTTPS health with a browser-like User-Agent, MCP initialize and unauthenticated `tools/list` denial. The previous probe used Python urllib's default User-Agent and received HTTP 403; the cause is not confirmed. Whether the browser-like User-Agent resolves it remains pending a new Actions run. No live external handshake result is claimed yet.
- **Client status:** Claude remote MCP and Gemini CLI support remote Streamable HTTP; actual authenticated connectors are not configured/tested. ChatGPT Free has no direct custom MCP server connection; use GitHub fallback if repository access exists. Muse runtime remains unavailable for verification; use GitHub fallback if repository access exists.
- **Isolation:** no Cloudflare deployment made in this follow-up; Task Controller deployed version remains the prior version. No changes to General MCP, Databricks, scheduler, Vercel, Rupaiyya, production routes or paid resources.

Latest follow-up commits: `f36d34f` (health test revision), `c413eff` (initialize boundary), `01673ff` (external MCP smoke), `e941353` (README), `0191bf1` / `2bef233` (tests), `1e3fd3b` (AGENTS policy). Verify the actual branch HEAD and latest workflow result before further action.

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

## Muse cross-system integration — 2026-12-19 IST

Isolated branch `research/muse-cross-system-integration` from main `09b4dd1`. Recovered heads: Claude unified `a9b35c2`, native `11b6371`, Codex adaptive `e15b418`, Gemini recursive `cb52f2e`. Implemented dependency-free `vincent/cross_system/` (config/conflict detection, tensor-shape contract, routing, alignment, verified learning/self-correction/curation, recursive/adaptive reasoning, checkpoint-manifest compatibility, consolidated ablation + compute-matched validation with automatic regression rejection), 24 contract tests in `tests/test_cross_system_integration.py`, deterministic synthetic screen `experiments/cross_system_screen.py`, receipt `docs/research/muse_cross_system_receipt.json`, docs `docs/research/muse_cross_system_integration.md`, and free-CPU workflow parked at `configs/workflows/muse-cross-system-integration.yml` (GitHub App token lacks workflow scope: 403 on `.github/workflows/`; copy it into `.github/workflows/` to activate CI; no Actions result claimed yet). All mechanisms disabled by default with exact baseline parity; recursive/adaptive require explicit experimental acknowledgement (rejected under matched compute on the Gemini branch). Native invariants preserved (617,426,443 parameters, 27 banks, 56 blocks, 29 datasets); parent checkpoint and optimizer continuity untouched; no Databricks, GPU, paid compute, scheduler, merge, deployment or promotion. Unresolved: divergent native/Gemini base not on main, torch binding to actual VincentNativeLM not done, alignment anchor provenance, retention-vs-acquisition tradeoff. Synthetic results are compatibility evidence only, not actual 617M improvement.

## Muse cross-system Phase 2 — 2026-12-19 IST

Continued `research/muse-cross-system-integration` from `952083b`. Implemented all 10 review corrections: measured compute matching (CPU/wall/ops, budget consumption verified), strict bank/dimension validation, per-seed superiority over original + compute-matched baselines, byte-level checkpoint/optimizer integrity with Adam continuity proof, Claude/Codex/Gemini adapters binding actual module signatures (modules absent in this tree; `AdapterUnavailable` with provenance, delegation proven by contract tests), learned second-moment router with no privileged domain input, 21 adversarial/regression tests (45 total passing locally), independent held-out gate, and source-pinned 617M diagnostic (`notebooks/research/cpu_muse_cross_system_617m_diagnostic.py`, pins in `configs/muse_cross_system_617m_diagnostic.json`, self-test passing, NOT submitted). Measured synthetic outcome: routing alone 0.8442 vs baseline 0.8350 but rejected 2/3 seeds on retention; combined 0.8408 at 118,440 ops vs matched 0.8335, rejected all seeds on retention and held-out (1/3). No efficiency/intelligence claim. Blockers unchanged: GitHub Actions workflow scope 403 (workflow parked in `configs/workflows/`, updated for Phase 2); adapter execution requires branch reconciliation; native diagnostic requires subsequent owner-authorized Databricks execution. No merge, deployment, promotion, GPU, paid compute or scheduler change.

## Muse cross-system Phase 3 — 2026-12-19 IST

Continued from `8f6e1a8`. Vendored 19 actual implementation files (Claude unified/learning_core/adaptive_repair, Codex codex_adaptive, Gemini recursive_adaptive, native architecture/tokenizer/alignment) under `vincent/cross_system/vendor/` with source lock `configs/cross_system_source_lock.json`; adapters bind actual modules; mock/signature-only tests removed. Local: 49 tests, 47 passed, 2 torch tests skipped (torch absent locally, no heavy local execution); Claude/Gemini real-module tests pass. CI workflow parked updated to install pinned torch==2.5.1+cpu and run real-module tests; activation remains the exact one-file owner copy documented in `docs/research/muse_cross_system_owner_activation.md` (existing workflows investigated, none reusable compatibly). Hypotheses: H1 calibrated routing accepted 2/3 seeds, H2 verified-only anchors rejected all, H3 combined+calibrated accepted 2/3; no arm accepted overall, retention seed 261219 remains the blocker. Memory/CPU/wall/ops recorded; early rejection added. Diagnostic binds actual VincentNativeLM, MCP V2 artifact manifest prepared; nothing submitted, merged, deployed or promoted.

## Muse cross-system Phase 4 — 2026-12-19 IST

Continued from `da923cb`. Resolved review defects: actual read-only 617M parent loading via custody `load_vincent_checkpoint`, measured (not constant) parameters/banks/blocks/datasets, actual-parent disabled bitwise parity, checkpoint/optimizer/RNG before-after integrity, CPU-only + admission enforcement, pinned complete dependency closure without `--no-deps` (`experiments/cross_system_requirements.lock`, incl. safetensors), no silent native-construction skipping, diagnostic nonzero exit on verification failure (tested), vendored-source reconstruction verification (`experiments/verify_vendored_sources.py`, passing), corrected workflow + refreshed MCP V2 bundle with exact hashes. Local: 52 tests, 50 passed, 2 torch awaiting CI. Implemented vs executed: actual-parent load/parity/integrity and CI torch tests are implemented but NOT yet executed — they require owner workflow activation and authorized Databricks custody environment. No synthetic experiments, submission, merge, deployment or promotion.


## Independent audit — 2026-12-19

Read docs/research/independent_integration_audit.md and configs/independent_integration_source_comparison.json. Native inventory run 923476147549780 shows exact 617,426,443 semantic coefficients (73,586,059 registered FP32 + 543,840,384 frozen INT8), not 73M total. Full-graph train-only run 815314181418037 eight steps, two-step parity, no acceptance/candidate. Repaired adapter, checkpoint interchange and native hold; CI first failure 50493521420 corrected at f5559eb8465f38572e7e5e73d6035a47b7b6a959. Reconnect MCP read scope if available; no native submission, merge, production or authorization changes. Preserve agent branches. Follow final receipt in audit report; CI success is not native validation.


## Independent integration audit — final verified handoff (2026-12-19 19:50 IST)

- Isolated branch: `research/independent-integration-audit-20261219`; base `main@09b4dd1f2e15730c36f46c00bb5d44a8cecd7c0f`; no merge.
- Latest tested code head: `8bf4cdfb33165c62b1d76083c3c7a349bc3e12ab`.
- Public CPU CI run **50494047752**: SUCCESS; **69 passed, 0 failed, 0 skipped**; artifact `independent-integration-tests`, SHA-256 `ef2f593125561e046b12ee0538f10c964e705a7af4b4a433d09f274e01bfb896`.
- Audit report updated in commit `418812b75f4b6cd216f6652de07d782b67f20bfc`; it records current Claude/Gemini source-head comparisons and read-only Databricks capability status.
- Parameter inventory: 617,426,443 semantic coefficients = 73,586,059 registered FP32 + 543,840,384 frozen INT8; quantization scales excluded. This is inventory, not trainable count or evidence all coefficients were optimized. Existing eight-step native train-only receipt updated 5/13 fit, 2/9 calibration, 0/2 generated exact answers before/after; no acceptance, candidate or promotion.
- Databricks OAuth/read-only status probe now succeeds. Native standing policy is still invalid and six attestations are missing; no workload was registered or submitted. Free CPU route `research-cpu-v1` is distinct from generic `research-v1`. Do not infer execution authorization from read capability.
- Cloudflare connector authenticated; no deployed Worker inspected or modified. No authorization, scheduler, live service, deployment, or production change.
- Keep Claude/Codex/Gemini/Muse source branches read-only. Do not merge, deploy, submit Databricks, access private checkpoint bytes from public CI, repeat the completed native diagnostic, or promote a model.


- Parameter-count qualification: immutable inventory receipt records `trainable_params=null`; 73,586,059 is verified registered FP32 elements, not an explicit trainable count in that receipt. The 543,840,384 INT8 semantic elements are frozen buffers in the parent loader; 177,957 scales are metadata. The separate eight-step expanded-graph receipt reports all 520 tensors changed, but does not establish an inventory-time trainable count or an intelligence gain.





## Vincent Central Task Controller — final implementation handoff (2026-12-19)

- Isolated branch: `research/vincent-central-task-controller-20261219`; last comparison: **50 ahead, 0 behind main**. No main merge.
- Source: `cloudflare/vincent-task-controller/` (Worker, shared task contracts module, D1 schema, Wrangler config, README, executable SQLite tests).
- Dedicated D1: `vincent-task-controller`, UUID `65518836-e49f-4269-b0ec-de940f379fba`, APAC primary, read replication disabled, five agent rows, five application tables, 90,112 bytes. D1 stores only SHA-256 token hashes, scopes and complete per-agent instructions.
- Dedicated Worker: `vincent-task-controller`; MCP endpoint `https://vincent-task-controller.shahnabeel9210.workers.dev/mcp`; health route `/health`; workers.dev enabled; previews disabled. Latest deployed version `c3e178c7-eaba-4d45-b968-5837678b4e4a` serves at 100%; usage model `standard`; only binding is D1 `DB`.
- Cloudflare architecture inspection confirms no service binding, cron schedule, Databricks connection, or integration with General MCP, scheduler, or Rupaiyya.
- Agent identities: `coordinator`, `claude`, `gemini`, `chatgpt_free`, `muse`. Unique 256-bit bearer tokens; only SHA-256 hashes stored in D1. Plaintext tokens were delivered only to the owner in the current chat, never committed.
- MCP tools: `vincent_instructions`, `task_assign`, `task_list`, `task_get`, `task_claim`, `task_progress`, `task_complete`, `task_verify`.
- Invariants: coordinator-only assignment; unique dedupe key; atomic conditional D1 claim; five active claims maximum; dependency unlock only after verified parents; self-verification blocked; durable task events/handoffs for assignment, claim, progress, completion and verification. Completion handoff routes to coordinator.
- GitHub Actions run **50502152923** succeeded on Node 22 CPU runner after the shared-contract module refactor. It executed **8 SQLite-backed regression tests** covering schema, dedupe, five-task claim cap, dependency gating/unlock, independent verification, scopes and handoff persistence. URL: https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50502152923
- Earlier live health smoke run **50501485671** failed in the network step; GitHub's available run interface did not expose the failure detail. Cloudflare configuration inspection verifies the deployed version and workers.dev route, but a successful HTTP health response and authenticated MCP initialize/tools/call handshake remain unverified. The non-deterministic external smoke step was removed from canonical CI. Do not claim end-to-end endpoint health or agent handshakes.
- Client support: Claude remote custom connectors are available on Free and accept fixed bearer/API-key headers (Free limit: one custom connector); Gemini CLI supports Streamable HTTP and custom headers. Muse support is conditional on its actual runtime supporting Streamable HTTP and custom Authorization headers. ChatGPT Free has no direct custom MCP connection in the ChatGPT web app; authenticated ChatGPT custom MCP requires OAuth 2.1 and does not accept fixed customer bearer/API keys. The `chatgpt_free` token is usable only from another bearer-capable MCP host (e.g. Codex), not the ChatGPT Free web app.
- Owner intervention needed only for direct ChatGPT integration (eligible Business/Enterprise/Edu workspace plus OAuth 2.1 provider/adapter) and Muse runtime configuration or confirmation of Streamable HTTP/custom-header support.
- Free-tier qualification: D1 is free-available and currently about 90 KB; Worker uses the standard usage model. Cloudflare account plan/billing usage was not visible through the available read surface, so account-level zero-billing cannot be guaranteed. No paid plan change, GPU, Databricks job, production service change, checkpoint mutation or main merge was initiated.
- Setup instructions and per-client recipes are in `cloudflare/vincent-task-controller/README.md`. Every agent's first command is `vincent_instructions`. Never place bearer tokens in prompts, source control, issue comments or logs.
