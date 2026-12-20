
## Vincent Qwen Studio autonomous coding MVP — 2026-12-20

**Branch:** feature/vincent-qwen-studio-20261220  
**Pre-work verified HEAD:** 244ece76f94ff335820e32a5778d512e360ac8ce  
**Pre-work CI:** run 50585396791 — success (17 tests, Next.js production build and Wrangler dry-run).

### Implementation scope

The isolated Studio now contains a coding executor and a GitHub Actions worker contract in addition to the existing Qwen/Drive/security foundation:
- Authenticated Studio task submission, task list/detail, polling, pause/resume/cancel, progress events, diffs, test receipts and explicit branch publication approval.
- Durable Object idempotent queue, serialized task leases, heartbeats, attempt limits, progress history, checkpoint persistence, cancellation and awaiting_approval gate.
- Qwen-only model call through the controller endpoint; provider calls require both ALLOW_INFERENCE=true and QWEN_ACCOUNT_ZERO_COST_CONFIRMED=true and a provider response with exact model identity and numeric cost 0.
- Bounded edit manifest: safe relative paths, no symlinks/protected deployment/credential/CI/lockfile paths, maximum 24 files, 128 KiB per file, 256 KiB source context and 512 KiB edit/diff/checkpoint total.
- Only allowlisted test commands. The worker creates a disposable test copy without .git, CI workflow files, environment/credential/key paths or symlinks, runs commands as nobody with a minimal environment, discards that copy and reapplies only the validated edit manifest. It runs at most two Qwen repairs.
- If a worker restarts, it may restore a validated checkpoint only when repository, base branch, pinned base SHA and task branch still match, and it reruns tests before approval.
- A one-use HMAC approval binds owner/task/repository/branch/base SHA/checkpoint hash. Publishing rechecks task ownership, public repository visibility, passing test receipt, unchanged base SHA and absence of the target branch; the only GitHub write is a commit and new studio/<task-id> branch. No merge or PR merge is exposed.

### Activation blockers — intentionally not bypassed

- Dedicated Supabase project does not exist; the existing Rupaiyya project must not be reused. The migration is prepared only and has not been applied.
- Cloudflare Worker/Durable Object deployment and free-plan pricing/limits have not been independently verified; no deployment was attempted.
- Missing Worker bindings/config: STUDIO_STATE, SUPABASE_URL, SUPABASE_PUBLISHABLE_KEY, ALLOWED_REPOSITORIES, ALLOWED_ORIGIN.
- Missing Worker secrets: STUDIO_CONTROLLER_SECRET, APPROVAL_HMAC_SECRET, GITHUB_WRITE_TOKEN, GITHUB_DISPATCH_TOKEN; these have not been created or exposed.
- The worker workflow file is branch-only. GitHub workflow dispatch requires the workflow to exist on the default branch. No main commit was made. Once separately registered, workflow checkout is pinned to this feature branch.
- Missing Actions secret/variable: STUDIO_CONTROLLER_SECRET and VINCENT_STUDIO_API_URL.
- Qwen account-level zero-cost pricing/limits have not been verified; no OpenRouter request/live model response was made and inference remains disabled.
- Google Drive OAuth/encryption/folder configuration is absent and the integration remains inactive.
- No live task was dispatched, no public target repo was cloned/tested, no real approval token or GitHub write was executed, and no deployment was performed.

### Resume and verification

Read AGENTS.md, vincent-qwen-studio/README.md, SECURITY.md and INTEGRATIONS.md before continuing. The CI acceptance job performs npm ci --ignore-scripts, blocking production and full-tree high/critical npm audit, source syntax checks, npm test, npm run build and Wrangler dry-run. It does not deploy. Package-lock bootstrap must be committed after CI generates it, then CI must consume the committed lockfile without regenerating it.

Latest branch push and CI evidence is recorded in the 2026-12-20 final verification update below. Never label the system production-ready until a real authorized Qwen coding loop, isolated test receipt, checkpoint resume and separately approved GitHub branch publication have been exercised.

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

## Final hardening before reproducible lockfile bootstrap — 2026-12-20

- The test runner uses a disposable directory directly under the OS temporary directory, separate from the private-mode repository checkout root. It no longer changes the checkout parent permissions to expose the disposable workspace. The original checkout and its .git directory remain inaccessible to the unprivileged test account.
- Disposable test-copy filtering also excludes SSH key filenames and sensitive credential/config directories. The test workspace is removed after the command run.
- Publication now requires at least one recognized test command (npm test, node --test, pytest, Go test or Cargo test). A build/lint-only plan is not a test receipt and cannot reach awaiting_approval.
- CI run 50588448503 on commit cb6b7f447ddde35e1f678987c841677cbfdc7f8b passed 36/36 tests, blocking production and full-tree dependency audits, Next.js production build and Wrangler dry-run. The CI-generated package-lock artifact was validated by npm ci. The current CI workflow commits the generated lockfile only after all checks pass; the workflow gives the token contents:write scope, persists no checkout credential, and exposes GITHUB_TOKEN only in the final lockfile-commit step. The commit is restricted to vincent-qwen-studio/package-lock.json on this feature branch.
- A post-lockfile push is generated using GITHUB_TOKEN, so GitHub does not automatically start another push workflow for that commit. The recorded passing run validates the exact generated lockfile in the workspace before its commit; do not imply that a follow-on workflow ran on the bot-created lockfile commit unless an actual receipt is observed.


## Final verification update — 2026-12-20

- Feature branch HEAD after lockfile commit: df84fc49e86ba0db3168eb385364aaff90861f25.
- CI run 50588889484 completed SUCCESS on implementation commit 641f0c372384c6643d2ed35a8d618beb2009f487. Job 156098174571 passed all 37/37 tests, source syntax checks, production and full-tree high/critical dependency audits (both reported 0 advisories), Next.js production build and Wrangler dry-run.
- The same CI job generated package-lock.json, ran npm ci against it, and committed it as df84fc49e86ba0db3168eb385364aaff90861f25 using its narrowly scoped GITHUB_TOKEN lockfile commit step. The subsequent bot push does not trigger a new push workflow, so do not describe run 50588889484 as a status check on df84fc49; it validates the exact generated lockfile in the job workspace before the lockfile commit.
- Current lockfile root pins: Next.js 15.5.31, React/React DOM 19.1.1 and Wrangler 4.176.0; PostCSS override remains 8.5.35. Verify changes through CI's blocking npm audit on future dependency updates.
- This remains a mocked coding-loop MVP. No live provider call, public target-repository worker execution, real approval/publish transaction, Supabase project activation, Cloudflare deployment or Drive OAuth activation occurred. Production readiness is not established.
- Main branch and production Vincent/Rupaiyya assets remain untouched. No merge was performed.
## Final exact-head verification and live-operation gate — 2026-12-20

- Current feature branch HEAD at verification: `ff9c4bac676de917bf2fb2d8baf3ae1f9379b05e`.
- Exact-head CI run `50589145834`, job `156098972173`, completed SUCCESS. Verified: Node 22, `npm ci` (107 packages audited; 0 vulnerabilities), blocking production and all-scope `npm audit` (0 high / 0 critical; output reported 0 vulnerabilities), `npm test` (37 passed / 0 failed), Next.js production build and Wrangler dry-run (70.18 KiB upload estimate; `STUDIO_STATE` Durable Object binding in dry-run only). The package-lock file was already current in this exact-head run; no lockfile mutation was made by the job.
- Test #3 explicitly reports an end-to-end MOCK lifecycle (analysis, isolated branch, proposed edits, bounded repair, tests and approval gate). It is not evidence of real Qwen inference or execution against a user-selected repository.
- The current session's Supabase project inventory contains only `Rupaiyya`; there is no dedicated Vincent Studio project. Do not use or migrate Rupaiyya. Cloudflare's read-only Worker lookup found no accessible `vincent-qwen-studio-api`; no Worker or Durable Object was deployed.
- The coding-worker workflow remains only on this feature branch. GitHub dispatch requires workflow registration on the default branch; that requires explicit owner approval to change main. Do not merge, dispatch or deploy without that approval.
- Still unconfigured/unverified: dedicated free Supabase project, Cloudflare free-tier/DO cost and bindings, controller and HMAC secrets, scoped GitHub dispatch/write credentials, target-repository allowlist and public test repository, Qwen provider credentials and enforceable account-level zero-cost limits, and optional Drive OAuth.
- No inference request, real repo task, approval token, GitHub publish/commit, PR/merge, deployment or Rupaiyya mutation occurred. Production readiness remains NOT ESTABLISHED.


## Provider revalidation and fail-closed Qwen status — 2026-12-20

- Inspected exact feature branch pre-change HEAD `c4c79899b250c0f926da194cadf6995cd8dc8b7f` and current Qwen policy, Worker inference path, queue model allowlist, provider tests, INTEGRATIONS and README before changing anything.
- Corrected the stale OpenRouter allowlist: `qwen/qwen3-coder:free` is now disabled; `qwen3-coder-next` is listed as a DashScope candidate but also disabled. No model is enabled. Tests now assert that provider discovery exposes no enabled route and that direct selection of either model fails closed. The exact response-cost validator remains strict for the OpenRouter adapter.
- Current provider findings: OpenRouter free route was removed in November 2026 (OpenRouter catalog / Qwen route information). Alibaba's Qwen-Coder API guide provides a `qwen3-coder-next` example and describes a 1M-token, 90-day quota for new users in China (Beijing); the current Model Studio pricing page states the listed `qwen3-coder-flash` models have no free quota. Exact account/model eligibility is unresolved, so no switch is made.
- No DashScope/OpenRouter credential was present, no live inference call was made, and no API key was created or revealed. Do not set `ALLOW_INFERENCE` or `QWEN_ACCOUNT_ZERO_COST_CONFIRMED`.
- Existing connected Supabase inventory contains only Rupaiyya. Do not reuse it. No `vincent-qwen-studio-api` Worker or Durable Object was deployed; no Drive OAuth secret/client was configured. The worker workflow remains feature-branch-only and cannot be dispatched through the default-branch workflow route without explicit main-branch authorization.
- Previous CI evidence is limited to run `50589145834` / job `156098972173` (37/37 tests, build, audits and Wrangler dry-run) on `ff9c4bac676de917bf2fb2d8baf3ae1f9379b05e`; this run does not prove live operation or validate this provider-policy correction. See the new exact-head CI receipt after commit.
- No Qwen inference, target-repository checkout, real test execution, GitHub commit/PR, Cloudflare deploy, Supabase migration, Drive OAuth, main merge or production change occurred. The Qwen coding-worker lifecycle remains an isolated, mock-tested MVP; live operation is NOT ESTABLISHED.

## Studio exact-target and recovery hardening — 2026-12-20

- Branch: feature/vincent-qwen-studio-20261220; parent 885dd86b9ee181b26acfe530cf42ed20dc937657. Exact Qwen480 target is pinned and still disabled. No alternative model is admitted. Existing old checkpoints fail closed, test failure receipts persist before subsequent generation, and publication requires new recognized zero-exit test evidence. Direct controller completion cannot mark success without owner publication.
- GitHub-first public CPU CI only. No deployment, model transfer, live provider, main merge, target repository mutation, private access, or paid resource. The branch push workflow is the verification route; record its exact head and terminal receipt before claiming CI success. No actual 15/30-minute inference-driven cycle is established; real integration awaits independently validated exact-model inference and free-only eligibility.

- CI run 50658302682 / job 156315176830 on 5440b5bbfab98e6e6c724fdc8b0b0bcdef8506f4 failed (34 passed / 7 failed); all failures traced to unmigrated legacy-model fixtures in tests/coding-state.test.mjs, not implementation executor tests. Updated those fixtures to bind the original exact model/revision and full test receipts, and added Durable Object rejection coverage. Build/dry-run were skipped on the failing run. A new exact-head run is required; no model calls.

### Exact-head Studio CI receipt — 2026-12-20

- Implementation head `53466fbd51a53e8c987805da592da818ea3a5112`; GitHub Actions run [50658524307](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50658524307), job 156315881583, terminal SUCCESS. Independently fetched job logs: npm test 42 passed, 0 failed; syntax passed; npm ci and production/full dependency audits reported 0 vulnerabilities; Next.js build compiled successfully; Wrangler dry-run showed 74.65 KiB / gzip 15.37 KiB with no deployment. Committed lockfile was already current. No model, private data, target-repository task, or real authorization/training was exercised. GitHub warning: checkout/setup-node pinned actions target Node.js 20 and are run on Node 24 by the service; review updated pinned revisions later, without any new model workload.
- Five newly added public mock tests cover wrong model/revision, mismatch recovery refusing regeneration, missing/failed test evidence, resumed failed attempt using the next repair, and Durable Object checkpoint rejection. Existing tests also cover owner isolation, cancellation, stale lease, and approval. This is controller contract evidence only, not independent real-model evaluation or live custody.
- Live coding controller remains disabled. Required external prerequisites: independently validated exact-BF16 model inference with enforceable zero-cost/resource limits and sustainable timings; separate isolated Studio authentication project (not Rupaiyya); scoped owner credentials, an explicitly approved target repository; independently verified deployment/free-tier limits; and default-branch workflow registration in an approved isolated repository rather than modifying Vincent main. Do not claim 15/30-minute cadence, operational autonomous Qwen coding, or production readiness.
