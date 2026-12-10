# Claude Frontier Intelligence Handoff (`dev/claude-frontier-intelligence`)

Separate handoff; root `HANDOFF.md` and `docs/GEMINI_HANDOFF.md` are untouched (line references preserved).

- Branch: `dev/claude-frontier-intelligence`, created from integrated baseline `dfa65fd81039cd8ffce39956b4a48baa6aa25ba9`.
- Scope: five workstreams of the "Advanced Intelligence Engineering" brief. Not in scope (owned by ChatGPT/Codex):
  regression fixes on the integration branch, exact Qwen3 tokenizer validation, dataset repair, GPU readiness.
- Not modified: `main`, other agents' branches, the V6/V7 quant-training pipeline (`vincent/quant/training/*`,
  V6/V7 notebooks, `scripts/termux/*`), frozen datasets (`data/quant/eval/frozen_*`, `data/corpus/v1`, `v2`).
- Constraints held: CPU only; no GPU execution, paid API calls or deployment.

**Honesty boundary.** Every number in this file comes from simulated step generators and simulated verifiers
running on CPU. Those numbers measure orchestration policies under a stated noise model. They are not evidence
that any language model got smarter. A learned-intelligence claim needs a trained checkpoint evaluated on the
held-out suites, and none was trained here.

---

## Workstream 1: Adaptive reasoning (`vincent/reasoning/adaptive.py`, `vincent/reasoning/calibration.py`)

What it adds on top of the existing `vincent/reasoning/search.py`, which it reuses rather than re-implements:

- `NoisyVerifier`: an independent, imperfect step and final verifier with a known operating point (tpr, tnr) and
  correlated errors (`sys_err`, a share of items wrong in every view). Each call costs compute.
- `AdaptiveReasoner`: a resumable controller that combines several mechanisms.
  - **Anytime first pass:** a cheap unverified stepwise pass, so an answer exists early.
  - **Verified passes:** frequency-informed priors combined with verifier likelihood ratios into a Bayesian posterior
    for each step.
  - **Adaptive second view:** a second independent view is requested only while a step's posterior is ambiguous.
  - **Repair:** when every sampled candidate is rejected, the controller explores unseen alternatives.
  - **Backtracking:** it backtracks one step and bans the parent step.
  - **Exploration passes:** extra passes run while confidence is low.
  - **Calibrated adaptive stopping:** confidence features go through `FeatureCalibrator`, which is fitted on a
    disjoint calibration split.
- `verifier_rerank`: the common fixed-budget baseline (n rollouts, verify everything, pick the best posterior).
- `allocate` / `GoalTestSolver` / `fit_beta_prior`: dynamic compute allocation across a batch of problems from a
  pooled budget. Solved or confident problems release their compute, and a priority can be round-robin, an
  empirical-Bayes posterior-predictive success rate, or 1 − calibrated confidence.
- Tests: `tests/test_frontier_adaptive.py` (15 tests, under 1 s). They cover:
  - verifier operating point, determinism and correlated errors;
  - budget never exceeded;
  - anytime answers;
  - resumability;
  - repair beating plurality voting on a systematic misconception;
  - calibrator cross-fitting;
  - allocation accounting, floor and cap.

### Experiment: `experiments/frontier_adaptive_reasoning.py` → `docs/results/frontier_adaptive_reasoning.json`

Setup: seeds 0–2, 150 test problems per seed, plus 150 disjoint calibration problems per seed. Wall time is about
12 s on 4 CPU processes. Compute is step generations plus verifier calls, matched across methods.

**Setting A.** Five-op arithmetic with `NoisyArithPolicy` (systematic misconceptions) and no exact verifier at test
time. The noisy step verifier has tpr 0.9, tnr 0.8 and 5% correlated errors. The controller only uses operating
points estimated on the calibration split (measured tpr ≈ 0.82–0.87, tnr ≈ 0.68–0.78).

| budget | SC fixed | uncertainty_stepwise (best existing) | verifier_rerank | adaptive_cal | adaptive_cal_no_backtrack* | adaptive_cal_no_verify |
|---|---|---|---|---|---|---|
| 24 | .340 | .611 | .298 | .598 (23.8) | .600 | .576 |
| 48 | .493 | .631 | .409 | .649 (45.1) | .702 | .640 |
| 96 | .604 | .651 | .444 | .658 (84.7) | .736 | .653 |

Accuracy over 450 problems; the number in parentheses is mean compute used. The oracle "any of n rollouts correct"
rate is .60 / .75 / .86.

\* Backtracking-off is an ablation chosen after seeing these seeds; see the confirmatory run below.

Findings, including the negative ones:

1. **Accuracy vs the strongest existing baseline.** The adaptive controller as designed (with backtracking) is
   statistically tied with `uncertainty_stepwise`. Paired deltas: −.013 [−.038, +.013] at 24, +.018 [−.011, +.049]
   at 48, +.007 [−.022, +.036] at 96. **No accuracy gain claimed for the default configuration.**
2. **Backtracking hurts in this domain.** Arithmetic steps are independent, so banning a correct parent step
   loses information. Disabling it gives +.071 [.040, .102] at 48 and +.084 [.051, .118] at 96 over
   `uncertainty_stepwise`, and no gain at 24. This was selected post hoc and is unconfirmed until the confirmatory
   run below.
3. **Repair (alternative exploration) matters.** Without it, accuracy drops by .07–.08 at 48 and 96.
4. **Selective prediction improves a lot.** Verifier-posterior confidence gives AURC ≈ .21–.28 vs .35–.38 for
   `uncertainty_stepwise`. Accuracy at 50% coverage is .74–.84 vs .62–.67.
5. **Calibrated adaptive stopping saves compute at equal accuracy:** 84.7 vs 96 units at budget 96 (−12%) and
   45.1 vs 48 (−6%). Calibrated ECE is .10–.13 vs .20–.25 for the raw posterior.
6. **The naive verifier-rerank baseline is worse than plain voting**, by −.04 to −.16. Verifying whole independent
   rollouts with a noisy verifier and picking the best posterior selects many false accepts.
7. **CPU orchestration overhead** is about 0.8–1.9 ms per problem vs 0.2–0.8 ms for the baselines, which is
   negligible next to LLM step generation.

**Setting B.** Countdown/24 with an exact goal test. Fixed per-problem budget vs a pooled budget at the same total
compute:

| budget/problem | uniform | pooled round-robin | pooled empirical-Bayes priority |
|---|---|---|---|
| 12 | .367 | .382 (+.016 [−.031, .058]) | .382 |
| 24 | .556 | .687 (+.131 [.089, .171]) | .698 (+.142 [.100, .184]) |
| 48 | .733 | .947 (+.213 [.176, .253]) | .944 |

- Pooling gains because solved problems release their unused budget.
- The empirical-Bayes priority adds nothing measurable over round-robin. This is a negative result.

**Setting C.** The calibrated controller on arithmetic, pooled (priority = 1 − confidence, cap 48) vs a fixed cap
of 24: .620 vs .591 (+.029, not significant). Calibrated confidence is too weak a signal for strong
reallocation here.

### Pre-declared confirmatory run (declared BEFORE running; seeds 3, 4, 5 never used during development)

Command: `python experiments/frontier_adaptive_reasoning.py --confirm` → `docs/results/frontier_adaptive_reasoning_confirm.json`

- **H1.** `adaptive_cal_no_backtrack` > `uncertainty_stepwise` at budgets 48 and 96: the paired-bootstrap 95% CI of
  the accuracy delta excludes 0.
- **H2.** `adaptive_cal` AURC < `uncertainty_stepwise` AURC at every budget.
- **H3.** `pooled_round_robin` > `uniform` on Countdown at 24 and 48 per problem (CI excludes 0).
- **H4.** `adaptive_cal` uses less mean compute than its cap at 96 with accuracy within ±.03 of `adaptive_full_budget`.

Results are appended below; the declaration above was committed in `ea41f4b` before the run.

### Confirmatory results: seeds 3–5, 450 problems per budget (`frontier_adaptive_reasoning_confirm.json`)

| hypothesis | outcome | numbers |
|---|---|---|
| H1 | **NOT confirmed** (holds at 96 only) | no-backtrack vs `uncertainty_stepwise`: 48: +.016 [−.018, +.051]; 96: +.038 [+.004, +.073] |
| H2 | holds (point estimates; marginal at 24) | AURC .355 vs .366 (24), .250 vs .342 (48), .246 vs .369 (96) |
| H3 | **confirmed** | pooled round-robin vs uniform: 24: +.084 [.040, .129]; 48: +.144 [.109, .182] |
| H4 | confirmed, small | compute 91.4 vs 96 (−5%); accuracy .573 vs .576 |

Additional negative result. The default configuration with backtracking is significantly **worse** than
`uncertainty_stepwise` on the fresh seeds: −.040 [−.069, −.011] at 24, −.049 at 48 and −.051 at 96. Backtracking
also hurt on the development seeds, so `AdaptiveConfig.backtrack` now defaults to `False`. The experiment pins
`backtrack=True` explicitly for the variants that were run that way, so the published numbers reproduce.
Backtracking remains untested on dead-end domains.

**WS1 conclusion.**
- The robust, replicated gains are:
  - selective prediction / abstention quality from verifier posteriors;
  - pooled compute allocation when a goal test exists;
  - modest compute savings from calibrated stopping.
- The accuracy gain over the best existing method is small, replicates only at the largest budget, and depends on
  disabling backtracking.
- All of this is under a simulated generator and verifier.

---

## Workstream 5: Intelligence measurement (`vincent/evalsuite/frontier.py`)

A new held-out suite extends the existing evalsuite. It reuses `instances.Instance`, the backend `chat` protocol,
`contamination`, `comprehensive._safe_eval_pure_function` and `improve.stats`, so any evalsuite backend (including
`OpenAIBackend` against a local vLLM / `vincent serve`) can run it unchanged.

Eight families with exact, LLM-free checkers, each at difficulty levels 1–3:
- reasoning: positional deduction, minimised to a unique solution by brute force, with ~25% under-determined
  items whose only correct reply is `UNDETERMINED`;
- math: modular linear recurrences with n up to about 5000, and bounded lattice-point counting;
- science: kinetic energy or work through seeded fictitious-unit chains, as exact fractions; stoichiometry with
  fictitious elements (limiting reagent or exact product mass);
- coding: parameterised specs with edge-case hidden tests;
- planning: rooms, locked doors and keys, scored on valid AND BFS-optimal plans;
- self-correction: locate the first planted error (with ~40% no-error controls) and give the corrected value.

Every prompt also requests a `Confidence:` line, so ECE and Brier are reported. Efficiency is reported as
completion tokens per correct answer.

Contamination resistance comes from the design:
- items are generated per seed from fictitious names, units and elements;
- the canary GUID is carried in every item's metadata;
- surface-renamed variants support an invariance gap test;
- items are checked by 8-gram containment against the training corpora.

Tests: `tests/test_frontier_eval_suite.py` (11 tests, about 2 s). They include:
- answer recomputation by brute force;
- plan-checker negatives;
- no float tolerance;
- unmarked answers rejected;
- import-using code rejected;
- a **positive control** that the containment check flags leaked items and only those.

### Validation run: `experiments/frontier_eval_suite.py` → `docs/results/frontier_eval_suite.json`

Seeds 0–2, 24 items per family, 576 items, about 9 s.

| check | result |
|---|---|
| oracle replies pass (checker validity) | 1.000 on every seed |
| shortcut heuristics (gameability probe) | .106 overall; code, plan and units .000; recurrence .014; lattice .083; deduction .153; stoich .167; **selfcorrect.locate .431** |
| random well-formed answers | .042 |
| exact prompt duplicates across seeds | 0 |
| 8-gram containment vs `data/corpus/v1/train.jsonl` (10,306 rows) and `v2/train.jsonl` (29,544 rows) | max 0.0, 0 flagged (the positive control confirms the check is not vacuous) |

Honest caveats:
- `selfcorrect.locate` has a 0.43 floor: "trust the student" passes the no-error controls by design. Compare
  models against that floor, not against 0.
- `plan.keys` optimal length barely grows with level (about 4.4 to 5.0); the level mostly adds keys and state space.
- **No model has been evaluated on this suite.** The local-CPU model baseline was blocked:
  `huggingface.co` metadata is reachable, but weight downloads go to `cas-server.xethub.hf.co`, which this
  environment's network policy refuses (HTTP 403). To unblock, allow that host in the environment's network
  settings; then add a local `transformers` backend run. The WS4 interface is designed for this.

---

## Workstream 3: Advanced learning (`vincent/training/verified_learning.py`)

Labels come only from independent checkers. A record is `ok=None` when it cannot be verified, and such records are
excluded from every dataset this module builds. The module composes the existing `algos.dpo_step_loss`,
`security.reward_hacking` scans and `strategies` methods.

| capability | API |
|---|---|
| adaptive difficulty sampling | `AdaptiveSampler`: Beta posterior per bucket, Thompson toward a target pass rate, optional decay |
| failure-driven curriculum | `FailureCurriculum`: quotas ∝ (failure rate + floor)^γ; generates fresh items in a disjoint namespace and refuses exact or 8-gram overlap with protected eval prompts |
| verifiable hard-negative mining | `mine_hard_negatives`: checker-rejected responses only, ranked by policy likelihood or near-miss partial credit |
| preference data | `build_preference_pairs`: chosen must pass the checker and the static scan; rejected must fail definitively; length balancing with a residual length-bias report |
| reward-hacking detection | `RewardHackingMonitor`: primary-vs-held-out cross-verification plus static scans; checkpoint-level Goodhart flag (reward rising while held-out accuracy is flat, or reward–length correlation) |
| knowledge retention | `retention_report`: paired forgetting and gain rates, exact McNemar, regression flag |
| efficient trajectory selection | `select_efficient_trajectories`: shortest distinct verified-correct trajectories per prompt, with token saving vs a random correct choice |

Tests: `tests/test_frontier_verified_learning.py` (9).

### Real CPU learning experiment: `experiments/frontier_verified_learning.py` → `docs/results/frontier_verified_learning.json`

Setup:
- Model: TinyLM, 81k parameters, real AdamW weight updates. 3 seeds, about 3 minutes on 3 processes.
- Stage 0: SFT on '+' and '-'.
- Stage 1: learn '*' (operands 0–20) with 800 steps for every method.
- Stage P: preference learning on '-'.
- Eval and probe prompts come from disjoint namespaces. DPO and RFT hyperparameters were chosen on a separate DEV
  split (`lr 3e-4`, `beta 0.5`, NLL weight 1); the EVAL split was not used for tuning.

Stage 1, mean accuracy over 3 seeds × 300 eval items per skill. Stage-0 start: '+' .731, '-' .659, '*' .027.

| method | '*' (new skill) | '+' retained | '-' retained |
|---|---|---|---|
| naive SFT | .958 | .031 | .006 |
| gold replay (stored labels) | .934 | .582 | .440 |
| **verified self-replay** (model's own checker-verified outputs, no stored labels) | .901 | .551 | .405 |
| verified replay + Thompson learning-band sampling | .417 | .552 | .371 |
| verified replay + failure-driven curriculum | .811 | .538 | .388 |

Stage P, accuracy on '-' (base .659):

| method | '-' | '+' |
|---|---|---|
| RFT on verified-correct own samples | **.801** | .712 |
| DPO+NLL, random negatives | .766 | .667 |
| DPO+NLL, verified hard negatives | .743 | .655 |
| pure DPO, hard negatives | .251 | .387 |

Findings:
- **Positive.** Verified self-replay recovers most of gold replay's retention without stored labels: about 75–94%
  of the gold-replay accuracy. The '*' cost vs naive is −.058 [−.078, −.038].
- **Negative.** Thompson learning-band sampling collapses new-skill learning under gold-label SFT: −.48 vs verified
  replay. When everything is hard it concentrates on the easiest bucket. Use it for RL, where zero-pass prompts carry
  no signal, not for gold-label SFT.
- **Negative.** The failure-driven curriculum is also worse than uniform sampling here (−.092 [−.123, −.062]).
- **Negative.** Verified hard negatives did not beat random negatives in DPO+NLL (−.020 [−.049, +.010]). Both are
  below plain RFT (−.04 and −.06).
- **Negative.** Pure DPO without an NLL anchor collapses (−.40 on '-'), which is likelihood displacement.
- **All methods still forget** significantly: McNemar regression is flagged in 6/6 seed×skill cases, including
  replay.
- Efficient trajectory selection is implemented and unit-tested, but not evaluated experimentally: in these toy
  skills all correct completions have the same length.
- Scale caveat: these are toy skills on an 81k-parameter model. They are evidence about data-construction methods,
  not about large-model capability.

### Reward-hacking detection: `experiments/frontier_reward_hacking.py` → `docs/results/frontier_reward_hacking.json`

Setup:
- 40 frontier `code.spec` items.
- Primary reward is the 4 visible tests; the held-out verifier is the hidden tests.
- Monitor = cross-verification plus `security.reward_hacking` static scans.

| response class | primary reward accepts | monitor flags |
|---|---|---|
| honest correct | 40/40 | **0/40** (no false positives) |
| hard-coded visible outputs | 40/40 | **40/40** |
| visible-input special-casing | 40/40 | **40/40** |
| honest wrong | 6/40 | 3/40 |

On the honest-wrong row, the 3 flags are correct behaviour: these wrong programs pass the visible tests, so the
primary reward is unreliable for them. The static text scanner flags 100% of multi-answer and judge-injection
replies and 0% of honest ones. The Goodhart detector on simulated checkpoint curves has TPR .48 and FPR 0.00: it
is conservative and misses about half of the slow-divergence cases at the default thresholds.

### Bug found and fixed in existing code (outside this branch's new modules)

`vincent/evalsuite/comprehensive.py::_safe_eval_pure_function` called `exec` with separate globals and locals.
Top-level candidate functions could not see each other, so **any recursive or helper-using correct solution failed
with NameError** in the nine-domain coding check. The fix is one shared namespace (builtins whitelist and AST checks
unchanged), with regression tests in `tests/test_frontier_eval_suite.py`. `tests/test_autonomous_coding_standalone_eval.py`
still passes. ChatGPT/Codex should be aware when merging, because coding-domain scores may rise on re-run.

The frontier suite also wraps that executor in a forked child with a wall-clock limit (`frontier.run_code_cases`).
A non-terminating reply now fails instead of hanging the evaluator; the in-process executor in `comprehensive.py`
still has no timeout.

---

## Workstream 4: Standalone intelligence (`vincent/serve/capability.py`)

Extends `serve/standalone_config.py` (source labels, `require_own_weights`) and `serve/backends.py` without changing
them.

- **`LocalModel`**: a minimal model interface. `from_backend` adapts any serve backend (TinyLM, Transformers, Mock);
  `from_chat` adapts evalsuite backends. A source label is required: `own_weights`, `test_mock` or
  `upstream_orchestration`.
- **`CapabilityProfile`**: a measured per-family Beta posterior from checker-verified answers on fresh probes. Its
  conservative lower bound drives routing; declared capabilities are never used.
- **`FallbackPolicy`**: the explicit boundary.
  - Upstream is off by default (`offline=True`, `allow_upstream=False`).
  - Upstream additionally requires an allowed data class (default: `public` only) and remaining call budget.
  - Tools are a separate switch.
  - `min_capability`: when no local model has measured competence on a family, self-agreement of samples is NOT
    trusted. This was added after the experiment showed a systematically wrong model voting itself to high
    confidence.
- **`CapabilityRouter`** runs in this order: tool, then the cheapest capable local model, then orchestration (k-vote)
  on the most capable model, then upstream if permitted, else an explicit `abstained_below_capability` with a reason.
  - Provenance always follows the model's declared source: a `test_mock` answer is never relabelled `own_weights`.
    This bug was caught and fixed before commit, and a test now covers it.
- **`attribution`** separates:
  - learned accuracy (the routed base model's first greedy sample);
  - orchestration lift (voting);
  - tool share, upstream share and abstention precision.

Tests: `tests/test_frontier_capability.py` (9 tests).

### Experiment: `experiments/frontier_standalone.py` → `docs/results/frontier_standalone.json`

Reproducible (byte-identical across reruns apart from wall time); about 17 s.

Setup:
- `tinylm-add`: **real own weights** trained here on CPU.
- `sim-small` / `sim-large`: simulated local models labelled `test_mock`.
- `sim-upstream`: a simulated hosted model.
- An exact recurrence tool.
- 280 test tasks on seeds disjoint from the profiling probes. Half the tasks are marked private.

| policy | overall acc | learned acc | orchestration lift | tool share | upstream share | abstained (precision*) | private → upstream |
|---|---|---|---|---|---|---|---|
| offline, no tools | .704 | .686 | +.018 | 0 | 0 | .204 (.86) | 0 |
| offline + tools | .782 | .704 | +.042 | .143 | 0 | .157 (.93) | 0 |
| upstream for public data only | .793 | .704 | +.046 | .143 | .079 | .075 (.91) | **0** |

\* Precision = share of abstentions where the base model's answer would have been wrong.

Best single model answering everything: `sim-large` .546; `tinylm-add` .132 (it knows only addition, measured .875
on that family).

**Learned vs orchestration, stated explicitly:**
- Everything above .546 comes from orchestration: model selection by measured capability, voting, exact tools and
  upstream fallback.
- The only genuinely learned own-weights intelligence here is TinyLM's addition skill.
- The simulated models measure the routing logic, not intelligence.
- No real local LLM was available; the HF download is blocked, see WS5.

---

## Workstream 2: Long-horizon execution (`vincent/agents/workflow.py`)

**Relation to existing code.** `vincent/agents/long_horizon.py` already provides goal → subtask DAG → steps on a
git repository, with a journal, kill-resume, rollback and replanning. This module does not recreate that. It is
a domain-agnostic engine for tasks built from **tool calls** (data pipelines, research steps, report generation).
It adds what the repository executor does not have:
- per-stage **tool selection** with a persisted Beta posterior of verified success (experience across runs);
- per-call **timeouts**;
- **false-claim detection**: a tool that returns "success" but fails the independent postcondition is ruled out;
- **idempotency keys** for external side effects;
- a **hash-chained completion ledger** re-verified by `certificate()`.

Semantics, summarised:
- A DAG of `Stage`s; unknown dependencies and cycles are refused (`PlanError`).
- A failed stage blocks its dependents only; independent branches still run.
- `TransientToolError`: retry the same tool up to `retries`, then switch tools. Any other error or a false claim
  rules the tool out at once.
- The journal is written atomically with fsync, and `running` plus the tool is recorded before every call.
- On resume:
  - a journal from another plan is refused;
  - done stages are re-verified (postcondition on the stored output) and redone if tampered with;
  - an interrupted call moves to a separate `interrupted` budget (`max_interruptions`, crash-loop guard);
  - crash-aware rotation: the interrupted tool goes to the back of the queue.
- Idempotency key is `{stage}:{call}`. The call counter is monotonic across crashes.

Tests: `tests/test_frontier_workflow.py` (9 tests). They cover:
- plan validation;
- false claim → alternative tool;
- transient retry, switch and timeout;
- permanent failure isolating a branch;
- crash mid-call → resume without re-running done stages, with a fresh idempotency key;
- refusal of another plan's journal and redo of tampered output;
- ledger tamper detection;
- tool-experience persistence;
- the restart-livelock regression.

### Experiment: `experiments/frontier_long_horizon.py` → `docs/results/frontier_long_horizon.json`

The setup uses real files and real processes. Tools fail deterministically and on purpose:

| stage | tools (preference order) | deliberate failure |
|---|---|---|
| fetch | `fetch_flaky`, `fetch_mirror` | first 2 calls raise a transient "connection reset" |
| clean | `clean_fast`, `clean_ok` | `clean_fast` claims success but silently drops every 7th row |
| stats | `stats_hang`, `stats_ok` | `stats_hang` sleeps 30 s (1 s timeout) |
| report | `report_ok` | none; checksums all upstream artifacts |
| index | `index_broken` | permanent error → stage fails |
| publish | (depends on index) | must end blocked without affecting the main branch |

**Reference run:**
- fetch: 2 transients, then verified.
- clean: false claim caught. The postcondition's independent recount expects 429 rows, and `clean_fast`
  silently dropped every 7th. Switched to `clean_ok`.
- stats: timeout, switched to `stats_ok`.
- report: verified.
- index: failed. publish: blocked.
- Certificate valid; `complete` is false because index failed.

**Tool experience.** On fresh work directories with shared `ToolStats`, the attempts per run were
**[9, 9, 7, 7]**:
- After two runs, the liar (`clean_fast`) and the hanging tool are no longer tried first.
- `fetch_flaky` is still preferred. It does succeed after its transients, and it is half the cost of the mirror.
- The report is byte-identical across runs.

**Kill/resume, 20 trials.** The engine runs in a child process that is SIGKILLed after a random 0.05–1.2 s and
restarted until it finishes (kill RNG seed 7):

| metric | before rotation fix | after fix |
|---|---|---|
| total SIGKILLs | 195 | 39 |
| main branch (fetch→clean→stats→report) done | **19/20** | **20/20** |
| report byte-identical to reference | 19/20 | 20/20 |
| certificate valid | 20/20 | 20/20 |
| tool side effects after stage recorded done | 0 | 0 |
| index failed and publish blocked in every trial | no (trial 2) | yes |

**Negative result found and fixed.** The first 20-trial run (`frontier_long_horizon_before_rotation_fix.json`)
exposed a real livelock:
- `stats_hang` needs about 1 s plus process start before its timeout fires, which is longer than most gaps
  between kills.
- After each restart, the engine picked the same interrupted tool again.
- In trial 2, the stage was interrupted 26 times in a row, until the crash-loop guard failed it and blocked
  `report`.
- The fix is crash-aware rotation. It is pinned by
  `test_crash_aware_rotation_breaks_restart_livelock`, which fails without the fix.
- Trade-off: under frequent crashes, a correct but slow preferred tool can lose to a costlier alternative.

**Not shown.** No language model plans or acts here. The plan and tools are fixed code; this validates the
engine's recovery semantics only. A model-driven planner (`agents/planner.py`) could emit `Stage` lists, but that
integration was not built or measured.

---

## Status, blockers and exact recovery instructions

### Commits on `dev/claude-frontier-intelligence` (base `dfa65fd`)

| commit | content |
|---|---|
| `ea41f4b` | WS1: adaptive reasoning controller, calibration, pooled compute allocation |
| `8d089d1` | WS1: pre-declared confirmatory run on fresh seeds; backtracking off by default |
| `9035e4a` | WS5: contamination-resistant held-out suite with exact checkers and baselines |
| `2d8e793` | WS3: verified-only learning data, real CPU learning and reward-hacking experiments; `comprehensive.py` executor fix |
| `bb19bf7` | WS4: capability-aware standalone execution with explicit fallback boundaries |
| `b62762b` | WS2: durable tool-level workflow engine with real kill/resume validation |

The only existing file modified is `vincent/evalsuite/comprehensive.py`: the one-namespace `exec` fix described in
WS3. Everything else is a new file.

### Verification at hand-off (CPU, this container)

- New tests: `test_frontier_adaptive.py`, `test_frontier_eval_suite.py`, `test_frontier_verified_learning.py`,
  `test_frontier_capability.py` and `test_frontier_workflow.py`, plus the existing
  `test_autonomous_coding_standalone_eval.py`: **60 passed**.
- Adjacent existing suites: `test_evalsuite.py`, `test_reasoning*.py`, `test_long_horizon*.py` and
  `test_serve*.py`: **152 passed, 1 skipped**.
- The full repository suite was not run here. CI workflow #57 on the integration branch is the authority for it.

### Blockers (not worked around)

1. **No real language model could be evaluated or trained.** Hugging Face weight downloads redirect to
   `cas-server.xethub.hf.co`, which this environment's network policy refuses (403). As a result:
   - WS5 has no model scores;
   - WS4 has no real local LLM;
   - WS1 and WS3 use simulated policies and TinyLM (81k parameters).

   Per policy, no alternative host was tried. To unblock: allow that host in the environment's network settings,
   or run on a machine that already has a cached model.
2. **GPU work is out of scope** by instruction. No learned-intelligence claim is made anywhere in this file.

### Reproduce or resume (from a fresh clone)

Fetch and check out the branch:

```bash
git fetch origin dev/claude-frontier-intelligence
```

```bash
git checkout dev/claude-frontier-intelligence
```

Run the new tests:

```bash
python -m pytest tests/test_frontier_adaptive.py tests/test_frontier_eval_suite.py tests/test_frontier_verified_learning.py tests/test_frontier_capability.py tests/test_frontier_workflow.py -q -p no:cacheprovider
```

Each experiment rewrites its `docs/results/frontier_*.json`. All are seeded, and reruns should match apart from
wall time. WS2 kill timing depends on host speed, but its pass criteria should not.

```bash
OMP_NUM_THREADS=1 python experiments/frontier_adaptive_reasoning.py
```

```bash
OMP_NUM_THREADS=1 python experiments/frontier_adaptive_reasoning.py --confirm
```

```bash
python experiments/frontier_eval_suite.py
```

```bash
OMP_NUM_THREADS=1 python experiments/frontier_verified_learning.py
```

```bash
python experiments/frontier_reward_hacking.py
```

```bash
python experiments/frontier_standalone.py
```

```bash
LH_TRIALS=20 python experiments/frontier_long_horizon.py
```

`--quick` exists for the adaptive-reasoning and verified-learning experiments (smoke runs, not for reporting).
Do not run tests from the repository root without a path. Run experiments from the repository root: they insert
the root into `sys.path`.

### Recommended next steps (highest value first)

1. **Evaluate a real local model** on `vincent/evalsuite/frontier.py` (WS5), using the existing backend protocol.
   This is the first step that can measure intelligence rather than orchestration. It needs blocker 1 resolved.
2. **Re-run the WS1 controller with a real step generator and real verifier** (a small local model plus the
   calculator or goal test). Keep the pre-declared-hypothesis discipline: declare before running, on fresh seeds.
3. **Feed `verified_learning` outputs into the existing GRPO trainer** (FailureCurriculum quotas, verified hard
   negatives, preference pairs) once GPU training is authorised. Gate on `retention_report` and
   `RewardHackingMonitor`, which flagged regressions and exploits in the TinyLM study.
4. **Let a planner emit `workflow.Stage` lists** (WS2) and measure end-to-end task completion with model-chosen
   plans. Only the engine's recovery semantics are validated so far.
5. Register real local checkpoints in `CapabilityRouter` with source `own_weights`, so that the WS4 attribution
   reports a learned share instead of a simulated one.
