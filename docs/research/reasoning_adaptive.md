# Reasoning benchmark v1 and intelligence-per-token policies (SIMULATED solvers)

**Read this first.** Every accuracy number below comes from a *simulated* solver with noise parameters
that were chosen by hand, not fitted to any model. No language model, paid API, GPU or download was
used. The numbers measure how the inference *policies* behave under that noise model, checked by a
real independent verifier. They are not model-capability results. Raw data:
`docs/results/reasoning_adaptive.json`. Reproduce:
`OMP_NUM_THREADS=1 nice -n 10 /opt/vvenv/bin/python experiments/reasoning_adaptive.py` (about 90 s).

## 1. Benchmark: `data/reasoning_bench/v1`

- 32 operator-authored tasks: 24 multi-step math (difficulty 1/2/3: 5/12/7 tasks), 8
  competition-style coding tasks (2/4/2). One JSON file per task, SHA-256 manifest; `load_suite` refuses
  tampered files.
- Built by `scripts/build_reasoning_bench.py`. Each hand-written math gold answer is **recomputed
  independently** (sympy integration/summation/solve, brute-force enumeration, `Fraction`
  arithmetic) and the build aborts on disagreement. This caught one authoring error (the
  `recurrence` gold was wrong by hand; corrected to 1525). Coding expected values come from the
  reference and are cross-checked against a separate naive brute-force oracle on every case small
  enough for it. `--check` (run in the tests) confirms the committed files equal a fresh build.
- **Math checker** (`reasoning_bench.check_math_answer`): only explicitly marked answers
  (`\boxed{}` or `Final answer:`), every marker must agree, no last-number fallback; parsed into
  exact sympy (decimals become exact rationals, names allow-listed, power towers rejected via
  `verifiers._check_powers`) and compared with `simplify`/`equals`. No numeric tolerance, unlike
  `verifiers.math_equal`, which accepts `0.952380952` for 20/21 within 1e-6.
- **Coding checker**: one fenced block at most; hidden cases run case by case in the real
  bubblewrap+seccomp sandbox (`code_checks.check_source`), compared on the host. Case 0 is the
  visible example; the rest are hidden (greedy traps, touching intervals, undirected edges,
  extraneous inputs, large inputs where brute force times out).
- **Adversarial traps**, all of which must fail: hedged/conflicting answers, unmarked answers,
  `\text{correct}` injection, code injection, power-tower DoS, decimal approximations, extraneous
  roots in set answers; for code: 3 known wrong programs per task (greedy, brute force that
  times out, visible-example special-casing, hardcoding, blanket `except`, float arithmetic,
  directed-only graph, ...) plus two code blocks, `os._exit(0)` before the code, prose only.
- **Validation** (`python -m vincent.benchmarks.reasoning_bench validate`, real sandbox):
  52/52 must-pass replies pass, 264/264 must-fail replies fail, 0 skipped.
- **Scoring** (`score --responses file.json`): accuracy with Wilson 95% intervals overall, by
  domain and by difficulty; sandbox `skipped` is reported as unverified, never as a pass.
  With n=32 an interval is about ±0.17 wide; small differences are not detectable.

## 2. Harness: `vincent/benchmarks/reasoning_adaptive.py`

Reuses `engine.reasoning.EFFORT` tiers and `adaptive_consistency` (Beta-posterior early stopping),
`engine.router.NeuralRouter` (trained on the routing dataset's difficulty labels, train split,
coding/pro_code/reasoning prompts, 86 rows), `memory.compression.compress`, `improve.stats`
(`paired_bootstrap`, `wilson`, `mean_std`). Each task's prompt is 36 irrelevant chat-history
sentences plus the question (mean 486 tokens; compressed to mean 69 with the question retained in
32/32 tasks). Tokens = (prompt + completion) per sample; the prompt is re-sent per sample (no prefix
caching assumed).

Simulated solver: per-sample correctness p = sigmoid(logit(p_d) + task offset, sd 0.8); wrong
answers drawn from the task's known wrong answers / wrong programs (correlated errors), 3-5% of
answers unmarked (the strict checker rejects them); completion length log-normal around 250/500/900
tokens by difficulty (+200 for code). Profiles `sim_strong` p_d = 0.9/0.7/0.5 and `sim_weak`
0.7/0.45/0.3. 5 seeds x 32 tasks per policy (160 task-runs).

## 3. Results (5 seeds; Wilson interval pooled over 160 runs; paired bootstrap over 32 tasks, seed-averaged)

| profile | policy | accuracy | Wilson 95% | tokens/task | samples | acc per 1k tokens |
|---|---|---|---|---|---|---|
| sim_strong | single | 0.625 | 0.548-0.696 | 1110 | 1.00 | 0.563 |
| sim_strong | bon5 | 0.713 | 0.638-0.777 | 5498 | 5.00 | 0.130 |
| sim_strong | bon9 | 0.763 | 0.691-0.822 | 9904 | 9.00 | 0.077 |
| sim_strong | adaptive (router + early stop + compression) | 0.738 | 0.664-0.800 | 2638 | 4.14 | 0.280 |
| sim_strong | adaptive_oracle (operator difficulty) | 0.713 | 0.638-0.777 | 3210 | 4.34 | 0.222 |
| sim_strong | adaptive_full_ctx (no compression) | 0.738 | 0.664-0.800 | 4365 | 4.14 | 0.169 |
| sim_strong | early_stop9 (no routing) | 0.763 | 0.691-0.822 | 3966 | 5.93 | 0.192 |
| sim_weak | single | 0.488 | 0.411-0.564 | 1055 | 1.00 | 0.462 |
| sim_weak | bon5 | 0.588 | 0.510-0.661 | 5413 | 5.00 | 0.109 |
| sim_weak | bon9 | 0.581 | 0.504-0.655 | 9791 | 9.00 | 0.059 |
| sim_weak | adaptive | 0.563 | 0.485-0.637 | 2670 | 4.29 | 0.211 |
| sim_weak | adaptive_oracle | 0.563 | 0.485-0.637 | 3182 | 4.43 | 0.177 |
| sim_weak | adaptive_full_ctx | 0.563 | 0.485-0.637 | 4459 | 4.29 | 0.126 |
| sim_weak | early_stop9 | 0.581 | 0.504-0.655 | 4095 | 6.33 | 0.142 |

Paired comparisons (delta [95% CI]):

- adaptive vs bon9: accuracy -0.025 [-0.088, +0.038] (strong), -0.019 [-0.063, +0.025] (weak) at
  27% of the tokens; acc-per-1k +0.20 [+0.14, +0.29] / +0.15 [+0.10, +0.23].
- adaptive vs bon5: accuracy +0.025 [-0.019, +0.075] / -0.025 [-0.088, +0.019] at 48-49% of tokens.
- adaptive vs single: accuracy +0.113 [+0.044, +0.181] / +0.075 [+0.019, +0.138] at 2.4-2.5x tokens;
  acc-per-1k is *lower* (-0.28 / -0.25, CI excludes 0).
- early_stop9 vs bon9: identical answers on every run (delta 0) at 40-42% of the tokens.
- Compression alone (adaptive vs adaptive_full_ctx): same accuracy, 40% fewer tokens.

## 4. What this does and does not show

- Under this noise model, early stopping and compression cut tokens 2.5-4x relative to fixed
  best-of-9 with no detectable accuracy loss; early stopping gave the same answers as full voting.
- **Single-sample remains the best accuracy per token.** Extra samples buy accuracy at a steep
  marginal token price. "Intelligence per token" depends on the price you put on an error.
- **The difficulty router is weak here**: 41% agreement with operator difficulty (chance 33%;
  out-of-distribution, trained on 86 routing prompts), and routing by the *operator's* labels was
  not better (tier "high" on hard tasks spends tokens where voting cannot fix correlated errors).
  The adaptive gain over fixed budgets comes from early stopping and compression, not routing.
- **Coding accuracy was identical under every policy** (0.60 strong / 0.625 weak). Selecting the
  first sample that passes the visible example adds nothing, because almost every known wrong
  program also passes the visible example. That is a real finding about visible-test
  self-verification: it needs extra, independently generated test inputs to discriminate.
- Compression is lossless here **by construction** (context is irrelevant filler and the question is
  kept); real conversations that hold needed facts will lose some accuracy. Retention is measured
  and reported (32/32), not assumed.
- Limitations: simulated solver, hand-set parameters, 32 tasks, completion length independent of
  correctness, prompt re-sent per sample (prefix caching would shrink the full-context penalty).
  A real local model in the repo is far too small to solve these tasks, so it was not used.

## 5. Update (efficiency window)

Code-sample selection with independently generated inputs (`*_select` policies,
`vincent/benchmarks/code_selection.py`) now lifts coding accuracy from 0.60 to 0.90 (sim_strong, bon9)
and from 0.625 to 0.85 (sim_weak). Accuracy is SIMULATED; the sandbox runs are REAL. Router diagnosis,
probe-then-escalate, the fact-retaining compression evaluation and latency are in
`docs/research/efficiency.md`. Compression is now query-protected by default.
