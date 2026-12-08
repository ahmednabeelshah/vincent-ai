# Compute efficiency: routing, code-sample selection, context compression

Raw data: `docs/results/efficiency.json` (`experiments/efficiency.py`, about 15 min on CPU) and
`docs/results/reasoning_adaptive.json` (`experiments/reasoning_adaptive.py`). Each section is labelled:
**SIMULATED** means the accuracy comes from `reasoning_adaptive.SimulatedSolver` or a rule-based reader with
hand-set noise. It is not a language model. **REAL** means real code paths running on this machine: the
bubblewrap+seccomp sandbox, compression and wall-clock timing.

## 1. Difficulty router (SIMULATED solver, real router and estimator code)

**Why it is near chance.** `vincent/benchmarks/difficulty.py:router_diagnosis`:
- Training data is 86 rows (easy/medium/hard = 12/45/29). In distribution (routing test split, n=45),
  accuracy is 0.60 [0.45, 0.73]. Always predicting "medium" scores 0.56, so the router has learned
  almost nothing beyond the majority class.
- On reasoning_bench (out of distribution) it scores 0.41 [0.26, 0.58], below the majority class
  (0.50). Confusion: easy tasks go to medium 6/7 times; 3/9 hard tasks go to easy.
- The router learned prompt length (mean 20/29/34 words by label). On the bench, length correlates only
  0.23 with difficulty.
- Even perfect labels would only partly help. The operator label explains R² = 0.53-0.55 of the
  simulated per-task solve logit, and oracle-label routing lost accuracy against no routing
  (-0.05 [-0.094, -0.013], strong profile).

**Replacement: probe-then-escalate.** Draw 2 samples. An L2 logistic regression estimates P(the 2-probe
answer is correct) from prompt features plus whether the probes agree and how many are usable. Stop if
the estimate clears a threshold chosen on training data; otherwise escalate to Beta early stopping
(max 9). Evaluation is leave-one-task-out: fit on 31 tasks with seeds 0-4, test on the held-out task with
seeds 5-9. CIs are paired bootstraps over 32 tasks.

| estimator (held-out AUC [95%], target = 2-probe answer correct) | sim_strong | sim_weak |
|---|---|---|
| prompt features only | 0.50 [0.42, 0.59] | 0.48 [0.40, 0.58] |
| old router label | 0.44 [0.34, 0.52] | 0.38 [0.28, 0.45] |
| prompt + probe agreement | **0.75 [0.67, 0.83]** (ECE 0.07) | **0.62 [0.54, 0.72]** (ECE 0.14) |

The base-rate "estimator" scores below 0.5 because of a leave-one-out artifact; it carries no signal.

| policy | strong acc | tokens | weak acc | tokens |
|---|---|---|---|---|
| single | 0.606 | 673 | 0.431 | 675 |
| early_stop9 (no routing) | 0.819 | 5392 | 0.619 | 5860 |
| old router + early stop | 0.763 | 3460 | 0.606 | 3626 |
| oracle labels + early stop | 0.769 | 4154 | 0.631 | 4384 |
| **probe_escalate** | **0.819** | **4838** | **0.619** | **5459** |

- probe_escalate vs early_stop9: same answers on every run (accuracy delta 0) with 10% / 7% fewer
  tokens. The token CI excludes 0: -554 [-846, -293] and -401 [-736, -139].
- Old router vs no routing: accuracy -0.056 [-0.131, +0.006] (strong) and -0.013 [-0.05, +0.025] (weak)
  for about 36-38% fewer tokens. It is a price trade, not a win.
- **Conclusion:** prompt-based routing never beat no routing on accuracy. The useful difficulty signal is
  disagreement among the first samples, so `IntelligenceEngine.solve` now defaults to
  `effort="early_stop"`: no routing, Beta early stopping up to 9 samples, no decomposition or
  verification. `auto` remains as a legacy option, and serving accepts `early_stop`. The learned 2-probe
  stop is a small extra saving that needs a per-model calibration set. It is not wired into the engine.

## 2. Code-sample selection with generated inputs (REAL sandbox; SIMULATED sampling)

`vincent/benchmarks/code_selection.py` generates about 14 inputs per task from the input schema in the
problem statement, including the size bound the statement gives (for example `len(a)=20000`,
`len(nums)=60`, `n=200000`). Hidden contract cases are never read; only the visible example is. Each
candidate runs in the sandbox (`code_checks.run_outputs`, new). It is rejected if it crashes, times out,
fails the visible example, or breaks a reference-free property (an exact-mean identity, interval-merge
invariants, range or boundary rules stated in the question). Surviving candidates are clustered by their
outputs, and the cluster with the most samples wins.

- REAL sandbox results: all 8 references are valid. 23/24 known wrong programs pass the visible example.
  16/24 are rejected outright by properties, timeouts or errors, and all 24/24 produce outputs that differ
  from the reference. About 1.2 s of sandbox time per distinct program (15 runs).
- SIMULATED accuracy (code tasks, 5 seeds x 8 tasks, paired bootstrap over tasks):

| | strong | weak |
|---|---|---|
| bon9 first-visible-pass → bon9_select | 0.60 → **0.90** (+0.30 [0.13, 0.48]) | 0.625 → **0.85** (+0.225 [0.075, 0.375]) |
| bon5 → bon5_select | 0.60 → 0.85 (+0.25 [0.10, 0.43]) | 0.625 → 0.75 (+0.125 [0.05, 0.23]) |
| early_stop9 → early_stop9_select | 0.60 → 0.90 at 5488 tok/task overall | 0.625 → 0.85 |

Selection now beats first-pass-visible. Caveat: in the simulation, wrong samples are drawn from 3 known
cheats, so the correct program is often the plurality valid cluster. With a real model, correlated wrong
programs that agree with each other could win the vote. The 8-task CIs are wide.

## 3. Context compression that retains facts (REAL compression; SIMULATED reader)

`vincent/benchmarks/fact_retention.py`: 360 items, 300 sentences each. The context holds 50 facts
(10 entities x 5 attributes, written in 4 templates, 30% split into an entity intro plus an "Its ..."
pronoun sentence), with near-miss distractors and chat filler. There are three query types:
lookup, reverse-by-number and a two-fact sum. Retention means every needed sentence was kept. The reader
is deterministic; it resolves "its" against the kept text and is 100% correct on the full context.

| target ratio | head | tail | compress (old) | **compress (protected, new default)** |
|---|---|---|---|---|
| 0.05 | 0.03 | 0.04 | ret 0.86 / reader 0.64 | ret 1.00 / reader 1.00 (achieved ratio 0.075, over budget 84%) |
| 0.10 | 0.07 | 0.08 | 0.89 / 0.67 | 1.00 / 1.00 (0.100, over 13%) |
| 0.20 | 0.13 | 0.15 | 0.90 / 0.68 | 1.00 / 1.00 (0.165, never over) |

How protection works (`memory/compression.py`, `protect=True` by default):
- These sentences are never dropped:
  - sentences mentioning a query entity;
  - sentences containing a number that appears in the query;
  - sentences containing a discriminative query term (one found in at most 25% of the sentences).
- A kept sentence that opens with an anaphor ("It", "Its", "They", ...) brings its preceding sentence.
- The output can exceed the budget; this is reported as `over_budget`.

The old compressor lost accuracy mainly through dangling pronouns that re-attached facts to the wrong
entity. Retention 0.86-0.90 vs reader accuracy 0.64-0.68 shows this.

Caveat: I wrote this benchmark and the protection rules, so the rules fit it. A paraphrased query that
shares no entity, number or term with the fact is not protected.

## 4. Latency (REAL, best of 3, this container)

| path | before | after | output |
|---|---|---|---|
| `select_history` 64 turns x 262k chars, prose with identifiers | 1.54 s | **0.082 s** | identical |
| `select_history` 64 x 262k, adversarial dense identifiers | 2.11 s | 0.53 s | identical |
| `compress` 1000 sentences | 1.50 s | 0.067 s | identical selection (unprotected) |
| `compress` 3000 sentences | 2.60 s | 0.16 s | identical selection |

- `select_history` / `excerpt`: the hot spot was re-tokenising every candidate window and whole turn
  with `search_terms`. The new `context_budget.TermCounter` uses `str.find` plus O(len(term)) checks of
  the token boundaries for both tokenisations, so it returns the same count. It is property-tested
  against the reference on random ASCII and Unicode text (including the Kelvin sign and İ, which fall
  back to the reference path).
- `compress`: redundancy is now updated incrementally (O(n) per pick instead of O(n·k)).
