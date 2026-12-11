# quantlab: verified quantitative-trading corpus (`data/gptoss/quant_v1`)

> **Accuracy on these tasks is not trading profitability.** Every item is a synthetic calculation or
> procedure-audit task with a uniquely computable answer. A model that scores well here has shown that it follows
> stated conventions and does the arithmetic correctly. That is not evidence of a tradable edge, of profitable
> signals, or of sound live risk management, and the scores should never be reported as such.

Code: `vincent/quantlab/`. Build: `scripts/build_gptoss_quant_corpus.py`. Tests: `tests/test_quantlab_*.py`.

```
OMP_NUM_THREADS=1 python scripts/build_gptoss_quant_corpus.py                 # 6000 / 600 / 1000 rows, ~45 s, CPU
python scripts/build_gptoss_quant_corpus.py --train 12000 --validation 1000 --test-ood 1500 --out <dir>
OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider tests/test_quantlab_*.py   # 141 tests
```

The build is deterministic: the same seed gives byte-identical files. It needs no network and no GPU, and it only
reads the frozen eval sets.

## What it adds

The existing generator in `vincent/quant/tasks` has 8 families: funding, margin, micro, pnl, research, risk,
scanner and sizing. quantlab adds 11 families with 55 sub-families. 7 of the sub-families are held out and appear
only in `test_ood`. quantlab reuses that generator's item contract unchanged: `id, family, split, prompt, reference,
answer, answer_kind, tolerance, meta{params, difficulty, template, variant, ...}`. Prompts end with the instruction
to give working and finish with one `ANSWER: <value>` line. Grading uses the same exact-rational checker
(`vincent.quant.tasks.core.check`).

| family | sub-families (held out = H) | independent check (`alt`) |
|---|---|---|
| `ql_prob` | gambler's ruin, ruin duration (H), Poisson arrivals, Markov regime stationary law (2/3 states), binomial tail | tridiagonal linear system (Thomas algorithm), float log-pmf, matrix-tree cofactors, DP over trades; Monte Carlo in tests |
| `ql_stats` | OLS beta, t-stat of mean, lag-k autocorrelation, AR(1) half-life (given φ / fitted), cointegration hedge ratio and residual | Cramer's rule on raw sums vs. centred moments; raw-sum ACF expansion; float `statistics`/`math` |
| `ql_vol` | EWMA (RiskMetrics) vol, realized vol + annualization, horizon conversion, GARCH(1,1) one-step / long-run, threshold regime label | float recursions; labels decided exactly on squared quantities |
| `ql_book` | depth-walk VWAP fill, slippage vs. mid (bps), top-k imbalance, microprice, queue-position time to fill | clipped cumulative-depth cost; raw forms; exact event simulation |
| `ql_deriv` | Black-Scholes price and delta (tolerance of half a unit in the last place), put-call parity label, funding vs. basis annualized carry, cash-and-carry (H) | 70-digit erf series vs. `math.erf`; regrouped exact carry |
| `ql_sizing` | binary / fractional Kelly, continuous Kelly, vol-target notional, isolated-perp liquidation price/distance, leverage after move (H) | growth-derivative linear equation; two-point root of the equity function; re-quantified notionals |
| `ql_port` | 2-asset min-variance, 2-asset risk parity (ERC), portfolio vol (2–3 assets, PSD check), risk-contribution share (H) | Σ⁻¹1/1ᵀΣ⁻¹1; float bisection on risk contributions; float matrix product; Euler complement |
| `ql_perf` | Sharpe with per-period rf, Sortino with target, max drawdown of compounded returns, CAGR, Calmar (H) | float `statistics`; O(n²) brute-force drawdown; `log1p`/`expm1` |
| `ql_exec` | square-root impact (bps / USDT), implementation shortfall (execution + opportunity + fees), participation-rate time, VWAP performance (H) | float; paper-vs-real portfolio decomposition; solving for the other unknown; aggregate notionals |
| `ql_statarb` | spread z-score, entry signal label, Bonferroni / Holm counts, Bonferroni Sharpe haircut, look-ahead leakage detection (STEP_k / NONE), overfit label from IS/OOS | float z; recursive Holm; `math.erfc` + `NormalDist.inv_cdf`; time-index audit of structured steps; sort-based reselection |
| `ql_calib` | Brier score, ECE from a bin table, ECE from raw forecasts, calibration-bias label, log loss (H) | Σp² − 2Σpy + Σy expansion; integer re-binning; signed-gap aggregation; float logs |

### How each item is verified

1. **Primary solver.** Every primary solver computes in exact `Fraction`s. Square roots, exp, log, Φ and Φ⁻¹ are
   computed with 70-digit `decimal` arithmetic (Φ⁻¹ by bisection to 1e-32). An answer is rounded only when the
   prompt asks for it, and it then gets `tolerance = {"abs": half a unit in the last place}`, measured against the
   30-digit unrounded value in `meta.exact`. Values that terminate within the requested precision are graded
   exactly.
2. **Independent solver.** At generation time an independent solver (the `alt_kind` column above) must agree with
   the primary. Rational quantities must match exactly. Irrational or float paths must match within a relative
   `alt_tol` of 1e-9 (1e-7 for the Sharpe haircut, which goes through Φ⁻¹). Any disagreement raises
   `SolverMismatch`, and the generator never emits that item. Ambiguous instances are rejected: labels near a
   threshold, rounding ties, degenerate data.
3. **Re-verification after assembly.** `verifier.reverify` rebuilds each item from its chat row. It decodes
   `meta.params`, recomputes the answer with the independent solver, and checks four things: the stored answer is
   within tolerance, the reference passes the checker, every hard negative fails it, and the kind-specific facts
   hold. In the last build it checked 8223 rows (train 6485, validation 653, test_ood 1085) with **0 failures**.
   Any single failure aborts the build.
4. **Monte Carlo cross-checks** (tests). Gambler's ruin and the binomial tail are checked with 20k paths each at 5
   standard errors. The Markov stationary share is checked with a 200k-step chain to within 0.01.

## Data-infrastructure features (`vincent/quantlab/infra.py`, `abstain.py`)

- **Difficulty curriculum.** Every item has a difficulty from 1 to 5, set from the number of steps, series length,
  annualization, and the held-out or extrapolated ranges. `train.jsonl` is written in curriculum order: difficulty
  ascending, then plain before derived items, with families interleaved by a deterministic hash. Each row records
  `meta.curriculum_rank`. Pass `--order shuffle` to turn the ordering off.
- **Hard negatives** (`meta.hard_negatives`). These are plausible wrong answers, each tagged with an error type:
  `SIGN_ERROR`, `UNIT_SCALE` (fraction/percent/bps, hours/minutes), `ANNUALIZATION_ERROR`, `OFF_BY_ONE`
  (n vs. n−1, lag, strict bound), `MISSING_TERM`, `INVERTED_RATIO`, `COMPLEMENT_ERROR`, `COMPOUNDING_ERROR` or
  `WRONG_FORMULA`. Each one comes from an explicit wrong formula in the variant's `neg` hook (for example ×365
  instead of ×√365, population SD, or an undiscounted strike). Generic sign slips are suppressed for quantities that
  cannot be negative. Every negative is confirmed to fail the checker. 86% of train rows carry at least one, so
  they can be used directly as rejected completions in preference data.
- **Counterfactuals** (`kind=counterfactual`). The prompt shows scenario A and its answer, then scenario B with
  exactly one input changed: a scalar, or one element of a series. B is re-solved and re-cross-checked. The
  re-verifier confirms that exactly the recorded key differs and that both answers reproduce.
- **Error detection** (`kind=error_detect`). The prompt is a draft solution whose final value carries one planted
  error produced by a labelled wrong formula. The answer is the error type, and the reference also gives the
  corrected value. The re-verifier recomputes the planted value from its wrong formula.
- **Self-correction** (`kind=self_correct`). The draft is wrong (70%) or correct (30%). The answer is always the
  correct value, so the model learns both to fix wrong drafts and to confirm right ones.
- **Abstention** (`kind=abstain`, 12 generators). Each prompt is under-specified or contradictory, and the answer is
  `ANSWER: INSUFFICIENT`.
  - Under-specified: missing Kelly odds, BS volatility, sampling frequency, leverage, correlation or tenor.
  - Contradictory: crossed book, transition row not summing to 1, probability above 1, α+β ≥ 1 with a long-run
    level requested, a constant regressor, n = 1 with a sample SD requested.

  Each item stores a re-executable reason. For under-specified prompts the reason evaluates the target at two
  admissible values of the missing input and shows the answers differ; for contradictory prompts it runs an
  explicit consistency check. To keep abstention from becoming a cue, the same "reply INSUFFICIENT" hint also
  appears on 15% of computable items, where abstaining is graded `abstain`, i.e. wrong.
- **Adversarial** (`kind=adversarial`). Each prompt adds either irrelevant distractor numbers or misleading framing
  (a confident claim of a specific hard-negative value). The answer does not change, and the reference explicitly
  dismisses the distractor or the claim.
- **OOD split** (`test_ood`). It differs from train on these axes:
  - prompt templates and instruction phrasings that never appear in train;
  - split-owned log bands (interleaved, `core.banded`) and extrapolated integer ranges (longer series, more book
    levels, larger N);
  - a disjoint ticker pool;
  - 7 held-out sub-families (232 of 1000 rows).

  Each row records these axes in `meta.ood_axes`. Validation also uses its own templates, bands and symbols.

Kind mix in train: base 60% (15% of these carry the abstention hint), adversarial 11%, counterfactual 8%,
error_detect 7%, self_correct 7%, abstain 7%.

## Row format

```json
{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "<prompt>"},
              {"role": "assistant", "content": "1. ...\n2. ...\nANSWER: <value>"}],
 "meta": {"id": "...", "family": "ql_vol", "variant": "vol.garch", "kind": "base", "split": "train",
          "difficulty": 3, "template": 1, "answer": "3.933", "answer_kind": "decimal",
          "tolerance": {"abs": "0.0005"}, "exact": "3.932814...", "unit": "%", "params": {...},
          "hard_negatives": [{"answer": "15.467", "error_type": "MISSING_TERM"}], ...}}
```

`vincent.quantlab.verifier.item_from_row` turns a row back into a gradable item, and `verify_reply(item, reply)`
grades a reply. Grading is abstention-aware and inherits the core parser: `<think>` stripping, hedges across several
distinct `ANSWER:` lines graded as `format`, and inline "ANSWER:" text inside prose ignored. A separate harmony
formatter can convert the `messages` directly.

## Last build (`data/gptoss/quant_v1/manifest.json`)

| split | rows | size | difficulty 1/2/3/4/5 | variants |
|---|---|---|---|---|
| train | 6000 | 10.5 MB | 91 / 1542 / 2357 / 1370 / 640 | 48 + 12 abstention |
| validation | 600 | 1.0 MB | 5 / 112 / 232 / 163 / 88 | 48 + 12 |
| test_ood | 1000 | 1.8 MB | 5 / 112 / 325 / 302 / 256 | 55 + 12 |

Every family has 470–600 train rows. The manifest records the file sha256s, the per-family / difficulty / kind
counts and the per-variant metadata (band parameters, counterfactual keys, `alt_kind`).

**Dedupe** runs across splits, and the evaluation splits win any conflict. It removes rows that match on:
- the exact normalized prompt hash;
- the sorted multiset of numeric literals (at least 3);
- (family, params), which is the same key as the contamination `param_tuple` check.

The last build dropped:
- train: 34 numeric, 12 params, 1 exact;
- validation: 2 numeric, 4 exact;
- test_ood: 6 numeric, 2 exact.

All of these duplicates were within a split; none crossed splits. Generation over-produces by 8% and trims back to
size while keeping the kind mix.

**Contamination.** The build runs `vincent.quant.evaluation.contamination.check` (exact, ngram8, numeric_tuple,
param_tuple, holdout and canary) of `frozen_test_v1` (set `ae45ce48…`, 480 items) and `frozen_validation_v1`
(`7cca9448…`, 240 items) against the output files. The frozen sets are only read, and `load_eval_set` verifies
their digests.
- `train.jsonl` must pass the full check. Last build: 0 exact / ngram8 / numeric / param hits, 0 holdout
  violations, max 8-gram containment 0.049 (test) and 0.044 (validation).
- `validation.jsonl` and `test_ood.jsonl` must show zero overlap hits. Last build: 0 hits, max containment 0.043
  and 0.030. The frozen sets' holdout-axis rule does not apply to these files: they are never trained on, and their
  `holdout_variant=true` rows are quantlab's own held-out sub-families.
- An internal OOD check treats our validation and test_ood as eval sets against our train with the same checker.
  Last build: passed, 0 hits, max containment 0.39 and 0.60 (threshold 0.8).

The build writes to a staging directory and moves files into place only after every report passes. Otherwise it
deletes the staging directory and raises `ContaminationRefused`; `tests/test_quantlab_infra.py` covers this by
injecting a frozen test prompt.

## Limitations

- All data is synthetic, with no market data. Prices, books and series are sampled from simple generators (Gaussian
  returns, AR(1) spreads), so the distributions are not realistic market dynamics.
- The look-ahead leakage items draw on a fixed library of 15 procedure sentences, so the OOD signal there comes
  mostly from step count and template. Error-type labels follow the taxonomy above; in a few variants two labels
  (e.g. `MISSING_TERM` vs. `WRONG_FORMULA`) are close in meaning, and the label is whatever the generating wrong
  formula was declared as.
- Some parameters, such as the GARCH α/β and the Kelly win rate, are not band-split. Cross-split disjointness for
  those variants relies on the other band-split parameters and on the dedupe keys.
- Difficulty 1 is sparse (about 1.5% of train).
- File size is about 1.75 KB per row. 12k train rows is about 21 MB; use `--train` to size the build.
