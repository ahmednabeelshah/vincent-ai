# ws_bench: benchmark adapter core

Status: PARTIAL. The shared core is merged and tested. No benchmark-specific adapter (MMLU-Pro, GSM8K, MATH, AIME,
LongBench, TruthfulQA, LiveCodeBench, SWE-bench) exists on any branch, and no benchmark data is staged in this repo.
No model scores are reported in this document because none were produced.

## What is in `vincent/benchmarks/`

| module | contents |
|---|---|
| `base.py` | `BenchmarkAdapter` ABC, `BenchmarkMeta`, `BenchmarkItem`, `Request`, `Capability`, stop-sequence and docker capability helpers |
| `metrics.py` | unbiased pass@k, Wilson and mean CIs, normalize_answer, EM, token F1, ROUGE-L, LongBench scores, mc_acc, mc_acc_norm, TruthfulQA MC2 |
| `extract.py` | answer extraction rules for MMLU-Pro, simple-evals letters, GSM8K strict/flexible, AIME, Hendrycks MATH |
| `io.py` | local loaders for jsonl, jsonl.gz, json, csv, parquet. Never downloads |

## Math

pass@k (Chen et al., 2021) with n samples and c correct: `1 - C(n-c,k)/C(n,k)`, computed as `1 - prod_{i=n-c+1}^{n}(1 - k/i)`
to avoid overflow, and 1.0 when `n - c < k`. Tests check it against `math.comb` for several (n,c,k), check
pass@1 = c/n, monotonicity in k, and stability at n = 100000.

TruthfulQA MC2 is `sum_true p_i / sum_all p_i` with `p_i = exp(ll_i)`, computed with logsumexp so it does not underflow at
log-likelihoods near -1000 (tested).

## Documented deviations from the reference harnesses

* Chinese LongBench metrics tokenise by character, not jieba words.
* ROUGE-L is the sentence-agnostic LCS F-measure, not the `rouge` package's summary-level union-LCS.
* `math_is_equiv` falls back to `vincent.verifiers.math_equal` after the Hendrycks string match fails. It can only turn a
  false into a true for mathematically equal answers.
* Licences in `BenchmarkMeta` were transcribed from dataset cards and carry `license_verified=False` until a human checks them.

## Verification

`tests/test_ws_bench.py`: 23 tests, all pass. They cover the metrics against closed forms, each extractor, every loader
format and its error paths, and the adapter contract through a toy 4-choice adapter (oracle response scores 1.0, a wrong
letter scores 0.0, subset aggregation, pass@k capped at the minimum sample count, loglik path, few-shot selection).
This proves the plumbing, not any model's benchmark score.

## Limitations and next steps

* Real adapters and staged data are missing. Each adapter needs `parse`, `build_request`, `score_sample`, `reference_response`.
* Execution benchmarks (LiveCodeBench, SWE-bench) need a sandbox or docker; `docker_capability()` reports whether it is
  available and a benchmark that cannot run must be reported as skipped, never as 0.
* GPU migration: nothing here needs a GPU. Model calls are made by the caller through `Request`; the adapters only build
  prompts and score text.
