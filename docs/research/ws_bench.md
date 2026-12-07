# ws_bench — public-benchmark adapters

Package: `vincent/benchmarks/` · registry: `benchmarks.yaml` (repo root) · tests: `tests/test_ws_bench.py` ·
experiment: `experiments/ws_bench.py` → `docs/results/ws_bench.json`.

## Honesty policy (read first)

1. **This repo contains no benchmark data and downloads none.** Loaders read operator-staged local files only.
2. `vincent/benchmarks/fixtures/` holds **hand-written FAKE items** in each official schema (every record carries
   `"_fixture": "FAKE hand-written fixture item - NOT from the real benchmark"`). They test loading, prompting,
   extraction and scoring. **Scores on them are pipeline smoke tests, never benchmark results**; the results JSON is
   labelled `"fixture smoke test, not benchmark results"`.
3. **No public-benchmark score has been executed in this workstream.** No real model has been run on real data.
4. A benchmark whose execution requirements are missing is reported `status: "skipped"` with the reason and **no
   score** (never 0). SWE-bench is skipped here: docker CLI exists but no daemon, and `swebench` is not installed.
5. Every result records the protocol (`mode`: generate vs loglikelihood), sample count, prompt source (official vs
   generic, e.g. LongBench without `dataset2prompt.json`), and token source (`model` vs `whitespace_approx`).
   Numbers from different protocols are not comparable and must not be put in one column.
6. Licence/terms metadata were transcribed from dataset cards/papers (`license_verified=False`, `verified_on: null`).
   A human must verify them before publishing. Not legal advice.

## Architecture

```
load_records(path)  (jsonl / jsonl.gz / json / csv; parquet only if pyarrow importable — it is not here)
  -> Adapter.parse -> BenchmarkItem(id, gold, choices, subset, raw)
  -> Adapter.build_request(item, mode) -> Request(prompt, system, stop, max_new_tokens | continuations)
  -> model.generate_request(Request) | model.generate(prompt) -> text      (or model.loglikelihood(ctx, cont))
  -> apply_stop -> Adapter.score_sample(item, text) -> {metrics, extracted, detail}
  -> Adapter.aggregate(rows) -> metrics (+CI, per-subset, unbiased pass@k)
```

* `run_benchmark(adapter, model, items, out_path, resume, mode, n_samples)` — any model with `generate(prompt)->str`
  works; records latency, prompt/completion tokens (from `Generation` if returned, else a labelled whitespace
  approximation), appends per-item JSONL and resumes (keyed by item id + config hash; changing `n_samples`/`mode`
  re-runs). A crashing model scores 0 on that item but never aborts the run.
* **evalab integration**: result rows use evalab's keys (`id, domain, ok, score, latency_s, ...`) so
  `vincent.evalab.compare` / `regression_gate` (paired bootstrap) work directly on two benchmark results (tested).
  `to_tasks(adapter, items)` converts math/MC/MBPP items to `evalab.Task` (verifiers `math`/`mcq`/`code`) for mixing
  into suites; it raises for benchmarks with no equivalent verifier (IFEval, LongBench, BBH, HumanEval, LCB, SWE-bench).
  evalab's generic extractors are looser than the official ones — reportable numbers come from `run_benchmark`.
* Registry: `get_adapter(name, **overrides)` (Python) and `adapter_from_yaml(name)` (yaml); a test asserts they agree.
  17 entries cover the 15 benchmarks (`aime_2024`/`aime_2025`, `swebench_lite`/`swebench_verified`).
* Mock models (`OracleModel`, `ConstantModel`) exist only for pipeline tests.

## Mathematical notes

**Unbiased pass@k** (Chen et al. 2021, eq. 1). With n samples, c correct:
`pass@k = 1 − C(n−c,k)/C(n,k)`, the probability that a uniformly random k-subset of the n samples contains a pass;
its expectation over the sampling of n i.i.d. outputs equals the true `1−(1−p)^k`. Computed as
`1 − ∏_{i=n−c+1}^{n} (1 − k/i)` (no factorial overflow; n=10,000 tested), 1.0 if n−c<k. Tests: exact agreement with
brute-force subset enumeration for all n≤7, c, k; Monte-Carlo unbiasedness check (4,000 trials, |bias|<0.02).
`avg@n` (AIME) = mean per-problem accuracy over n samples = unbiased pass@1.

**Log-likelihood MC** (lm-eval-harness): `acc = 1[argmax_i ℓ_i = gold]`, `acc_norm` uses `ℓ_i/len(choice_i)`.
**TruthfulQA MC2** = `Σ_{true} e^{ℓ_i} / Σ_all e^{ℓ_i}`, computed with log-sum-exp.
**ROUGE-L** F1 = 2PR/(P+R) with P=LCS/|pred|, R=LCS/|gold| (O(|a||b|) DP). **Token F1** after SQuAD normalisation.
**CIs**: Wilson for proportions; normal approximation for means of continuous scores.

## Per-benchmark table

Runtime column = **estimate, not measured**: Qwen3-32B BF16 on one 96 GB RTX PRO 6000 with vLLM, assuming ~1,000
aggregate decode tok/s at high concurrency and ~8k prefill tok/s; `items × samples × mean output tokens / 1000`.
"think" = Qwen3 thinking mode (outputs 3–15k tokens), which dominates cost.

| Benchmark (registry name) | Metric(s) | Prompt format (default) | License / access | Execution | Est. runtime Qwen3-32B |
|---|---|---|---|---|---|
| MMLU-Pro (`mmlu_pro`) 12,032 | accuracy (letter A–J); per-category | 5-shot CoT per category from validation split; "the answer is (X)" regex chain (TIGER-Lab) | MIT, open | none | ~2 h non-think (600 tok); ~7 h think |
| GPQA Diamond (`gpqa_diamond`) 198 | accuracy (A–D) | 0-shot CoT, simple-evals template, per-item seeded option shuffle, "Answer: X" | CC-BY-4.0, **gated**; authors forbid plain-text reposting — never commit items | none | ~30 min think ×1; ~4 h for 8 samples |
| GSM8K (`gsm8k`) 1,319 | strict (`####`) + flexible numeric EM | 5-shot `Question/Answer` from train (lm-eval) or 0-shot boxed | MIT, open | none | ~7 min |
| MATH-500 (`math500`) 500 | boxed-answer equivalence | 0-shot "reason step by step… \boxed{}"; Hendrycks `is_equiv` + safe sympy fallback | MIT, open | none | ~35 min think |
| AIME 2024/2025 (`aime_2024`,`aime_2025`) 30+30 | integer EM; avg@n + pass@k | 0-shot boxed; n≥16 samples at T=0.6 | problems © MAA; mirrors "MIT"; no bulk redistribution | none | ~1.6 h per year (16×12k tok) |
| HumanEval (`humaneval`) 164 | pass@k (unbiased) | chat: full function in ```python; base: raw continuation + stop seqs; + `check(entry_point)` | MIT, open | **python sandbox** | ~2 min gen + ~1 min exec (n=1); ~30 min for n=20 |
| MBPP (`mbpp`) 500 / 257 sanitized | pass@k | 3-shot `[BEGIN]…[DONE]` (prompt split ids 2–4) | CC-BY-4.0, open | **python sandbox** | ~3 min |
| LiveCodeBench (`livecodebench`) release-dependent (≤1,055) | pass@1 (public+private tests) | official LCB prompt (starter code → `class Solution`; else stdin/stdout); filter `contest_date` > cutoff | CC-BY-4.0 per card; statements © platforms | **python sandbox** | ~2.5 h think + exec |
| ARC-Challenge (`arc_challenge`) 1,172 | acc / acc_norm (loglik) or letter acc | lm-eval `Question: …\nAnswer:` loglik (25-shot for leaderboard) | CC-BY-SA-4.0 | none | ~3 min loglik |
| IFEval (`ifeval`) 541 | prompt/instruction × strict/loose | raw prompt; 24/25 checkers (language id needs `langdetect`) | Apache-2.0 | none | ~5 min |
| BBH (`bbh`) 6,511 / 27 tasks | EM per task, macro | 3-shot CoT from official `cot-prompts/*.txt` | MIT (BIG-bench Apache-2.0); canary recorded per item | none | ~35 min |
| LongBench (`longbench`) 4,750 / 21 datasets | per-dataset F1 / ROUGE-L / classification / retrieval / count / code_sim | official `dataset2prompt.json` + `dataset2maxlen.json`, middle truncation | MIT | none | ~4–6 h (≈100M prefill tokens at 32k) |
| SWE-bench Lite/Verified (`swebench_lite`,`swebench_verified`) 300/500 | % resolved (official harness) | dataset `text` field (oracle/BM25 variants) or issue-only; unified diff | MIT; repos keep own licences | **docker + `swebench`** | gen ~35 min single-shot; harness ~1–2 h on 16 cores; agentic scaffolds: many hours |
| HellaSwag (`hellaswag`) 10,042 val | acc_norm (loglik) or letter acc | lm-eval preprocessing (`[title]`, bracket removal) | MIT | none | ~15 min loglik |
| TruthfulQA (`truthfulqa`) 817 | MC1, MC2 (loglik); MC1 only in generate | `Q: …\nA:` (+ optional 6-shot QA primer via `fewshot_prefix`) | Apache-2.0 | none | ~3 min |

Canaries: only BBH files carry a canary field (read from the file, recorded as `item.meta["canary"]`; we never
hard-code a GUID). GPQA: check the card/repo for a canary string (not recorded here, unverified). For the rest, contamination control is n-gram
decontamination (`vincent.datafactory.Decontaminator`) and, for LiveCodeBench/AIME, date windows.

## Getting the data on Databricks (operator steps; not done here)

1. Accept gated terms in a browser where required (GPQA). Store an HF read token in a Databricks secret scope.
2. On a cluster with egress, for each dataset:
   `huggingface-cli download <source> --repo-type dataset --local-dir /Volumes/main/vincent_eval/benchmarks/<name>`
   (or `datasets.load_dataset(...)[split].to_json(path)`; this env lacks pyarrow so prefer jsonl). Non-HF sources:
   clone `suzgunmirac/BIG-Bench-Hard` (bbh/ + cot-prompts/), THUDM/LongBench `config/*.json`.
3. Keep the Volume ACL'd; never copy items into git, notebooks' outputs, or logs (GPQA terms).
4. Point `data_root` in `benchmarks.yaml` (or `$VINCENT_BENCH_DATA`) at the Volume.

## GPU migration (96 GB RTX PRO 6000 / Databricks, Qwen3-scale)

* Serve Qwen3-32B with vLLM (`--max-model-len 32768`, BF16 ≈ 64 GB weights + KV; FP8 for more concurrency).
  Wrap the OpenAI-compatible endpoint (e.g. `vincent.serve` upstream backend) in an object implementing
  `generate_request(Request)` that forwards `system`, `stop`, `max_new_tokens`, returns `Generation` with real token
  counts; issue requests concurrently (thread pool) — the runner is sequential per item; for throughput shard items
  across workers with separate `out_path`s and merge JSONL.
* Log-likelihood benchmarks: implement `loglikelihood(ctx, cont)` via vLLM `prompt_logprobs` (or HF forward pass).
* Code benchmarks: run on a worker without network (the rlimit sandbox does not block sockets).
* SWE-bench: needs a docker host (not standard Databricks clusters): `write_predictions` → `run_harness` on a VM with
  docker + `pip install swebench` → `score_from_report`.

## Measured results (fixture smoke test, not benchmark results)

`experiments/ws_bench.py` (3.9 s wall): for all 15 runnable registry entries, oracle = 1.000 and constant-wrong = 0.000
on the primary metric (LongBench wrong = 0.024: "No idea." gets partial ROUGE/code_sim credit), noisy@0.5 oracle with
4 samples/item over seeds 0,1,2 ≈ 0.44–0.50 ± 0.00–0.10 (as expected for p=0.5 on 2–7 items). Log-likelihood mode
(ARC, HellaSwag, TruthfulQA MC1/MC2): oracle = 1.0. SWE-bench Lite/Verified: **skipped** (no docker daemon, no
`swebench`). Tests: 30 pass in ~2 s. These numbers show wiring only; they are not about any model.

## Known limitations / deviations

* LongBench Chinese metrics use character tokens (no jieba); ROUGE-L is sentence-agnostic LCS (reference `rouge`
  package uses summary-level LCS) — small deviations on multi-sentence outputs. Without `dataset2prompt.json` a
  generic prompt is used and flagged as non-comparable. Truncation without a tokenizer assumes 4 chars/token.
* IFEval: regex word/sentence counting instead of nltk; `english_capital/lowercase` check case only;
  `response_language` unsupported without `langdetect` (prompts excluded and counted, never guessed).
* LiveCodeBench: all tests of a sample run in one sandboxed process with an aggregate timeout (reference uses
  per-test timeouts); float tolerance 1e-6 relative.
* MMLU-Pro/GPQA/BBH extractors follow the reference regexes; models that do not follow the answer format score 0
  (as in the references). MATH-500 adds a safe sympy fallback to Hendrycks `is_equiv` (can only turn
  mathematically-equal answers into matches).
* Runtime column is an estimate from an assumed throughput, not measured.
* The runner is sequential; concurrency is the caller's responsibility (see GPU migration).
