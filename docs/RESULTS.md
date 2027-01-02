# Measured results (CPU, 4 cores, no GPU, no paid API calls)

Raw data: `docs/results/cpu_experiments.json`, `docs/results/engine_data.json`. Reproduce: `python experiments/cpu_experiments.py` and `python experiments/engine_data_results.py`.
**Read this first.** Everything below is from *tiny byte-level arithmetic LMs (0.29M params)*, *synthetic seeded suites* or *simulated solvers with a known error model*. These results validate that the algorithms are implemented correctly and do real weight updates on a verified objective. They are **not** evidence about Qwen3-32B quality, and **no public-benchmark score is reported** because none was run. Single runs unless stated; differences of a few points are noise.

**Test suite:** 170 tests pass (`pytest tests`, ~67 s CPU) — original 93 + security, verifiers/lab, data factory, engine, training algorithms, HF/PEFT path on a tiny random Qwen3, serving, notebooks executed in dry-run.

## Training algorithms (tiny LMs, exact-match arithmetic accuracy, held-out prompts)
| Experiment | Result | Verdict |
|---|---|---|
| E1 SFT from scratch (`+`, 800 steps) | acc 0.00 → 1.00; weights moved (L2 Δ 28.2) | works |
| E2 LoRA r=8 (new op `-`) | 0.015 → 0.975 with 35k/322k trainable params; **base weights bit-identical**; merged ≡ unmerged (max logit diff 1.5e-5) | works. (Forgets `+`: adapters here replace, not add, behaviour) |
| E3 QLoRA (NF4 base) | quantised base keeps `+` at 1.00; adapters learn `-` 0.995 | works |
| E4 DML vs independent (2 peers, 250 examples, 3 seeds) | 0.278 independent vs 0.283 DML | **no measurable benefit** (within noise) |
| E5 multi-teacher KD (teachers: `+`-expert, `-`-expert; student sees no labels from teachers) | static avg `+`0.32/`-`0.21; entropy-weighted 0.41/0.20; **label-agreement weighted 0.92/0.90**; gold-SFT reference 0.92/0.87 | label-agreement weighting works; entropy weighting fails because wrong specialists are confidently wrong |
| E6 DPO (under-trained policy, verified-vs-wrong pairs) | 0.15 → 0.245 | works (small) |
| E7 GRPO/RLVR, exact verifier reward, no KL (250 iters, G=12) | operands ≤9: **0.087 → 0.443**; operands ≤30: 0.587 → 0.620 | works; gain shrinks when the base is already strong. First attempt (shaped reward + KL, 60 iters) showed no gain — documented because setup matters |
| Sanity: GRPO on a dense bandit | reward 0.003 → 0.935 in 60 iters | implementation verified |
| E8 rejection sampling (n=8, verifier) → SFT | 0.23 → 0.875 (2076/3000 prompts yielded a verified sample) | works (largest gain) |
| E9 merging, same-task fine-tunes | SLERP/TIES/DARE all retain 1.00 | merge code correct |
| E9 merging, cross-task specialists (`-`,`*`) | all methods ≈ chance (≤0.10) vs specialists 0.89–0.92; also with LoRA specialists and smaller LRs | **negative result**: tiny models have no spare capacity to host two tasks. Do not assume merges work; gate through the lab |
| E10 MoE (4 experts, top-1) | aux loss: utilisation entropy 0.909→0.997, max/mean load 1.93→1.09, no dead experts; task accuracy 0.52/0.37/0.41 vs 0.52/0.40/0.50 without | balancing works, with a small accuracy cost here |
| E11 weakness-targeted vs uniform mix (3 seeds, equal compute) | mean-of-min accuracy 0.431 vs 0.391; mean accuracy 0.572 vs 0.599 | trades mean for worst-domain accuracy; **not significant at n=3** |
| E12 HPO (successive halving, 9 configs) | 13 objective calls; best lr 3.4e-3 → held-out 0.997; naive lr 1e-5 → 0.00 | works |
| E13 resume/early-stop | resume after a deliberately **corrupted** newest checkpoint is bitwise identical to the uninterrupted run; patience-3 early stop fired at step 100 | works |

## Engine (simulated solver, known error model — validates control logic only)
| Effort | Accuracy (all) | Calls/task all | Easy: acc / calls | Hard: acc / calls |
|---|---|---|---|---|
| none | 0.755 | 1.0 | 0.967 / 1.0 | 0.553 / 1.0 |
| low | 0.820 | 2.41 | 0.978 / 2.13 | 0.696 / 2.68 |
| medium | 0.888 | 4.89 | 1.00 / 4.25 | 0.825 / 5.50 |
| high | 0.910 | 8.26 | 1.00 / 5.74 | 0.853 / 10.46 |
Adaptive stopping spends fewer samples on easy prompts than hard ones at every tier. A design bug found by this study (judge re-solving replaced a good vote → accuracy *below* single call) was fixed by restricting the debate judge to choosing among candidates. Platt calibration of the confidence: ECE 0.280 → 0.050 (held-out half).

## Router, memory, data factory
* **Router** (480 held-out synthetic prompts, 3 classes, different generator seed): regex router 71.5% → trained MLP 100%. Caveat: train/test share prompt templates, so this is in-distribution; it shows trainability, not natural-language generalisation. Needs real routing logs.
* **Memory** (2,000 items): add 0.045 ms vs 0.443 ms; search 0.79 ms vs 13.7 ms (old store scans 300 records in pure Python).
* **Data factory** (3,000 synthetic records → 1,690 accepted in 7.3 s): 1,174 duplicates, 136 contaminated vs 200-per-domain eval prompts, 0 contaminated kept, 0 unverified accepted. Verification caught a bug in my own instruction-following generator (response too short for its own constraint) — fixed. Diversity is limited (code/instruction templates are few: 85/68 unique accepted), so the programmatic generators are a verified seed set, not a substitute for teacher/real data.

## Not measured (and why)
Hosted-model baselines (offline-only, per your instruction), public benchmarks (no datasets supplied/downloaded), any Qwen3 training, real GPU memory/throughput (estimates only — `docs/GPU_ESTIMATES.md`), the Transformers backend on real weights (tested on a tiny random Qwen3 only), vLLM serving.
