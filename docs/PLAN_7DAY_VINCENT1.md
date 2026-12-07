# Seven-day execution plan — Vincent-1 (Qwen3-32B student, QLoRA on one 96 GB GPU)

Nothing below starts without your explicit authorisation of (a) GPU credits, (b) weight downloads (~65 GB bf16 for 32B; ~1.2 GB for the 0.6B smoke model), (c) paid teacher API calls. Every notebook defaults to `DRY_RUN=true`.

**Budget (GPU hours, estimates — see `docs/GPU_ESTIMATES.md`; MFU 30% is an assumption to be calibrated on Day 1):**

| Item | GPU h | Notes |
|---|---|---|
| Day-1 calibration + smoke (0.6B) + base-model eval | ~6 | measured MFU replaces the assumption; all later numbers rescale |
| HPO on 1.7B proxy | ~6 | successive halving, resumable |
| SFT 32B QLoRA, 40M tokens | ~17 | ≈ 1.3 steps/s-equivalent at seq 4096; checkpoint every 100 steps |
| Rejection-sampling SFT, 15M tokens (+ vLLM sampling ~4 h) | ~10 | verifier-filtered self-generated data |
| DPO, 15M tokens | ~6 | reference = adapter-off policy (no 2nd 32B copy) |
| GRPO/RLVR, 20M tokens ×3 rollout overhead | ~25 | vLLM rollouts cut this substantially |
| Final eval + merge + serving smoke | ~8 | |
| Contingency (20%) | ~16 | |
| **Total** | **≈ 95 GPU h** | ~4 days of pure GPU time inside the 7-day window |

Parallel cheaper path to evaluate on Day 2: **Qwen3-30B-A3B** (3.3B active params ⇒ roughly 10× fewer FLOPs/token than the dense 32B; LoRA bf16 fits at ~69 GB). Caveat: HF MoE kernels are slow and adapting attention-only limits capacity — decide with the Day-2 proxy numbers, not assumptions.

## Gates (a day does not start until the previous gate passes)
G0 license gate: a human fills `verified_on` in `licenses.yaml` for the student and each teacher after reading the *current* terms. G1 estimator vs measured memory within 15% on the smoke run. G2 SFT checkpoint beats base on held-out lab suite with CI lower bound > 0 in ≥2 domains and **no domain regression** (regression gate). G3 each later stage must pass the same gate vs the previous stage or it is discarded (the previous adapter is kept).

## Day 0 (no GPU, already built)
Audit, verifiers, lab, data factory, engine, training framework, API, notebooks, tests (see `docs/RESULTS.md`). Remaining human tasks: G0; put public benchmark jsonl files (GSM8K/MATH/HumanEval-style, IFEval, MMLU-Pro subsets…) in a UC volume and register them with `load_jsonl_tasks`; create secret scope for `DATABRICKS_TOKEN`, `VINCENT_API_KEY`.

## Day 1 — calibrate & baseline (~6 GPU h)
`00_env_check` (measured TFLOPS, memory) → `configs/smoke_qwen3_0p6b.yaml` full SFT→eval→merge→serve loop on 0.6B (proves the real HF path end-to-end for pennies) → baseline eval of **base Qwen3-32B** (vLLM) on lab suites + public sets. Output: the baseline numbers every later claim is compared against. `01_data_build` on CPU in parallel (20k+ verified synthetic examples, decontaminated vs all eval sets).

## Day 2 — data & hyper-parameters (~6 GPU h + API spend you authorise)
Teacher expansion (`03_distill_multi_teacher`): only license-cleared Apache-2.0 teachers (gpt-oss-120b via Databricks, Qwen3-30B-A3B); accepted only if the objective verifier passes (else ≥2-teacher consensus). Weakness analysis on the Day-1 baseline → domain mix via `weakness_weights`. `07_hpo` on the 1.7B proxy (lr, rank, alpha) → config for 32B. Decide dense-32B vs 30B-A3B.

## Day 3 — SFT (~17 GPU h)
`02_sft_qlora` with auto-resume (survives pre-emption), early stopping on held-out loss + lab accuracy every 500 steps. Curriculum: easy→hard pacing over the first 30% of steps. Gate G2.

## Day 4 — self-improvement data & preference (~16 GPU h)
vLLM sampling from the SFT model (n=8/prompt) → rejection-sample verified solutions → SFT round 2 (small LR); build preference pairs (verified vs failed samples, never LLM-judge alone) → `04_dpo`. Gate G3.

## Day 5 — RLVR (~25 GPU h)
`05_grpo_rlvr` on math/code/instruction prompts where the SFT model's pass rate is 10–80% (zero-variance groups are filtered: they give no gradient). Monitor `frac_pos`, reward, KL, held-out accuracy; stop on regression. Gate G3.

## Day 6 — specialisation & weakness round (~10 GPU h)
Train per-domain adapters (math/code/science/multilingual) from the best checkpoint; fuse by concatenation or evaluate TIES/DARE merges in the lab (cross-task merges failed on the tiny models — adopt only if the lab says so). One more weakness-targeted round on the lowest domains. Router (`NeuralRouter`) trained on logged routing outcomes; calibrate confidence/ECE on held-out data.

## Day 7 — freeze, serve, report (~8 GPU h)
Final lab run with CIs vs baseline and vs each stage (ablation table: SFT only / +RFT / +DPO / +RLVR / +engine adaptive compute). Merge adapter into bf16 weights, register `vincent-1@v1` in `models.yaml`, `09_serve` (vLLM + Vincent API), run API smoke + latency/throughput profile, promote only through `registry.promote` (needs a passing eval record). Write the cost/quality report (GPU h actually used vs this table).

## Kill criteria
Stop and report (don't burn credits) if: measured MFU < 12% (re-plan sequence length/packing), memory > 90% of estimate envelope, G2 fails after two HPO-adjusted attempts, or any stage shows a regression the gate flags.

## What success looks like (honest)
Measured, held-out improvement of Vincent-1 over the *base* Qwen3-32B on verifiable domains (math/code/instruction) with confidence intervals, plus adaptive-compute savings on easy prompts. It will not by itself match frontier proprietary models; the report quantifies the remaining gap on the benchmarks you supply.
