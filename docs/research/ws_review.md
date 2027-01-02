# ws_review: survey of public techniques relevant to Vincent

**Citation status.** The web was unreachable in this session (arxiv, huggingface and vendor hosts failed DNS), so every citation is recalled from memory and **unverified**. Check ids before quoting externally. Structured copy: `docs/results/ws_review.json`.

**Evidence separation.** 'Measured here' refers only to the repo's tiny-model or simulated experiments (`docs/results/*.json`, `docs/RESULTS.md`). That is mechanics evidence, not evidence about Qwen3-scale behaviour. Large-model effects come from the cited papers and are not reproduced here.

## Tulu 3 post-training recipe (SFT, DPO, RLVR)
- **Citation (unverified):** Lambert et al., 2024, 'Tulu 3: Pushing Frontiers in Open Language Model Post-Training', arXiv:2411.15124
- **In Vincent:** `vincent/training/algos.py (sft_loss, dpo_loss, grpo_loss)`, `vincent/training/algolab/`, `vincent/datafactory/`, `vincent/evalab/`
- **Measured here (tiny/simulated only):** Tiny model: SFT beat every preference method (DPO 0.143 vs SFT 0.422, ws_algolab.json); RL arms did not beat base at 60 iters; E6 DPO 0.15->0.245 and E7 GRPO 0.087->0.443 in cpu_experiments.json.
- **Gap:** No decontaminated real SFT mixture, no on-policy preference data pipeline, no staged SFT->DPO->RLVR driver on HF models.
- **Priority:** high

## DeepSeek-R1 / GRPO (RL from verifiable rewards, reasoning distillation)
- **Citation (unverified):** DeepSeek-AI, 2025, 'DeepSeek-R1', arXiv:2501.12948; GRPO introduced in Shao et al., 2024, 'DeepSeekMath', arXiv:2402.03300
- **In Vincent:** `vincent/training/algos.py (group_advantages, rollout, grpo_loss)`, `vincent/training/algolab/rl.py`, `vincent/verifiers.py`
- **Measured here (tiny/simulated only):** E7: GRPO with exact reward 0.087->0.443 (operands<=9) but 0.587->0.620 when base already strong (cpu_experiments.json). ws_algolab: GRPO 0.283 vs REINFORCE 0.280, no gain over base (60 iters, p=0.85). Mechanics only; says nothing about R1-scale emergence.
- **Gap:** No HF-model GRPO loop (vLLM rollouts + peft), no overlong/format handling, no DAPO-style variants.
- **Priority:** high

## Qwen3 technical report (thinking modes, thinking budget, strong-to-weak distillation, MoE)
- **Citation (unverified):** Yang et al. (Qwen Team), 2025, 'Qwen3 Technical Report', arXiv:2505.09388
- **In Vincent:** `vincent/serve/infra/budget.py (ThinkingBudgetController)`, `vincent/training/hf.py`, `vincent/research/arch/ (Qwen3-style dense preset)`
- **Measured here (tiny/simulated only):** Budget early exit on a synthetic reasoner: 224 vs 298 thinking tokens at 0.917 vs 0.926 acc (ws_infer.json); mechanics only.
- **Gap:** Student target is Qwen3 but no real fine-tune has been run; no strong-to-weak distillation run.
- **Priority:** high

## STaR / rejection-sampling fine-tuning (RFT, expert iteration)
- **Citation (unverified):** Zelikman et al., 2022, 'STaR', arXiv:2203.14465; Yuan et al., 2023, RFT for math reasoning, arXiv:2308.01825
- **In Vincent:** `vincent/training/algos.py (rejection_sample)`, `vincent/improve/engine.py`, `vincent/datafactory/pipeline.py`
- **Measured here (tiny/simulated only):** E8: 0.23->0.875 with verifier-filtered samples, the largest gain in cpu_experiments.json; ws_improve targeted arm 0.276 vs uniform 0.254 (3 seeds, within noise).
- **Gap:** No rationalisation (hinted retry) step; no multi-iteration loop on a real model; no diversity filter on accepted samples.
- **Priority:** high

## RLVR: reinforcement learning with verifiable rewards
- **Citation (unverified):** Named in Tulu 3 (arXiv:2411.15124); see also DeepSeek-R1 (arXiv:2501.12948)
- **In Vincent:** `vincent/verifiers.py`, `vincent/training/algolab/rl.py`
- **Measured here (tiny/simulated only):** See E7 and the ws_algolab RL table. Verifier harness tested against injection/timeouts (tests/test_evalab.py).
- **Gap:** Verifiers cover synthetic tasks; need real math answer formats (boxed), code unit tests at scale, IFEval-style.
- **Priority:** high

## Process reward models ('Let's Verify Step by Step')
- **Citation (unverified):** Lightman et al., 2023, arXiv:2305.20050 (PRM800K)
- **In Vincent:** not implemented
- **Measured here (tiny/simulated only):** Not implemented, nothing measured.
- **Gap:** No PRM or step-level labels; outcome verifiers only.
- **Priority:** low

## Math-Shepherd (automatic process supervision by Monte-Carlo rollouts)
- **Citation (unverified):** Wang et al., 2023, arXiv:2312.08935
- **In Vincent:** `vincent/engine/reasoning.py (adaptive_consistency, voting only)`
- **Measured here (tiny/simulated only):** Not implemented. Engine voting measured only on a simulated solver (RESULTS.md engine table).
- **Gap:** No step-value estimation, no best-of-n reranker.
- **Priority:** low

## Test-time compute scaling (best-of-n, self-consistency, verifier search, budget forcing)
- **Citation (unverified):** Snell et al., 2024, 'Scaling LLM Test-Time Compute Optimally Can be More Effective than Scaling Model Parameters', arXiv:2408.03314; Wang et al., 2022 self-consistency, arXiv:2203.11171; Muennighoff et al., 2025 s1, arXiv:2501.19393
- **In Vincent:** `vincent/engine/engine.py`, `vincent/engine/reasoning.py`, `vincent/serve/infra/budget.py`
- **Measured here (tiny/simulated only):** Simulated solver with known error model: accuracy 0.755 (1 call) -> 0.910 (8.3 calls) with adaptive stopping (RESULTS.md, engine_data.json). Control logic only.
- **Gap:** Never run against a real model; difficulty-conditioned allocation not validated on real data.
- **Priority:** high

## Distillation from reasoning models (sequence-level KD, multi-teacher)
- **Citation (unverified):** DeepSeek-R1 distilled models (arXiv:2501.12948); Hinton et al., 2015, arXiv:1503.02531; Hsieh et al., 2023, 'Distilling Step-by-Step', arXiv:2305.02301
- **In Vincent:** `vincent/training/distill.py`, `vincent/training/algos.py (multi_teacher_kd_loss, teacher_weights)`
- **Measured here (tiny/simulated only):** E5: label-agreement weighting 0.92/0.90 vs entropy weighting 0.41/0.20 vs static 0.32/0.21 (cpu_experiments.json); DML vs independent no benefit (E4). Teacher licence must pass the gate (licenses.yaml).
- **Gap:** No teacher-trace generation pipeline with licence gate on real teachers; no trace length/quality filters.
- **Priority:** high

## Model merging: task arithmetic, TIES, DARE, SLERP, model soups
- **Citation (unverified):** Ilharco et al., 2022, arXiv:2212.04089; Yadav et al., 2023 (TIES), arXiv:2306.01708; Yu et al., 2023 (DARE), arXiv:2311.03099; Wortsman et al., 2022 (soups), arXiv:2203.05482
- **In Vincent:** `vincent/training/merge.py`, `vincent/training/merge_lab/methods.py`
- **Measured here (tiny/simulated only):** Same-task merges retain 1.00 (E9). Cross-task specialists near chance (<=0.10) vs 0.89-0.92 (E9). ws_merge.json: uniform TA 0.335, DARE 0.331, TIES 0.294, specialists 0.417; no method significantly beats uniform.
- **Gap:** Untested on real LoRA/full fine-tunes at billion-parameter scale; keep behind the eval gate.
- **Priority:** medium

## Mixture of experts (Switch, Mixtral, DeepSeekMoE)
- **Citation (unverified):** Fedus et al., 2021, arXiv:2101.03961; Jiang et al., 2024 (Mixtral), arXiv:2401.04088; Dai et al., 2024 (DeepSeekMoE), arXiv:2401.06066
- **In Vincent:** `vincent/training/tinylm.py (n_experts, top_k, aux_coef)`, `vincent/research/arch/ (moe preset with shared expert, z-loss)`
- **Measured here (tiny/simulated only):** E10: aux loss gives balance (entropy 0.909->0.997) with a small accuracy cost; ws_arch: moe 0.595 vs dense 0.528, p=0.23 (not significant).
- **Gap:** No expert-parallel training; using pretrained Qwen3-30B-A3B needs only inference/LoRA.
- **Priority:** low

## LoRA / QLoRA
- **Citation (unverified):** Hu et al., 2021 (LoRA), arXiv:2106.09685; Dettmers et al., 2023 (QLoRA), arXiv:2305.14314
- **In Vincent:** `vincent/training/lora.py (LoRA + NF4)`, `vincent/training/hf.py (peft path)`
- **Measured here (tiny/simulated only):** E2: r=8 LoRA 0.015->0.975 with 35k/322k params, base bit-identical; E3 NF4 base keeps `+` at 1.00 (cpu_experiments.json). peft path tested on a tiny random Qwen3.
- **Gap:** No real 32B QLoRA run; memory estimates only (docs/GPU_ESTIMATES.md).
- **Priority:** high

## FlashAttention 1/2
- **Citation (unverified):** Dao et al., 2022, arXiv:2205.14135; Dao, 2023, arXiv:2307.08691
- **In Vincent:** not implemented
- **Measured here (tiny/simulated only):** Not implemented (use framework SDPA/flash kernels on GPU); CPU tiny models gain nothing.
- **Gap:** Enable via attn_implementation in HF on GPU; no repo code needed.
- **Priority:** medium

## Liger-Kernel (fused Triton kernels, chunked loss)
- **Citation (unverified):** Hsu et al., 2024, arXiv:2410.10989
- **In Vincent:** not implemented
- **Measured here (tiny/simulated only):** Not implemented, not measurable on CPU.
- **Gap:** Optional GPU install for memory saving with large vocabularies.
- **Priority:** low

## FP8 training
- **Citation (unverified):** Micikevicius et al., 2022, arXiv:2209.05433; Peng et al., 2023 (FP8-LM), arXiv:2310.18313
- **In Vincent:** `vincent/serve/infra/quant.py (int8/NF4 inference only)`
- **Measured here (tiny/simulated only):** Inference int8: 3.5x smaller, exact match 0.975 equal to fp32, KL 9.6e-5 (ws_infer.json). No FP8 training measured.
- **Gap:** Not needed for fine-tuning on a 96 GB card; revisit for pretraining.
- **Priority:** low

## Benchmark decontamination
- **Citation (unverified):** Brown et al., 2020 (13-gram overlap), arXiv:2005.14165; Touvron et al., 2023 (Llama 2), arXiv:2307.09288; Yang et al., 2023, 'Rethinking Benchmark and Contamination for Language Models with Rephrased Samples', arXiv:2311.04850
- **In Vincent:** `vincent/datafactory/decontam.py`, `vincent/datafactory/scale/contamination.py`
- **Measured here (tiny/simulated only):** ws_data.json: verbatim and single-insertion recall 100%, but substitution every 4-7 words recall 0%; 136/3000 synthetic records contaminated and removed (RESULTS.md).
- **Gap:** No paraphrase/embedding decontamination; no check against real public benchmarks (none staged).
- **Priority:** high

## FineWeb-Edu-style classifier filtering
- **Citation (unverified):** Penedo et al., 2024, 'The FineWeb Datasets', arXiv:2406.17557
- **In Vincent:** `vincent/datafactory/scoring.py (heuristic quality)`, `vincent/datafactory/dedupe.py`
- **Measured here (tiny/simulated only):** Quality score is heuristic only; dedupe measured (ws_data.json: 4,135 near-dups removed of ~32.6k kept). No classifier trained.
- **Gap:** Relevant only for continued pretraining; for post-training use verifier gating.
- **Priority:** low

## Eval methodology: error bars, paired tests, held-out splits, harnesses
- **Citation (unverified):** Miller, 2024, 'Adding Error Bars to Evals', arXiv:2411.00640; EleutherAI lm-evaluation-harness (github.com/EleutherAI/lm-evaluation-harness)
- **In Vincent:** `vincent/evalab/`, `vincent/benchmarks/`, `benchmarks.yaml`
- **Measured here (tiny/simulated only):** Wilson CIs, paired bootstrap, regression gate (tests/test_evalab.py). Many arch/algo gaps are 'not significant at n=3'. No public benchmark executed (ws_bench.json is mechanics only).
- **Gap:** No real model run on any public benchmark; answer extraction not audited against lm-eval-harness.
- **Priority:** high

## DPO and preference variants
- **Citation (unverified):** Rafailov et al., 2023, arXiv:2305.18290
- **In Vincent:** `vincent/training/algos.py (dpo_loss)`, `vincent/training/algolab/preference.py`
- **Measured here (tiny/simulated only):** ws_algolab: DPO 0.143 vs SFT 0.422 (p=0.042), worse on the tiny model; E6 gains only from an under-trained policy.
- **Gap:** Optional after SFT/RLVR; needs beta and length-normalisation sweeps.
- **Priority:** medium

## PagedAttention / continuous batching / speculative decoding
- **Citation (unverified):** Kwon et al., 2023 (vLLM), arXiv:2309.06180; Leviathan et al., 2022, arXiv:2211.17192
- **In Vincent:** `vincent/serve/infra/{paged,scheduler,speculative}.py`
- **Measured here (tiny/simulated only):** Speculative output identical to target at T=0; wall speedup 1.57x (k=2) on CPU, slowdown at T=1 (ws_infer.json). Use vLLM/SGLang adapters in production.
- **Gap:** No real-engine measurement.
- **Priority:** medium

## Top-15 prioritised adoption list

| # | Action | Expected effect (large model, per literature, unverified) | Evidence strength in this repo | Cost |
|---|---|---|---|---|
| 1 | Staged SFT on Qwen3-8B/32B with verified, decontaminated data (QLoRA first) | large, usually the dominant gain (literature) | medium (tiny-model SFT/LoRA work, E1/E2) | 1-2 GPU days |
| 2 | RLVR/GRPO with exact verifiers on top of SFT | medium-large on math/code (literature) | medium (mechanics only, E7) | GPU days plus vLLM rollouts |
| 3 | Rejection-sampling SFT loop from own model with verifier | medium | strong on tiny model (E8 0.23->0.875) | low-medium |
| 4 | Real-model baseline on public benchmarks with CIs and canary checks | enables every other decision | process; high | low (needs staged data) |
| 5 | Strengthen decontamination (paraphrase/embedding) before publishing any score | prevents inflated scores | strong (0% recall measured on substitution) | low |
| 6 | Reasoning distillation from permitted teachers with licence gate | medium-large | medium (E5 weighting); licences unverified | medium |
| 7 | Adaptive test-time compute: self-consistency plus budget forcing at serve time | medium on hard tasks | weak (simulated only) | inference cost |
| 8 | vLLM/SGLang with prefix cache for rollouts and serving | throughput gain (literature) | weak here (CPU) | low |
| 9 | FlashAttention-2 / SDPA flash in HF training | memory and speed only | external | trivial |
| 10 | Keep SFT as default; DPO/SimPO only as ablation | avoids regressions | medium (tiny negative result) | low |
| 11 | Merge only same-base LoRA adapters behind a regression gate | small, uncertain | weak (null/negative on tiny) | low |
| 12 | Weakness-targeted data mixing (improve loop) | small | weak (not significant at n=3) | low |
| 13 | Process reward / best-of-n reranker once real traces exist | medium on math | none here | high (label cost) |
| 14 | Liger kernels for large-vocab loss memory | memory | external | trivial |
| 15 | Defer FP8 training and MoE pretraining | n/a for fine-tuning | none | high |

Tiny-model findings that should temper adoption: preference methods at or below SFT (ws_algolab), RL not above base at 60 iterations (ws_algolab), cross-task merging near chance (E9), DML no benefit (E4), weakness-targeted mixing not significant at n=3 (E11), MoE/hybrid/looped architectures not significantly different from dense (ws_arch).
