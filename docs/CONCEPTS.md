# Vincent — concepts: mathematics, implementation, limitations, evaluation

Each section: **Math** (what is optimised/computed) · **Impl** (where) · **Limits** (honest) · **Eval** (how it is checked, and where the measured numbers are: `docs/RESULTS.md`).

## 1. Objective verifiers (`vincent/verifiers.py`)
**Math.** Numeric answers: exact `Fraction` equality, else `|a-b| ≤ tol·max(1,|b|)`. Symbolic: `simplify(a-b)=0` after a character whitelist and name allow-list (model text is never `eval`'d). Code: pass iff solution+asserts exit 0 in a separate interpreter (`-I`, rlimits CPU/AS/FSIZE/NPROC, scrubbed env, temp cwd, timeout); score = fraction of asserts passed. Instruction following: IFEval-style programmatic constraints. Hallucination: abstention on unanswerable items; groundedness (numbers in answer must appear in context).
**Limits.** The sandbox blocks neither network sockets nor determined escapes: run only in a disposable container (Databricks job cluster). Symbolic equivalence is incomplete (`simplify` can time out / miss identities). Factual match is string-based.
**Eval.** `tests/test_evalab.py` (injection attempt `__import__(...)` → not equal, infinite loop → timeout, memory bomb → fail, env not leaked).

## 2. Evaluation lab (`vincent/evalab/`)
**Math.** Accuracy with Wilson 95% interval. Model comparison on identical tasks: paired bootstrap over per-task score differences (mean Δ, 95% CI, P(Δ>0)). Regression gate fails a domain when the CI upper bound < −tolerance (a *statistically clear* regression, not noise). Expert utilisation: normalised entropy `H(p)/log E`, max/mean load, Gini, dead-expert fraction. Routing accuracy with confusion pairs.
**Impl.** `tasks.py` seeded generators (math, logic, code, instruction, science, factual-in-context, long-context needle, hallucination); `split_of(id)` hashes ids into train/dev/heldout (30% heldout); eval seed disjoint from train seeds; `load_jsonl_tasks` adapts local public-benchmark files. Runner is resumable (per-task JSONL), ledgers latency, tokens, GPU peak.
**Limits.** **Built-in suites are synthetic mechanics tests, not public benchmarks.** Scores must never be quoted as GSM8K/MMLU/HumanEval. Real baselines require the public datasets to be supplied (no downloads happen here) and a served model.
**Eval.** Mock `NoisyOracle(p)` models of known accuracy are separated by the lab (`test_lab_discriminates_models`).

## 3. Data factory (`vincent/datafactory/`)
**Math.** *Dedupe:* shingle-set Jaccard via MinHash (signature agreement estimates J); LSH bands×rows retrieves pairs with prob `1-(1-J^r)^b`; exact normalised hash first. *Decontamination:* drop any record sharing a word 8-gram with any eval prompt (GPT-3/Llama criterion). *Difficulty:* empirical `d = 1-(k+½)/(n+1)` from teacher pass-rate, binned 1–5; heuristic ridge model for a-priori estimates. *Quality* ∈[0,1]: unverified ⇒ 0 (hard gate); verified adds structure, length sanity, distinct-trigram ratio, language-consistency terms.
**Impl.** `pipeline.process`: streaming iterator → schema → decontam → dedupe → **verify (cached)** → quality → shard; checkpoint = consumed count + dedupe state + accepted line count; replay after interruption is byte-identical (tested). `synth.py`: programmatic generators with solutions correct by construction and re-verified (math, logic, code-with-tests, instruction, decomposition, 10 languages via instruction wrappers).
**Limits.** Synthetic data teaches format and verified procedures, not breadth of knowledge; multilingual coverage is wrapper-level only. LLM-teacher expansion (notebook 03) is gated by license + explicit authorisation.
**Eval.** Verified-only acceptance, duplicate rejection, decontamination (0 contaminated kept), resume-equality tests; acceptance statistics in RESULTS.

## 4. Trainable routing + model selection (`engine/router.py`)
**Math.** MLP `softmax(W₂ ReLU(W₁x+b₁)+b₂)` over hashed text embeddings, cross-entropy + L2, Adam; confidence = max prob, calibrated by temperature `T = argmin NLL(softmax(z/T))`. Online update = reward-weighted CE step. Model/expert choice = Thompson-sampling bandit: `θ~Beta(α,β)`, pick `argmax θ − λ·cost`.
**Limits.** Hashing embeddings are lexical; the production path should swap in a neural embedder (same interface). Bandit assumes stationary rewards.
**Eval.** Held-out-seed routing accuracy vs the regex router (RESULTS), ECE before/after calibration.

## 5. Adaptive test-time compute (`engine/reasoning.py`, `engine/engine.py`)
**Math.** Self-consistency: plurality over canonicalised answers (numerically-equal merged). *Adaptive stopping:* with `n` samples and top count `k`, posterior of the top answer's frequency is `Beta(k+1,n−k+1)`; stop when `P(f>½) ≥ τ` (τ=.95; .85 for budgets ≤3). Confidence = `(k+1)/(n+2)`, then Platt-calibrated `σ(a·logit(c)+b)`. Effort tiers `none/low/medium/high` set max samples, verification, decomposition, correction rounds. A judge in the debate step may only *choose among candidates* (design fix found in testing: a re-solving judge replaced a good vote with one noisy sample). Corrections are adopted only if they pass verification.
**Limits.** Gains depend on error independence across samples; correlated systematic errors are not fixed by voting. Simulated backends validate the control logic, not capability.
**Eval.** Simulated-solver study: accuracy vs calls per effort tier; "easy prompts cost ≈2 calls" (RESULTS).

## 6. Memory & RAG (`engine/memory.py`)
**Math.** Score `s = cos(q,m)·exp(−w·age/half-life)`; MMR re-rank `argmax λs − (1−λ)·max_j cos(m,picked_j)`; semantic tier = k-means centroids (representatives as summaries) used to narrow search when n>200. Vectorised search is one matmul; add is amortised O(1) (old store: O(n) scan per add).
**Limits.** Hash embeddings; no cross-session persistence beyond JSONL; consolidation does not rewrite memories into abstractions (no LLM summarisation).

## 7. Supervised fine-tuning, LoRA, QLoRA (`training/algos.py`, `lora.py`)
**Math.** SFT: masked token CE. LoRA: `W' = W + (α/r)BA`, `B=0` at init (training starts at the base function). QLoRA: base stored NF4 (blockwise absmax, 64-wide), dequantised in forward; gradients flow only through `A,B`. Adapter fusion by concatenation is exact for a sum of deltas.
**Limits.** NF4 here is the CPU reference; production uses bitsandbytes. Quantisation error compounds on very small models.
**Eval.** Base weights bit-identical after LoRA training; merge ≡ unmerged logits (max |Δ|=1.5e-5); QLoRA trains.

## 8. Multi-teacher distillation (`algos.multi_teacher_kd_loss`, `distill.py`)
**Math.** `L = T²·KL(Σᵢ wᵢ pᵢᵀ ‖ p_θᵀ)`; weights static, entropy-adaptive `wᵢ∝exp(−Hᵢ/τ)`, or label-agreement `wᵢ∝exp(−CEᵢ(gold)/τ)`. Frozen API teachers give text only → sequence-level SFT on records accepted by the verifier or by ≥k-teacher consensus. Parallel inference with a thread pool. **License gate runs before any call (fail-closed).**
**Limits.** Entropy weighting trusts confident-but-wrong specialists (observed, RESULTS). Cross-tokenizer logit KD is not implemented (needs alignment).

## 9. Deep mutual learning + collaborative verification (`dml_loss`, `distill.cross_verify`)
**Math.** Peer k: `L_k = CE_k + α·mean_{j≠k} KL(p_j ‖ p_k)` with peers detached. `cross_verify`: peers propose, every peer scores every candidate by length-normalised log-likelihood, winner = (verified, mean peer score); losers → DPO rejects.
**Limits.** DML is a regulariser; its benefit is regime-dependent. Measured effect on the tiny model is within noise (RESULTS) — do not assume gains at scale without an ablation in the lab.

## 10. Preference + RL (`dpo_loss`, `grpo_loss`, `rollout`)
**Math.** DPO: `−log σ(β[(log π(y_w)−log π_ref(y_w))−(log π(y_l)−log π_ref(y_l))])`. GRPO: group advantage `Aᵢ=(rᵢ−mean)/(std+ε)` (also `dr_grpo`, `rloo`), clipped ratio objective, optional k3 KL. RLVR = GRPO with programmatic verifier reward. Rejection sampling: keep shortest verified sample per prompt, SFT on it.
**Limits.** RLVR needs a base that already solves a non-trivial fraction (zero-variance groups give no gradient: `frac_pos` is logged). HF `generate` rollouts are slow for 32B — use vLLM rollouts for long runs.
**Eval.** Dense-reward bandit sanity (reward 0.003→0.94 in 60 iterations); verified-reward arithmetic gains (RESULTS).

## 11. Model merging (`training/merge.py`)
**Math.** SLERP on flattened tensors; TIES = trim top-k% |τ|, elect sign by Σ, disjoint mean; DARE = random drop `p` + rescale `1/(1−p)` (unbiased); task arithmetic `θ₀+λΣτᵢ`. Incompatible key sets/shapes raise.
**Limits.** Works when fine-tunes share a base and stay in a roughly linear regime. **On the tiny arithmetic LMs, cross-task specialist merges fail (RESULTS)**; same-task soups succeed. Gate every merge through the lab.

## 12. MoE + load balancing (`tinylm.MoEFFN`)
**Math.** Top-k routing with renormalised gates; aux loss `E·Σₑ fₑPₑ` (≥1, =1 at perfect balance).
**Eval.** Utilisation entropy/max-to-mean with and without aux loss (RESULTS). Production MoE (Qwen3-30B-A3B): LoRA on attention only (experts are 128 small matrices) — encoded in the estimator.

## 13. Curriculum, weakness targeting, HPO (`curriculum.py`, `hpo.py`)
**Math.** Pacing `g(t)=min(1,g₀+(1−g₀)t/T)`; weakness weights `p_d ∝ (e_d+floor)^γ`; successive halving keeps the top 1/η at each η× budget rung (13 objective calls instead of 27 full runs in the test).
**Limits.** Small-budget rankings can mis-order configs whose advantage appears late (e.g. low-lr/long-run).

## 14. Trainer, checkpointing, memory estimator (`trainer.py`, `estimator.py`)
Atomic checkpoints (tmp+`os.replace`), newest-valid fallback past corrupted files, SIGTERM-triggered save, non-finite-gradient step skipping, early stopping with best-weights restore, deterministic `batch_fn(step)` ⇒ resumed run is bit-identical (tested, including a deliberately corrupted newest checkpoint). Estimator: weights+grads+optimizer+activations(checkpointing)+logits; time = tokens·FLOPs/(peak·MFU). **All GPU numbers are estimates until calibrated by notebook 00.**

## 15. Serving (`vincent/serve/`)
OpenAI-compatible `/v1/chat/completions` with real incremental SSE, stop sequences (cross-chunk safe), usage accounting, `reasoning_effort`, model@version/aliases, promotion gate (candidate must carry a passing eval record and not regress vs stable), fail-closed auth with brute-force throttling, backends: local transformers, vLLM/any OpenAI-compatible upstream, tiny local model, mock.
