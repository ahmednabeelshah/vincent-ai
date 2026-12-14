# GEMINI_HANDOFF.md — Parallel Research & Engineering Handoff (`dev/gemini-fusion-research`)

## Branch, Baseline & Isolation Status

| Field | Exact Value |
|---|---|
| **Dedicated Branch** | `dev/gemini-fusion-research` |
| **Base Commit (from `dev/neural-fusion`)** | `5d43c88cd5847ec49d88873603ccfb739ef69194` |
| **Verified Upstream CI Baseline Preserved** | GitHub Actions run `49184897485` / job `151306136155` (`SUCCESS`, 27 sampled peers, 29 expansion blocks, `237,772,800` decoded elements, 11 passing regression tests, exact checkpoint reload) |
| **Production Backend / `main` / `Rupaiyya`** | Completely untouched (`api/`, `orchestrator.py`, `vercel.json`, `web/`, `main` unmodified) |
| **Registered Scope Preserved** | All **27 peer models** and all **29 datasets** preserved (`0` excluded, `source_backbone = None`) |

---

## Completed Implementations Across All Five Workstreams

All new code lives cleanly under `vincent/fusion_research/` and `tests/test_gemini_fusion_research.py` to avoid merge conflicts with ChatGPT's active `dev/neural-fusion` checkpoint and Databricks GPU work.

### 1. Advanced Neural Fusion (Highest Priority)
* **`vincent/fusion_research/quant_adapters.py`**
  * `PEER_ARCHITECTURE_PROFILES` + `peer_registry_with_profiles()`: reconciles all **27 registered peers** against `blueprint()` and `active_source_terms_summary_2026-12-13.json` (reusing existing license evidence; zero exclusions).
  * `decode_heterogeneous_tensor()`: unified reference decoder supporting `BF16`, `F16`, `F32`, `FP8_E4M3_BLOCK128` (MiniMax M2 / DeepSeek-V3 with NumPy/Torch cross-check), `FP8_E4M3_UE8M0_BLOCK32` (DeepSeek-V4.1-Flash), and `MXFP4_GROUP32` (Kimi-K3 / GPT-OSS).
  * Architecture-specific peer operator adapters (`unified_branch_factory`): `SwiGLU` (`HeterogeneousPeerBranch`), Kimi `SiTU` (`kimi_situ_expansion.expert_core`), GPT-OSS `ClampedSwiGLUBranch` (`alpha=1.702, limit=7.0`), Nemotron-3 `Mamba2SSMBranch` (causal selective-scan recurrence), and DeepSeek/Kimi/GLM-5 `MLALatentAttentionBranch` (compressed-KV causal attention).
* **`vincent/fusion_research/compression_dedup.py`**
  * `ChunkedTensorDeduplicator`: content-addressed chunk store realizing actual lossless physical storage deduplication **only** for bit-exact chunks in matching semantic slots (`approximate_pruning_performed = False`).
  * `quantize_groupwise_int8`, packed 4-bit `quantize_groupwise_nf4` (2 nibbles/byte), and `compress_low_rank_plus_quantized` (**LoQ**: FP16 top-$r$ SVD outlier factors + group-wise NF4/INT8 residual) with `measure_compression_distortion` measuring both weight Frobenius error and functional activation distortion.
* **`vincent/fusion_research/progressive_fusion.py`**
  * `linear_sum_assignment_max()`: pure-NumPy exact Hungarian algorithm (zero SciPy dependency).
  * `align_experts_functionally()`: aligns experts using combined router-cosine + activation `linear_cka` and **rejects** pairs below functional correlation gates (never assuming shape equality implies semantic compatibility).
  * `whitened_svd_bridge()`: input-covariance Cholesky-whitened SVD minimizing functional error $\|(W - \hat{W})X\|_F^2$.
  * `build_progressive_fusion_plan()`: deterministic 3-wave Databricks Free Edition memory-bounded schedule across all 27 peers with `ReceiptStore`/`work_key` caching.
  * `graft_progressive_wave()`: supports multi-wave progressive appending onto `PeerBlockBank` with zero-gain bit-exact parent parity verification and optional whitened-SVD bridge initialization.

### 2. Complete 29-Dataset Preparation
* **`vincent/fusion_research/dataset_pipeline.py`**
  * `resolve_all_29_datasets()`: classifies all **29 registered datasets** from `dataset_evidence_receipt_2026-12-13.json` into `phase_1_trading_finance` vs `phase_2_general_intelligence` with explicit access/rights/split-risk resolution actions (`excluded_datasets = 0`, `trading_first_enforced = True`, `general_phase_locked_until_trading_acceptance = True`).
  * `normalize_chat_record()` & `evaluate_record_quality()`: Unicode NFKC, `<think>` -> `<|vincent_think|>` canonicalization, stub/placeholder/unclosed-fence/trigram-repetition rejection, and 3-tier difficulty scoring.
  * `MinHashDeduplicator`: exact SHA-256 + 64-permutation LSH MinHash (`bands=16`, 5-gram shingles, exact Jaccard verification).
  * `ContaminationGuard`: blocks exact hashes, 13-gram substring overlaps, `parameter_signature`/`trade_id` leaks, and temporal boundary crossings (`created_ms >= earliest_test_timestamp_ms`).
  * `process_and_partition_stream()` + `PackedMemmapDataset`: deterministic hash-grouped `train` / `validation` / `independent_test` splitting with verified zero cross-partition overlap, `.jsonl.gz` output, and zero-copy `uint32`/`int32` `numpy.memmap` packed token shards.

### 3. Advanced Unified Training Methodology
* **`vincent/fusion_research/unified_training.py`**
  * `estimate_databricks_free_memory()`: exact RAM/VRAM budget check for Databricks Free Edition 16 GB CPU and 24 GB A10G.
  * `apply_yarn_rope_scaling()`: YaRN NTK-by-parts RoPE frequency interpolation extending `VincentLatentAttention` context lengths (e.g. `512 -> 2048 -> 8192`).
  * `build_differential_param_groups()`: separate LR/decay groups for native core, routers, peer bridges, and progressive `PeerBlockBank.gains`.
  * `OnlineDiagonalEWC`: empirical Fisher diagonal accumulation on Phase 1 trading anchor batches + quadratic forgetting-prevention penalty.
  * `pcgrad_step_gradients()`: exact Projected Conflicting Gradients for multi-task joint updates.
  * `router_z_and_diversity_losses()`: Router Z-loss + peer bridge orthogonality regularization to prevent peer collapse.
  * `CurriculumBatchScheduler` & `UnifiedVincentTrainer`: cosine decay with warmup, gradient accumulation, optional frozen-parent anchor KL replay, and SHA-256-verified resumable checkpoints (`save_resumable_state` / `load_resumable_state`).

### 4. Independent Contamination-Resistant Evaluation
* **`vincent/fusion_research/eval_suite.py`**
  * `build_independent_eval_tasks()`: parametric eval-salted (`INDEPENDENT_EVAL_SALT`) fresh tasks across 5 behavioral domains: `math_and_logic`, `coding_and_autonomous` (isolated `subprocess` sandbox verifier), `trading_and_finance` (exact `Decimal` PnL/sizing/profit-factor/liquidation), `science_and_knowledge`, and `instruction_self_correction_long_context` (JSON constraints, arithmetic self-correction, long-context needle retrieval).
  * `evaluate_candidate()`: integrates `ContaminationGuard`, 6th-domain **27-peer knowledge retention & functional contribution audit** (`verify_peer_functional_contributions`), 95% Wilson intervals, `compare_eval_reports()`, and machine-checkable Phase 1 (Trading) -> Phase 2 (General) `evaluate_acceptance_gates()`.

### 5. Optimization & Production Readiness
* **`vincent/fusion_research/inference_runtime.py`**
  * `LatentKVCache` + `VincentStandaloneEngine`: incremental compressed-KV attention caching `[B, T, kv_latent_dim]` (`2 * d_model / kv_latent_dim` memory compression) with exact causal parity vs full recomputation, sparse top-$k$ peer routing toggle, and automatic loader compatibility for both base `VincentNativeLM` and `PeerBlockBank`-expanded checkpoints (`load_any_vincent_checkpoint`).
  * `VincentOpenAIAdapter`: OpenAI-compatible `/v1/models`, `/v1/chat/completions`, and SSE streaming contract (`data: [DONE]`) with exact token accounting, isolated from production `api/`.
  * `run_production_readiness_checks()`: verifies KV-cache logit parity (`max_abs_err <= 1e-4`), checkpoint load latency, SSE conformance, and tokenizer compression ratio.

### Coordinated Runner & Regression Suite
* `vincent/fusion_research/run_research_suite.py`: executes all 5 workstreams end-to-end offline using real 27-model / 29-dataset registries and synthetic fixtures (`synthetic_weights_only = True`).
* `tests/test_gemini_fusion_research.py`: full pytest suite covering every workstream.

---

## Verification Status & Unresolved Blockers

| Check | Status | Details |
|---|---|---|
| **Code Implemented & Pushed to `dev/gemini-fusion-research`** | **VERIFIED** | Pushed via GitHub MCP (`vincent/fusion_research/*`, `tests/test_gemini_fusion_research.py`, `GEMINI_HANDOFF.md`). |
| **Live CI / Pytest Execution on `dev/gemini-fusion-research`** | **UNVERIFIED (TOOLING BLOCKER)** | This Gemini session has GitHub MCP only (no local shell, no Databricks connector), and the GitHub MCP token returns `403 Forbidden` when creating/updating `.github/workflows/*.yml` (missing `workflow` OAuth scope). Existing push-triggered workflows filter on `branches: [dev/neural-fusion]` only, so CI did not auto-run on `dev/gemini-fusion-research`. **No test execution or live pass is claimed until actually run.** |
| **Full-Weight Source Integration & GPU Training** | **OUT OF SCOPE / CHATGPT LANE** | Owned separately by ChatGPT via Databricks MCP + private checkpoints. Do not claim complete source-model fusion or frontier intelligence from sampled/synthetic runs. |
| **External Dataset Admission (`29/29`)** | **PENDING UPSTREAM RIGHTS/ACCESS** | All 29 datasets are retained and classified; admission remains gated on upstream rights/access resolution and 13-gram decontamination (`admitted_for_training = False`). |

---

## Integration Instructions for ChatGPT / CI / Databricks

1. **Run the complete regression suite on `dev/gemini-fusion-research` (free CPU):**
   ```bash
   git fetch origin dev/gemini-fusion-research
   git checkout dev/gemini-fusion-research
   python -m pytest -q tests/test_gemini_fusion_research.py
   python -m vincent.fusion_research.run_research_suite --out /tmp/vincent_gemini_research
   ```
2. **Integrate into `dev/neural-fusion` (conflict-free):**
   * All files are isolated under `vincent/fusion_research/`, `tests/test_gemini_fusion_research.py`, and `GEMINI_HANDOFF.md`. Cherry-pick or merge `dev/gemini-fusion-research` into `dev/neural-fusion` after CI green.
3. **Wire into ChatGPT's private Databricks A10G pipeline:**
   * Swap `branch_factory` in `all_peer_expansion.py` / Notebook 45 with `vincent.fusion_research.quant_adapters.unified_branch_factory` to enable native `Mamba2SSMBranch`, `ClampedSwiGLUBranch`, and `MLALatentAttentionBranch` alongside GLM/MiniMax/Kimi experts.
   * Use `vincent.fusion_research.progressive_fusion.graft_progressive_wave` for multi-wave expansion beyond Wave 1 without losing zero-gain parent parity.
   * Wrap private A10G training loops with `OnlineDiagonalEWC`, `apply_yarn_rope_scaling`, and `UnifiedVincentTrainer` (resumable `.pt` + `.sha256.json` state).
   * Evaluate trained private checkpoints with `vincent.fusion_research.eval_suite.evaluate_candidate` and `vincent.fusion_research.inference_runtime.run_production_readiness_checks` before unlocking Phase 2 general training.
