# Unified Execution and Research Integration Receipts (2026-12-25 UTC)

Summary of verified execution across Workstreams 1, 2, 3, and Batch 3 recovery. Zero additional spend (INR 0), CPU-only, zero original checkpoint mutation, zero production promotion.

## 1. Workstream 1: 15-Minute Autonomous Research Scanner

- Reviewed PR #135 (`b4e7430`), PR #136 (`9824921`), issue #108, live run `51783366326`, and subsequent live resume run `51787147084` (`auto-research-45861b2a7a85c1583c995ad3c1c94cb4`, `vincent/research/arch/models.py:DecoderLM`).
- Root causes identified:
  1. `FallbackCodingClient.complete_role()` (`vincent/external_coding/providers.py`) did not re-raise `CYCLE_BUDGET_REACHED` or `CYCLE_DEADLINE`, causing unintended `openrouter/free` fallback calls in both `51783366326` and `51787147084`.
  2. `InferaftClient._post_with_compat_and_backoff()` (`vincent/external_coding/inferaft.py`) raised `CYCLE_BUDGET_REACHED` instead of adaptively clamping `payload["max_tokens"]` to the remaining cycle budget when feasible.
  3. Regeneration prompts in `vincent/external_coding/pipeline.py` lacked targeted guidance for `PATCH_TRUNCATED_RESPONSE` and `PATCH_EMPTY`.
- Fix submitted in **PR #137** (branch `fix/ws1-scanner-budget-and-patch-20261225`, commit `1c4c927`):
  - Re-raise `CYCLE_BUDGET_REACHED` and `CYCLE_DEADLINE` immediately without fallback.
  - Adaptively clamp `max_tokens` down to remaining budget (`>=512`) before raising `CYCLE_BUDGET_REACHED`.
  - Add targeted regeneration hints for `PATCH_TRUNCATED_RESPONSE` and `PATCH_EMPTY`.
  - Unit tests: `tests/test_external_coding_inferaft.py` **37/37 passed** (plus baseline `tests/test_external_coding_engine.py` **113/113 passed**).
- Status/blocker: `vincent/external_coding/` is protected from autonomous merges; PR #137 awaits owner/ChatGPT review and merge. `INFERAFT_API_KEY` is not exported in this VM, so live 3/3 productive DeepSeek cycles remain pending on GitHub Actions after PR #137 merge.

## 2. Workstream 2: Native Checkpoint Retrieval and Restoration

- Source: Databricks Unity Catalog Volume `workspace.default.vincent_parent_readonly/native_sampled_recovery_v9b` (strictly read-only).
- Files downloaded and SHA-256 verified: **11/11**, **839,101,658 bytes** total:
  - `VINCent_COMPLETE.json`: `7c01060895a799abf779dda3887e5fff8c76903e7d485367b35d0a4234ea9e93`
  - `provenance_manifest.json`: `bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661` (exact match to target digest)
  - `model.safetensors.index.json`: `1bc3cbdd405c242ab84085e58834869e6ee12a89a68ba2bbea828b14a0a5a28a`
  - `config.json`: `d8a37229d40c5836f7e3876cbcadc9d00640b8882716aa81b61ff07339cec8a3`
  - `tokenizer.json`: `5083ce762a0366350a031623d85ee34f2324dc10f8771608ab6ec83d3a138e81`
  - `model-00001.safetensors`..`model-00007.safetensors`: all 7 shard SHA-256 digests verified (`match=True`).
- Tensor inventory verified: **645 tensors**, **617,604,400 total elements** (`177,957` FP32 scale buffer elements, **617,426,443 semantic coefficients**), `27` peer banks, `56` expansion blocks (`linear_projection_slice: 40`, `swiglu_expert: 10`, `kimi_situ_expert: 6`).
- Full model restoration via `bridge.native_recovery.restore_streamed` (`expanded_fusion.py` loaded from `origin/research/adaptive-functional-fusion-20261216`):
  - Restore elapsed: **9.229 s**
  - FP32 baseline inference: `logits_shape: [1, 7, 777]`, `finite: true`, `repeat_max_abs_diff: 0.0`
  - Prefill: `54` tokens in `7,718.29 ms` (`7.0 tok/s`)
  - Greedy 8-token decode: `11,780.61 ms` (`0.68 tok/s`)
  - Peak RSS: **1,309.3 MiB**
- Calibration activations captured from `layers.{0,1,2}.moe_norm`: `[54, 128]` per layer (ephemeral only, never committed).

## 3. Batch 3 Terminal Receipt Recovery

- Databricks run `421849029666980` (job `944927129470496`, task `843526776960209`): **`TERMINATED` / `SUCCESS`** (`elapsed_s: 29708.021`, `execution_device: cpu`).
- Summary metrics: `units_run: 4`, `records_total: 18`, `fold_verdict: 6`, `noise_verdict: 1`, `work_remaining: 1`, `d_content_acc: 0.0145`, `d_copy_acc: 0.0154`, `d_derive_acc: 0.0189`, `d_ret_ce: 0.042`, `d_template_acc: 0.0016`, `d_tf_ce: 0.0017`, `promotion_allowed: false`, `quality_claim_allowed: false`.

## 4. Workstream 3: DeepSeek-V4.1-Flash-1214 and Qwen4-35B-A3B Integration

- Recovered PR #123 (`research/model-ingestion-selective-adapters-20261225`, head `abcc0ea`): `tests/test_native_ingestion.py` **23/23 passed** in `0.57 s`.
- Executed **real HTTP 206 range-only tensor retrieval** (zero full-shard downloads):
  - `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`layers.0.ffn.experts.0`, shard `model-00003-of-00048.safetensors`): **18,800,640 bytes** read in `6.72 s`, decoded **35,389,440 logical coefficients** (`hidden=5120`, `intermediate=2304`, FP4 E2M1 + `F8_E8M0` scales), `all_finite: true`.
    - `gate_proj.weight`: packed `2705331f29b3390271162614bcb648752133d1fb1cf99006e083a5ae4244754d`, decoded `1897433b886b3a1f4615bc719cba2905e5104a7fa51729e20d9ddb775fb89e1c`
    - `up_proj.weight`: packed `11ee277097b65e23ed159a906c09af0d9f0287aee44be6281d3b10522be74811`, decoded `4b900a20a33253eb98ed0b59f4303f8fbc8509784984666de9011d3430b21e59`
    - `down_proj.weight`: packed `4876a5ac180aad5d6a83057a378d26843512dae7c9e8e6741f3b977f459207ef`, decoded `5f2a74b4d8f356ade7bc1f8be26c30778a3ba6f25643460b7042ea8027ec7a35`
  - `Qwen/Qwen4-35B-A3B` (`model.language_model.layers.0.mlp.experts`, expert `0`, cross-shard `model-00011-of-00033.safetensors` & `model-00012-of-00033.safetensors`): **6,291,456 bytes** read in `3.44 s`, split **3,145,728 logical coefficients** (`hidden=2048`, `intermediate=512`, BF16), `all_finite: true`.
    - `gate_up_proj`: `c03b9964c6d474a463af26caabfc2dbdd97ff95eb196eba5a3357400b0ad9409`
    - `down_proj`: `f16463b89c4fecdf56cc288823d6720712624355f2ee428eb17259cf8b31b784`
  - Retrieval peak RSS: **656.1 MiB**.
- Adapter calibration on **real Vincent V9B layer-0 activations** (`[54, 128]`, disjoint `37` train / `17` held-out):
  - `DeepSeek-V4.1-Flash-1214`: `calibrate_seconds: 0.045`, `heldout_cosine_sim: 0.53703`, `finite: true`. Overlay SHA-256: `b396a49bd10a291f10530fdd3c9e9c6c50e5edc1676f5785f7c00bb4497a695e` (`5,243,268` bytes).
  - `Qwen4-35B-A3B`: `calibrate_seconds: 0.009`, `heldout_cosine_sim: 0.37714`, `finite: true`. Overlay SHA-256: `e7033980ddb873ec0e88eef5cd3b877f73f71a507e6e2c9f2ee62f3b909a6446` (`2,097,516` bytes).
- Matched 4-arm comparison on restored 617M V9B (48 tokens, residual gate `0.01`, `peak_rss_mb: 1,464.1`):

| Arm | Wall (ms) | Tok/s | Max Logit Diff | Mean Logit Diff | KL vs Base | Argmax Agree | Finite |
|---|---:|---:|---:|---:|---:|---:|---|
| `original_27bank` | 8938.73 | 5.37 | 0.0 | 0.0 | 0.0 | 1.0 | true |
| `deepseek_1214_only` | 8211.41 | 5.85 | 0.024356 | 0.002191 | 4e-6 | 1.0 | true |
| `qwen4_bank28_only` | 7776.65 | 6.17 | 0.039604 | 0.003631 | 1e-5 | 1.0 | true |
| `combined_ds_plus_qw4` | 6316.46 | 7.60 | 0.062693 | 0.005122 | 2.1e-5 | 1.0 | true |

- Methodological caveat: Wall-time decrease across sequential arms reflects CPU cache/warmup effects, NOT adapter speedup. No intelligence gain or native training speedup is claimed (`quality_claim: ADAPTER_CALIBRATION_AND_PARITY_ONLY_NO_NATIVE_TRAINING_YET`, `promoted: false`).

## 5. Remaining Blockers and Next Steps

1. Review/merge **PR #137** (WS1 fixes) and run 3/3 live productive DeepSeek cycles on GitHub Actions.
2. Review/merge **PR #123** (WS3 ingestion primitives).
3. Run matched native training/retention panels (with warm-up-controlled multi-seed timing) on isolated DeepSeek-1214 and Qwen4-35B-A3B candidate checkpoints before any promotion consideration.
4. No checkpoint files, credentials, or raw tensors were committed to GitHub.
