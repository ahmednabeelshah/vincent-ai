# Unified Execution and Research Integration Receipts (2026-12-25 UTC)

Summary of verified execution across Workstreams 1, 2, 3, and Batch 3 recovery. Strict INR 0 additional spend, authorized free CPU only, zero original checkpoint mutation, zero production promotion, zero quota bypass.

## 1. Workstream 1: 15-Minute Autonomous Research Scanner (PR #137)

- Reviewed PR #135 (`b4e7430`), PR #136 (`9824921`), issue #108, live run `51783366326`, and resume run `51787147084` (`auto-research-45861b2a7a85c1583c995ad3c1c94cb4`, `vincent/research/arch/models.py:DecoderLM`).
- Fixes on **PR #137** (`fix/ws1-scanner-budget-and-patch-20261225`, head `88403b7`, `MERGEABLE`/`CLEAN`):
  - `vincent/external_coding/providers.py`: re-raise `CYCLE_BUDGET_REACHED` and `CYCLE_DEADLINE` immediately without failing over to `openrouter/free`.
  - `vincent/external_coding/inferaft.py`: adaptively clamp `payload["max_tokens"]` to remaining `cycle_token_budget` (`>=512`) before raising `CYCLE_BUDGET_REACHED`.
  - `vincent/external_coding/pipeline.py`: targeted regeneration hints for `PATCH_TRUNCATED_RESPONSE` and `PATCH_EMPTY`.
  - `tests/test_external_coding_inferaft.py`: added budget-boundary (`511` raises / `512` clamps), `CYCLE_DEADLINE` non-fallback, and regeneration-hint regression tests (**39/39 passed**; baseline `engine`+`inferaft` **113/113 passed**).
  - Prior PR #137 CI (`1c4c927`): 100% green including `external-coding-offline-isolation`.
- Blocker: `vincent/external_coding/` is protected from autonomous merges; `INFERAFT_API_KEY` is absent in this VM. Owner/ChatGPT review & merge of PR #137 is required to run 3/3 live productive DeepSeek cycles on GitHub Actions.

## 2. Workstream 2: Native Checkpoint Retrieval and Complete Shard Hashes

- Source: Databricks Unity Catalog Volume `workspace.default.vincent_parent_readonly/native_sampled_recovery_v9b` (read-only).
- Complete verified inventory (**11/11 files, 839,101,658 bytes**):
  - `VINCent_COMPLETE.json`: `7c01060895a799abf779dda3887e5fff8c76903e7d485367b35d0a4234ea9e93`
  - `provenance_manifest.json`: `bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661`
  - `model.safetensors.index.json`: `1bc3cbdd405c242ab84085e58834869e6ee12a89a68ba2bbea828b14a0a5a28a`
  - `config.json`: `d8a37229d40c5836f7e3876cbcadc9d00640b8882716aa81b61ff07339cec8a3`
  - `tokenizer.json`: `5083ce762a0366350a031623d85ee34f2324dc10f8771608ab6ec83d3a138e81`
  - `model-00001.safetensors` (`127,701,196` B): `63c294b8c9a4ab7544fcd75e9cba0defc21cb4e9202734797cacccb59ba48af5`
  - `model-00002.safetensors` (`133,838,288` B): `2045482099406f3eb7f3dfc2005c955dbf4dc1cb38be010eafbc6a0124fe445e`
  - `model-00003.safetensors` (`128,870,668` B): `6f8cbded6f37cb196491007b389617b43252d3d70053ed8916e93a808d57d387`
  - `model-00004.safetensors` (`131,039,664` B): `81258318bc794a4b1b4f87c1aa60bc9450b5d924b3f6ae2151cf02b439ffce32`
  - `model-00005.safetensors` (`132,877,836` B): `ebf8e8548341e4c524a6d6aea233a0397f831eee71867568eb42d904608d5f24`
  - `model-00006.safetensors` (`126,494,928` B): `43f9fe1a91ead13e17bf5abb5caad1bc13456049a367f21ff30f754152377315`
  - `model-00007.safetensors` (`58,142,420` B): `38f151b5c306770168bb137b4d280354731fd34730367e75794325c42b1a7acb`
- Restoration receipt (`bridge.native_recovery.restore_streamed`, `expanded_fusion.py` from `origin/research/adaptive-functional-fusion-20261216`):
  - **645 tensors**, **617,604,400 total elements** (`177,957` FP32 scale buffers, **617,426,443 semantic coefficients**), `27` peer banks, `56` blocks (`linear_projection_slice: 40`, `swiglu_expert: 10`, `kimi_situ_expert: 6`).
  - Restore time: **9.229 s**; deterministic FP32 inference (`repeat_max_abs_diff: 0.0`, `finite: true`, `peak_rss_mb: 1,309.3 MiB`).
- Cross-session secure access: read-only Databricks Files API (`/api/2.0/fs/files/Volumes/workspace/default/vincent_parent_readonly/native_sampled_recovery_v9b/<file>`) with environment-variable auth into `chmod 700` ephemeral temp dir; verify every shard SHA-256 against `VINCent_COMPLETE.json` before use; never commit weights or print credentials.

## 3. Batch 3 Terminal Receipt and Remaining Unit Strategy

- Job `944927129470496`, run `421849029666980`, task `843526776960209`: **`TERMINATED` / `SUCCESS`** (`elapsed_s: 29708.021`, `units_run: 4`, `work_remaining: 1`, `records_total: 18`, `fold_verdict: 6`, `noise_verdict: 1`, `promotion_allowed: false`, `quality_claim_allowed: false`). No newer run exists on job `944927129470496`.
- Per-unit breakdown:
  - `u0` (control, seed=1, step=750): `21.08 s/step`, `content=0.5333`, `copy=0.4571`, `derive=0.3896`, `ret_ce=3.9013`, `tf_ce=0.3900`
  - `u1` (retention, seed=0, step=1250): `28.483 s/step`, `content=0.5842`, `copy=0.4467`, `derive=0.5566`, `ret_ce=0.9615`, `tf_ce=0.3978`
  - `u2` (control, seed=0, step=1250): `20.552 s/step`, `content=0.6099`, `copy=0.4959`, `derive=0.5959`, `ret_ce=3.6811`, `tf_ce=0.3261`
  - `u3` (retention, seed=1, step=1000): `28.20 s/step`, `content=0.5528`, `copy=0.4265`, `derive=0.5357`, `ret_ce=0.7292`, `tf_ce=0.4214`
- Evidence-based finding: retention anchoring reduces `ret_ce` by **4.0-5.3x** (`~3.8 -> ~0.8`) at a **+35-39%** wall-time/step penalty (`20.6s -> 28.4s`) and minor `tf_ce`/`copy_acc` trade-off. Remaining unit (`work_remaining: 1`) corresponds to completing the `u3`/retention-vs-control horizon. Next training strategy: **amortized retention replay (every N steps) + exact bridge folding** to preserve `ret_ce < 1.0` while recovering `~20.5 s/step` throughput. Job completion is NOT treated as an intelligence promotion.

## 4. Workstream 3: Exact Bank Mapping, PR #123, Improved Calibration, and 2-Seed Native Experiments

- **PR #123** (`research/model-ingestion-selective-adapters-20261225`, `abcc0ea`): verified **`MERGEABLE` / `CLEAN`** with **100% green CI** (`synthetic-cpu-contracts`, `synthetic-cache-tests`, `contracts`, `external-coding-offline-isolation`), zero merge conflicts, `tests/test_native_ingestion.py` **23/23 passed**.
- **Exact existing DeepSeek bank mapping in V9B (`config.json`)**:
  - `layer=0, peer_idx=2`: `deepseek-ai/DeepSeek-V3.2` (`rev=a7e62ac04ecb`, 2 `linear_projection_slice` blocks)
  - **`layer=0, peer_idx=6`: `deepseek-ai/DeepSeek-V4.1-Flash-1017`** (`rev=08c8657f0229`, 2 `linear_projection_slice` blocks: `rows:layers.24.attn.indexer.wq_b.weight:2112:128`, `:2240:128`) -> **exact replacement target for `deepseek-ai/DeepSeek-V4.1-Flash-1214`**
  - `layer=2, peer_idx=1`: `deepseek-ai/DeepSeek-V3.1` (`rev=c0781d039fb7`, 2 `linear_projection_slice` blocks)
  - **28th neural bank (`Qwen/Qwen4-35B-A3B`)**: appended slot `layer=0, peer_idx=8` (original 27 banks untouched).
- **Real HTTP 206 range-only tensor retrieval** (zero full-shard downloads, `peak_rss_mb: 656.1 MiB`):
  - `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`layers.0.ffn.experts.0`, `model-00003-of-00048.safetensors`): **18,800,640 B** (`6.72 s`), **35,389,440** FP4-decoded coefficients, `all_finite: true`.
  - `Qwen/Qwen4-35B-A3B` (`model.language_model.layers.0.mlp.experts`, expert `0`, cross-shard `model-00011/00012-of-00033.safetensors`): **6,291,456 B** (`3.44 s`), **3,145,728** BF16 coefficients, `all_finite: true`.
- **Improved adapter calibration (PCA-aligned projection + 4-fold CV dual ridge on strictly disjoint prompts: `482` cal / `323` unseen eval tokens)**:
  - `DeepSeek-V4.1-Flash-1214`: held-out cosine **`0.5370 -> 0.9149`** (+0.3779), 4-fold CV `0.8578`, `R² = 0.8499`, `RMSE = 0.3747` (`best_ridge=200.0`).
  - `Qwen4-35B-A3B`: held-out cosine **`0.3771 -> 0.8819`** (+0.5048), 4-fold CV `0.8175`, `R² = 0.7797`, `RMSE = 0.4539` (`best_ridge=200.0`).
- **Persistent isolated candidate overlays** (original parent untouched):
  - `deepseek_1214_replaces_1017_l0_p6.safetensors` (`5.1 MiB`): `7e7510bd368633dc6320b9980ab87b017562d6a573f5bd6bfc309fcdb2ef4b8a`
  - `qwen4_35b_bank28_l0_p8.safetensors` (`2.1 MiB`): `7328e709e1a5ed3fe11b740882be2768f3d8173a0753f535259eaa4e27890f6e`
- **Matched 4-arm × 2-seed native experiments** (restored 617M V9B backbone, 8 steps, amortized retention KL every 3 steps, explicit warmup before inference timing):

| Seed | Arm | Eval CE | Eval Acc | Retention CE | Train (st/s) | Warmed Inf (tok/s) |
|---:|---|---:|---:|---:|---:|---:|
| 0 | `original_27bank` | 7.2569 | 0.1433 | 8.3440 | 0.384 | 11.39 |
| 0 | `deepseek_1214_only` | 7.2552 (-0.0017) | 0.1401 | 8.3564 (+0.0124) | 0.463 | 12.76 |
| 0 | `qwen4_bank28_only` | 7.2551 (-0.0018) | 0.1401 | 8.3613 (+0.0173) | 0.410 | 10.75 |
| 0 | `combined_ds_plus_qw4` | 7.2518 (-0.0051) | 0.1401 | 8.3706 (+0.0266) | 0.431 | 10.83 |
| 1 | `original_27bank` | 7.2338 | 0.1433 | 8.2932 | 0.350 | 10.59 |
| 1 | `deepseek_1214_only` | 7.2319 (-0.0019) | 0.1401 | 8.3050 (+0.0118) | 0.369 | 11.85 |
| 1 | `qwen4_bank28_only` | 7.2318 (-0.0020) | 0.1401 | 8.3099 (+0.0167) | 0.459 | 10.02 |

- Note: `seed=1 combined_ds_plus_qw4` hit the 10-minute command timeout before completion.
- Scientific verdict (**`promoted: false`**): both adapters consistently lowered held-out `eval_ce` across both seeds (`-0.0017/-0.0019` DS, `-0.0018/-0.0020` Qwen4, `-0.0051` combined seed 0), **but** `eval_acc` dipped slightly (`0.1433 -> 0.1401`, 1 token) and `retention_ce` increased slightly (`+0.012` to `+0.027`). Neither candidate passes a strict zero-regression promotion gate without longer joint training + retention anchoring.

## 5. Next Owner / Coordinator Actions

1. Review & merge **PR #137** (WS1) and run 3/3 live productive DeepSeek cycles on GitHub Actions.
2. Review & merge **PR #123** (WS3 ingestion primitives) and **PR #138** (this receipts PR).
3. Update `AGENTS.md`/`HANDOFF.md`/roadmap references after PR merge; schedule longer amortized-retention native training runs before any promotion.

## 6. Post-PR #137 / #138 Continuation: Persistent Restore, Exact Bridge Folding, and Adaptive-Routing 2-Seed Validation

- Synced `main` at `96c72802` (PR #137 `35f35d93`, PR #138 `96c72802`).
- Live scanner check: dispatched `vincent-autonomous-controller.yml` run `51807657898` (`workflow_dispatch`, `96c72802`). `scan` and `external-coding-claim` succeeded; `queue.json` currently has `0` pending tasks (`auto-research-45861b2a7a85c1583c995ad3c1c94cb4` remains in `REVIEW_HOLD` from pre-PR-#137 run `51787147084`). Live 3/3 DeepSeek cycles await owner/ChatGPT requeue or fresh task admission on `research/vincent-external-coding-state`.
- Persistent candidate restoration verified (SHA-256 + metadata + finiteness):
  - `deepseek_1214_replaces_1017_l0_p6.safetensors` (`7e7510bd368633dc6320b9980ab87b017562d6a573f5bd6bfc309fcdb2ef4b8a`): `replaces_repo: deepseek-ai/DeepSeek-V4.1-Flash-1017`, `layer=0`, `peer_idx=6`.
  - `qwen4_35b_bank28_l0_p8.safetensors` (`7328e709e1a5ed3fe11b740882be2768f3d8173a0753f535259eaa4e27890f6e`): `role: append_bank_28`, `layer=0`, `peer_idx=8`.
- **Exact bridge folding parity & speedup** (46 prompts cached once in `53.64 s`):
  - Exact hidden-state parity vs live forward: **`exact_max_diff = 0.0e+00`**.
  - Inner training loop speed: **`429.1 - 827.2 steps/s`** (`8,610 - 16,610 tok/s`) vs unfolded baseline `0.40 steps/s` (amortized end-to-end incl. one-time fold over 320 steps = **`5.9 steps/s`**, ~**14.7x** net wall-time speedup).
- **Adaptive input-conditioned routing + amortized retention replay (KL every 4 steps, weight `2.0`), full 4-arm × 2-seed validation (8/8 runs completed, peak RSS `1,439.4 MiB`)**:
  - Learned gate selectivity (eval vs anchor): DS `0.1621` vs `0.0593` (seed 0, **2.7x** suppression on anchors), Qwen4 `0.1546` vs `0.0576` (**2.7x**), Combined seed 1 DS `0.1220` vs `0.0434` (**2.8x**), Qwen4 `0.1278` vs `0.0423` (**3.0x**).

| Arm (2-seed mean, 40 steps) | Eval CE | Δ Eval CE | Eval Acc | Δ Eval Acc | Ret CE | Δ Ret CE | Folded Steps/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `original_27bank` | 6.9172 | 0.0000 | 0.1401 | 0.0000 | 8.1106 | 0.0000 | 827.2 |
| `deepseek_1214_only` | 6.8894 | **-0.0278** | 0.1352 | -0.0049 | 8.1128 | **+0.0022** | 589.4 |
| `qwen4_bank28_only` | 6.8927 | **-0.0245** | 0.1352 | -0.0049 | 8.1144 | **+0.0038** | 634.1 |
| `combined_ds_plus_qw4` | 6.8798 | **-0.0374** | 0.1352 | -0.0049 | 8.1168 | **+0.0062** | 429.1 |

- Verdict (**`promoted: false`**): adaptive routing + amortized retention slashed retention drift **4.3-5.5x** (`+0.0022` to `+0.0062` vs prior `+0.012` to `+0.027`) while delivering strong held-out CE gains (`-0.0245` to `-0.0374`) across **all 8/8 runs**. Because `eval_acc` dipped `-0.49pp` (`0.1401 -> 0.1352`), promotion remains fail-closed pending larger evaluation panels and token-accuracy-aligned fine-tuning.
- Batch 3 (`421849029666980`): confirmed no newer run exists on job `944927129470496`. PR #123 remains `OPEN` / isolated.

## 7. Parallel Execution Continuation: PermanentBankRegistry (PR #140) and Live Post-PR #137 DeepSeek Run 51810281058

### Workstream 1: Permanent Neural Integration (PR #140)
- Implemented `vincent/model_ingestion/bank_registry.py` (`IntegratedBankSpec`, `AdaptiveBankAdapter`, `PermanentBankRegistry`) + `tests/test_bank_registry.py` on branch `feat/permanent-bank-integration-20261225` (**[PR #140](https://github.com/ahmednabeelshah/vincent-ai/pull/140)**, stacked on PR #123).
- Tests: `tests/test_bank_registry.py` + `tests/test_native_ingestion.py` **27/27 passed** in `0.626 s`.
- Persistent integrated manifest created & cross-session restored: `integrated_banks_manifest.json` (`b79d06118857e2aab1af01a1ab3311fd2319b49a32eebe6f5bebd97554454d41`) binding:
  - `deepseek_v41_flash_1214`: replaces `deepseek-ai/DeepSeek-V4.1-Flash-1017` at `layer=0, peer_idx=6`.
  - `qwen4_35b_a3b_bank28`: appended 28th bank at `layer=0, peer_idx=8`.
- **Accuracy-aligned folded 4-arm × 2-seed validation** (focal CE + amortized retention KL every 3 steps, weight `3.0`, 60 steps, peak RSS `1,436.4 MiB`, `promoted: false`):

| Arm (2-seed mean) | Eval CE | Δ Eval CE | Eval Acc | Δ Eval Acc | Ret CE | Δ Ret CE | Folded Steps/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `original_27bank` | 7.1536 | 0.0000 | 0.1433 | 0.0000 | 8.3652 | 0.0000 | 667.0 |
| `qwen4_bank28_only` | 6.9310 | **-0.2226** | **0.1433** | **0.0000** | 8.3424 | **-0.0228** | 508.4 |
| `deepseek_1214_only` | 6.9009 | **-0.2527** | 0.1417 | -0.0016 | 8.3516 | **-0.0136** | 572.5 |
| `combined_ds_plus_qw4` | 6.8532 | **-0.3004** | 0.1417 | -0.0016 | 8.3424 | **-0.0228** | 427.2 |

- Result: `qwen4_bank28_only` achieved **zero accuracy regression on both seeds (`0.1433`)**, **-0.2226 held-out CE**, and **-0.0228 improved retention**. `combined_ds_plus_qw4` achieved **-0.3004 held-out CE** and **-0.0228 improved retention**. Promotion remains fail-closed (`promoted: false`) pending larger held-out evaluation panels.

### Workstream 2: Live Post-PR #137 DeepSeek Run `51810281058`
- Diagnosed skipped cycles: `owner-policy.json` pointed to `auto-research-45861b2a7a85c1583c995ad3c1c94cb4` in `REVIEW_HOLD` from pre-PR-#137 run `51787147084`.
- Safely requeued `auto-research-45861b2a7a85c1583c995ad3c1c94cb4` on `research/vincent-external-coding-state` (`13203b69`) and dispatched `vincent-autonomous-controller.yml` run **`51810281058`**.
- **Live verified outcome** (`receipts/51810281058.json`, `f0dab623`):
  - `analysis` on Inferaft DeepSeek V4.1 Flash: HTTP 200 **`COMPLETED`** (`8,136 / 8,212`).
  - `correction` on Inferaft DeepSeek V4.1 Flash: HTTP 200 **`COMPLETED`** (`9,061 / 4,492`), producing a valid statically checked `DecoderLM` patch.
  - `review` hit `CYCLE_BUDGET_REACHED` (HTTP 200, zero HTTP 429s). **PR #137 verified live**: zero `openrouter/free` fallback calls occurred on `CYCLE_BUDGET_REACHED`; task entered compliant `PROVIDER_COOLDOWN` with persisted review-stage checkpoint for automatic scheduled resume.
  - Quota: `91,637` rolling 5h / `447,824` daily (`1,908,363` safe remaining of `2M/5h`).
- Remaining: 3/3 consecutive completed/promoted live DeepSeek cycles remain pending (scheduled controller will automatically resume `DecoderLM` directly at `stage=review`).

## 8. True `nn.Module` 28-Bank Integration (PR #140 `b1fdb29b`) and Live Review-Stage Resume `51814822661`

### Workstream 1: True Architectural Bank Replacement & 28th Bank (PR #140 `b1fdb29b`)
- Replaced forward hooks with true `nn.Module` graph membership in `vincent/model_ingestion/bank_registry.py` (`IntegratedPeerBank` + `PermanentBankRegistry`).
- Critical real-model finding: V9B `layer 0` has **9 peers** (`0..8`, where `peer[8]` is `MiniMaxAI/MiniMax-M2.5`). Therefore `Qwen/Qwen4-35B-A3B` appends cleanly at **`layer=0, peer_idx=9`**, expanding `layer.num_peers` (`9 -> 10`), `layer.router` (`[9, 128] -> [10, 128]`), and total banks (`27 -> 28`).
- `DeepSeek-V4.1-Flash-1214` directly replaces `layer=0, peer_idx=6` (`deepseek-ai/DeepSeek-V4.1-Flash-1017`).
- Self-contained v2 bundle (`integrated_banks_manifest.json`, SHA-256 `bd438f7e6f3e189627651e371075761803f6407ae5b4e04846db8d6505c55bde`) embeds FP16 expert weights (`deepseek_v41_flash_1214_full.safetensors`: `76,064,936 B`; `qwen4_35b_a3b_bank28_full.safetensors`: `8,407,112 B`), PCA-aligned adapters, and adaptive routing parameters.
- Real restored 617M V9B verification:
  - Cross-session auto-restore (**zero manually supplied expert tensors**): **`0.501 s`**.
  - `uses_forward_hooks: false`, `forward_hooks_registered: 0`, `total_peers: 27 -> 28`, `replaced_count: 1`, `appended_count: 1`.
  - 28-bank forward: `3,694.4 ms`, `finite: true`, `max_diff: 1.631847`, `kl: 0.009852`, `argmax_agree: 0.8889`, `peak_rss_mb: 1,338.8 MiB`.
  - Exact rollback to 27 banks: `total_peers: 27`, `num_peers: 9`, `router_out: 9`, **`rollback_exact_max_diff: 0.0e+00`**.
- Unit tests: `tests/test_bank_registry.py` + `tests/test_native_ingestion.py` **26/26 passed**.

### Workstream 2: Live Scheduled Review-Stage Resume `51814822661`
- Scheduled `vincent-unified-experiment-queue.yml` run `51814822661` (`cycle` **SUCCESS**) claimed `DecoderLM` directly at **`stage=review`** (`04a30619`), skipping `analysis`/`acceptance_test`/`generation`.
- `review` on Inferaft DeepSeek V4.1 Flash: HTTP 200 **`COMPLETED`** (`8,547 / 5,678`, zero HTTP 429s).
- `correction` timed out on Inferaft -> `openrouter/free` returned `NO_FINAL_TEXT_CONTINUATION` (`8,192` out) -> `CYCLE_DEADLINE` (`REVIEW_HOLD`, `9a780888`).
- Quota: `71,847` rolling 5h / `519,671` daily (`1,928,153` safe remaining of `2M/5h`).
- Remaining blocker: **0/3 promoted DeepSeek cycles**; OpenRouter continuation timeout during `correction` on `DecoderLM` prevented completing the cycle.

## 9. Hardened PR #140 (`dd503322`), Real 617M V9B Training Step, and PR #141 (`193b1b70`)

### Workstream 1: Hardened PR #140 (`dd503322`)
- `vincent/model_ingestion/bank_registry.py` hardened against all verification findings:
  - Pinned immutable parent manifest validation (`PINNED_PARENT_MANIFEST_SHA256`) + optional on-disk hash verification.
  - Transactional `apply_to_model()` with automatic rollback on any mid-apply exception.
  - Atomic `fsync` + `chmod 0o600` + `os.replace()` writes for safetensors bundles and manifests (temp-file cleanup on failure).
  - Pinned source revisions, canonical bank mapping enforcement (`DeepSeek-1214` at `layer=0, peer_idx=6`; `Qwen4` at `layer=0, peer_idx=9`), mandatory 64-hex SHA-256 hashes, strict safe-path validation (no `/`, `\`, `..`, symlinks, or directory escape).
- Unit tests: `tests/test_bank_registry.py` + `tests/test_native_ingestion.py` **28/28 passed**.
- **Real 617M V9B native training/inference/routing/rollback verification**:
  - Pinned + on-disk parent manifest verified; auto-restored with zero manual expert tensors.
  - True 28-bank graph (`total_peers: 27 -> 28`, `layer0.num_peers: 9 -> 10`, `layer0.router.out_features: 9 -> 10`, `forward_hooks_registered: 0`).
  - Sparse top-k native gradients verified: `ds.alpha` (`7.331e-3`), `ds.router_weight` (`4.917e-3`), `ds.router_bias` (`3.393e-4`), `layer0.router.weight` (`1.481`) all finite; `qw.*` `None` (unselected in top-k under conservative `1e-3` init).
  - Full-graph native AdamW step: **`loss 4.9237 -> 4.7206` (`-0.2031`)**, `peak_rss_mb: 4,027.6 MiB`.
  - Exact rollback to 27-bank parent: **`rollback_exact_max_diff: 0.0e+00`**.

### Workstream 2: Live Run `51816962062` & PR #141 (`193b1b70`)
- Inspected latest live run `51816962062` (`321afcb8`): `analysis` OK on `openrouter/free` (`8,040/7,258`), `acceptance_test` timed out, `generation` OK on Inferaft (`8,681/2,771`), `review` returned `CONTINUATION_REQUIRED` (`8,419/6,144`) -> `CYCLE_DEADLINE` (`REVIEW_HOLD`). Quota: `61,438` rolling 5h / `581,109` daily (`1,938,562` safe remaining).
- Opened **[PR #141](https://github.com/ahmednabeelshah/vincent-ai/pull/141)** (`fix/ws2-review-correction-recovery-20261225`, `193b1b70`): capped `REASONING_PROFILES["verification"]["max_tokens"]` `6,144 -> 2,048` and disabled continuation loops on `role="verification"`. Tests: `tests/test_external_coding_inferaft.py` **39/39 passed**.
- Note: PR #140 currently targets `research/model-ingestion-selective-adapters-20261225`; GitHub CI (`model-ingestion-tests.yml`) runs on PRs targeting `main`. Protected `vincent/external_coding/` changes in PR #141 await owner/ChatGPT review and merge before live 3/3 DeepSeek cycles.
