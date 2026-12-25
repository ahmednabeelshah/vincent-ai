# CPU-Optimized Native Training Implementation (2026-12-25)

## Scope and evidence rules

This report separates source implementation, offline fixture tests, live execution and scientific acceptance. No inference-only timing is presented as training speed. No theoretical speedups are multiplied. No native weights were changed, no Databricks job was submitted, no checkpoint payload was read or written, and no checkpoint was promoted.

The target architecture remains 617,426,443 coefficients, 27 banks and 56 expansion blocks, with 73,586,059 trainable and 543,840,384 frozen coefficients. These are architecture/manifest facts, not a claim that every coefficient is active on every token.

## Archived research recovered

Issue #108 and all five archived research documents were read from `docs/cpu-research-archive-20261225`:

1. `inference.md`
2. `native-intelligence.md`
3. `native-training.md`
4. `original-chatgpt-research.md`
5. `original-deepseek-research.md`

The original DOCX binaries and embedded graphics are not in the repository archive. The text extractions are preserved on the documentation branch. Issue #108 is the retrieval index.

## Claude experiments and checkpoint receipts

- Claude Batch 2, Databricks run `422269984476165`, job `802778021441688`, commit `05cbfd577de40e71091f135a6d874e49fbfd95e6`: terminal SUCCESS, CPU only, 31,920.7 seconds. The report status is `RESEARCH_CONTROLLER_CPU_V1_COMPLETE`, but `quality_claim_allowed=false`, `promotion_allowed=false`, `completed_candidates=[]`, and `work_remaining=1`. Four reported work units used 500, 1,000, 1,000 and 750 steps; reported step times were 28.919, 28.870, 20.985 and 28.311 seconds. This is a completed research controller run, not an accepted model improvement.
- Actual native baseline custody receipt H-003: 645/645 tensors restored, six matched restore prompts had exact logits and generated IDs, 12/176 exact answers, zero checkpoint writes. The selective inference route was slower than reference (0.5829x); no inference optimization was accepted.
- Run `624421911137904`: actual-model bridge-fold parity and restoration receipt; parent unchanged, frozen buffers unchanged, 645/645 tensor inventory, zero checkpoint writes, no optimizer steps (16 memory-only optimizer steps), peak RSS 5.39 GB. It verifies identity/parity, not a full training result.
- Run `986995079637521`: actual-parent bridge-fold benchmark. Batch 4: folded 7.569 s versus recompute 22.925 s (3.029x); batch 16: folded 18.042 s versus recompute 131.837 s (7.307x). Gradient relative L2 was 1.23e-6 and 3.03e-6; update relative L2 was 4.94e-5 and 1.38e-4. The receipt reports zero optimizer steps and 16 memory-only optimizer steps. Treat these as measured fold/gradient-path results, not verified end-to-end training speedups.
- Run `508726587682215`: actual model, seed 1, 250 steps, 28.406 s/step, 9,538.7 s total; content accuracy 0.3869 and retention CE 0.6499. Quality claims and promotion were disabled.
- Run `980896789588517`: actual model, seed 0, 250 steps, 7.385 s/step, 2,115.2 s total; content accuracy 0.3689, retention CE 3.4284, template accuracy 0.9525 and zero fully exact answers. Quality claims and promotion were disabled. This is not a matched-seed comparison with run 508726587682215.
- Issue #108 records a 2.88x 250-step folded candidate that missed its preregistered trajectory tolerance. It is a rejected/inconclusive result, not an accepted speedup.
- Historical random-weight full-shape tests measured approximately 3.21x at 768 tokens and 6.14x at 3,072 tokens, with gradient relative L2 3.9e-7. These are synthetic timing results, not native model evidence.

Claude-owned candidate volume contents (`controller_v1`, `inflight.json`, cumulative chain states) remain excluded from Vincent synchronization. No Claude controller, run or checkpoint was changed.

## CPU optimization disposition

| Method | Status | Notes |
|---|---|---|
| FPOC / exact bridge folding | IMPLEMENTED | `vincent/neural_fusion/bridge_fold.py` folds supported frozen branches and reconstructs bridge gradients by the chain rule. Norm-spectral branches remain unchanged. |
| Optimized forward/backward | IMPLEMENTED | Blockwise dequantization into a reused buffer, matrix multiplication kernels, folded autograd and optional activation checkpointing. |
| Persistent compiled artifact cache | IMPLEMENTED | Existing `CompiledArtifactStore` uses content-addressed keys, metadata binding, safetensors, payload hashes, atomic no-replace publication and symlink-safe directory descriptors. Cache remains opt-in. |
| CPU thread/optimizer path | IMPLEMENTED | New `cpu_training.py` exposes bounded thread-pool configuration and foreach AdamW with FP32 master parameters. |
| BF16 mixed precision | IMPLEMENTED, gated | New parity gate checks finite logits, loss, gradients and measured speed. BF16 remains disabled unless it is at least 1.02x faster and within the configured numerical/gradient tolerances. No actual-model BF16 acceptance. |
| Four-arm staged benchmark | IMPLEMENTED | New harness screens all four arms for exactly 50 optimizer steps, then runs matched seeds and scores positive reasoning/held-out gain per measured CPU-hour. |
| CPU batching and NUMA tuning | NOT SELECTED | Batch and thread settings must be measured on the actual runner. Larger batches can change optimizer trajectory; no universal thread count is assumed. |
| Selective bank activation | PARTIAL / GATED | Existing task-conditioned adaptive fusion remains. No unproved top-k pruning is enabled; exact softmax routing generally needs all nonzero-gate branches. |
| Progressive unfreezing | IMPLEMENTED | Existing reversible INT8-to-FP32 path and parity checks remain. No native block was unfrozen in this work. |
| Sparse gradients | REJECTED FOR NOW | CPU scatter/update overhead is not shown to beat dense kernels at equal wall-clock quality. |
| Direct folded-matrix training | DEFERRED | It changes the parameterization and optimizer trajectory. The archived 250-step result failed its preregistered tolerance. |
| Ternary/integer training | REJECTED FOR NOW | Existing frozen INT8 weights are part of the parent function; ternarization changes that function and no custom CPU kernel/equal-quality gain is demonstrated. |
| Custom C/AVX extension | NOT IMPLEMENTED | PyTorch CPU matmul already dispatches to compiled CPU kernels. A separate extension is not justified without a measured kernel bottleneck and a parity benchmark. |
| Forward-gradient / alternative backprop | REJECTED | Activation-memory savings do not establish equal-quality CPU-hour gains; variance and convergence costs remain. |

FPOC is algebraic reassociation. It does not make an arbitrary optimizer step free. Training folding must account for the fold/unfold and chain-rule gradient costs. Inference-only FPOC, KV compression, speculative decoding, certified skips and cache improvements are not training speedups.

## Four-arm benchmark contract

The new `run_staged_cpu_benchmark` accepts a caller-supplied arm runner and compares:

1. conventional learning, original runtime;
2. conventional learning, optimized runtime;
3. retention-aware learning, original runtime;
4. retention-aware learning, optimized runtime.

All arms start from the same immutable parent and matched data order. Every arm receives a 50-step screening run. Survivors are evaluated across at least five unique matched seeds. Required per-arm metrics are training seconds, training tokens/sec, isolated peak RSS, reasoning accuracy, held-out performance, retention token CE, gradient relative error and checkpoint integrity. Optimized runtime is compared with the original runtime for the same learning objective. RAM is compared on the same basis. The selector requires a positive paired 95% confidence interval, retention non-inferiority, gradient/trajectory parity, checkpoint integrity and measured speedup. A faster arm with no genuine quality gain cannot win. The profiler is injected so the exact native training step can be profiled without hard-coding an unrelated model or dataset.

## Databricks checkpoint and autonomous-controller boundary

Current capability diagnostic: `scope_verified=true`, `checkpoint_scope_in_token=true`, but `checkpoint_permission_in_token=false`. The authorized checkpoint-authorization diagnostic returned `scope_verified=true`, `execute_scope_preserved=true`, `file_access_attempted=false`; a subsequent capability read still reports the dedicated permission absent. The available Databricks tool surface exposes no Unity Catalog GRANT or workspace-admin ACL mutation. No payload read was attempted.

The separate `vincent-checkpoint-sync` Files API 2.0 synthetic receipts (runs `51589805017` and `51590262973`) prove synthetic immutable-object serialization and cross-run restore only. They do not prove the actual native base exists in `/Volumes/workspace/default/vincent_checkpoint_sync`. The original native base remains in its canonical private custody repository. No native base or delta was uploaded.

The CPU workload capability reports that `research-cpu-v1` itself does not require the checkpoint permission claim. It still requires exact owner-reviewed CPU source, successful pinned owner-push CI with the Vincent-Review trailer/digest, read-only PREPARE returning READY, shared quota/lease checks and a separate submit authorization. No Databricks CPU submission was made.

The existing five-minute controller remains the external-coding controller. The native research lane enforces a 900-second minimum cadence and reuses the existing durable runner store, shared Inferaft ledger adapter, campaign/CPU-lease gates, deduplication, recovery and Telegram adapter. Live adapter binding into the five-minute workflow is not activated because its runtime cannot yet prove Claude/AntiGravity/DeepSeek lease state and the live researcher/CPU adapters are not bound. Do not bypass those checks or start a competing job.

## Final status

- IMPLEMENTED: source and benchmark harness on PR #107 branch.
- OFFLINE TESTED: 64 CPU/adaptive/bridge-fold tests passed in 7.76s (run 51717974884); 2 persistent-cache contracts passed in 0.83s (run 51717981287); unified continuous research workflow succeeded (run 51717981231).
- LIVE VERIFIED: Claude's historical receipts and the read-only native parity/restore receipts described above; no new live execution this turn.
- SCIENTIFICALLY ACCEPTED: no new CPU optimization or native learning improvement accepted.
- ₹0 additional spend, CPU-only, no Databricks submission, no checkpoint access/write/promotion, no production activation, no merge.


## Final integration update (2026-12-25)

The CPU training engine is now wired into `run_native_coordination_step` through `FoldedCPUTrainer`. The added `expanded_fusion.py` and `vincent_native/global_width.py` provide zero-gain peer-block insertion and append-only hidden-width growth for future scaling; the scaled fixture tests do not validate billion-parameter operation. Each optimizer step uses the training-compatible BridgeFolder path: frozen peer projections are folded, backward reconstructs bridge gradients, the fold is removed before the optimizer update, and the next forward reuses/refills the content-addressed derived artifact cache. The native coordinator creates the cache under the separate `work_dir/compiled-artifacts` directory and closes it after the run. Foreach AdamW/SGD is selected for CPU and restored optimizer state cannot silently turn the optimizer back to a scalar execution policy.

The coordinator now reports training duration, sequence-token throughput and process high-water RSS separately from inference throughput. Its RSS is explicitly `PROCESS_HIGH_WATER_NOT_ISOLATED`; only an isolated per-arm benchmark callback may supply the memory value used for a matched four-arm comparison.

The benchmark harness now enforces SHA-256 immutable-parent and data-order receipts across arms/seeds, exactly 50 screening optimizer steps, at least five matched validation seeds, Bonferroni familywise 95% confidence intervals, retention/gradient/trajectory/checkpoint/RSS gates, and same-objective runtime comparisons. It will not accept a faster arm without a positive paired reasoning/held-out gain per measured CPU-hour.

Latest offline results: 64 CPU/adaptive/bridge-fold tests passed in 6.20s (GitHub Actions run 51717270950); 2 persistent-cache contract tests passed (run 51717270969); unified continuous research workflow succeeded (run 51717981231). The synthetic benchmark fixture is a mechanics check only. No live native training or scientific acceptance is established.


### Final benchmark safety refinement

The benchmark receipt now requires `rss_scope=ISOLATED_ARM` in addition to positive peak RSS, immutable-parent digest and matched data-order digest. Process high-water RSS from the native coordinator is explicitly rejected as an isolated per-arm measurement. The real tiny CPU fixture executed the four 50-step screening arms but was correctly held before validation because its RSS was process-wide, not isolated. Deterministic synthetic receipts test the matched-seed/familywise selection logic; no native multi-seed benchmark or scientific acceptance is claimed.

Final branch validation: 65 passed in 9.44s (run 51717974884); 2 persistent-cache tests passed in 0.95s (run 51717981287); unified continuous research workflow succeeded (run 51717981231). The reviewed-research notebook trailer gate remains failed because no notebook was submitted and no review trailer was fabricated.


## Independent continuation verification (2026-12-25)

- Rechecked PR head `8734c18dbe0bae9f59feeb05a179735c3fc7ebaf` and source implementation. CPU/adaptive suite run `51718221387`: 65 passed in 9.12s. Cache workflow `51718221405`: 14 compiled-artifact tests and 2 bridge-cache tests passed, but both modules are included in the 65-test suite. Therefore there are 65 unique tests, not 67.
- Unified workflow `51718221390` succeeded for five executed jobs; native continuation and live Inferaft jobs were skipped. Reviewed-research workflow remains blocked by the required authentic `Vincent-Review` commit trailer.
- Implementation review confirms exact chain-rule folding for supported branches, finite-gradient validation, CPU foreach optimizers, optimizer-state policy preservation, content-addressed derived-artifact caching, and hashed optimizer/RNG checkpoint restore primitives. Offline fixtures do not prove native cross-job restoration.
- The 50-step/five-seed four-arm benchmark is currently a callback harness. The actual tiny fixture correctly returns HOLD because its RSS receipt is process-wide, not isolated per arm. No native model/data callback, reviewed CPU notebook, review digest or CPU PREPARE receipt exists at this head.
- Databricks free CPU workload `research-cpu-v1` is available and does not require the checkpoint permission claim, but still requires owner-pushed reviewed source and PREPARE READY. Checkpoint scope is present while `checkpoint_permission_in_token=false`; diagnostic did not attempt file access. Exact service principal is `vincent-checkpoint-sync`, target Volume `/Volumes/workspace/default/vincent_checkpoint_sync`. Admin must verify effective catalog/schema/read-volume grants and refresh the scoped OAuth token before immutable parent custody can be checked.
- Latest registered runs checked are terminal; global visibility is not attested. No Batch 3 or other new Databricks run was submitted. The 15-minute DeepSeek lane remains offline-tested; no live provider request or quota use.