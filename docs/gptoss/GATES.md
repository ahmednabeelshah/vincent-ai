# GPT-OSS-20B completion gates G01–G20

Branch `claude/gpt-oss-20b`, created from `5e60ed7`. Every result below was produced on CPU in a cloud container.
No GPU was used, and no Databricks job was submitted. A CPU result is never presented as a GPU result.

Classifications:
- **PASS**: the CPU-side deliverable exists and is backed by an executed test or measurement.
- **GPU VALIDATION REQUIRED**: the CPU-side deliverable is complete, but the gate's acceptance evidence can only be
  produced on the GPU host.
- **BLOCKED**: an external resource is missing.
- **FAIL**: the deliverable does not meet its acceptance criteria.

| Gate | Status | Evidence |
|---|---|---|
| G01 Repository and inherited-engineering audit | **PASS** | `docs/gptoss/INHERITANCE.md`: matrix of every Qwen component (reused / adapted / replaced / not applicable) with reasons. Commit `d4aa026`. |
| G02 Official architecture and parameter verification | **PASS** | `vincent/gptoss/spec.py`, with metadata vendored at pinned revision `6cee5e81…` (`configs/gptoss/gpt_oss_20b/PROVENANCE.json`, SHA-256 per file). `verify_against_official`: 7/7 checks OK. Total 20,914,757,184 parameters, active per token 4,187,440,704 (3,608,307,264 without the input embedding). Checked against HF metadata, the index byte size (13,761,264,768), all 459 tensor names, and a meta-device instantiation. `tests/test_gptoss_spec.py`. |
| G03 Architecture-specific model implementation | **PASS** (CPU) | `mxfp4.py`: dequantization is bitwise equal to the transformers reference (FP32 and BF16); OCP-MX quantization is idempotent; autograd recomputes in backward. `routing.py`, `harmony.py` (identical to the official chat template), `packing.py` (packed equals isolated within 1.8e-7, sliding window included). Sinks and YaRN use the HF module, checked through the tiny config. `tests/test_gptoss_arch.py`. Not run at 20B scale; see G08. |
| G04 Trading-focused intelligence infrastructure | **PASS** | `vincent/quantlab/`: 11 families, 55 sub-families, an independent verifier per item, abstention, adversarial, counterfactual, error-detection and self-correction variants, dedupe. `docs/gptoss/QUANTLAB.md` states that problem-solving accuracy is not trading profitability. `tests/test_quantlab_*`. Commit `7d1666d`. |
| G05 Verified dataset preparation | **PASS** | `data/gptoss/quant_v1`: 6,000 train, 600 validation, 1,000 OOD test rows. Every row is verifier-checked. `manifest.json` records SHA-256 hashes, 0 contamination hits against `frozen_test_v1` and `frozen_validation_v1` (exact, 8-gram, numeric-tuple and parameter-tuple; max containment 0.049), and 0 hold-out violations. All rows encode through harmony. Frozen sets are unchanged. `pipeline.check_dataset` is tested. |
| G06 Fine-tuning implementation | **PASS** (CPU) | `adapters.py` (attention / experts / shared / router / combined), `trainer.py` (warmup-cosine, token-weighted micro-batch accumulation, early stopping, auxiliary loss), MXFP4 adapter hook. Scope comparison: `docs/gptoss/results/finetune_scope_comparison.json` (3 seeds, LR grid). Combined adapters with a frozen router and 25 % replay gave the best trade-off: test-B loss 0.027, forgetting 0.030. Tiny model only. |
| G07 Expert-routing diagnostics | **PASS** | `routing.py`: entropy, top share, dead experts, drift and auxiliary loss (matches transformers). Collapse detection is tested on positive and negative cases (`test_routing_collapse_detection_positive_and_negative`). `notebook_runtime.run_training` stops on a collapse that is new relative to the base model. Collapse already present in the base model is reported but does not stop training. The memory stop sits above `vram_stop_fraction`, and either stop restores the best adapter state (`test_routing_collapse_stop_is_relative_to_base`, `test_memory_stop_halts_at_checkpoint_and_restores_best_state`). The routing-stop test injects the collapse through a wrapped `diagnose`. |
| G08 Conservative execution profile | **GPU VALIDATION REQUIRED** | `configs/gptoss/profiles/rtx6000_conservative.yaml`: BF16 experts, attention LoRA r16, sequence 2048, estimated 49.2 of 80.7 GiB (analytic estimate). `profiles.validate` refuses changed thresholds and profiles that do not fit. Training requires a stress receipt and an equivalence receipt for this profile, measured on the GPU and bound to the exact code and config fingerprint. None exists yet. |
| G09 Optimized execution profile | **GPU VALIDATION REQUIRED** | `rtx6000_optimized.yaml`: combined adapters, sequence 4096, estimated 58.1 GiB (analytic estimate). Requires conservative stress, optimized stress and optimized equivalence receipts. A10G feasibility profile (MXFP4 experts, sequence 1024): estimated 18.5 of 19.8 GiB, so thin headroom. BF16 experts on the A10G (about 47 GiB) do not fit and are refused. |
| G10 Memory and computational estimators | **PASS** (analytic) | `memory.py` (`estimate`, `fits`, `step_time_bounds`). Every output is labelled ESTIMATE. Tests check the term arithmetic and monotonicity. Not calibrated against a GPU measurement. |
| G11 Numerical equivalence safeguards | **PASS** | `equivalence.py` uses the canonical bound: 1e-3 when the control is 0, otherwise max(1e-3, 4 × control), plus a loss-difference limit of 1e-4. A widened bound needs a noise floor of at least the control. `receipts.py` verification recomputes the receipt's numbers (fabrication is detected), checks thresholds, expiry (14 days), the HMAC and the simulation flag. Adversarial tests are in `tests/test_gptoss_readiness.py`. Thresholds are unchanged from the canonical values. |
| G12 Deterministic checkpoint recovery | **PASS** (CPU) | `checkpoint.py`: atomic saves, manifest SHA-256, RNG state; corrupt or partial checkpoints are skipped; a checkpoint from a different run config is refused. An interrupted run resumed from a checkpoint is bitwise equal to an uninterrupted run (test). |
| G13 Evaluation and promotion infrastructure | **PASS** | `evaluation.py`: one harness for original, adapted and fused models. Wilson intervals, paired bootstrap, McNemar. Separate axes for frozen-test, OOD, family and abstention. The promotion decision is never collapsed into one score. The selection log passes `gates.check_selection_log`. `tests/test_gptoss_pipeline_eval.py`. |
| G14 Adapter export and merge validation | **PASS** (CPU) / reload at scale **GPU VALIDATION REQUIRED** | `pipeline.export_adapters` writes the FP32 adapters. `verify_merge` gates on three things: (1) merged logits under the adapted model's replayed expert routing are within atol (0.05 in the notebook, 1e-4 in FP32 unit tests); (2) every tensor the merge must not touch is SHA-256-identical; (3) with reload, the reloaded tensors are bitwise identical and its logits are within atol. It reports the natural-routing difference, the routing flips and `delta_lost` (the part of each delta lost to BF16 rounding). Injected wrong merges fail in FP32 and BF16: delta applied twice, transposed delta, dropped expert delta, changed router. Merging into MXFP4 is refused. The notebook ends `MERGE_FAILED` (not DONE) when verification fails. Reload is skipped in the notebook for memory, so a 20B reload check remains. |
| G15 Complete Databricks training notebook | **GPU VALIDATION REQUIRED** | Every cell of the generated notebook runs end to end on CPU (`tests/test_gptoss_notebook_rehearsal.py`, on transformers 5.8.1 and 5.26): report, train blocked without receipts, validate, train, OOD and frozen-test evaluation (batched generation), export and merge. The run uses a tiny model, a byte-level harmony tokenizer and simulation-flagged receipts. Preflight blocks untested transformers releases. `notebooks/vincent_gptoss_20b_v1.ipynb`, generated by `scripts/build_gptoss_notebook.py` (`--check` passes), with 30 pinned sources. Report, validate and train modes. Training requires the confirmation phrase and valid receipts. Executed on CPU without weights: it ends BLOCKED with exit code 1 and writes nothing. The runtime has its own tests. Never executed on Databricks. |
| G16 Knowledge-distillation framework | **PASS** (framework) | `vincent/distill_xarch/`: provenance records (fabricated or untrained teacher output is rejected: 0/279 accepted), verifier gate, cross-tokenizer span KL and ULD, representation aligner, per-family teacher router, calibration. `docs/gptoss/DISTILLATION.md`. The toy experiment shows **no consistent benefit** over SFT; the doc reports this honestly. A real benefit needs the trained Qwen teacher and a GPU. |
| G17 Executable two-model fusion prototypes | **PASS** (prototype) | `vincent/fusion/`: additive and cross-attention bridges, expert transplant and layer interleave between a Qwen3-structure dense model and a GPT-OSS-structure MoE. Each is the receiver exactly at initialization, with bit-exact unified checkpoints. Weight averaging across the two architectures is refused (`IncompatibleMergeError`). The additive bridge transfers capability (add 0.007 → 1.000, with retention). **It does not beat strong unfused controls** (`docs/gptoss/FUSION.md` §4.1). Not demonstrated at scale. |
| G18 Architecture extensibility | **PASS** | `vincent/fusion/adapters.py` has `register_adapter` and built-ins for qwen3, gpt_oss, llama and mistral. The compatibility analyzer is driven by descriptors. `tests/test_fusion_extensibility.py` registers a new family and fuses it. The procedure for adding a family is in `FUSION.md` §7. |
| G19 A10G quality candidate (branch `claude/gpt-oss-20b-a10g`) | **CPU-VERIFIED**, **GPU VALIDATION REQUIRED** | `a10g_quality.yaml` trains the RTX conservative configuration unchanged on one A10G: attention LoRA r16 with FP32 masters, 2048 tokens, micro-batch 1 × 16, canonical thresholds. Any drift is refused by `profiles.check_quality_candidate`. Exact execution changes: packed MXFP4 experts with BF16 dequantization that is bitwise exact over every (byte, scale) pair; `chunked_eager` attention (BF16 bitwise vs stock eager on CPU, FP32 ≤ 2.3e-7); chunked loss; equivalence reference path offloaded to host memory. Estimated 17.9 of 19.8 GiB; the stock path would need 24.6 GiB. Estimator terms are calibrated against measured CPU allocation peaks, including one real-width layer. The A10G equivalence receipt adds component checks (attention, loss, experts) against the stock implementations on the GPU. `docs/gptoss/A10G.md`, `tests/test_gptoss_a10g.py`. No GPU run. |
| G19 Full regression and dependency-stack testing | **PASS** (GPT-OSS scope); 5 known V7 failures, all predating this branch | see [§G19](#g19) |
| G20 GitHub synchronization and handoff | **PASS** | All commits are pushed to `origin/claude/gpt-oss-20b`. See `HANDOFF.md` (GPT-OSS section at the end), `docs/gptoss/workstreams.json` and this file. |

## G19

Full suite with the CI environment (`OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`,
`--timeout=300`) on transformers 5.26, at commit `24b7a07`: **2,411 passed, 5 failed, 10 skipped** (opt-in stress
tests). The 5 failures are the known V7 layer-profiler and stress-equivalence tests (`test_quant_v7_memory.py` ×4,
`test_quant_v7_notebook.py` ×1). They depend on where a transformers release wraps gradient checkpointing, were
already recorded in the previous handoff, and fail the same way at base commit `5e60ed7`. The V7 pipeline is outside
this assignment and was not modified.

Dependency stacks:
- **transformers 5.26.0:** all GPT-OSS, quantlab, distillation and fusion suites pass. CI job: `gptoss-cpu`.
- **transformers 5.8.1** (the Databricks pin, tested through a temporary overlay that has since been removed): all
  GPT-OSS, distillation and fusion suites pass, including the full notebook rehearsal. This needed four fixes (see
  `HANDOFF.md`). CI job: `pinned-stack-cpu`.
  - One V7 test (`test_v7_stress_with_length_repair_probe_equivalence_and_profile`) fails on the overlay, and fails
    the same way at the base commit. The overlay differs from the exact CI pin (accelerate 1.16, not 1.13), so the
    CI job is the authority for V7.
- **transformers < 5:** the GPT-OSS suites skip themselves (`tests/gptoss_stack.py`).

CI run `48688621292` (commit `8f7f32d`): `gptoss-cpu` failed 1 of 336 because the rehearsal's merge check
measured 0.097 against 0.05. Root cause: the check compared two BF16 runs whose expert routing differed at a few
near-ties (a jump that depends on the CPU's kernels), not merge error. The check now gates on the merge with the
adapted routing replayed, and its threshold is unchanged; see the handoff. After the fix, the GPT-OSS, quantlab,
distillation and fusion suites pass 346/346 on both 5.26 and 5.8.1. GitHub CI run `48702367844` (commit `21950ea`) passed every job:
`gptoss-cpu` 346 passed; `pinned-stack-cpu` (5.8.1) 115 + 205 passed; `cpu-regression` 2,256 passed, 18 skipped;
`gpu-readiness-cpu` 118 passed; `namespace-smoke` passed.

## Blockers

1. **Tokenizer and weights are unavailable in this container.** The HF CDN returns 403 for `tokenizer.json` and the
   safetensors files. Tokenizer behaviour was checked only through the vendored chat template and the special-token
   map. No 20B forward pass was run. Both checks run automatically on the GPU host: the notebook's preflight
   requires the files and verifies their hashes.
2. **G08, G09, G14 (reload at scale) and G15 need the GPU host.** Physical execution goes through Vincent GPU MCP
   and is outside this assignment.

## Ordered GPU-host actions

1. Run the notebook in `report` mode on the GPU host. Expect READY only if the tokenizer, weights and dataset hashes
   verify.
2. Run `validate` with profile `gptoss_rtx6000_conservative`. It writes the stress and equivalence receipts.
3. Run `train` with the confirmation phrase. It refuses to start unless the receipts verify for the exact
   fingerprint.
4. Evaluate with `evaluation.compare_models` and decide promotion with `promotion_decision`. Then export and merge,
   with reload enabled if memory allows.
5. Only after step 4: validate `gptoss_rtx6000_optimized`. It needs the conservative stress receipt as well.
