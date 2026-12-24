# CPU inference programme — current status update (2026-12-24 IST)

This update supersedes earlier statements in the historical Stage I report that actual-checkpoint access was unavailable. The verified synthetic Stage I result remains synthetic; actual-checkpoint restoration has since been independently verified through Vincent's existing main-only GitHub native CPU workflow.

## Actual-checkpoint restoration and baseline validation

- Latest main baseline used for the H-007 feature branch: `e20c8c575381f78ebb18c0d2754f06e38c7dc782`.
- Successful H-003 native receipt: [run 51553032447](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51553032447), source commit `d5d467a6e6e7d2c595d6ade80539a130a5609a8c`.
- Actual checkpoint inventory: 617,426,443 semantic coefficients, 27 neural banks, 56 expansion blocks.
- H-003 task score: 12 exact answers / 176 held-out tasks (6.82%), matching the historical baseline exactly. This is BASELINE_MATCH, not a model-quality improvement.
- Tensor restoration parity: 645/645 exact tensor matches; no shape, dtype or value mismatches.
- Matched greedy parity probes: 6/6 exact token agreement, zero measured logit deviation.
- Peak RSS: approximately 2.50 GB. Checkpoint writes: zero.
- The current native loader and release validation remain the existing private, read-only loader and SHA-256-verified release inventory used by `scripts/vincent_native_v9b.py` and `bridge/native_recovery.py`. The corrected scoring path uses `parse_expected` in `scripts/vincent_native_v9b_diagnostics.py`; it does not infer expected answers from presentation labels.

## CPU fold validation stage H-007

An isolated implementation branch, `research/native-cpu-fold-h007-mainline-20261224` (current HEAD `dc2ea2a1a665f80af4fcff021adabe02b874a7e3` (validated code tree `bd3e74ddb205e51fa094beb3c5a1acd81e256f61`; the later commit is documentation-only)), is based on the latest main commit and adds H-007 to the existing native stage sequence after the receipt-gated H-003, H-004 and H-006 stages. Synthetic-only CI run [51579548143](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51579548143) passed: 8 inference-safe bridge tests, 7 incremental/folding/LVPA tests, and 22 controller/resume/source-binding tests. Three training-only tests were explicitly deselected to keep this inference programme separate from the training-fold workstream. It does not add a scheduler and does not run on the private checkpoint from a feature branch.

H-007 is designed to compare, on the actual 617.43M checkpoint and a deterministic stratified 50-prompt sample from the existing 176-task held-out suite:

1. Existing native engine baseline.
2. Optimized unfolded incremental FP32 baseline.
3. Non-mutating folded FP32 bridge inference.
4. Folded FP32 plus Latent Value Pullback Attention (LVPA).

The benchmark uses the same prompt rendering, greedy decoding, batch size 2 and 64-token generation limit across variants. It audits all decode steps and records exact greedy agreement, answer accuracy, absolute/relative logit errors, KL divergence, total variation, TTFT, decode latency distributions, tokens/s, peak RSS, fold compilation time and break-even prompts. It uses the corrected decimal ground-truth parser.

Progress is checkpointed every five prompts to the existing research-state branch. Resume is bound to the release, held-out panel, native runner, H-007 driver and exact fold-source digests; only sanitized numeric aggregates are persisted. Prompts, generated text, token IDs, logits, tensors and checkpoint contents remain in runner memory. Repeated transient failures are bounded; memory, compiler and numerical failures fail closed.

Acceptance requires 50/50 exact greedy prompt agreement, 100% token-position agreement, unchanged answer accuracy, finite logits, absolute error <= 1e-3, relative error <= 1e-3, relative-L2 error <= 1e-3, mean KL <= 1e-4, mean total variation <= 1e-3, zero ambiguous-step fallbacks, and at least 1.5x end-to-end speedup over the optimized unfolded baseline after accumulated compilation overhead. No BF16/INT8 exactness claim is made. No accepted result enables the default inference path or production; it is only an admission candidate for the existing autonomous controller. The 50-prompt paired benchmark is the initial gate; a full 176-task candidate accuracy run remains mandatory before any default or production enablement.

## Execution and authorization boundary

- The Databricks source-review/admission status remains HOLD_SOURCE. It has not been bypassed and no new Databricks execution is claimed.
- The existing main-only GitHub native CPU workflow is the authorized fallback. H-003 already proves it can access and restore the actual checkpoint under existing custody controls.
- H-004 native run [51571019637](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51571019637) failed at the 1,800-second step timeout (exit 124) after pilot-batch encoding. No H-004 acceptance receipt or resumable progress was published; the state remains H-003 COMPLETED. No checkpoint writes occurred. Competing run 51571786042 was cancelled by the existing concurrency group.
- The existing main-only native CPU continuations 51577782777 (in progress) and 51578509331 (queued) are on main commit `e20c8c575381f78ebb18c0d2754f06e38c7dc782`; they were not launched by this branch. No additional native job was started. The unified research workflow on `research/original-hypothesis-contract-gate` is separate and was not treated as a native CPU result.
- H-007 actual-checkpoint execution remains pending: H-004/H-006 must first satisfy their existing receipt gates, and the H-007 code must be reviewed and merged by the repository owner. No main merge, deployment, checkpoint modification, retraining, paid compute or GPU execution has occurred.
- The H-007 runner preserves legacy source fingerprints for H-003/H-004/H-006 so its dispatch extension does not invalidate in-flight progress; H-007 uses a new digest including its driver and fold source.
- The training-side `research/cpu-bridge-folding-20261223` workstream remains separate. H-007 uses the inference-only, non-mutating `install=False` compiler path and does not replace training-time folding.
- AntiGravity's native expansion and ChatGPT's Databricks checkpoint-synchronization workstreams remain separate. This CPU stage reuses their existing architecture and custody contracts without modifying their controllers or active jobs.

---

# Vincent AI CPU inference programme, stage 1

Date: 24 December 2026  
Research branch: \`research/cpu-inference-fpoc-20261224\`  
Base: \`research/cpu-bridge-folding-20261223@2582903f174259ca3f57a2761438014d7d0ad8e1\`

## Scope and status

This is an isolated, CPU-only post-training inference research branch. It does not modify the parent branch, the original checkpoint, the 27 source banks, any training optimizer state, the Claude Databricks controller, the 15-minute autonomy scheduler, the Vercel configuration, or production aliases.

Stage 1 integrates **exact bridge operator compilation** with the existing incremental native decoder. The default decoder path is unchanged. The new path is explicitly opt-in through \`exact_batch_greedy(..., fold_bridges=True)\`.

The compiler has a non-mutating mode:
- It composes supported frozen operators once and calls them directly from the incremental runner.
- It does not monkey-patch a model's \`forward\`, alter its \`state_dict\`, or change checkpoint tensors.
- The decoder's full reference path remains the original, unfolded model. Ambiguity fallbacks and \`audit="all"\` therefore do not compare the folded model against itself.
- Unsupported module graphs, unsupported branch types, compilation errors, or an empty fold set fail closed to reference \`batch_greedy\`.
- The first implementation stores FP32 derived operators in memory for the lifetime of a call. It does not yet persist a reusable artifact to disk, and compilation is repeated for each call.

This is a code integration, not yet a performance acceptance. The branch-scoped CPU test workflow is the verification gate. No benchmark or trained-checkpoint result is claimed until a run receipt is inspected.

## Exact operator compilation

For a peer with input bridge \(B_{in}\), frozen matrices \(G,U,D\), and output bridge \(B_{out}\):

\[
G'=GB_{in},\quad U'=UB_{in},\quad D'=B_{out}D.
\]

The original SwiGLU map

\[
B_{out}D\{\operatorname{SiLU}(GB_{in}x)\odot(UB_{in}x)\}
\]

becomes

\[
D'\{\operatorname{SiLU}(G'x)\odot(U'x)\}.
\]

This is exact in real arithmetic because the bridges and frozen projections are linear and the nonlinearity remains in its original location. FP32 accumulation changes rounding order, so it is classified as **numerically equivalent**, not bitwise identical. The native RMSNorm and branch scale remain after the compiled operator.

Other supported transformations:
- SiTU: compile the two input projections and output projection; preserve the SiTU activation and its constants exactly.
- Matrix projection: compile \(G'=WB_{in}\), keep SiLU after \(G'\), and retain \(B_{out}\) after SiLU. The output bridge cannot cross that nonlinearity.
- Linear slice: compile \(M=B_{out}WB_{in}\).
- Spectral normalization: do not fold across the nonlinear activation. The original branch implementation remains in use.

The inference compiler reuses the existing blockwise frozen-weight dequantization and scale handling. It uses FP32 matrices only in this stage. BF16/INT8 compiled matrices are not promoted: the supplied prototype's INT8 result changed the top token at 2 of 576 positions.

## Verification contract

The new regression test uses the repository's V9B-shaped **synthetic fixture** (27 peers, 56 expansion blocks, real native module classes, random synthetic weights). It checks:
1. Full greedy output against the unchanged reference decoder.
2. Full per-step reference auditing, not just final text.
3. That at least one bridge operator compiled and derived bytes are reported.
4. That model state tensors are bitwise unchanged.
5. That no branch instance has a replacement \`forward\` method after the run.
6. That an unsupported branch still returns through reference fallback.

These tests are not a trained-checkpoint test. The required 50 real prompts, held-out suites, sampling-distribution checks, task accuracy, memory and latency comparison remain blocked by private checkpoint custody and the repository's public-runner security rule. Keep \`actual_model: false\`.

## Claude prototype: independent source audit

The uploaded ZIP contains a standalone AVX-512 C runtime and Python exporter. It is useful as a research prototype but is not ready to become Vincent's serving ABI without hardening. Static inspection found:
- AVX-512 intrinsics are compiled unconditionally; no CPUID dispatch, AVX2 implementation or scalar fallback.
- Hidden size, head dimensions, maximum banks/peers/blocks/latent size and cache capacity are fixed in the C source.
- The latent array is fixed-size, and the token/context indices are not comprehensively checked before indexing.
- The matrix row interleave path requires a fixed row multiple and exits rather than selecting a portable fallback.
- The binary weight stream has no self-describing versioned manifest, complete shape contract or content digest.
- There is no complete public model/cache destruction API.
- OpenMP is entered for small peer operations; thread-start and oversubscription costs need measurement.
- The C cache retains projected values, so it does not yet exploit latent-value pullback.

The original proposal's headline timings and the prototype's raw result JSON are not identical. The raw \`results/e1.json\` receipt reports: unfolded current engine 391.069 ms/token; existing engine with bridge folding 12.838 ms/token; C FP32 2.568 ms/token; C BF16 1.502 ms/token; C INT8 1.107 ms/token. The report's rounded headline lists different values (2.24/1.25/0.95 ms). The raw file is still a **submitted result**, not an independent reproduction. Its 576-position synthetic parity shows FP32 top-1 agreement 576/576, BF16 576/576, and INT8 574/576. Folded storage was reported as 114.5 MB FP32, 58.1 MB BF16 and 30.8 MB INT8, compared with an 808 MB synthetic original inventory. None of those numbers is a trained-checkpoint result or a result of this branch's CI.

The 391 ms baseline is not a fair optimized baseline. The prototype itself estimates roughly 12–27x over a well-built unfolded path. The large headline ratio against 391 ms primarily measures removed implementation waste. No 100x or 1,000x end-to-end speedup is established.

## Mechanism disposition

| Mechanism | Mathematical status | Stage-1 decision |
|---|---|---|
| FPOC / rank-collapsed bridge operators | Exact over real arithmetic for compatible linear chains; FP32 is order-changed | Integrated as an opt-in FP32 compiler; benchmark gate pending |
| LVPA | Exact reassociation \(\sum_s\alpha_s W_v c_s=W_v\sum_s\alpha_s c_s\) | Queue for a context-length break-even experiment; 128-wide model with 64-wide latent implies only 25% KV bytes saved if keys remain full-width, while value aggregation becomes 2x wider per head than a 32-wide value head |
| CRCE | A final-layer-only peer omission can preserve greedy argmax if a rigorous logit perturbation bound is smaller than the top-two margin | Research only; earlier-layer pruning needs downstream Lipschitz propagation; no sampling-equivalence claim |
| CATE / CSTP | Softmax-tail omission can be bounded if skipped score upper bounds and value norms are available before loading/scoring the block | Not promoted; norm-only bounds may be too loose and metadata must actually avoid KV reads and score computation |
| RCAP | Adaptive precision is useful only with a conservative residual-to-logit bound and selective refinement | Not promoted; margin heuristics alone are not certificates |
| ASODD | Exact only for binary active masks and linear bank addition | Reject as exact for Vincent's continuous softmax router; binning continuous gates is approximate |
| BGSE | Greedy verification can accept matching target tokens; exact sampling requires the \(p/q\) rejection correction and residual distribution | Queue only if a much cheaper draft exists and measured acceptance compensates for draft + verifier cost |
| LR-KV-SR | Exact if residuals are fully retained; approximate when residuals are discarded | Not promoted until residual sparsity and reconstruction cost are measured |
| VGAD | External correctness checks can validate domain-specific outputs but not reproduce the target token distribution | Not an inference-equivalence optimization; keep out of generic serving |

For attention-tail pruning, if retained and omitted normalized outputs are \(y_H\) and \(y_T\), and omitted mass is \(\rho\), then \(y=(1-\rho)y_H+\rho y_T\). If both value mixtures have norm at most \(V_{max}\), the safe output bound is \(\|y-y_H\|\le 2\rho V_{max}\). A useful logit certificate must further propagate this error through all downstream operators. A bound on unnormalized tail mass alone is insufficient.

## New falsifiable hypothesis

**Exact cross-bank subexpression sharing (ECSS).** Hash the exact FP32 bytes and shapes of frozen bridge/projection operators during the same compile pass. If two banks contain bitwise-identical linear suboperators, compute the shared projection once and reuse it. This is common-subexpression elimination, not a new algebraic identity. It is exact only for identical operands, dtypes and execution semantics. Prediction: if no duplicate operators exist, the hash pass produces no inference gain and should be disabled; if repeated projections exist, measured operator count and weight traffic fall in proportion to reused calls. The hypothesis must be tested on the real checkpoint and against exact output parity.

## Scaling bounds (stored parameters, not active parameters)

For a dense model with all parameters resident, raw weight storage is approximately \(P\) bytes at INT8, \(2P\) at BF16 and \(4P\) at FP32, before scales, metadata, KV cache and runtime overhead.

| Stored parameters | INT8 | BF16 | FP32 |
|---:|---:|---:|---:|
| 617M | 0.617 GB | 1.234 GB | 2.468 GB |
| 1B | 1 GB | 2 GB | 4 GB |
| 7B | 7 GB | 14 GB | 28 GB |
| 10B | 10 GB | 20 GB | 40 GB |
| 70B | 70 GB | 140 GB | 280 GB |
| 100B | 100 GB | 200 GB | 400 GB |
| 1T | 1,000 GB | 2,000 GB | 4,000 GB |

These are decimal raw-storage calculations, not serving benchmarks. A 512 MB machine cannot hold 617M dense INT8 weights, even before overhead. A 32 GB machine cannot hold dense INT8 70B weights. Sparse active computation may change bytes/token, but Vincent's 20.6x prototype arithmetic reduction must not be extrapolated to conventional dense models. The decode lower bound remains

\[
T_{token}\geq \frac{B_{active\ weights}+B_{KV}}{BW_{effective}},
\]

and the compute lower bound is also relevant:

\[
T_{token}\geq \max\left(\frac{F_{token}}{F_{CPU}},\frac{B_{active\ weights}+B_{KV}}{BW_{effective}}\right).
\]

No vCPU/RAM tok/s table is reported here because there is no measured bandwidth or full-checkpoint run on the target runner. At 1/2/4/8/16 vCPU, the number of threads is not a substitute for measured sustainable bandwidth. TTFT, decode latency, batching throughput, energy and cost must be measured separately.

## Acceptance and stop rules

1. Keep bridge compilation opt-in until the synthetic integration CI passes and a fair unfolded incremental baseline is measured on the same runner.
2. Require FP64 algebraic parity, FP32 logit error distributions, full audited greedy token agreement, exact model-state immutability and no fallback-path regression.
3. Reject BF16/INT8 as exact paths if any held-out token differs; low-precision paths need a separate approximate classification and sampling-distribution gate.
4. Promote only if end-to-end decode improves by at least 1.5x over the optimized unfolded incremental decoder at the target concurrency, after including compile time, memory and cache costs. If the compilation break-even exceeds the intended serving lifetime or peak RAM erases the benefit, keep the unfolded path.
5. Do not enable CRCE/CATE/RCAP until their error certificates include normalization, accumulation and downstream propagation. Greedy token agreement alone is not a full distribution guarantee.
6. Do not run the 50-prompt real-checkpoint suite on a public runner. Actual-model validation requires a separately authorized private execution path with verified checkpoint SHA256s and no overlap with the active Claude CPU job.

## Remaining work

- Independently reproduce the C prototype in a bounded public synthetic CI job, first fixing portable SIMD dispatch, shape and index validation, safe cache lifetime, and binary artifact integrity.
- Benchmark this branch's FP32 compiled decoder against the existing optimized unfolded incremental decoder, separately reporting prefill, time-to-first-token, per-token decode, compile time, peak RSS and 1/2/4/8/16-thread scaling.
- Add persistent, digest-bound compiled artifacts; current matrices are in-memory only.
- Implement LVPA behind a separate flag and measure its latency/memory break-even by context length.
- Revisit final-layer CRCE and block CATE only with rigorous certificates and measurable compute avoidance.
- Keep CPU inference evaluation independent from the training folding campaign. No new scheduler or Databricks submission is approved by this branch.


## Stage-1 verification receipt

GitHub Actions run `51434861763` on commit `b939405a809b061acba43100a47758c11f828429` completed successfully on an Ubuntu CPU runner. It passed five selected tests from the incremental decoder suite and all eleven tests in `tests/test_bridge_fold.py`. This covers audited greedy parity for the folded incremental path, immutable state, ordinary incremental decoding, ambiguity fallback, full-topology bridge-fold training parity and checkpoint state preservation. The initial broad suite failure `51434582574` remains documented: six inherited mixed Mamba/MLA tests referenced a `vincent.fusion_research.quant_adapters` module absent from this branch. The workflow was scoped to tests supported by the branch, not to conceal failing assertions.

The uploaded C files also passed a local compile-only check with GCC 14.2.0: `vfold.c` built as an AVX-512/OpenMP shared library using `-O3 -march=native -fopenmp`; `roof.c` built with OpenMP; the included Python scripts passed `py_compile`. This verifies source/build syntax only. The C runtime was not loaded against a model, and `roof.c` was not run. No timing, bandwidth, energy or C parity result was generated by this check.

Stage-1 CI is **synthetic integration validation only**. It does not measure speedup, and does not authorize production use. The FP32 folded path stays opt-in; no full-checkpoint test, sampling-distribution test or fair performance comparison has been completed.


## Independently reproduced synthetic E1 receipt

GitHub Actions run `51436665462`, commit `1d395b979a8f9900783be3547d6ae473e8ce2e46`, used an Ubuntu standard CPU runner with AVX-512F/BW. It built and ran the uploaded prototype C kernel without changing its arithmetic. The prototype harness paths were adapted only in the temporary test copy.

| Variant | Max absolute logit error | Relative L2 error | Greedy agreement | Folded weight bytes | Measured ms/token |
|---|---:|---:|---:|---:|---:|
| FP32 | 1.90735e-6 | 3.13443e-7 | 576/576 | 114,496,512 | 1.911 |
| BF16 | 0.00122626 | 4.09413e-4 | 576/576 | 58,135,552 | 1.195 |
| INT8 | 0.00533891 | 1.58623e-3 | 574/576 | 30,835,712 | 0.417 |

Peak resident memory reported by the harness was 1.471 GB. The same run measured the old repeated-dequantization incremental path at 1,005.9 ms/token and its repository-folded path at 11.61 ms/token. Those old-engine measurements are not a fair speedup denominator: they include the expensive repeated INT8 dequantization. They must not be advertised as the acceleration ratio over a well-optimized unfolded implementation.

The prototype raw results are now independently reproduced for synthetic random weights, with small run-to-run timing variation. This does **not** establish performance or intelligence preservation on the trained checkpoint. The DOCX report's rounded 2.24/1.25/0.95 ms headline is not the latest runner measurement; the table above is the verified run receipt.

The folded incremental decoder integration also passed six selected tests, including full-step greedy audit against the untouched reference, state-dict immutability, unsupported-module fail-closed fallback, and ordinary decoder behavior. The existing bridge-fold regression suite passed eleven tests. This evidence is from random synthetic model weights only.

## Fair baseline status

A separate benchmark now compares:
1. Frozen INT8 peer weights dequantized once to FP32, with both bridges and nonlinear boundaries retained.
2. The same native incremental runner using the non-mutating folded FP32 compiler.

It checks per-logit parity and reports median/p95 token latency, derived operator bytes, compilation time, peak RSS and compilation break-even tokens. One earlier attempt failed because Python did not include the repository root on `sys.path`; the script now inserts its checkout root and the workflow passes `GITHUB_WORKSPACE`. A run using the corrected script is pending final receipt. No fair unfolded-versus-folded speedup is claimed until that result is verified.

## Reproducibility and deployment gate

- Branch: `research/cpu-inference-fpoc-20261224`; no PR, merge or production deployment.
- Checkpoint: `actual_model: false`. No private checkpoint bytes or custody credentials entered Actions.
- Original checkpoint tensors and source banks remain unchanged. FP32 bridge compilation is opt-in; default decoding is unchanged; unsupported graphs fall back to reference.
- The public C kernel is AVX-512-only and is not a portable production runtime. No AVX2/scalar dispatch, runtime shape contract, self-describing artifact manifest, or robust cache-lifetime API has been implemented.
- Claude's separate Databricks controller and its reserved compute were not invoked or changed. Databricks external coding access remains gated by missing service-principal/federation and job-level permissions.
- No competing scheduler was created. The existing 15-minute autonomy system was inspected but this experiment lane has not yet been admitted into its persistent queue. It remains a branch-local, push-triggered synthetic validation workflow.


## Fair unfolded-versus-folded baseline: verified

GitHub Actions run `51438394449` on commit `d58fa7f254f4969a26aa5e43b9f51d2fa99d837d` passed the full branch validation sequence, including six selected incremental-decoder tests, eleven bridge-fold regression tests, AVX-512 prototype compilation, E1 parity and the fair baseline.

The fair benchmark ran both inference paths through the same Python incremental runner, with two CPU threads, a synthetic random V9B-shaped model, context 64, 32 decode positions per measured pass, one warm-up and three measured repeats (96 token samples per path). Frozen INT8 peer matrices were dequantized to FP32 once for both routes. The unfolded route retained both bridges; the folded route used the non-mutating FP32 compiler.

| Metric | Unfolded | Folded FP32 |
|---|---:|---:|
| Median decode latency | 120.413 ms/token | 12.978 ms/token |
| P95 decode latency | 125.623 ms/token | 13.352 ms/token |
| Peer operator storage | 2,074,312,704 bytes | 68,157,440 bytes |
| Greedy positions | Reference | 32/32 identical |

- **Measured speedup:** 9.278x.
- **Maximum absolute logit deviation:** (5.9605	imes10^{-7}).
- **Compilation time:** 0.8901 s.
- **Break-even:** 8.285 decode tokens under the measured median-latency delta.
- **One-time INT8-to-FP32 dequantization before the comparison:** 0.3855 s.
- **Peak RSS:** 2.8415 GB.

These measurements support a strong synthetic proof-of-concept for exact bridge compilation integrated into the incremental runner. They do not include prompt prefill/TTFT, multi-user batching, energy, storage loading or a trained checkpoint. The 68.2 MB value is the compiled peer-operator representation, not the complete model footprint. A single synthetic runner result does not establish production performance.

**Stage-1 decision:** retain opt-in FP32 bridge compilation as a synthetic-validated research candidate. Do not enable it by default or promote BF16/INT8 as exact. The C prototype's INT8 route disagreed at 2/576 positions. Actual-checkpoint parity, broader held-out evaluation and repeated hardware measurements remain mandatory.
