# Vincent CPU optimization research handoff
Date: 2026-12-25
Status: isolated draft research branch only. No merge, deployment, Databricks submission, checkpoint write, or model promotion.

## Recovery sources

Read current `main` `AGENTS.md` and `HANDOFF.md`, branch copies, Issue #108, PR #107 and all five archived research documents before this review.

Archived documents on `docs/cpu-research-archive-20261225`:
- `docs/research/cpu-optimization/inference.md` (blob `4b8f6e4242996632c5bd4b6b0f0b7afda999752e`)
- `docs/research/cpu-optimization/native-intelligence.md` (blob `775dc6537d9bedf9dc50251c4586fcef58dafbfc`)
- `docs/research/cpu-optimization/native-training.md` (blob `6ad183a69436b5df9e3c5a04cf35047e58149b6d`)
- `docs/research/cpu-optimization/original-chatgpt-research.md` (blob `a565dfaa15ba284ac74f76a5ff4d119def937de9`)
- `docs/research/cpu-optimization/original-deepseek-research.md` (blob `45b734b8c5f6761c7ceaf49e17032b304e690b4b`)

Issue #108 is the retrieval index, not a verbatim archive. The five files above are the recovered text sources. The original three DOCX binaries and embedded figures were not preserved; the two pasted proposals are archived as extracted text, and exact equivalence to their original pasted formatting is not claimed.

## Native architecture and immutable constraints

- Parent: 617,426,443 semantic coefficients, 73,586,059 trainable, 543,840,384 frozen persistent coefficients, 27 banks, 56 expansion blocks.
- Original parent checkpoint remains immutable. Candidate artifacts and optimizer state are separate and reversible.
- INR 0 additional spend. Standard free CPU only for public, non-sensitive work. No GPU, paid runners, paid inference, new scheduler, Databricks submission, Vercel deployment, or external fallback.
- The narrow V9B read exception is for the exact immutable release ID 484448688, through the existing native workflow on standard GitHub-hosted ubuntu-24.04 CPU runners only, read-only and ephemeral. It expires 2027-01-01 00:00 IST. No other workflow, checkpoint, corpus, data source, or payload access is authorized.
- Do not bypass H-003 -> H-004 -> H-006 continuation, the single native CPU lease, owner-review gates, or private checkpoint custody.
- No source changes to Claude's controller, shared checkpoint ACLs, production services, or Databricks jobs.

## Evidence ledger

### Actual native-model evidence

- H-003 baseline receipt in the native state branch: actual_model=true; 645/645 tensor shards and full tensor inventory verified; six matched restore prompts had exact logits and generated IDs; no checkpoint writes. The 176-task panel had 12 exact answers and 12 historical-reference exact answers. This is baseline restoration and parity evidence, not an optimization win.
- Native selective routing measured 0.5829x relative speed, therefore slower than its reference. Reject that route as currently implemented.
- Run 624421911137904 verified actual-parent fold parity/restoration, 645/645 tensors, unchanged parent and frozen buffers, 16 memory-only optimizer steps, zero training optimizer steps. This is not a training benchmark.
- Run 986995079637521 measured actual-parent fold/gradient operation at batch 4: 7.569 s folded versus 22.925 s recompute (3.029x); batch 16: 18.042 s versus 131.837 s (7.307x). Gradient relative L2 was 1.23e-6 and 3.03e-6; update relative L2 was 4.94e-5 and 1.38e-4. The receipt reports zero optimizer steps. These are measured fold/gradient-path results, not end-to-end training speedups.
- The 250-step folded candidate was reported at 2.88x but failed its preregistered trajectory tolerance. This is a scientific/trajectory rejection of that candidate, not proof that the folding identity is wrong. The proposed FP32 accumulated drift explanation remains a hypothesis, not a demonstrated root cause.
- Current native H-004 receipt is INCONCLUSIVE after three seeds. Baseline held-out CE mean was 1.673022; candidate held-out CE mean was 1.897291; baseline CPU seconds mean was 65.7429. Candidate exact-correct mean was zero. H-006 has not been accepted and the native continuation remains at stage index 2. Do not infer acceptance from earlier synthetic H-004/H-006 results.
- Native V9B 50-prompt inference, native-generator TTFT/decode, and native FP32/BF16/INT8 quality comparison have not been completed.

### Synthetic and fixture evidence

- PR #107 native-adaptive-validation run 51730677637 succeeded on commit e88a54ed5403317159a21b0d2b4a962b33e08667: 86 Python tests, 16 Node tests, and 16 pinned JARVIS tests passed. These are offline fixtures and contracts, not a native model training result.
- Reviewed-research run 51730677633 failed at the exact-one owner-pushed Vincent-Review trailer gate. Downstream frozen archive and authorization tests were skipped. Do not weaken or bypass that gate.
- Earlier public frontier H-004 Muon (+5.54 percentage points) and H-006 INT8 AdamW parity (-0.22 percentage points) were synthetic/proxy experiments. They do not override the current native H-004 INCONCLUSIVE receipt.
- Random native-shaped FPOC tests reported approximately 3.21x at 768 tokens and 6.14x at 3,072 tokens. These are synthetic timings.

## Method disposition and repair routes

Status labels: REJECTED means the tested formulation failed its stated gate; DEFERRED means no adequate native experiment exists; IMPLEMENTED means code exists, not that scientific acceptance has been earned.

### Training and learning

| Method | Evidence / exact reason | Failure class | Repair or next test |
|---|---|---|---|
| FPOC / exact bridge folding | Algebraically exact in real arithmetic. Actual-parent fold/gradient operation measured 3.029x and 7.307x, but zero optimizer steps. The separate 250-step candidate was 2.88x and missed preregistered trajectory tolerance. | Candidate scientific/trajectory failure; not an implementation proof failure. FP32 drift is unproven. | Keep original bridge parameters and optimizer coordinates; reconstruct bridge gradients by chain rule. Compare conventional and folded paths over identical batches, seeds, optimizer states and multiple updates. The new regression test in this branch checks 10 consecutive AdamW updates on three seeds using a small CPU fixture. Native 250-step matched validation remains required. |
| Direct training of compiled/folded matrices | Changes parameterization and Adam trajectory even if the initial function is identical. The 250-step candidate missed tolerance. | Scientific/optimizer-trajectory failure. | Keep deferred unless a separate candidate beats exact folding at equal steps and equal wall time on at least three paired seeds. Never replace original weights. |
| Blockwise dequantization and persistent compiled-artifact cache | Implemented with bounded reusable buffers, content-addressed keys, hashes, atomic publication and opt-in cache. | No known rejection; native end-to-end gain not established. | Test cache invalidation after every bridge/frozen-weight version change; compare cold/warm fold cost and total training time. |
| Foreach AdamW/SGD and CPU thread configuration | Implemented with FP32 master parameters and scalar fallback. | No known scientific failure; performance is hardware-dependent. | Benchmark scalar versus foreach and thread counts on the same CPU, with identical optimizer state and final weights. Accept only measured end-to-end training speedup with trajectory parity. |
| BF16 autocast | Implemented behind finite logits/loss/gradient and >=1.02x speed gates. Random-weight and stand-in results do not prove native quality. | Numerical and hardware compatibility risk. | Keep disabled unless native paired test passes logits, loss, gradient, held-out reasoning, retention CE and measured speed gates. |
| Forward-gradient / MeZO / Forward-Forward alternatives | Forward-gradient variance grows with parameter dimension; evidence cited in the source reports checkpointed backpropagation up to 31.1% more accurate. Main benefit is activation memory, not necessarily lower compute to matched quality. | Scientific efficiency failure for broad replacement, not implementation failure. | Do not replace backprop for 73.6M parameters. A bounded evolution-strategy experiment may be appropriate only for the 56 scalar block gains. |
| Ternary / integer training | Ternarizing frozen INT8 banks changes the parent function; training commonly retains higher-precision master weights; no equal-quality custom CPU kernel is demonstrated. | Numerical/scientific and hardware compatibility. | Test only an isolated trainable overlay or QAT candidate, with original parent untouched and a matched quality/retention gate. Do not claim storage savings if FP32 master weights remain. |
| Sparse gradients / meProp | Scattered CPU updates may cost more than dense kernels. Skipping backward on easy examples can bias training toward hard or incorrect cases. No equal-clock native result exists. | Hardware/economic uncertainty and sampling-bias risk. | One bounded sparsity sweep with measured density, update overhead and equal-wall-clock held-out quality. Reject if scatter/update cost erases savings. |
| Selective expert routing | Exact softmax mixtures require all nonzero-gate contributions. Existing native route was 0.5829x, slower than reference. | Hardware/implementation inefficiency; approximation risk. | Do not reuse the existing route. Test certified last-layer contribution bounds separately; include certificate overhead and full fallback. |
| SSD / compressed optimizer state | 73.6M trainable parameters require roughly 1.2 GB for ordinary Adam state, so SSD is not the established bottleneck. Factored/INT8 mechanics-only measurements are not training-quality results. | Resource mismatch; compression may add numerical error or latency. | Defer until isolated RSS proves optimizer state is the limiting resource. Require matched training quality and restore parity. |
| Distributed asynchronous CPU learning | Technically plausible, but adds communication and stale-update risk; a persistent free-runner farm may violate provider terms and shared-lease rules. | Operational/hardware constraints, not algorithmic disproof. | Only bounded, provider-compliant, independently admitted workers. Compare equal-token and equal-wall-clock quality. No multi-account or quota circumvention. |
| Progressive zero-init expansion | Function-preserving initialization is plausible and existing reversible expansion code exists. It increases trainable work and is not a CPU speed optimization by itself. | Not rejected; wrong objective if treated as a speedup. | Keep as an intelligence-capacity hypothesis. Validate exact initial parity, added-parameter cost, held-out gains and retention separately. |
| Looped depth | Tiny stand-in (two seeds) lost to a compute-matched control. | Scientific failure for the tested formulation. | Do not repeat unsupervised looped depth. Supervised intermediate-state training is a distinct formal-domain hypothesis, not a repair of the same method. |
| Failure mining, staged curriculum, place-value embedding | The archived two-seed tiny stand-in reports these as rejected, but does not provide per-method metrics or a more granular causal diagnosis. | Scientific rejection with incomplete diagnostic detail. | Keep rejected pending a new preregistered hypothesis. Do not invent a failure mechanism. |
| Verified scratchpad and replay for retention | Accepted on a tiny stand-in; more training steps also helped. | Synthetic-only acceptance. | Preserve as candidate methods, but revalidate on native held-out reasoning and retention before any claim. |
| Sample, verify, learn | Deferred because current exact-answer probability is too low; at p=0.02 and k=64 the chance of one accepted sample is about 0.73. | Data/acceptance-rate bottleneck. | Revisit only after a task family reaches p>=0.02 and compare with same-token-budget generated data. |
| Verified disk memory | Retained as a knowledge store, rejected as a reasoning mechanism because lookup does not compose unseen facts. | Scientific scope limitation. | Use only for verified recall; compare against equal-count bridge parameters and require <=0.01 unrelated-task regression. |
| Trillion weights generated from seeds | Adds no information beyond the seeds and training data; nominal parameter count is not intelligence. | Scientific/conceptual failure. | Permanently reject as an intelligence claim. |

### Inference and serving

| Method | Evidence / exact reason | Failure class | Repair or next test |
|---|---|---|---|
| LVPA (Latent Value Pullback Attention) | Exact real-arithmetic transformation; trades KV memory for additional value aggregation. No native timing. | Not rejected; unvalidated CPU trade-off. | Test long contexts against full K/V cache, including prefill, decode, active bytes/token, TTFT, TPS and memory. Keep exact fallback. |
| FPOC (Frozen Peer Operator Compilation) | Prioritized exact transformation; real-parent fold/gradient path has measured speedup, but no end-to-end native training or 50-prompt inference result. | Not rejected; integration and numerical acceptance incomplete. | Preserve original branch fallback and test native logits, greedy IDs, task quality and end-to-end time. |
| CRCE (Certified Router Contribution Elision) | Mathematically promising, but Lipschitz/output bounds may be too loose to skip enough work. No native measurement. | Certification/economic risk. | Prototype last-layer-only first; prove each accepted omission cannot change argmax; measure certificate overhead and skip fraction. |
| CATE (Certified Attention Tile Elision) | Long-context block bounds may reject most skips. No native measurement. | Certification/economic risk. | Test long-context only. Avoid computing every score before pruning; include value-norm term in output error bound; fall back on uncertain blocks. |
| RCAP (Residual-Certified Adaptive Precision) | Strong numerical framework, but residual refinement may be too expensive and may erase the gain. | Hardware/economic risk. | Measure refinement rate and total time against optimized INT8/BF16; retain exact fallback. |
| ASODD | Exact only for linear bank functions and binary gates. Nonlinear experts cannot be collapsed into one linear operator; continuous gates require an error bound. | Mathematical scope restriction, not a general implementation failure. | Restrict to eligible linear/binary subsets; bound quantized gate error; cap cache cardinality and fallback on unsupported banks. |
| CSTP | Tail bound can be loose for flat attention scores. Certification overhead may exceed savings at short context. The bound must include value norms. | Certification/economic risk; original pseudocode also risks computing all scores before pruning. | Use block maximum key/value norms and a coarse-to-fine score path. Test long contexts and report exact attention error plus measured net savings. |
| BGSE | Exact greedy verification is possible, but low acceptance or expensive draft makes it slower. A same-cost self-draft has no speed advantage; tokenizer/LM-head mismatch invalidates verification. | Hardware/economic and compatibility risk. | Measure draft cost ratio and acceptance. Only enable if full-verifier equality holds and measured speedup exceeds 1. |
| LR-KV-SR | Dense residual removes memory savings; truncation is not bounded unless residual norm is tracked; online SVD is expensive. | Numerical and hardware cost. | Use precomputed/blockwise basis, sparse residual with a certified norm, and compare total decode time, not cache size alone. |
| VGAD | Verifier false positives can corrupt answers; no reliable verifier for open-ended text. | Scientific safety limitation. | Restrict to code/math/formal tasks with independent verifiers and full-depth fallback. |
| Quadratic mixture compilation (M4) | Full-shape error 34-41% on the full-shape test; small stand-in was misleading. | Scientific approximation failure. | Keep rejected as a full-layer replacement. A separately defined local/small-subset approximation would need its own held-out calibration and strict error bound. |
| Certified neuron skipping (M5) | Only 0.5-0.8% neurons skipped at epsilon 0.001 and 2-3% at epsilon 0.01; bound/sort overhead likely dominates. | Economic/hardware failure, not invalid mathematics. | Do not prioritize. Revisit only if a larger tolerance is acceptable and measured net time saved exceeds 2%. |
| Bilinear gated-unit collapse (M6) | 48-79% full-shape relative error; high-degree nonlinear structure is not captured. | Scientific approximation failure. | Reject this formulation. Do not generalize it to exact folding. |
| Margin-guarded precision ladder (M7) | Random-weight test showed 97.3% BF16 and 89.3% INT8 acceptance with zero accepted-but-wrong over 960 tokens; calculated speed was 1.31/1.19 ms versus 2.24 ms FP32. It is approximate, calibration-dependent and was reclassified from exact to tolerance-based. | Numerical generalization and hardware risk. | Require 100,000 native tokens with disjoint calibration/test sets, zero accepted-but-wrong, and measured gain over plain BF16. Exact fallback must replay the prefix at FP32 if cache precision differs. |
| Shared weight stream / continuous batching | Up to 3.7x throughput reported in a stand-in; batch 1 gets no benefit and queueing can increase latency. Small load-test seed count and wall-clock noise limit confidence. | Workload/hardware mismatch. | Test batch 1/8/32 under concurrent load; report aggregate throughput and p95 latency separately. |
| INT8 / NF4 / INT4 kernels | Existing tiny-model tests found INT8 slower than FP32 and NF4 slower due to forward-time decompression. Another random native-shaped test showed BF16/INT8 speed estimates; hardware and kernel path differ. | Hardware incompatibility/dequantization overhead, not a universal precision failure. | Benchmark direct integer kernels and dequantization separately on the exact runner. Never assume lower bit width is faster. |
| NUMA, mmap, SSD prefetch | Theoretical/architecture proposals; mmap does not remove weight streaming and SSD may evict pages when active weights exceed RAM. | Hardware/working-set constraint. | Measure page faults, memory bandwidth and cache residency before predictive prefetch or NUMA work. |

### Additional rejected hypotheses and retained mechanisms

The native-intelligence archive explicitly rejects these additional formulations:
- Adding more frozen banks as a capacity strategy: Result A did not show the random frozen banks contributing enough benefit to justify their compute. The stand-in ablation without banks lost only 0.027 accuracy, below the stated 0.03 bar; changing random banks shifted results by only 0.003. This does not establish that trained native banks are useless.
- Averaging or adding donor weights: no shared neuron basis is established, so elementwise sums do not preserve a meaningful aligned representation. Revisit only with a separately validated neuron-alignment method, not raw averaging.
- Dense trillion-parameter weights in 32 GB: even 2-bit weights require about 250 GB. This is a memory-capacity impossibility under the stated assumptions, not an implementation bug.
- Forward gradients over tens of millions of weights: variance grows with parameter count. A low-dimensional ES probe over the 56 block gains is a distinct, potentially repairable experiment.
- Looping hidden layers without new supervision: lost to the repository's compute-matched test. Supervised step-cell recurrence is a different hypothesis and survives only for formal domains with verifiable intermediate states.

Other native-intelligence proposals:
- H2 spectrum-matched donor test is unrun. It compares real banks with random neuron directions at matched singular values and a free compiled block. Run early only if native bank custody and the matched 3-arm/2-seed CPU budget are admitted; donor value requires +0.03 content accuracy over both controls on both seeds.
- H3 supervised step cell is not a general-language replacement. It requires intermediate-state supervision and verified halting; test lengths 1-4 against 5-16, require >=0.90 exact accuracy at twice the training length and +0.05 over scratchpad at equal compute.
- H6 closed-form readout is a diagnostic, not a learning system. It cannot learn features and least-squares differs from the normal objective. Refit existing checkpoints and compare held-out accuracy only.
- The archived two-seed stand-in accepted verified scratchpad, replay for retention and additional training steps. It rejected looped depth, failure mining, staged curriculum and place-value embedding. For failure mining, staged curriculum and place-value embedding, the archive does not give per-method effect sizes or a causal diagnosis; the rejection reason is only that they failed the reported tiny-stand-in comparison. Do not invent more specific reasons.
- The H1 compiled-bank-algebra idea survives as engineering but not as new intelligence. Its risk is the different Adam path when the compiled matrices themselves become trainable; this is why exact bridge-coordinate training is preferred.

Additional inference mechanisms:
- Exact causal-prefix reuse and prefix caching are retained. A cache key must bind token prefix, immutable weight version and precision; cross-customer timing leakage must be avoided. Cache correctness is exact only when all three match.
- Distributed inference across hosts is not a single-stream speed optimization: network round trips can cost as much as a token. Avoid it except when memory capacity forces sharding.
- FlashAttention and conventional blocked matrix multiplication remain baseline engineering comparisons, not novel Vincent mechanisms.
- M1 rank-collapsed expert operator is the same exact algebraic family as FPOC; do not count the same fold gain twice.
- M2 last-layer skip certificate estimated about 3-4% MAC savings for one or two of nine experts, not a native measured wall-clock gain. Keep only if measured net saving exceeds 2%.
- The M7 margin certificate preserves greedy argmax only when its error bound is valid. It does not prove sampling-distribution equivalence. If fallback reuses a low-precision KV cache, exact FP32 fallback must replay the full prefix; otherwise it can return a wrong token despite a valid local logit bound.
- Low-bit inference results are hardware-specific. INT8/NF4 decompression can erase storage gains; INT4 is not presumed faster than INT8. Benchmark direct kernels and unpack/dequantization separately.

## Current implementation branch: PR #107

PR #107 remains draft/open/unmerged on `research/native-adaptive-audit-20261225`; it is behind current main and must not be merged without a controlled base update and fresh review.

Implemented on the branch:
- BridgeFolder training-compatible fold/unfold and chain-rule bridge-gradient reconstruction.
- Blockwise dequantization with a reused buffer.
- Content-addressed compiled-artifact cache with metadata/hash binding and atomic publication.
- CPU foreach AdamW/SGD with scalar fallback and FP32 master parameters.
- BF16 parity/speed gate, disabled unless measured checks pass.
- Four-arm conventional/retention-aware and original/optimized CPU benchmark.
- Five-seed paired statistical acceptance with retention CE, held-out accuracy, gradient parity, time, RSS and checkpoint-integrity gates.
- 50-prompt inference benchmark harness with matched identities, token-output hashes, optional streaming TTFT/decode, optional quality callback, isolated RSS and optional KL/TV comparison.
- Adaptive native research integration with fixture/native separation and fail-closed custody, lease and promotion checks.

The previous scientific coordinator had defects: MSE was labelled intelligence accuracy, retention MSE was labelled CE, baseline throughput self-compared to candidate throughput, single-run acceptance lacked paired statistics, fixture fallback could be mistaken for native provenance, and expansion could be triggered by gradient pressure without held-out gain. PR #107's audit says these were corrected in the isolated branch. Review the code and its tests before any merge.

## Work completed in this continuation

Added and passed a regression test on the PR branch: conventional training versus `FoldedCPUTrainer` for three seeds and ten consecutive AdamW steps on a small CPU fixture. It compares loss, all trainable gradients, RNG consumption and updated parameters after every step. GitHub Actions run 51732963302, commit `12f01c5d991a14698affc199406bc771179447cd`, succeeded: 87 Python tests in 14.82s, 16 Node tests, and 16 pinned JARVIS tests (13 kernel plus 3 integration). This verifies the current original-parameter/chain-rule implementation on a synthetic CPU fixture only; it does not establish native 250-step trajectory preservation or a native speedup.

## Mandatory next steps

1. Verify the new multi-step fold/unfold trajectory test in GitHub Actions and record the exact run ID, commit and result.
2. If it fails, classify the exact gradient/update mismatch and repair only the isolated branch; rerun the same deterministic seeds.
3. After it passes, run a matched native 250-step test only through the existing V9B workflow after H-004/H-006 gates allow it. Do not bypass the sequence.
4. Complete native 50-prompt FPOC/reference inference and native FP32/BF16/INT8 comparisons only through the authorized existing workflow and its read-only ephemeral path.
5. Test LVPA, CRCE, CATE and RCAP independently with exact fallback and end-to-end CPU timing. Do not combine theoretical speedups.
6. Do not submit Batch 3 or a Databricks job while global campaign visibility/shared lease is unverified. PR #107's latest coordination comment reports `global_visibility_attested=false`, no CPU notebook/review digest/PREPARE READY for its probe, and no job submission.
7. Keep main, checkpoints, Claude/AntiGravity campaigns, production services and Databricks untouched.

Acceptance objective: maximize held-out reasoning and retention at equal or lower CPU-hours, then separately maximize native inference throughput and latency. Speed alone never wins. Original parent weights remain immutable.
