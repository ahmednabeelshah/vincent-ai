# Stage 2 — Adaptive neural fusion, local exploratory result

## Native diagnostic (read-only)
Reconciled registered run 1079540832992874, task 121958716960690, source 39e2f9a5ea01251ac7407d1dba64cd152ad91469. Provider SUCCESS; scientific status V9B_FROZEN_DIAGNOSTIC_COMPLETE; CPU only; optimizer steps 0; checkpoint readback and restoration true; semantic exclusion false; promotion false. Parent manifest bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661. Historical 12/176, development 1/36. The nine teacher-forced conditional rows are all non-top1. Omitting Mistral-Large-4-1T-A52B improved all nine rows (mean logp delta +0.0958364); omitting NVIDIA-Nemotron-3-Super improved all nine (+0.0819190); omitting Kimi-K3.1-Pro worsened all nine (-0.1112404). Hidden-state shuffle mean delta -0.4037074 (six worsened, three improved). These are small conditional screens, not generated accuracy, evidence for deletion, or verified redundancy. Do not fit weights to these nine rows. Peer pair interactions and native redundancy remain unverified.

Reviewed AGENTS/HANDOFF, R3 diagnostic and routing code, prior local CPU and learning-repair reports, fixture construction and actual HeterogeneousPeerMoELayer equations. Native already has input-dependent softmax routing; merely adding a context-dependent router is not a new native improvement. Previous random-graph, readout and alignment screens failed; learned lookup binding succeeded on a separate local task but compositional retention failed. Full archive review and private identity resolution are incomplete.

## Executed local study
Base commit 392092c69206d98e55fa701b90a9ef6f50af0316. This branch adds research files only; no production imports, no data registry changes, no checkpoint writes. Local checkout was unavailable (GitHub DNS disabled); connector source inspection succeeded. These are native-equation-derived stand-ins, NOT actual VincentNativeLM fixtures: 27 synthetic matrix banks and 56 synthetic SiLU projections, no attention, tokenizer, real SwiGLU/SiTU or language generation. The old parent is an intentionally competent analytic binary classifier on one of three tasks, not V9B. No native dataset, benchmark item or sealed question used.

Python / PyTorch 2.10.0+cpu, deterministic algorithms, one thread, BLAS threads capped at one. Each arm 160 Adam updates, batch 96, 768 generated training rows; 384 disjoint generated development and 384 shifted holdout rows per seed (128 each task). Shift is input scale 1.35, not new reasoning tasks. The fixture uses explicit task identity available at inference. Matching seeds share initialization and streams; context modulation adds 972 parameters versus dense, matched sham has the same parameter count. Frozen source buffers hashed after every arm. Gate normalization, finite parameters, exact disabled identity and protected old-task retention assertions passed in all runs. The corrected studies were rerun: complete non-timing JSON outputs were identical. 24 final arms plus 9 initial refinement arms superseded by corrected control and 24 repeat arms = 57 executions, 9,120 updates (3,840 final study updates). No remote CI or compute requested.

## Results
Each array is ordered by seed. Scores are counts out of 384. First cycle seeds 41,43,47. Columns: dev; shifted; unprotected old answers lost on shift; protected shift; training-loop seconds (descriptive only).
| Arm | dev | shift | old lost | protected shift | seconds |
|---|---|---|---|---|---|
| Frozen |261,263,251|253,256,265|0,0,0|—|—|
| Static |262,267,255|255,260,260|7,1,5|262,261,265|.3695,.2261,.2694|
| Dense |351,352,341|348,345,347|4,2,3|352,347,350|.2198,.2827,.4131|
| Top-6 |350,350,329|348,337,341|9,4,4|357,341,345|.3434,.5714,.3425|
| Ridge aligned top-6 |331,332,326|321,321,317|5,1,8|326,322,325|.2558,.3801,.4851|
| Projected gradient + aligned top-6 |332,321,326|327,313,315|4,4,10|331,317,325|.3537,.4158,.5665|

Gradient projection detected 128,123,118 negative-dot updates of 160. It did not improve accuracy over the dense control; projection against old replay gradients is not guaranteed to prevent forgetting. Ridge alignment fitted train inputs only, one stage (not a progressive native alignment study). Sparse weights mask the residual mixture but all banks are still computed/cached; 6/27 active gates does not mean 78% FLOP reduction. No speed claim; timing excludes source extraction, alignment, initialization and evaluation, and was not a controlled warm/cold crossover. No JIT/Numba or parallel optimization applied (small torch differentiable tensors; no notebook submitted).

Second cycle seeds 101,103,107. Final sham uses deterministic random permutation of row contexts, replacing the initial cyclic roll (ordered evaluation rows made it predictable). Initial sham shift 342,332,345 retained as negative methodology record; corrected values below. Other arms unchanged across correction. Columns as above, plus all parent-correct shift answers lost with explicit old-task protection and parameter count.
| Arm | dev | shift | old lost | protected shift | all lost | parameters | seconds |
|---|---|---|---|---|---|---|---|
| Frozen |261,255,248|240,260,263|0,0,0|—|—|—|—|
| Dense |341,346,347|339,341,343|6,2,4|345,343,347|16,13,21|756|.7597,.2776,.2503|
| Context modulation |342,358,359|354,350,363|1,1,1|355,351,364|19,15,12|1728|.3992,.3114,.2769|
| Corrected sham |347,350,349|346,344,350|2,1,3|348,345,353|12,14,15|1728|.2886,.2993,.3365|

Unprotected shift: context 1067/1152 (92.62%), dense 1023/1152 (88.80%), sham 1040/1152 (90.28%). Gain versus sham 2.34 percentage points; less than 5-point prior research threshold. Context loses to sham on one development seed and one shifted domain ties sham; no multiplicity-adjusted CI or independent sealed evaluation. Protected old task retained 384/384 by construction, but context lost 46/763 previously correct predictions across all tasks even with protection. No candidate satisfies the retention gate. Rejected for native promotion. Context-conditioned source readout modulation remains a hypothesis for a future isolated native fixture; do not launch private training on this evidence. For next work use existing experiments/v9b_learn/native.py with all native expansion types, compare actual unchanged learned router and equal-capacity sham, verify disabled exact output, train on disjoint development only, require per-item retention and signed independent gates before native candidate admission.

## Reproduce
From branch root, enter experiments/v9b_stage2; use a CPU-only PyTorch 2.10.0+cpu environment:
    export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    python adaptive.py > results.json
    python refine.py > refinement.json
Outputs are deterministic except seconds. Tested adaptive.py Git blob 8bd3400e150039169b25658e118734d8790c0184; corrected refine.py bf684041a596bc3e8db4e5b517b8882a03a60a90. Both matched repository readback. No GPU, new Databricks execution, Vercel deployment request, paid resources, shared branch changes, registry or private checkpoint mutation. Native deployment suppression inherited from base. No promotion.
