# CPU learning efficiency roadmap (registered 2026-12-23)

Status: REGISTERED, not run, except where a row says otherwise. Sources: owner task (Claude Chat and DeepSeek reports) and ChatGPT's additions. Nothing here is a result.

## What counts

Learning efficiency of a method = CPU time the matched control needs to reach a fixed held-out target / CPU time the method needs to reach the same target.

- The target is a pre-registered score on held-out tasks the method never saw, plus retention: no task family may fall more than the pre-registered margin below the parent.
- CPU time includes every overhead of the method (fold, unfold, data selection, algorithm selection trials).
- At least 3 seeds. Immutable parent. Both arms on the same machine class.
- 10x, 50x and 100x are hypotheses to test, not expected outcomes. No evidence in this repository supports 50x or 100x today.
- Component speedups are never multiplied. Only an end to end measured ratio is reported. Throughput counts only when quality per update is shown to be unchanged.

## Why bridge folding alone stops early

A folded step costs F + U + N c: fold F and unfold U are fixed per weight update (about 70 G multiply adds each on the full topology), c is the per token cost, N the tokens per update. Dense frozen arithmetic is 518.6 M multiply adds per token against about 28 M folded. The measured step ratio grows with N and then saturates on the unfolded parts (bridges as an input of the folded matrices, transformer core, loss, optimizer).

## Folding investigations (next)

| id | idea | hypothesis and arithmetic | control | stop if |
|---|---|---|---|---|
| F1 | Actual parent parity | folding is exact on the real 617M weights | production low memory trainer | gradient relative L2 above 1e-4 |
| F2 | Amortized folding: update bridges every K micro batches, core every step | bridge gradients stay exact for fixed bridges; F+U and AdamW cost divided by K. Bridges are 71.8M of 72.2M trainable, so this is close to a batch size K times larger and may cost sample efficiency | K=1 at equal CPU time | target not reached sooner |
| F3 | Larger effective batches with learning rate retuned | same as F2 for every parameter | tuned small batch at equal CPU time | target not reached sooner |
| F4 | Incremental folds by column block updates: change only k of the 128 bridge columns per update | G (W + dW) = G W + G dW, and a k column dW costs k/128 of a fold; unfold needs only those k gradient columns, which stay exact. Dense AdamW updates give NO incremental saving, so the update rule must be block coordinate | full AdamW at equal CPU time | target not reached sooner, or fold drift not bounded by periodic refold |
| F5 | Fused unfolding: gate and up gradients in one pass per block; integer dot product kernels for fold and unfold | same flops, fewer passes. Integer kernels need a compiled extension: torch exposes no int8 product with int32 accumulation, and bf16 outputs are not exact (relative error about 2e-3 measured in a local probe) | current fold | under 1.2x on the step |

## Later phases

| id | idea | first bounded test | control | stop if |
|---|---|---|---|---|
| R1 | Training data selection and curriculum | loss aware and difficulty aware sampling on the stand-in | uniform random, same pool, selector time charged | no gain at equal CPU time on held-out, or retention fails |
| R2 | Safe reuse across steps | cache only values whose inputs are version checked (encodings, folded matrices). Reusing activations after upstream weights changed is stale, a separate approximate arm | no reuse | exact arm gives nothing, stale arm degrades quality |
| R3 | MeZO and hybrid gradient-free updates | low dimensional parts only (router, branch scales, norms) with first order for the rest. Zeroth order variance grows with dimension, so 72M bridge weights are excluded | first order on the same parts | slower to target |
| R4 | Automatic learning algorithm selection | budgeted bandit over a fixed, listed set of update rules; trial cost charged; final claim only on an untouched evaluation set | best single fixed rule | selector does not beat it |
| R5 | Consolidation and forgetting prevention | replay, distance to parent penalty, per family retention gates. The retention gate applies to every phase above from the start | no consolidation | retention not improved or target slowed past margin |
| R6 | Adaptive growth on measured capacity limits | only after a capacity test (train fit plateaus with a small generalization gap); zero initialized, function preserving blocks; original 27 banks and 56 blocks kept | same extra CPU time without growth | no gain |
| R7 | Joint cost, sample efficiency and convergence | Pareto front over the accepted items only, one confirmation run | accepted baseline | combination below its best part |

## Rules

Free CPU only, strictly zero rupees, no GPU jobs while quota is exhausted, one Databricks CPU job at a time, original checkpoints read only, every arm pre-registered before its first result, negative results kept.
