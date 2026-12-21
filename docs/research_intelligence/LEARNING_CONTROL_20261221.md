# Matched CPU learning control (2026-12-21)

Branch: research/native-learning-control-20261221 (from research/native-powered-diagnostic-20261221 @ cbd781c3).
Scope: tokenization, LM-head alignment, training objectives, neural interference, gradient propagation and adaptive fusion.
Everything here is CPU only. CPU-first architecture is permanent (owner directive on main, 2d4f4a6e); GPU stays an optional future accelerator.
No Databricks submission, no GPU, no paid compute, no checkpoint write, no production change, no main merge. The 617,426,443-coefficient parent, its 27 banks and 56 blocks are untouched.

## Claims boundary (read first)

* All experiments here run on the stand-in testbed: the real VincentNativeLM class at small scale (3 layers, d_model 128, 9 frozen random int8 peers, tokenizer vocab 777). It is the same code path as the native model, but it is NOT the 617M checkpoint.
* A gain on the testbed proves a mechanism works mechanically and learns measurably under matched conditions. It is not evidence that the native 617M model improves. That needs a separately authorized Databricks run (see LEARNING_CONTROL_DATABRICKS_REQUEST_20261221.json, NOT submitted).
* Frozen random peers carry no knowledge. Peer fusion findings on the testbed describe the fusion mechanics, not the value of the real pretrained banks.
* No metric below is invented. Single local runs are labelled pilots and are not decision evidence. Decisions come only from the paired multi-seed rule below, with a CI receipt id.

## What already existed and was reused

| Component | Location | Reused as |
|---|---|---|
| Native architecture | vincent/neural_fusion/vincent_native/architecture.py | the model itself; wrapped, never copied or edited |
| Testbed, digit-atomic encoding, trainer pieces | vincent/learning_core/* | build_testbed, digit encoding, chat rendering helpers, tokenizer cache |
| Learning-core ledger | docs/research_intelligence/learning_core/ledger.jsonl | retained: digit encoding, scratch response, mixed curriculum, replay; rejected: reversed answer, place-value embedding, looped depth, staged curriculum, Fisher anchor on top of replay, failure-mining self-correction (not repeated here) |
| v2 diagnostic tasks and scorer | experiments/native_diagnostic_v2/* | evaluation protocol, bit for bit (64 tasks, 4 rotations, unit = task, bootstrap CI, rule lower bound > 0.25 and mean >= 0.30) |
| Candidate catalogue (PCGrad, KD, EWC, representation alignment, top-k routing, retention) | experiments/vincent_unified/native_learning_candidates.py | PCGrad idea (re-implemented small and tested here on flat gradients); the rest stay catalogued for later stages |
| Experiment admission rules | docs/research_intelligence/ARCHITECTURAL_COURSE_CORRECTION_20261221.md | capability gap, objective, matched control, budget, stop conditions, rollback |

## Measured audit (testbed, initialization, same code path as native)

1. Tokenization. The tokenizer is near character level (print becomes pr + int). v2 prompts are 78 to 113 tokens for both BPE and digit-atomic encodings; the four option letters are single tokens (ids 74 to 77). Tokenization is therefore not the bottleneck for these tasks, and no vocabulary change is made (it would break checkpoint compatibility). Digit-atomic versus BPE is kept as a measured arm.
2. LM head. Initial CE 6.925 against ln V 6.655. Embedding std 1.0 versus lm_head std 0.051; cosine between embedding row i and head row i is 0.006 (untied, no bias). The head receives the largest gradient (4.6 versus at most 1.4 for attention in one measured batch, 1.3 versus 0.5 in another), so early training mostly fits the output prior. A forced choice always reading letter D (232 of 256 on the native model, v2 result) is the signature of an unfitted output prior.
3. Residual balance. Residual rms is about 1.0 (raw embedding) against attention output about 0.15 to 0.17 and each peer branch 0.25 (branch_scale 0.25 on a unit-rms branch norm): the stream is dominated by the embedding and the peers are normalized to a fixed size regardless of signal.
4. Gradient propagation. Every parameter group receives nonzero gradient at initialization (bridges, router, attention, branch scales, norms): there are no dead paths.
5. Interference. Per-family gradient cosine is +0.83 at initialization (shared init direction) and falls to -0.09 (letter format) and -0.05 (trace format) after training, with 54 percent and 57 percent of family pairs in conflict (local seed 0 pilots, 8 families). PCGrad on a two-group split sees real conflicts (16 of 120 pairs in a 60 step trace pilot; none in a 20 step letter pilot).
6. Fusion. At initialization the router is close to uniform and omitting any single peer changes CE by under 0.03. After 1500 pilot steps the mean CE change from omitting a peer is 0.0000 (letter) and 0.0087 (trace): the model learns to ignore frozen random peers, so how foreign banks enter the stream (gating, scale) is a genuine control point.

## Repairs implemented (all exact no-ops at initialization, bitwise, tested)

| Repair | Where | Targets |
|---|---|---|
| head_bias | ControlLM | output prior learned by a free vocab bias instead of through the full head matrix |
| head_tie | ControlLM | zero-initialized s * h E^T / sqrt(d) path: output rows learnable through the trained embedding |
| embed_gain | ControlLM | learnable log gain on the embedding stream (rebalance residual dominance) |
| layer_gain | ControlLM | per layer log gains on attention and peer outputs |
| fusion_gate | ControlLM | zero-initialized token dependent gate 1 + tanh(w.h + b) on the peer mixture |
| choice_aux | control.choice_loss | cross entropy restricted to the four option letters at the answer position (the exact forced-choice readout) |
| answer_weight | token weights | 3x weight on the answer letter token |
| pcgrad | control.pcgrad | gradient surgery between two family groups per batch (same compute) |
| scratch trace response | traces.py | verified step-by-step trace, then the value, then the letter; every trace is derived independently and asserted equal to the executed program output |
| digit vs bpe | ControlEncoder | encoding arm |

Training programs are generated with a wider parameter space than the evaluation programs and never share a source string with the v2 evaluation set or the dev set (asserted at run time and in tests).

## Pre-registered decision rule (fixed before any run)

An arm is ACCEPTED over the matched control (same init, data, batch order, steps, schedule, seed) only if all hold, over 3 seeds: mean paired gain in v2 task accuracy at least 0.03; positive gain for every seed; the paired bootstrap 95 percent interval (tasks resampled, averaged over seeds) excludes zero; held-out response CE not worse than control by more than 0.02. Otherwise REJECTED, or INCONCLUSIVE if the control sits at chance and the arm does not exceed it. Implemented in vincent/learning_control/aggregate.py and unit tested.

## Pilot (single local seed 0, 1500 steps, batch 32, one thread; NOT decision evidence)

| Format | v2 task accuracy (generated answer) | v2 forced choice | held-out response CE | response token accuracy |
|---|---|---|---|---|
| letter | 0.3711 | 0.3711, CI95 [0.316, 0.426], initial 0.25 | 0.4053 | 0.789 |
| trace | 0.3047, CI95 [0.266, 0.344] | not applicable | 0.0925 | 0.964 |

Reading: under matched steps the testbed leaves chance on the v2 family in both formats; the trace format drives token accuracy to 96 percent but the final value is still the hard part (the copyable trace tokens dominate the CE). Both are single seed numbers and say nothing about the native model.

## Stage 1 experiment (free GitHub Actions CPU, committed manifest experiments/learning_control/RUN.json)

78 jobs: 12 arms x {letter, trace} with digit encoding, plus BPE controls, 3 seeds, 2000 steps. Results and receipt ids go in LEARNING_CONTROL_RESULTS_20261221.md when the run finishes (until that file exists, there is no stage 1 result).

## Regression tests

tests/test_learning_control.py (36 tests): trace correctness against real execution, no overlap with evaluation programs, determinism; every mechanism and the full set bitwise equal to the unmodified model at init; gradient flows to every new parameter and changes outputs when perturbed; frozen int8 peers never change; encoder boundary and loss masks exact; choice loss against manual CE; PCGrad correctness; matched init and batch order across arms; deterministic training; scorer compatibility; aggregation decisions. CI contracts run 50783173784 (success, sha df3e5e28).

## Rollback and safety

Nothing here writes a checkpoint. A mechanism can be removed by not wrapping the model. Any native use must keep the parent immutable and write candidates to a separate path under the existing custody rules.
