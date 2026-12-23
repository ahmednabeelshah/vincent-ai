# Roadmap R1, loss based data selection with the folded step: pre-registration (2026-12-23)

Written before any result. A two step smoke run (code check only) came first.

**Question.** Folding makes a forward pass about 8x cheaper than a training step on the full size model (clean runner run 51253986112: 0.291 s forward at 768 tokens against a 2.262 s folded step). Does training on the highest loss tasks among 4x as many candidates reach a better held out quality per CPU second than uniform sampling?

**Design.** experiments/cpu_select/select_curve.py, stand-in testbed, the same data, seeds, model, objective, lr (4e-3) and batch (4) as the batch_curve b4 reference (experiments/cpu_folding_batch/results_local.json, seeds 0 to 4). Each step draws 16 candidates from the same random stream, scores each with a no gradient forward and trains on the 4 with the highest loss. Charged cost per step: 1 + 16 x 0.291 / (4 x 2.262) = 1.515 reference steps (scoring at batch size 1 on the stand-in is not representative and is not used). Two runs per seed: hard_eq_examples (cosine to 2,560 examples, measured at 640, 1,280, 2,560) and hard_eq_time (cosine to 1,688 examples, measured at 844 and 1,688, whose projected cost equals b4 at 1,280 and 2,560).

**Rule.** R1 passes iff hard_eq_time has mean paired content_acc difference against b4 at least -0.01 at 844 v 1,280, at least +0.02 at 1,688 v 2,560, and no seed below -0.03 at the second point. hard_eq_examples is reported (sample efficiency) and judged by the same thresholds at equal examples. A pass makes selection a candidate for a native folded run (own pre-registration). A failure is recorded and R1 stops in this form. Stand-in only; the retention probe is near constant here and is reported, not judged.

## Result (local sandbox run, code at commit 17b4a5f1, seeds 0 to 4; raw values in results_local.json)

| comparison | mean content_acc difference against b4 | seeds at the last point |
|---|---|---|
| equal examples, 640 / 1,280 / 2,560 | +0.037 / +0.056 / +0.090 | +0.097, +0.073, +0.108, +0.074, +0.097 |
| equal projected CPU time, 844 v 1,280 / 1,688 v 2,560 | -0.041 / -0.028 | -0.058, -0.035, -0.007, -0.053, +0.013 |

Verdict: R1 FAILS its pre-registered rule. Hard example selection is clearly more sample efficient (every seed better at equal examples), but scoring 4x candidates with separate forward passes costs more CPU time than it saves. R1 stops in this form. The sample efficiency gain is real on the stand-in, so the follow-up worth testing is selection whose scores cost nearly nothing: reuse the per example losses the training forward pass already computes (roadmap R2, safe computational reuse), pre-registered separately before any run.
