# Roadmap R2, data selection from losses the training pass already computes: pre-registration (2026-12-23)

Written before any result. A two step smoke run (code check only) came first.

**Why.** R1 (PREREG.md) showed hard example selection is more sample efficient on the stand-in (+0.090 content_acc at equal examples, every seed
better) but lost at equal CPU time because it scored 4x candidates with extra forward passes. R2 keeps the selection and removes the extra
passes.

**Design.** experiments/cpu_select/reuse_curve.py, stand-in testbed, the same data, seeds 0 to 4, model, objective, lr (4e-3), batch (4), folded
step and cosine schedule as the batch_curve b4 reference (experiments/cpu_folding_batch/results_local.json). The training forward's logits are
kept; one per row cross entropy is computed from them without gradient; each next batch is drawn without replacement with probability
proportional to each task's last seen loss (unseen tasks get the running maximum, so every task is visited early). No extra forward pass.

**Cost charge.** The only extra work is the per row loss over the logits. Measured at the native batch (4 x 192 tokens, 4 threads): 0.030 s at a
32,000 token vocabulary, 0.071 s at 65,536 and 0.158 s at 151,936, that is 1.3 % to 7.0 % of the 2.262 s folded step (clean runner run
51253986112). The worst case, 7 %, is charged. The stand-in's own overhead fraction is reported but not judged (its model is too small to be
representative). Two runs per seed: reuse_eq_examples (cosine to 2,560 examples, measured at 640, 1,280, 2,560) and reuse_eq_time (cosine to
2,392 examples, measured at 596, 1,192, 2,392 = the b4 milestones divided by 1.07).

**Rule.** R2 passes iff reuse_eq_time has mean paired content_acc difference against b4 at least -0.01 at 596 v 640 and 1,192 v 1,280, at least
+0.02 at 2,392 v 2,560, and no seed below -0.03 at the last point. reuse_eq_examples is reported (sample efficiency) and judged by the same
thresholds. A pass makes R2 a candidate for a native folded run with its own pre-registration (after the folded b4 candidate passes), and the
interaction with F3 (batch 16, lr x2) is then a separate pre-registered arm, never a multiplied claim. A failure is recorded and R2 stops in this
form. Stand-in only; the retention probe is near constant here and is reported, not judged.

## Result (local sandbox run, code at commit f882b88d, seeds 0 to 4; raw values in results_reuse_local.json)

| comparison | mean content_acc difference against b4 | seeds at the last point |
|---|---|---|
| equal examples, 640 / 1,280 / 2,560 | -0.006 / -0.008 / +0.001 | -0.011, +0.058, -0.079, -0.020, +0.054 |
| equal worst case CPU time, 596 v 640 / 1,192 v 1,280 / 2,392 v 2,560 | -0.006 / -0.021 / -0.011 | -0.015, +0.044, -0.075, -0.036, +0.028 |

Verdict: R2 FAILS its pre-registered rule, at equal examples as well. Sampling by stale losses from earlier passes gives no sample efficiency
gain (every task was still visited: 1,589 to 1,598 of 1,600 by the end), while R1's fresh scoring with the current model gave +0.090. The gain
in R1 therefore comes from scoring with the current weights, not from loss weighted sampling as such. R2 stops in this form. The stand-in
measured overhead was 1.6 % to 1.9 % of training time.
