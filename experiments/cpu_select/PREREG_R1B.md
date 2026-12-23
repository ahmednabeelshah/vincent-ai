# Roadmap R1b, fresh loss selection from 2x candidates: pre-registration (2026-12-23)

Written before any result, after R1 and R2 (PREREG.md, PREREG_R2.md). A two step smoke run (code check only) came first.

**Evidence that led here.** R1 (score 4x candidates with the current weights, train on the hardest quarter): +0.090 content_acc at equal
examples, every seed better, but -0.028 at equal projected CPU time (cost 1.515 reference steps per step). R2 (stale losses, no extra pass):
no gain at all. So the gain needs fresh scores; the open question is whether a smaller candidate pool keeps enough of the gain to pay for itself.

**Design.** experiments/cpu_select/select_curve.py with --pool-mult 2: each step draws 8 candidates, scores each with a no gradient forward and
trains on the 4 with the highest loss. Everything else as R1 (stand-in testbed, seeds 0 to 4, lr 4e-3, batch 4, folded step, b4 reference
from experiments/cpu_folding_batch/results_local.json). Charged cost per step: 1 + 2 x 0.291 / 2.262 = 1.257 reference steps (clean runner run
51253986112). Two runs per seed: hard2_eq_examples (cosine to 2,560, measured at 640, 1,280, 2,560) and hard2_eq_time (cosine to 2,036,
measured at 1,016 and 2,036, which cost at most what b4 pays for 1,280 and 2,560).

**Rule.** Same thresholds as R1: R1b passes iff hard2_eq_time has mean paired content_acc difference against b4 at least -0.01 at 1,016 v 1,280,
at least +0.02 at 2,036 v 2,560, and no seed below -0.03 at the second point. hard2_eq_examples is reported and judged by the same thresholds
at equal examples. A pass makes R1b a candidate for a native folded run with its own pre-registration; a failure closes fresh loss selection at
batch 4 on this testbed. Stand-in only; retention reported, not judged.

## Result (local sandbox run, code at commit 2d3ac7f7, seeds 0 to 4; raw values in results_r1b_local.json)

| comparison | mean content_acc difference against b4 | seeds at the last point |
|---|---|---|
| equal examples, 640 / 1,280 / 2,560 | +0.023 / +0.029 / +0.068 | +0.093, +0.113, +0.058, +0.027, +0.051 |
| equal projected CPU time, 1,016 v 1,280 / 2,036 v 2,560 | -0.024 / +0.006 | +0.037, +0.036, -0.015, -0.023, -0.003 |

Verdict: R1b FAILS its pre-registered rule (first point -0.024, last point +0.006 against the required +0.02). Halving the candidate pool kept
most of the sample efficiency (+0.068 against R1's +0.090 at 2,560 examples) and moved the equal time result from -0.028 to +0.006, close to
break even but not a gain. Fresh loss selection at batch 4 is closed on this testbed, as pre-registered. Across F3, R1, R2 and R1b the only
measured equal time gain beyond folding itself remains F3 (batch 16, lr x2).
