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
