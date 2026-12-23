# Roadmap F3, larger folded batches: pre-registration (2026-12-23)

Written before any result. A 64 example smoke run (code check only) came first.

**Question.** With the exact folded step, a training step of 3,072 tokens (batch 16) took 3.98 s on the full size random weight fixture against 2.17 s for 768 tokens (batch 4), local benchmark; per example that is 0.46 of the cost. Larger batches therefore shorten the time to a quality target only if they learn about as much per example. This experiment measures the per example part on the stand-in testbed; the cost part stays the full size benchmark. Their product is a projection, labelled as such, until a native run confirms it.

**Design.** experiments/cpu_folding_batch/batch_curve.py. Stand-in testbed, native160 data (1,600 training tasks), plain trace objective, folded fp32 step for every arm, same initial weights and held out sets. Arms: b4 (batch 4, lr 4e-3, the native160 calibration), b16 (batch 16, same lr), b16_lr2 (lr 8e-3), b16_lr4 (lr 1.6e-2). Each arm has its own cosine schedule ending at 2,560 examples. Measured at 640, 1,280 and 2,560 examples seen: content_acc, template_acc, ce, retention_acc. Seeds 0 to 4, free GitHub CPU.

**Rule.** An arm keeps sample efficiency iff at every milestone the mean paired content_acc difference against b4 is at least -0.01, no seed is below -0.02 at 2,560 examples, and mean retention_acc is at most 0.05 below b4. If several arms pass, the one with the highest mean content_acc at 2,560 is carried forward.

**Consequence.** A passing arm becomes the batch of the next isolated native folded candidate (its own pre-registration, after the folded control candidate passes its milestones). If none passes, F3 stops at batch 4 and the reason is recorded. Nothing here is a claim about the native model.

## Result (local sandbox run, code at commit 432c355a, 5 seeds; the GitHub run had posted no receipt when this was written)

At equal examples no larger batch keeps sample efficiency. Mean content_acc difference against b4 at 640 / 1,280 / 2,560 examples: b16 -0.097 / -0.117 / -0.112; b16_lr2 -0.064 / -0.084 / -0.072; b16_lr4 -0.054 / -0.090 / -0.092; every seed below -0.02 at 2,560. retention_acc is 0.6667 in almost every cell (this stand-in retention probe is near constant and does not discriminate). Verdict: F3 at equal examples FAILS; the chain and the folded candidate stay at batch 4.

## Amendment 1, equal projected CPU time (written after the result above, before any run of it)

The owner asks for comparison at equal compute. On the clean runner (run 51253986112) a folded step costs 2.262 s at 768 tokens and 4.636 s at 3,072 tokens, so one batch 16 example costs 0.512 of a batch 4 example. Equal projected CPU time to b4 at 2,560 examples is about 5,000 batch 16 examples. Arms b16_lr2 and b16_lr4 are run with their cosine schedules ending at 5,120 examples (320 steps), measured at 1,280, 2,560 and 5,120. Comparison at equal projected time: b16 at 2,560 against b4 at 1,280 and b16 at 5,120 against b4 at 2,560 (b4 values from the result above, same seeds). Rule: an arm passes iff the mean paired content_acc difference is at least -0.01 at both points and no seed is below -0.03 at the second. A pass makes batch 16 a candidate for a later native folded candidate at equal wall clock, with its own pre-registration; a failure closes F3. The projection uses random weight timing; it is not a native measurement.

## Amendment 1 result (local sandbox run, same code, 5 seeds; raw values in results_local.json)

Both arms pass. Paired content_acc difference against b4 at equal projected CPU time:

| arm | b16 at 2,560 minus b4 at 1,280 | b16 at 5,120 minus b4 at 2,560 | seeds at the second point |
|---|---|---|---|
| b16_lr2 | +0.076 | +0.094 | +0.095, +0.117, +0.109, +0.039, +0.111 |
| b16_lr4 | +0.037 | +0.061 | +0.068, +0.123, -0.018, +0.011, +0.120 |

Mean content_acc at 5,120 batch 16 examples (b16_lr2): 0.681 against 0.586 for b4 at 2,560 examples. Template accuracy stays at 0.97 to 0.99 in both. Retention probe uninformative (near constant). Carried forward: b16_lr2 (higher mean, every seed positive).

Limits: the cost ratio 0.512 is random weight timing on a clean runner, not the actual model; the larger batch also sees each training task about twice as often (1,600 task pool), and the held out sets use unseen programs; stand-in testbed only. Next: a native folded candidate at batch 16, lr twice the chain's, compared with the folded batch 4 candidate at equal wall clock, pre-registered separately and run only after the folded batch 4 candidate passes its milestones.
