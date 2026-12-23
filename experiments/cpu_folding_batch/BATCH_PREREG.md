# Roadmap F3, larger folded batches: pre-registration (2026-12-23)

Written before any result. A 64 example smoke run (code check only) came first.

**Question.** With the exact folded step, a training step of 3,072 tokens (batch 16) took 3.98 s on the full size random weight fixture against 2.17 s for 768 tokens (batch 4), local benchmark; per example that is 0.46 of the cost. Larger batches therefore shorten the time to a quality target only if they learn about as much per example. This experiment measures the per example part on the stand-in testbed; the cost part stays the full size benchmark. Their product is a projection, labelled as such, until a native run confirms it.

**Design.** experiments/cpu_folding_batch/batch_curve.py. Stand-in testbed, native160 data (1,600 training tasks), plain trace objective, folded fp32 step for every arm, same initial weights and held out sets. Arms: b4 (batch 4, lr 4e-3, the native160 calibration), b16 (batch 16, same lr), b16_lr2 (lr 8e-3), b16_lr4 (lr 1.6e-2). Each arm has its own cosine schedule ending at 2,560 examples. Measured at 640, 1,280 and 2,560 examples seen: content_acc, template_acc, ce, retention_acc. Seeds 0 to 4, free GitHub CPU.

**Rule.** An arm keeps sample efficiency iff at every milestone the mean paired content_acc difference against b4 is at least -0.01, no seed is below -0.02 at 2,560 examples, and mean retention_acc is at most 0.05 below b4. If several arms pass, the one with the highest mean content_acc at 2,560 is carried forward.

**Consequence.** A passing arm becomes the batch of the next isolated native folded candidate (its own pre-registration, after the folded control candidate passes its milestones). If none passes, F3 stops at batch 4 and the reason is recorded. Nothing here is a claim about the native model.
