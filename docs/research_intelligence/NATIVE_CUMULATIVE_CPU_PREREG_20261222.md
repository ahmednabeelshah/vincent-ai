# Cumulative native learning on free CPU: pre-registration (2026-12-22, written before any result)

**Question.** Does the actual native model (617,426,443 semantic coefficients, 73,586,059 trainable) keep improving on held out tasks as training exposure accumulates across free CPU jobs?

**Why.** v3.1 learned the response format in 160 steps and no reasoning; content accuracy about 0.17, exact generation 0. The stand-in study found exposure to be a bottleneck: the answer letter emerged only after tens of thousands of examples. One free job gives about 250 steps, so progress must accumulate.

**Design.** One chain (vincent/learning_control/cumulative.py). Arm: copy and derive token weights 3 plus true response rehearsal (the campaign treatment). Seed 0, batch 4, rehearsal 2, lr 0.0005, one cosine schedule over 1500 steps (6,000 examples), up to 250 steps per job. Each job resumes weights, AdamW moments and random streams, then appends one point. Point 0 is the untrained parent. Parent read from the read only copy; states and candidates in `vincent_candidates/native-progressive-a10g-v1/cumulative_cpu_v1`, separate from the A10G campaign states.

**Held out measures.** content_acc, copy_acc, derive_acc, letter_gold, full_exact (equals exact greedy generation of the whole response), template_acc on 64 unseen programs; ret_ce and ret_acc on 64 v2 tasks.

**Fixed decisions.** All require retention: ret_ce at most parent + 0.10.

| Flag | Rule |
| --- | --- |
| cumulative_improved | content_acc of the newest point at least 0.03 above the first trained point |
| letter_improved | letter_gold at least 0.10 above the parent (chance 0.25) |
| exact_improved | full_exact at least 0.05 above the parent |
| stalled, stop | last two content gains below 0.01 and neither letter nor exact improved |
| horizon, stop | 1500 steps reached |

**Limits.** No control arm, one seed: a gain can be attributed to training exposure on this chain, not to the weighting or rehearsal. Generation on v2 tasks is not run (too slow on CPU). Nothing is promoted.
