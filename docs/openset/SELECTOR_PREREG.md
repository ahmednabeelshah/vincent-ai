# Complementary model selector, offline replay: pre-registration (2026-12-23, written before computing any selector number)

**Question.** The 27B ternary and the 80B models fail different coding problems (oracle union 147/160, STUDY.md). Can a selector that uses only
information available at serving time, never the hidden tests, recover part of that union at a small cost?

**Selector.** Run the 27B first. If its answer fails the examples printed in the problem statement (the same visible check that triggers the
`+repair` turn), escalate the problem to a second model and use the second model's answer; otherwise keep the 27B answer. The visible check
outcome is read from the receipts: a problem was escalated exactly when the 27B `+repair` output file exists for it
(experiments/openset/results/51229885016/openset-27b-ternary/shard-*/outputs/openset-27b-ternary+repair/<id>.r0.txt). Hidden test results are
used only to score the final answer.

**Arms.** S_q4: second model 80B Q4_K_M (first attempt, not its repair). S_tq1: second model 80B TQ1. A problem the second model did not reach in
time keeps the 27B result. Baselines: 27B alone (135), 27B with its own repair turn (135).

**Replay is exact** for these runs because every arm used temperature 0 and the answers are recorded; it is not a new measurement of any model.

**Report.** Escalated problems, selector passes, gain over 27B alone, and the added time (escalations x the second model's median seconds per
problem from the run).

**Rule.** A selector shows a complementary gain iff it passes at least 140/160 (27B + 5) while escalating at most 25 % of problems (40). The
claim is limited to this public benchmark (HumanEval and MBPP, possible training data contamination) and this hardware; a pass makes a live,
pre-registered measurement on a fresh problem set the next step, never a deployment.
