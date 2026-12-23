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

## Result (2026-12-23, computed after the rule above was published)

**Deviation (found when the first computation escalated 160 of 160 problems).** The escalation proxy named above is invalid: the harness writes a
`+repair` output file for every problem (160/160), whether or not a repair was attempted, so it would escalate everything. The intended signal,
the visible example check, is recorded per problem in each shard's `metrics.json` (`repair_seconds` present means the visible examples failed and
a repair turn ran). That field is used instead; the rule and thresholds are unchanged. For the record, the invalid proxy gave S_q4 143/160 with
160 escalations, which fails the 25 % limit anyway.

| Selector | Escalated | Passes | Gain over 27B (135) | Added time (escalations x median s) |
|---|---|---|---|---|
| S_q4 (27B, then 80B Q4_K_M) | 33 (21 %) | 135 | 0 | about 10,100 s |
| S_tq1 (27B, then 80B TQ1) | 33 (21 %) | 134 | -1 | about 1,560 s |

**Verdict: no complementary gain (FAIL by the rule, 135 < 140).** Why: the visible examples are a weak failure detector for the 27B. Of its 25
hidden test failures only 2 fail the visible examples; 23 pass them, and 31 of the 33 escalations are answers that were already correct. The
oracle union (147) is therefore not reachable with this signal. A selector would need a stronger serving time check (for example generated
tests or agreement between two models), which is a new hypothesis and would need its own pre-registration.
