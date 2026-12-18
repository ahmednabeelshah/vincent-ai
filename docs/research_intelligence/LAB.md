# Vincent Unified autonomous research lab

## Frozen public experiment T1

Five paired initializations, 64 steps of AdamW per arm, batch 12. The same GRU reads the same samples in the same order. Test whether supervised full traces improve exact greedy generated signed final answers vs direct targets. Direct 96 and 192 differ only in right padding and cost. Their equality is a negative control for context handling. Both 192 arms process the same dense shape. Nonpadding tokens and supervision costs differ, so treat all evidence as exploratory. No answer extraction on overflow, missing EOS or malformed text. Trace format is checked but numerical intermediate results are not part of the final-answer metric.

Use a fixed price shift (+4100), disjoint within-study operand tuples, 48 training, 12 development, 24 confirmation, 20 OOD and 16 retention items per sign. Retention here is a separate in-distribution sample, not evidence of preservation of previously learned skills. Eight paired question-cluster sign flips with a single Holm family, report all signs including zero. This synthetic generator has sign-correlated distributions. No evidence of forecasting ability. Public only, no release.
