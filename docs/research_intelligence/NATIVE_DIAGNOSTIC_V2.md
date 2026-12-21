# Native read-only diagnostic v2 (repair campaign, VR-007)

Status: code and tests complete and verified by GitHub Actions; submitted ONCE under exact owner authorization (Databricks run 429261297639680, SUCCESS). Result: chance level, see NATIVE_DIAGNOSTIC_V2_RESULT_20261221.md. Any new run needs a new authorization. Nothing here is a native intelligence claim.

## Why v1 could not support its numbers
The v1 runs (Databricks 482740778556961 and 871260472395302) reported forced choice 1/3, coding 0/3 and self-correction 0/3. Those numbers cannot carry a conclusion:
- n = 3 per run. One correct answer of three is exactly what a 25 percent guesser produces.
- The tasks were four-option multiple choice, not code generation.
- Generation was capped at 6 new tokens and format_valid required the decoded text to be exactly one letter A to D, so any verbose or non-terminating output counted as a failure.
- Receipts redact raw text, so nobody could tell whether failures were wrong letters, digits, punctuation or end tokens.
- The "retry" only appended a fixed string, so it did not measure correction.
- A model that prefers one letter looks the same as a model that fails the task.

## What v2 changes
1. 64 generated Python-trace tasks over 8 families (list index, dict get, loop with condition, while loop, slice sum, string count, function with loop, conditional chain). Each answer is the real output of executing the snippet (experiments/native_diagnostic_v2/tasks.py). Tests re-execute every snippet with an independent exec and compare.
2. Every task is asked 4 times with the options rotated cyclically, so the correct answer visits A, B, C and D once each. A model that always answers one letter scores exactly 0.25 per task (tests: constant-letter models for each of the four letters).
3. Unit of analysis is the task (mean of its 4 rotations), with a seeded bootstrap 95 percent interval. Pre-registered rule: evidence above chance only if the lower bound is above 0.25 AND the mean beats 0.25 by at least 0.05.
4. Forced choice (argmax over the four letter logits at the first step) is reported separately from free generation.
5. First-token category histogram (letter option, other letter, digit, punctuation, word, whitespace, empty, end token) with no content leakage, to show what the model actually emits.
6. Self-correction is NOT measured unless forced-choice shows evidence above chance. Correcting a wrong answer is only meaningful when first-pass answers are better than guessing.

## Verified properties of the scorer (tests/test_native_diagnostic_v2.py, 12 tests)
- Oracle model: mean 1.0, flagged above chance.
- Constant-letter model, each letter: mean exactly 0.25, not flagged.
- Random model, 40 seeds: 0 of 40 flagged (nominal one-sided level 2.5 percent).
- Model that is right half of the time and random otherwise: flagged.
- Task set is deterministic (same seed, same SHA-256) and all 64 sources are distinct.

## Expected cost on the native parent
About 64 x 4 forward passes of roughly 70 to 100 tokens (about 1.7 s each from run 482740778556961) plus a short generation probe, roughly 10 to 15 minutes on the free Databricks CPU route, 0 optimizer steps, 0 remote writes, parent checkpoint hashed before and after. Measured in run 429261297639680: 661 s, 351 forward calls, peak RSS 2.15 GiB.

## What a result can and cannot say
- Above chance: the native parent carries some code-trace signal worth building on; the next step is a matched control and then a bounded learning proposal.
- At chance with a clean first-token histogram: the parent has no usable code-trace signal at this scale; the honest conclusion is a negative result and the learning proposal must target the base capability (tokenization, objective), not self-correction.
- A degenerate first-token histogram (for example all end tokens): an output-format defect, fixable without learning.
