# ws_knowledge: neuro-symbolic verification tools

Code: `vincent/knowledge/*` (SAT/DPLL and datalog, syllogism, word-problem math solver, unit handling, hypothesis tests, citation checker,
consistency checker, neuro-symbolic generate-then-verify wrapper). Tests: `tests/test_ws_knowledge.py` (17 pass).
Experiment: `experiments/ws_knowledge.py` (3 seeds, about 20 s CPU). Results: `docs/results/ws_knowledge.json`.
All data is synthetic and template-generated; "dev" templates were used to build the parsers and "heldout" templates were not.

## Results (mean +- std over 3 seeds, selected)
| Component | Dev | Held-out templates |
|---|---|---|
| DPLL vs brute force (random 3-SAT, n=12) | agreement 1.000, 0.28 ms vs 8.7 ms | n/a |
| Word-problem parser coverage | 1.000 | **0.000** (falls back to generator: 0.610 vs raw 0.603, no real gain) |
| Syllogism checker accuracy | 1.000 | **0.000** with dev lexicon; 1.000 precision but coverage 0.337 with extended lexicon |
| Citation checker macro-F1 | 1.000 (lexical-overlap baseline 0.445) | 0.949 (baseline 0.471); weakest kind "dir" 0.793 |
| Consistency checker F1 | 1.000 | **0.000** (every statement unparsed) |
| Hypothesis tests (difference) F1 | 0.770, type-I rate 0.113 | n/a |
| Simpson detection | stratified verdict acc 0.994 vs naive pooled 0.494 | n/a |

## Honest reading
* The dev numbers of 1.000 are evidence the code does what its templates say, not generalisation. On unseen phrasings the rule-based parsers
  either fail to parse (coverage 0) or cover a third of items. When they parse, they are precise; when they do not, they abstain.
* The word-problem tool gives no accuracy gain on held-out templates because it never fires.
* The citation checker is the only component that generalises reasonably (0.949 vs 0.471 baseline).
* The hypothesis tester's type-I rate (0.113) is above the nominal 0.05; treat its p-values as miscalibrated.
* No LLM was used; the "generator" for verification is a synthetic stub and TinyLM, so nothing here supports claims about real model accuracy.

## Next steps
Widen parsers via a learned semantic parser or normalisation layer, and re-measure on held-out templates; calibrate the hypothesis tester.
