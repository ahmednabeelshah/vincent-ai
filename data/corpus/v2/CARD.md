# vincent-verified-corpus v2.0.0

Synthetic, programmatically verified corpus. Every item comes from a deterministic generator in this repository (`vincent/datafactory`), records its generator, seed, level and variant, and regenerates bit-identically (audited at build). License: proprietary-internal (same terms as the repository; the repo has no LICENSE file). No model outputs, no web or third-party text.

## Regenerate

    python -m vincent.datafactory.corpus.v2.build --out data/corpus/v2 --seed 2 --budget 1800 --eval-budget 140 --cap 40 --eval-cap 3 --patience 400

Dataset sha256 `c371218244cd44e213418341211beba462573ad11edf4caf7c1b19e9fe9dcdf8`.

## Size is reported as structural diversity, not raw count

| split | items | distinct structural signatures | template inflation (items / signature) |
|---|---|---|---|
| train | 29544 | 10074 | 2.93 |
| eval | 2011 | 1370 | 1.47 |

Train items are capped at 40 per signature (eval 3). A signature is (family, problem structure): for v2 families the generator's coarse structure label (task, size class, sub-variant, operation chain); for v1 families the entity-stripped prompt skeleton + answer shape (`corpus/diversity.py`).

| family | train | signatures | eval |
|---|---|---|---|
| algo.code | 820 | 27 | 29 |
| code.bugfix | 1690 | 1063 | 138 |
| code.synthesis | 1266 | 596 | 85 |
| instruction.multi_constraint | 1786 | 1658 | 140 |
| logic.knights_knaves | 1794 | 1525 | 139 |
| logic.sudoku4 | 216 | 210 | 45 |
| logic.zebra | 1800 | 1800 | 140 |
| logic2.sat | 210 | 34 | 21 |
| logic2.seating | 1800 | 446 | 140 |
| math.algebra | 1743 | 580 | 140 |
| math.number_theory | 471 | 12 | 6 |
| math.word | 1605 | 58 | 139 |
| math2.calculus | 1180 | 33 | 77 |
| math2.combinatorics | 688 | 43 | 117 |
| math2.linear_algebra | 734 | 19 | 12 |
| math2.number_theory | 611 | 16 | 18 |
| math2.probability | 284 | 14 | 19 |
| multistep.compose | 1719 | 1048 | 139 |
| planning.grid_path | 673 | 55 | 51 |
| planning.water_jugs | 162 | 15 | 18 |
| planning2.hanoi | 475 | 24 | 63 |
| planning2.lights | 60 | 10 | 20 |
| planning2.sliding | 231 | 15 | 28 |
| science.physics | 1786 | 52 | 24 |
| science.stoichiometry | 1281 | 103 | 35 |
| science.units | 1754 | 64 | 32 |
| science2.chemistry | 118 | 3 | 42 |
| science2.physics | 403 | 11 | 3 |
| selfcorrect.mixed | 1330 | 512 | 134 |
| swe.module | 854 | 28 | 17 |

## Verification

* v2 items: the gold answer equals an independent oracle (`v2/oracles.py`: brute force, exhaustive enumeration, sympy, float SI recomputation, independent spec functions; it imports no generator).
* Every item's reply verifier accepts the reference and rejects reward-hack probes; code items run in the sandbox (reference passes visible + hidden cases, a wrong / mutated solution and a hard-coded-visible cheat fail).
* Self-correction items: the flawed attempt fails the verifier; the target is the verified reference.
* v1 families: v1 pipeline (N-version generator checkers + reply verifier + probes).

## Separation

Disjoint seed namespaces, held-out templates, a distinct eval frame, exact + MinHash dedupe, benchmark 8-gram decontamination, v2 eval items matching v1 train dropped, v2 train filtered by the v1 and v2 eval guards (`corpus/guard.py: load_all`).

## Curricula

See `curricula/` (easy_to_hard, balanced, staged sft/rft/grpo).
