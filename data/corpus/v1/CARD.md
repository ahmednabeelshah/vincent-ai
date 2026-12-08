# vincent-verified-corpus v1.0.0

Synthetic, fully programmatically verified training corpus plus an immutable, isolated eval split.
No model outputs, no web data, no licensed third-party text: every item comes from a deterministic generator in `vincent/datafactory` (source `synthetic:vincent-generators`).

## Regenerate

    python -m vincent.datafactory.corpus.build --out data/corpus/v1 --train 12000 --eval 1400 --seed 1

Dataset sha256: `7e0788782cbe8c348be6f522b2bbba37827f28f1ed2db2d4f8c7e189a4e3a35f`; files and per-split item-set hashes are in `manifest.json`.

## Contents

| split | items | domains |
|---|---|---|
| train | 10306 | {"code": 1680, "instruction": 857, "logic": 1874, "math": 2571, "planning": 753, "science": 2571} |
| eval | 1304 | {"code": 191, "instruction": 100, "logic": 272, "math": 300, "planning": 141, "science": 300} |

Families: code.bugfix, code.synthesis, instruction.multi_constraint, logic.knights_knaves, logic.sudoku4, logic.zebra, math.algebra, math.number_theory, math.word, planning.grid_path, planning.water_jugs, science.physics, science.stoichiometry, science.units.

## Verification

* Every item passes the independent N-version checker of its generator (`generators/checks.py`, which imports no generator) or, for planning, its own BFS + plan simulation.
* Every item's reply verifier (`corpus/verify.py`) accepts the reference and rejects reward-hack probes (empty, prompt echo, hedged / multiple answers, off-by-one, decimal approximations, suboptimal plans, claiming 'impossible', hard-coding the visible example, `os._exit`).
* Code items: sandbox-executed reference against visible + hidden cases (10852 hidden cases in train); bug-fix items' buggy versions and a hard-coded-visible cheat must fail.
* Verification pass rate of the shipped items: train 1.0, eval 1.0.

## Isolation

* Disjoint seed namespaces (`corpus-v1:train:*` / `corpus-v1:eval:*`) and disjoint templates (generator templates held out by hash for eval; eval uses its own instruction frame).
* `corpus/guard.py` refuses any training row whose normalized prompt hash, instance-specific 8-gram, or (4x4 sudoku) answer matches eval; wired into `train_guard` / `scripts/databricks_bench.py train-prep`.
* Both splits are 8-gram decontaminated against the reasoning benchmark, adversarial coding suite and public fixtures.

## Difficulty

Raw cost is measured from the solver (solution steps, brute-force search size, BFS states, backtracking nodes, reference AST size, constraint count) and bucketed 1..5 by per-family train quintiles (`difficulty_cuts`).

## Limitations

Templated synthetic data: narrow linguistic diversity; held-out templates measure template transfer, not real-world generalization. Majority-answer rates per family are in `quality_report.json`.
