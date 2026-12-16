# Vincent V9B Round 3 • CPU reproduction

Read [V9B_R2_R3.md](../V9B_R2_R3.md) in the repository or V9B_R2_R3.md at the root of the extracted package. Historical score 12/176. No accepted derivative. No model weights, private prompts, independent evaluation items or credentials are included.

The archive contains a snapshot of the required Vincent sources, verified receipts and R1 archive, plus R2 control modules and R3 experiments. The source snapshot is for reproducing CPU tests only. R1 is an immutable input from which the tests read selected, hash-pinned modules. Old operational directions are superseded. No provider access is required.

## Repeat

Use Python 3.12 on CPU with NumPy 2.3.5 and CPU PyTorch 2.8.0. The GitHub CPU workflow specifies the same environment. Commands run from the repository or the extracted package root. The checksum command applies to the package.

```bash
sha256sum -c SHA256SUMS
python -m pip install numpy==2.3.5
python -m pip install torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export R3_FULL_MAP=1
python -m unittest discover -s experiments/v9b_r3 -v
```

A complete run has 17 passing tests with no skips. Without PyTorch, 15 tests run and the two tensor studies skip. Omitting R3_FULL_MAP omits the expensive joint map. Tests recompute the studies and check the measured scores without writing results. Platform-dependent last digits of log probabilities may differ. Use the graph study's reported counts to detect decision drift.

## Contents

- PREREGISTRATION.md, REPLICATION.md and NATIVE_CPU.md record the successive decisions before each study. See INDEPENDENT_EVALUATION.md for the sealed evaluation contract.
- results/audit.json identifies all 27 sources and 29 dataset declarations. r2/evidence/inventory.json records all 56 slots and r2/evidence/history.json records checkpoint comparisons. results/study.json and results/replicate.json hold the first two experiments.
- results/random_graph.json and results/graph_study.json are extracted GitHub Actions measurements on random CPU fixtures. Inspect test_native.py and graph_study.py for the graph and controls.
- sidecar.py contains a disabled-by-default wrapper. Its optional grammar takes a first line of Signed ledger v1 opening followed by an unsigned integer, then one to eight action, modifier and unsigned amount lines, ending with Closing balance?. Opposite and inverted mean a standalone posting with the opposite sign. Void and canceled contribute zero. This route is external arithmetic assistance. No operational model uses it.
- routing.py and acceptance.py validate scientific evidence. A missing or failed record cannot authorize promotion. No final candidate has been frozen. Use a separate independent custodian for any future final grading.
- The R2 port is deliberately limited to research code and original evidence. All active instructions follow the current owner scope. The full original Vincent_V9B_R2.zip remains unchanged outside this package.
