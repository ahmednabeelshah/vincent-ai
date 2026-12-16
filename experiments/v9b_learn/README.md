# Local Vincent learning laboratory

[Findings and decisions](../../docs/research/v9b_learn/LEARNING_REPAIR.md) · [Initial protocol](PROTOCOL.md) · [Paired comparisons](results/summary.json) · [Six-name replication](results/repeat/replication.json)

This branch contains research-only code. Run from the repository root on Linux, Python 3.12. The study uses the existing VincentNativeLM, installer and expansion implementations. All source buffers are disposable synthetic tensors. No production entry point imports this package. There is no provider request, checkpoint discovery, launch mechanism, scoring change, registry update or promotion action.

## Local preflight

Use the pinned CPU environment from the preceding branch. Setup commands assume a fresh environment with package access. Experiments require no network.

```bash
python3.12 -m venv .study
. .study/bin/activate
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu
python -m pip install -r experiments/v9b_next/requirements.lock
python -m pip check
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 VINCENT_CPU_KERNEL_TESTS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=4
export TORCHINDUCTOR_COMPILE_THREADS=1
python -c 'from experiments.v9b_next.common import cpu,catalog; print(cpu(),catalog())'
python -m unittest discover -t . -s experiments/v9b_learn -v
python -m unittest discover -t . -s experiments/v9b_next -v
python -m unittest discover -s experiments/v9b_programs -p test_cpu_tokenizer_contract.py -v
python -m unittest experiments.v9b_r3.test_cpu_head_research experiments.v9b_r3.test_cpu_accuracy_gate experiments.v9b_r3.test_frozen_parent_diagnostic -v
```

## Reproduce the measurements

```bash
root=$(mktemp -d)
python -m experiments.v9b_learn.run_local "$root/study" --workers 3
```

The driver uses a new directory outside the checkout and limits concurrent seeds by CPU affinity and quota. Use one worker on a smaller machine. Keep approximately 1 GiB RAM per concurrent seed and 150 MiB of disk free for local tensors and receipts. Each child uses one Torch thread. No compilation or speed research is part of this study. Timings include local process contention and are descriptive only. The original experiments ran as successive module commands with the same arguments shown in the driver. The driver is a convenience wrapper.

- **Custody** — The public exclusion check runs in a separate process from fitting. It reuses the earlier historical exclusion list, adds previous development prompts and verifies data identities. No sealed inputs or independent questions enter this package. Sampled development metrics are not independent acceptance results.
- **Reproducibility** — Scripts persist local stage weights outside Git. Each checked load requires the stage identity, SHA-256, CPU weights-only decoding, strict state keys and the final tensor digest. A completed stage can be reused by invoking its downstream module with the same directory. There is no mid-update recovery or untrusted checkpoint support. Preserve the receipt alongside its checkpoint. Stage outputs have exclusive creation and a fresh run needs a new directory. Timing, serialization bytes and BLAS-dependent hashes may vary across platforms.
- **Comparisons** — Run `analysis` on a complete output folder lacking a summary to regenerate it. The test suite reads checked-in measurements, recomputes grouped comparisons, verifies parent linkage and tests corruption and retention failures. The larger replication uses a separate subfolder and `replication_check`. Records have one character per item in a correctness mask, in generator order. The order is fixed by `tasks.py`. No generated private text is stored.
- **Scope** — The fixture deliberately uses FP32 local source tensors, a byte tokenizer and a 64-token context. It preserves the functions and registration counts without loading any external model. Training never consumes the historical 176, independent evaluation, or unapproved datasets. Every result is developmental. No minimum scientific target, external review or independent custody requirement has been waived.

### Module map

| Stage | Implementation | Question |
|---|---|---|
| Integrity and data | native, tasks, screen, audit | Are target boundaries causal and do the bridges learn? |
| Initial training | binding, ground, match | Can the network bind a queried name to an unseen partner? |
| Single operations | skills, preserve, anchor, stability | How should old skills be protected while learning new operations? |
| Composition | curriculum, compose, trace | Can training assign credit to the correct step? |
| Inference isolation | rollout | Can repeated learned transitions account for the missing capability? |
| Regression | fullcheck, compare, analysis | Which answers were lost after exact checkpoint restoration? |
| Fresh task | replicate, replication_check | Does binding generalize to six names and new seeds? |

The shell driver runs the programs sequentially by stage. Parent qualification can intentionally stop a new run that fails a prerequisite. Never turn a failed prerequisite into a passing result by omitting a seed.
