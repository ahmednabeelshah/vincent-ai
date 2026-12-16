# Vincent adaptive fusion experiments

[Findings](../../docs/research/v9b_adaptive/REPORT.md) · [Future native protocol](../../docs/research/v9b_adaptive/NATIVE_CPU.md) · [Paired comparisons](results/summary.json) · [Test receipt](results/tests.json)

The package is isolated. All checkpoints it creates are synthetic and disposable. No production routes, external model calls, providers, registrations or private checkpoints are used. The existing VincentNativeLM, installer, head, attention, peer banks and source functions come from the learning repair branch at 392092c. The only input to generation is the tokenized user prompt. Do not use these four-state development scores as private V9B scores.

## Local CPU setup

Use Linux with Python 3.12. The measured environment used Python 3.12.16, Torch 2.11.0+cpu and the inherited [exact dependency lock](../v9b_next/requirements.lock). Run at the repository root. Only dependency installation needs package access.

```bash
python3.12 -m venv ../vincent-cpu
source ../vincent-cpu/bin/activate
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu
python -m pip install -r experiments/v9b_next/requirements.lock
python -m pip check
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=2 VINCENT_CPU_KERNEL_TESTS=1
python -c 'from experiments.v9b_next.common import cpu,catalog; print(cpu(),catalog())'
out=$(mktemp -d)
python -m experiments.v9b_adaptive.verify "$out/tests.json"
```

The verification command runs the current local suites in separate processes. It reconstructs the comparisons from the saved masks, checks source and parent identities, and exercises the native model with small buffers. The prior receipt listed 35 learning tests. This checkout discovers 32 there. The new suite explicitly checks the earlier six-name replication, donor swap and incomplete grades. The new count uses observed passes only.

## Reproduce a study

The measured run used individual module invocations in research order. The convenience driver below serializes the same stages and can run independent seeds concurrently. It is for a new replication. It creates an exclusive scratch directory outside the repository. It never submits a job. Allow about 1 GiB per worker and 250 MiB of scratch space. Prefer fewer workers on a small CPU.

```bash
python -m experiments.v9b_adaptive.reproduce "$out/trials" --workers 3
```

Use the stage commands in [reproduce.py](reproduce.py) to continue between completed stages. The file writers refuse overwrites. Reuse an intact completed stage only when its identity, state digest and serialized payload digest agree. There is no mid-update recovery. Stage receipts and split hashes are in Git. Fitted model binaries stay in local scratch. Do not reuse a receipt from another run with a different file. Serialization, timing and last-bit differences can depend on platform.

| Files | Purpose |
|---|---|
| [Protocol](PROTOCOL.md), [feedback](FEEDBACK.md), [refinement](REFINEMENT.md) | Decision rules and chronology |
| worlds, mixed | Labels, edge splits, counterfactual pairs and public exclusions |
| parents, skills, audit | Competent binding parents, teacher controls, gradient and omission audit |
| fusion, cooperate | Masked balancing, conditional gates, real sparse dispatch, projected gradients and pair losses |
| feedback, refine, matched | Learned recurrent communication and controls with identical training context perturbations |
| measure, validate, transfer, intervene | Unrestricted generation, shift checks, route and single-site interventions |
| timing, sparse | Cold process, repeated warm batches and full sparse regression |
| analysis, test_adaptive, verify | Fail-closed paired accounting, causal and software tests |

File names in results use the stage, seed and treatment. Masks are in deterministic generator order. A win never offsets a lost old answer. The labels native and flat in these files describe the final router inside a small fixture. Neither denotes private weights. The raw diagnostic summary is a separate read-only historical record.
