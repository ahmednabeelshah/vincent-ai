# Vincent next CPU experiments

These are offline research modules only. Run from the pinned branch root on Linux with Python 3.12. No provider client, private weight loading, new source model, launch, checkpoint write, release workflow or promotion. The active diagnostic is a dependency for scientific interpretation. It is never invoked here.

## Reproduce in an empty local environment

```bash
python3.12 -m venv .venv-vincent-cpu
. .venv-vincent-cpu/bin/activate
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu
python -m pip install -r experiments/v9b_next/requirements.lock
python -m pip check
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 VINCENT_CPU_KERNEL_TESTS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=4
export TORCHINDUCTOR_COMPILE_THREADS=1
python -c 'from experiments.v9b_next.common import cpu; print(cpu())'
python -m unittest discover -t . -s experiments/v9b_next -v
python -m unittest discover -s experiments/v9b_programs -p test_cpu_tokenizer_contract.py -v
python -m unittest experiments.v9b_r3.test_cpu_head_research experiments.v9b_r3.test_cpu_accuracy_gate experiments.v9b_r3.test_frozen_parent_diagnostic -v
```

Tests use the checked-in evidence. Exact trajectory hashes depend on the pinned software and CPU math libraries. Investigate changes before interpreting a different host. The tokenizer tests deliberately exercise the existing TorchScript path, which emits a deprecation warning.

The following commands regenerate the four local JSON files in this directory's results subdirectory. Run them in a disposable checkout if preserving the recorded measurements. No timing is asserted as a portable target. A fresh compilation cache is important for cold measurements.

```bash
python -m experiments.v9b_next.communication
TORCHINDUCTOR_CACHE_DIR=$(mktemp -d) python -m experiments.v9b_next.performance
python -m experiments.v9b_next.crossover
python -m experiments.v9b_next.pipeline
```

- **Communication** uses the existing untrained R3 software fixture and a public exclusion scan. Each graph row is keyed by the R2 inventory ID. P denotes a bank and B an expansion slot. Signs are intact minus intervened target-versus-foil log odds. The reported contrast is the effect of swapping the queried value minus the effect of swapping only a distractor. These interventions are causal diagnostics. No swapped hidden state may be used for grading a candidate.
- **Performance** reproduces the unchanged R3 head equations on cached causal positions. The optimizer receives 128 fit and 128 replay tokens per step for 64 steps in each arm. The time for audit hashes is separate. Crossover rotates thread configurations at each repetition. Training measurements include thread pool construction. A setting must be exact and clear the predeclared thresholds or the reference stays in place. The larger workload contains deterministic input tensors only.
- **Pipeline** uses the frozen fixture and the same three disposable readouts plus unmodified parent head. It shares a full hidden batch only within a decode call and only on identical token bytes and shape. A FIFO cap limits cached tensor and token payloads. Decoding uses original token limits and checks native greedy parity. A timing win does not establish production suitability.
- **Custody** lives outside training. See [CUSTODY.md](CUSTODY.md). No private key, sealed item, grade or credential is required or shipped.
- **Outputs** are local measurements only. A reference row in a timing table compares to itself and cannot achieve a speedup. The reference remains the fallback. The R3 private model, source revisions, account state and service settings stay untouched.

No local result changes the separate dual-CI requirements for a future coordinator-managed experiment.
