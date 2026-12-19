# Vincent native CPU training engine

Isolated systems research on Linux. For results and tradeoffs see [the training report](../../docs/research/v9b_engine/NATIVE_TRAINING.md). All public measurements use synthetic parameters in the real VincentNativeLM implementation. No private parent, benchmark panel or production job is needed.

## Run from the repository root

Use a dedicated Linux Python 3.12 process with the existing [locked CPU packages](../v9b_next/requirements.lock). Measurements used Python 3.12.16 and PyTorch 2.11.0+cpu. No downloads, provider credentials or orchestration are part of the engine. These are serial commands. Keep scratch on private local disk outside the checkout.

```bash
export CUDA_VISIBLE_DEVICES='' NUMBA_THREADING_LAYER=workqueue
export NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
python -m experiments.v9b_engine.tests
python -m experiments.v9b_engine.check_results
scratch="$(mktemp -d)"
python -m experiments.v9b_engine.reproduce "$scratch/short" ref_cut slab disk
python -m experiments.v9b_engine.reproduce "$scratch/large" whole9 gate9
```

The first command runs the native engine regressions. The next recomputes every comparison from the published receipts. The last two launch fresh processes from the original run arguments and check all available numeric digests. Use `all` for the full matrix, including deliberate memory failures. Hardware, math library, thread count and microbatch shape can affect floating-point reductions. Treat differences as failed parity checks on that environment. Timings themselves are never required to match.

The entry point `resources.enter(4)` must precede imports of Torch, NumPy and Numba. It lowers the process hard address-space limit, respects tighter host limits, pins affinity and sets workqueue before the first parallel call. Do not run it inside an existing service, shared notebook process or initialized OpenMP runtime. Use one trainer and one host thread per process, with up to four numerical workers. A hard cap constrains this process. Host page cache, unrelated processes and filesystem free space are outside that cap.

### Additional studies

```bash
python -m experiments.v9b_engine.profile workspace "$scratch/profile-workspace.json"
python -m experiments.v9b_engine.profile tape "$scratch/profile-tape.json"
python -m experiments.v9b_engine.numerics "$scratch/numerics.json"
python -m experiments.v9b_engine.schedule_study "$scratch/schedules.json"
for s in rotate blocks thaw; do
  python -m experiments.v9b_engine.coverage "$scratch/$s.json" "$s" || exit 1
done
```

The profiling hook measures instrumented operator times. Use the fresh-process receipts for throughput. The schedule comparison trains on generated symbol progressions with distinct held-out sequences. Its loss has no interpretation as a Vincent benchmark score.

### Crash and restart drill

Use a fresh directory with at least 6 GiB free for the full-size drill. Only the synthetic harness calls `os._exit(73)`. It exits in its own worker immediately before publication of update 2.

```bash
set -e
for stage in continuous first interrupt resume export verify; do
  if [ "$stage" = interrupt ]; then
    code=0
    python -m experiments.v9b_engine.recover "$scratch/recovery" "$stage" || code=$?
    test "$code" -eq 73
  else
    python -m experiments.v9b_engine.recover "$scratch/recovery" "$stage"
  fi
done
```

The five successful processes leave small JSON receipts. Keep every journal, scratch state and native artifact private. Repeat with a new directory and `--scale .04 --optimizer paged` on every invocation for a small disk-backed drill.

## Integration with local research

Preserve the latest private custody instructions, verification code and separate admission environment. This package does not implement private acquisition or override source, dataset, tokenizer, diagnostic, retention or promotion gates. A valid manifest hash alone does not establish custody. Do not pass an unverified parent or any evaluation data. A private environment must independently satisfy its own pins and this engine's tested dependency contract before reuse.

A complete disposable example follows. It runs only on synthetic weights. Supply an existing, new private run directory through `VINCENT_LOCAL_SCRATCH`. Reuse the same directory with an unchanged parent and inputs and a larger absolute step target to continue.

```python
from experiments.v9b_engine.resources import enter
enter(4)
from pathlib import Path
import os
from experiments.v9b_engine.fit import session, Policy
from experiments.v9b_engine.workload import fixture, stress
from experiments.v9b_r3.cpu_inference_bench import bench_tokenizer

student, _ = fixture(.04, seed=18)
tok = bench_tokenizer()
x, labels = stress(6, 32)
root = Path(os.environ["VINCENT_LOCAL_SCRATCH"])
receipt = session(student, x, labels, policy=Policy("workspace", micro=1),
                  journal=root / "journal", total_steps=3, batch_size=2,
                  seed=410, interval=1, tokenizer_hash=tok.sha256())
print(receipt["completed"], receipt["resumed"], receipt["weights"])
```

- After separate admission, `fit.load_student(root, trusted_manifest_sha256)` uses the verified Claude fast restore path to create a disposable student from a read-only parent. Never give the parent path to a writer. `fit.export_student(student, tok, new_path, receipt["identity"])` writes a new development artifact in the native checkpoint format. Export only to a new, private sibling path. Reopen with its returned manifest digest and compare the full state, tokenizer and deterministic behavior.
- Supply dense CPU long tokens and unshifted labels, same shape. Use `-100` on all unsupervised tokens including position zero. Every row needs at least one supervised target. For right padding set `pad_id` explicitly, with padded labels masked. Use authorized fixed-width buckets and whole batches. The harness holds the supplied input tensors in memory. Stream large datasets as separately tracked bounded experiments under the research data policy. Replacing an active session's input tensor rightly invalidates its resume identity.
- Prefer `Policy("workspace")` for short engineering probes. `Policy("selective")` additionally replays inexpensive spectral and pointwise operations. `cuts=(0,1,2)` rebuilds each full layer in backward. `optimizer="paged"` puts full-precision moments in a temporary, integrity-checked local file. Set `scratch` to a private disk directory. Full-size moments require about 551 MiB. Resident optimizer state eventually reaches that same size with any RAM AdamW schedule.
- `micro=0` uses a conservative estimate based on available virtual space, optimizer state, the largest active group and layer sizes. The chosen size is fixed in the journal. Explicit positive values bypass the estimate for controlled probes, never the hard cap. The estimator cannot predict all allocator workspaces or fragmentation. If an allocation fails, discard the in-memory trainer. Resume using the original binding, or restart the comparison under a new identity when changing the policy. No silent reduction changes or dropped rows.
- `schedule="full"` makes one simultaneous gradient step, then visits parameters sequentially to avoid optimizer tensor lists. `"rotate"` cycles layers, `"blocks"` separates each layer's bank parameters from its other parameters, and `"thaw"` grows the active suffix to all layers. Each update computes new gradients at the current weights, clips the active set once and advances only its own optimizer counters. All 27 banks still execute. These schedules change optimization. The SGD control also changes the algorithm.
- For inference or evaluation, first leave the Trainer scope and release all optimizer and workspace references. Use the original evaluation controls. Claude's guarded exact decoding and ablation utilities remain available in [cpu_inference_acceleration.py](../v9b_r3/cpu_inference_acceleration.py). Keep inference caches out of training.

## Recovery contract

A run binds the parent tensor/configuration digest, source hashes, CPU capability, PyTorch version, thread count, policy, tokenizer digest, full ordered data digest, seed and effective batch. Recreate the original student and inputs in a new process and call `session` again. The verified cursor determines epoch and permutation position. Only the absolute target and save interval may change without changing the training trajectory. Checkpoint at each step for minimum replay, or increase the interval to amortize I/O.

An exclusive journal lock protects publication. Parameters, optimizer counters, moments, CPU RNG and cursor metadata go into a private staged generation. The frozen buffers are verified against the starting state and supplied again by the parent. The writer syncs and checks hashes, tensor schemas and schedule counts before rename and directory sync. Two generations are retained. Corrupt generations are skipped and preserved for investigation. A damaged journal with no verified generation fails closed. Uncommitted work after the last verified update is replayed. The next lock owner reclaims recognizable abandoned stages. Temporary optimizer files are never trusted for recovery.

Allow space for two published generations and a staged one, plus any failed copies, export and temporary files. Checksums detect accidental corruption. They do not authenticate an attacker-controlled directory. Use trusted local storage supporting Linux advisory locks, same-filesystem atomic rename and fsync. No distributed filesystem, concurrent training on the same object, higher-order gradients, mixed precision, mutated source buffers, dropout, top-k pruning or automatic promotion is supported.
