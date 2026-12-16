# Round 5 local execution and integration

Read [the results and limitations](README.md) before running anything. CPU only. No service, credential, provider notebook, Actions job or deployment is needed. Everything here is opt-in. Existing private transfer, permission, scientific, deployment and acceptance gates remain in force.

## Ubuntu and Windows WSL2

Use x86-64 Ubuntu 24.04 with Python 3.12 and a local Linux filesystem. On Windows, follow [Microsoft's WSL installation instructions](https://learn.microsoft.com/en-us/windows/wsl/install). From an elevated PowerShell session use `wsl --install -d Ubuntu-24.04`, restart if requested, then confirm version 2 with `wsl --list --verbose`. Run the Linux commands inside Ubuntu. Keep the checkout and private state on the Linux filesystem under the home directory. Avoid shared or synced mounts for locks and atomic renames.

From Ubuntu, install the pinned CPU stack in a separate environment. The wheel index for torch is the [PyTorch CPU index](https://pytorch.org/get-started/previous-versions/). Use only approved package sources. Package availability and fresh installation on physical Windows and Ubuntu hosts were not tested here.

```bash
sudo apt-get update
sudo apt-get install -y git python3.12-venv
git clone --single-branch --branch research/local-round5-cooperation-20261216 \
  https://github.com/ahmednabeelshah/vincent-ai.git vincent-r5
cd vincent-r5
git rev-parse HEAD
umask 077
python3.12 -m venv "$HOME/.venvs/vincent-r5"
source "$HOME/.venvs/vincent-r5/bin/activate"
python -m pip install --no-deps --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0+cpu'
python -m pip install --only-binary=:all: -r experiments/v9b_next/requirements.lock
python -m pip check
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_THREADING_LAYER=workqueue CUDA_VISIBLE_DEVICES=""
python -m experiments.v9b_engine.tests
python -m experiments.v9b_round5.tests
python docs/research/round5/verify.py
```

The tested local environment used CPython 3.12.16 and the existing complete CPU lock, torch 2.11.0+cpu, NumPy 2.2.6, Numba 0.61.2, llvmlite 0.44.0 and safetensors 0.7.0. Run each entry in a new process before numerical imports. The launcher checks package pins, CPU affinity and cgroup limits where exposed, limits native thread pools and requires deterministic execution. It retains the workqueue guard. Never run concurrent Numba calls or fork an active trainer.

## First run with synthetic weights

```bash
export R5="$(mktemp -d "$HOME/vincent-r5-private.XXXXXXXX")"
export SMOKE=experiments/v9b_round5/smoke.json
python -m experiments.v9b_round5.sweep --fixture --plan "$SMOKE" --candidates 1 2 --run "$R5/tuned" --until 2
python -m experiments.v9b_round5.sweep --fixture --plan "$SMOKE" --candidates 1 2 --run "$R5/tuned" --until 4
python -m experiments.v9b_round5.run --fixture --plan "$SMOKE" --threads 1 --run "$R5/reference"
python -m experiments.v9b_round5.run --fixture --plan "$SMOKE" --threads 1 --probe --run "$R5/probe"
```

The sweep launches serial, isolated CPU processes. The first thread count defines the reference. Each tests the same initial weights, inputs, counts, recipe, optimizer and decoding budget. The selector checks training logits, scalar trajectory, group statistics, audited clipped gradients, final parameters and moments. Decoder selection requires equal generated IDs and text. It uses measured startup and median warm cost over the declared horizon as a selection heuristic. A candidate can win a warm comparison but lose over five calls. This is a bounded search over implemented modes. It does not guarantee the globally fastest configuration.

The winner is pinned in `selection.json`. Its state is under `cpu-N`. In a single process use `run --auto` to choose within the requested thread count. `--auto --calibrate-only` records a reusable screen without advancing the training journal. Calibration itself takes disposable gradient steps. Avoid repeatedly tuning a short run. Without `--auto`, the driver uses the original Round 4 reentrant FP32 arithmetic and reference decoding. Never reuse a synthetic screen on real weights. Accelerated validation is shadowed by reference decoding before checkpoint publication. Divergence uses the reference and is flagged. Standalone speed measurements exclude that extra verification.

### Workstation sizing

The local default caps are four CPU threads and 4 GiB of virtual address space. The public GitHub Actions workflow explicitly selects `VINCENT_CPU_PROFILE=github-public`, which admits up to 13 GiB of virtual address space subject to detected headroom (85% of available memory and at least 2 GiB reserved), OS/cgroup limits and the same four-core ceiling. The public profile is fixture-only; no private volume is authorized. Record the measured admission result, not the nominal runner specification. On a dedicated host, choose a process cap below available memory, e.g. `--threads 8 --workstation-gib 10` on a 16 GiB host with headroom. Larger machines can request up to 32 threads and 64 GiB. The process also respects lower OS bounds and uses at most 85% of currently available memory for a workstation cap. The explicit workstation mode uses native torch operations and compares reentrant replay against uncut execution. The bounded profile also has the existing fused/selected workspace variants. Eight threads with a 6 GiB process cap were exercised on the synthetic smoke. No 16–32-core throughput claim.

Reserve local space for three full training generations, paged moments, a transient initial rollback copy, existing history, and input files. Allow at least 6 GiB free for one V9B run in addition to its inputs. More is necessary for multiple candidates. The runtime estimates headroom again for the model, gradients, moments, maximum encoded width, replay and allocator scratch. Estimates cannot anticipate fragmentation. The OS limit is authoritative.

## Normal ChatGPT integration with Round 4

1. Respect the Round 4 pause and ownership. Use this separate branch or extract the exact reviewed Round 5 source overlay in a separate workspace. Do not switch, reset, merge, rerun or write into the coordinator's checkout. No new Actions transport, private upload or checkpoint download is required by this code. If the coordinator later integrates into a newer isolated checkout, verify the engine, runtime and Vincent dependencies before reusing any measurements.
2. The Round 5 package is additive. At reviewed code commit `681954059a91373420e909a7a0447a29dbe45ce8`, restore `experiments/v9b_round5/` beside the existing Round 4 packages. Verify the Git tree and blobs against the reviewed source. Use the integration receipt's source digest for the Python overlay. Preserve the existing private asset admission chain and original file-verification receipts separately. Do not substitute a different tree into an older pinned source verifier.
3. Prefer the tested 3.12 lock. The restricted bridge path recognizes only Python 3.13.5 x86-64 and torch 2.10.0+cpu with all versions in the original SHA-pinned `bridge/local-cpu.lock`. This compatibility path is unverified here. Start a clean subprocess using the admitted environment. Run the Round 5 tests and fixture first. A lock mismatch is a stop. Keep the older standalone native engine tests on their own 2.11 lock.
4. When explicitly resuming authorized private research, supply the already admitted read-only volume root containing `native_sampled_recovery_v9b/` and `native_unification_inputs_v2/`. The driver pre/post checks the 16 original files, original manifest, 839,101,658-byte parent, corpus, both validation assets, tokenizer and graph. It accepts only the repaired 30,509-row training corpus and 2,069-row pinned validation source. It never calls a synthetic fallback for private data. Keep output outside both Git and the entire parent volume.
5. Use `pilot.json` as a new comparison design. Its controls include replay and row normalization, so the ten historical Round 4 examples cannot substitute for this matched control. Leave `adaptive` false to hold example draws constant across arms. The plan defaults to three development and three retention rows for a feasibility check. Freeze a larger representative validation split before serious selection. Changing the plan invalidates the trajectory.
6. Use separate roots and fresh original students per arm. Inspect the diagnostic first. The commands below are for the coordinator's later, independently admitted run only. Set `V9B_VOLUME` to the existing private root and `R5` to a fresh owner-only local directory. Run from the verified checkout.

```bash
export PLAN=experiments/v9b_round5/pilot.json
python -m experiments.v9b_round5.run --volume "$V9B_VOLUME" --plan "$PLAN" --run "$R5/diagnostic" --probe --threads 4 --seconds 240
python -m experiments.v9b_round5.run --volume "$V9B_VOLUME" --plan "$PLAN" --run "$R5/control" --threads 4 --until 2 --seconds 240
python - "$PLAN" "$R5" <<'PY'
import json, pathlib, sys
plan = json.loads(pathlib.Path(sys.argv[1]).read_text())
for method in ('banks', 'rank', 'protect', 'joint'):
    with (pathlib.Path(sys.argv[2]) / (method+'.json')).open('x') as f:
        json.dump(dict(plan, arm=method), f)
PY
python -m experiments.v9b_round5.run --volume "$V9B_VOLUME" --plan "$R5/banks.json" --run "$R5/banks" --threads 4 --until 2 --seconds 240
```

7. Before trying accelerated training on actual weights, verify a short, identical candidate against reentrant execution in separate private roots. Compare every loss, counter, clipped gradient, parameter, moment and generated-token proof on representative actual rows. `--auto` is an engineering option and screens only a sample. Any backward discrepancy disqualifies that configuration. Prior actual-weight replay mismatches remain controlling. Never claim private equivalence from the fixture. Restore with the same plan, root, runtime and threads and a larger `--until` at a validated boundary. Do not extend failed Round 4 interventions or treat a small training receipt as scientific permission to scale.
8. Compare `events.jsonl` sample digests at every common step and require matched seeds, budgets and checkpoint starts. Inspect correct-to-incorrect transitions, generated answer hashes, CE and retention. Freeze the method and checkpoints before external acceptance. Only the coordinator may independently run the withheld panels in their existing evaluation environment. Do not promote based on this workflow. If an export is separately warranted, the inherited `experiments.v9b_engine.fit.export_student` is available for a verified bounded CPU student in a new private destination after leaving training. Use a fresh readback, full state and tokenizer comparison and reference decode. The journal is a training continuation format, separate from native parent and candidate formats.

## Curriculum, isolation and limits

The driver hashes historical and previously viewed 36-case prompts for exclusion only. It does not pass their labels to training or selection. New unexposed panels must stay closed. A custodian can supply a private JSON array of SHA-256 strings via the plan's `blocked_hashes` path by applying `curriculum.keys` to additional held-out prompts in a separate environment. Do not provide the trainer with questions or labels. If no such set exists, record that exclusion against the unseen set remains unverified.

Prompt matching normalizes Unicode, aliases, ordered lexical content, operator vocabulary and numeric multisets. This catches some rewordings and intentionally quarantines ambiguous collisions. It can miss paraphrases or conflate distinct operations. It is a heuristic. Inspect coverage by family before drawing conclusions. Prioritize validation on collisions, including overlength validation rows. Hold out separate internal development and retention subsets by stable ID. Shard training into current and protected rehearsal rows. No validation example enters either gradient path. Parallel tokenization uses bounded batches and ordered result collection.

Estimated difficulty uses operation markers and length. Stages progressively admit more complex references. Multi-step training uses the original ordered solution text and final answer span. It does not synthesize new private labels. Domain rotation alternates with capped weak-domain sampling, and the protected pool can emphasize domains with worse retention. Use adaptive feedback only in a prespecified separate study. A domain missing validation support gets neutral weight. The three-stage synthetic stress test uses identifier-disjoint Boolean examples, not a test of real trading reasoning.

Plans accept ordered `stages` with positive `steps`, `difficulty` from 1 to 3, `lr`, `end_lr` and optional linear `warmup`, then cosine decay. `counts` sets current and rehearsal rows per optimizer update. `interval` and stage ends set evaluation and publication boundaries. Pick interval and wall budget so at least one full evaluation and write fits. The loop derives samples by absolute step and keeps bounded journal generations and rotated telemetry. Large declared horizons are supported. Only 1,000 steps were exercised. `--seconds` is a cooperative per-invocation budget. One forward, update, setup or durable I/O operation can overrun it. The sweep adds a subprocess timeout. No unattended service is installed.

`receipt.json` records validated completion and attempted step. `progress.json` is written after publication. A pause between boundaries discards the unverified suffix. Recovery replays it deterministically from the latest valid generation. The journal binds parent, ordered data, tokenizer, code, stage schedule, seed, runtime and policy. It stores CPU RNG, full moments, counts and validation state. Invalid generations fall back to an earlier verified copy. A journal with no usable generation fails closed. A nonfinite update, lost prior answer or excessive mean token-CE rise on either internal panel rolls back and records `STOP.json`. The default CE tolerance is 0.1 nats per token per evaluation. Investigate before a new run. Do not remove a stop marker to retry a failed recipe. Preserve the entire private run directory across sessions.

## Accelerator boundary

`hardware.placement` accepts CPU, CUDA, hybrid or auto and evaluates supplied free bytes with 20% VRAM reserve. Unit tests use hypothetical 8, 12, 16 and 24 GiB capacities. The CPU launcher masks accelerators and makes no CUDA availability call. The separate low-level `hardware.session` API requires an independently admitted, explicitly authorized deterministic CUDA host, activation budget, FP32 and TF32 disabled. It can mirror trainable state, stage frozen int8 banks from host memory in hybrid mode and copy gradients to a host FP32 optimizer. This path is unexecuted. Its estimates are admission hints. No CUDA measurements, automatic GPU activation, mixed-precision training acceptance or GPU deployment are included. The measured CPU BF16 probe failed strict parity.

## Reproduce the exact engineering evidence

Use distinct fresh checkouts or worktrees at the recorded commits if exact source digests are needed. Do not reuse old journals after changes.

| Commit | Command from repository root |
|---|---|
| `5560179` | `python -m experiments.v9b_round5.lab compare`, then `probe` and `sustain` as separate invocations |
| `df05694` | `python -m experiments.v9b_round5.lab speed --scale .12 --repeats 4 --threads 1` and the same screen with 2 and 4 threads |
| `203b085` | `python -m experiments.v9b_round5.lab size --threads 2 --backend native` and then `--backend workspace` |
| `6819540` | The fixture sweep and reference example above, plus `python -m experiments.v9b_round5.run --fixture --plan "$SMOKE" --threads 8 --workstation-gib 6 --run "$R5/workstation"` |

Only aggregate synthetic receipts and public code belong in this repository. Keep data, weights, secrets and private run directories out of Git. No GitHub Actions job, Databricks job, GPU workload, paid service, Vercel deployment, production change or merge is part of these instructions.
