# Normal ChatGPT offline CPU execution and V9B admission

## 1. Reconstruct the exact source

Read AGENTS.md and HANDOFF.md on the bridge branch. Download the source artifact named vincent-local-source-392092c69206d98e55fa701b90a9ef6f50af0316 (verified artifact 16966588032, if still available). Reuse instead of triggering new workflows. Materialize its file ID locally. Obtain Git tree identity independently using the GitHub connector. Fetch the bridge tools and verify their Git blob hashes against the bridge commit. Run:

```sh
python restore_source.py SOURCE_ARTIFACT.zip FRESH_SOURCE --commit 392092c69206d98e55fa701b90a9ef6f50af0316 --tree 2d3d6aa47e55e784c583f1b2640f3f79bbcbae17
```

Keep a fresh untouched source tree for admission; run regression tests in a separate verified reconstruction because tests can create caches. Never add private files to the source tree.

## 2. Offline CPU environment

Download/materialize public dependency artifact 16967236784 (vincent-public-cpu-wheels-py313-v1, successful run 49728321759). If expired, regenerate once via a reviewed material workflow change on the isolated branch; verify no existing matching active run or artifact. No private data is involved. Local dependency wheel hashes are pinned independently of the artifact manifest. Run:

```sh
python local_access.py wheels WHEEL_ARTIFACT.zip NEW_WHEELHOUSE
python -m pip --isolated install --no-index --no-deps --require-hashes --target NEW_OVERLAY --find-links=NEW_WHEELHOUSE -r NEW_WHEELHOUSE/requirements.txt
export PYTHONPATH=/absolute/path/to/NEW_OVERLAY
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=2
python local_access.py preflight --source FRESH_SOURCE --lock local-cpu.lock
```

Without private files the command intentionally exits 2 with PRIVATE_VOLUME_REQUIRED. The 52-distribution lock is exact for the tested preinstalled ChatGPT base runtime plus the three added wheels, not a standalone wheelhouse for arbitrary machines. If base packages differ or are absent, stop and revalidate an approved offline CPU wheelhouse for that platform; do not silently change pins. A nested venv alone did not inherit the base torch; the tested overlay uses the original Python. No global installations.

## 3. Private checkpoint transfer and custody

The existing secondary Databricks catalog identifies workspace.default.vincent_checkpoints, but file_access=false. The current General MCP tools handle review and monitored compute, not a private binary export. Do not use a differently scoped connector to defeat the denial, start a notebook/job, expose bearer URLs, or move weights through public GitHub. No private copy was discovered in the checked Library/Drive search.

If an authorized owner-provided private export becomes available, materialize files through the supported file interface into a separate local directory. Preserve the original checkpoint manifest, VINCent_COMPLETE.json, config.json, tokenizer.json, model.safetensors.index.json, every safetensors shard, and original pinned input assets; follow manifest names, not guessed shard counts. Use only permitted private transfer and file sizes; large-file transfer capacity is not established. Do not share the local private directory or persist it in Git. Expected layout under PRIVATE_VOLUME:

- native_sampled_recovery_v9b/
- native_unification_inputs_v2/corpus/
- native_unification_inputs_v2/validation/

Run the following on the verified source without changing it:

```sh
python local_access.py preflight --source FRESH_SOURCE --lock local-cpu.lock --volume PRIVATE_VOLUME
python local_access.py preflight --source FRESH_SOURCE --lock local-cpu.lock --volume PRIVATE_VOLUME --baseline --max-seconds 600
```

The first verifies checkpoint marker/hash/bytes and corpus/validation panel identity without loading model tensors. The second additionally checks conservative memory headroom, restores the existing model, checks 27 peers/56 blocks, performs the 176 historical prompts with the repository's greedy scorer and single-generation parity, and re-verifies the checkpoint. It compares the aggregate 12/176 historical score, not exact historical per-item equivalence. No weights or generated replies are printed or written by this tool. A time bound is cooperative between generation steps; it does not guarantee a long kernel will stop. A 4 GiB cgroup does not guarantee model fit or training capacity; do not assert training readiness without measured real-model memory and CPU performance. The private branch of this tool remains unexecuted pending authorized assets.

## 4. Evidence and regression scope

Existing tests: 18 native/checkpoint regressions, one external-weight-dependent contextual test deselected; 3 actual CPU tokenizer/rank/hash contracts; 11 research-gate tests. All 32 applicable selected tests passed. The wheel/source tamper and missing assets negative controls passed. The original private V9B checkpoint remains inaccessible; final trained-model verification is blocked. The public runner had one setup failure and one successful corrected wheel transport, no duplicate successful runs. No research workflow, GPU, new Databricks compute, Vercel or MCP changes. Artifacts expire; no guaranteed permanent filesystem or cross-session connector availability.
