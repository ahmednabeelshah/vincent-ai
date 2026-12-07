# ws_data: verified synthetic data factory at scale

Code: `vincent/datafactory/generators/` (10 domains, 17+ generators), `vincent/datafactory/scale/` (factory, lsh, contamination, manifest, provenance, sources). Tests: `tests/test_ws_data.py` (11 tests, ~3 s). Experiment: `experiments/ws_data.py` -> `docs/results/ws_data.json`. Sample: `data/samples/ws_data_sample.jsonl` (425 records, 0.98 MB, force-tracked: `.gitignore` only ignores top-level `data/*.jsonl`).

## Architecture
Map stage (per shard, multiprocessing, resumable via checkpoints): generate -> licence gate -> independent verify -> benchmark decontamination -> exact dedupe -> MinHash signature + band keys. Reduce stage: cross-shard exact dedupe, sort-based global near-duplicate clustering, content-addressed shard write, manifest.
* Generators are seeded (`random.Random(f"{seed}:{gen}:{i}")`) so records are a pure function of (config, index); shard assignment is contiguous ranges, so any worker count gives the same dataset hash (tested with 1 vs 2 workers, plus crash-and-resume).
* Verification lives in `generators/checks.py`, which is tested not to import any generator module; checkers re-derive answers (safe arithmetic evaluator, stoichiometry balancer, sandboxed code execution, JSON-schema tool-call check, logic re-solve). Corruption tests show wrong answers, flipped knight/knave, wrong intermediate step, bogus tool args are rejected.
* Provenance per record: generator, versions of each transform (`generate@1.0.0, license@1.0.0, verify@1.0.0, ...`), source, licence, content hash; `validate()` checks the schema.
* Licensing: `SourceRegistry` is fail-closed (unknown source, non-allow-listed licence such as CC-BY-SA, or a teacher model whose licence forbids training are rejected).
* Manifest: shards named by sha256; `dataset_hash` = sha256 over ordered shard hashes; `diff()` over sorted record-hash index; `next_version()` gives semver (schema change = major, additions = minor, removals only = patch).

## MinHash / LSH maths
Shingles = word 3-grams (crc32). Signature of H=128 values, h_j(x)=splitmix64(x xor s_j); Pr[match]=J. Estimator std = sqrt(J(1-J)/H) <= 0.044. Banding with b=32, r=4: candidate probability P(J)=1-(1-J^r)^b (J=0.3: 0.23, J=0.5: 0.87, J=0.6: 0.99). Candidates are confirmed by signature agreement >= threshold (0.8 default), so the effective error comes from the confirmation step; `optimal_params` minimises w_fp*FP+w_fn*FN integrals of the S-curve (equal weights at t=0.8 gives b=8, r=16, whereas the shipped 32x4 trades extra candidates (FP mass 0.42, FN mass 0.0) for recall). A bug found by calibration: a textbook (ax+b) mod p family with small a yields near-monotone permutations and flattened S-curve; replaced by splitmix64.
Calibration (150 pairs per point): empirical candidate rate vs theory: J=0.30 0.287/0.226, 0.50 0.88/0.87, 0.60 0.973/0.988, 0.70+ 1.0/1.0. Small deviations at J=0.3 reflect the sampled J spread and 150-pair noise.
Global merge: sort each band's keys (O(N log N)), union-find over confirmed pairs, keep earliest per cluster.

## Results (38,000 generated records + 3 x 3,400 seed runs = 48.2k total; 2 workers, shared 4-core box)
* Wall 59.95 s, 634 records/s end to end; parallel efficiency 0.85. Final dataset 32,585 records (87.6% of verified, 85.7% of generated): 727 exact cross-shard dups, 4,135 near-dups removed.
* Per-stage records per CPU-second: generate 3,719; licence 174,620; verify 972 (the bottleneck, 42% of CPU); decontam 1,464; exact dedupe 32,901; minhash 2,368. Merge: 1.6 s load, 2.3 s dedupe, 1.2 s write.
* Acceptance: verified rate 0.9887 +/- 0.0014, final rate 0.9318 +/- 0.0033 (seeds 1-3, 3,400 records each). Rejections are almost entirely `code` (buggy sandbox cases); math/science rejects are a handful.
* Diversity (distinct 3-gram ratio / unique templates, 2,000 records per domain): math 0.40/23, agentic 0.36/4, multilingual 0.31/18, science 0.27/100, code 0.25/49, long_context 0.25/4, structured 0.13/4, instruction 0.07/42, logic 0.04/6, tool_use 0.03/6. Low ratios in logic/tool_use show heavy templating; near-dedupe removed 26% of tool_use and 25% of logic.
* Contamination (300 items from the repo's own eval suites, not public benchmarks): verbatim 100% (exact), one insertion 100% (13-gram/fuzzy), insertion every 9 words 100% (fuzzy containment), but substitution every 7 or 4 words 0%; false-positive rate on generated data 0/3000.
* Extrapolation (NOT measured; linear in per-record CPU 2.4 ms with measured efficiency, 16 cores): 1M records map ~0.05 h (~3 min), single-process merge ~0.05 h; 10M map ~0.5 h, merge ~0.57 h (n log n scaling); signatures 1 GB / 10 GB, band keys 0.26 / 2.6 GB. Real hardware will differ (I/O, memory bandwidth); the merge does not parallelise as written.

## Limitations
* Synthetic diversity is not real-world coverage: programmatic templates give correctness guarantees but narrow distributions (see low 3-gram ratios); verified != useful or representative. Number-masked prompts show math and science are mostly a few skeletons with varied numbers (masked-unique 0.30 and 0.075).
* Verifiers share assumptions with the task designs (same author); an error in problem semantics would not be caught.
* Decontamination does not catch paraphrase or sparse word substitution (measured 0% recall there); benchmarks used are stand-ins, no public benchmark was checked.
* Timings are from a loaded shared CPU box and noisy; large-scale numbers are extrapolations.
* Merge holds all signatures in memory in one process.

## Databricks / Spark migration
Map stage maps 1:1 onto a `mapInPandas`/UDF over a DataFrame of (index) partitions; seeds by index keep determinism. Write shards as Delta tables keyed by record hash. Signatures: array<bigint>[128]; band keys: explode to (band, key, id), `groupBy(band,key)` for candidates, confirm with signature agreement, connected components via GraphFrames (or iterative min-label propagation), keep min id per component. Decontamination: broadcast the benchmark 13-gram set. Versioning maps to Delta time travel plus the manifest hash; run the sandboxed code verifier on isolated workers only.
