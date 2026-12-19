# Independent integration audit — 2026-12-19

Status: source audit in progress; **no native validation or submission authorized by this audit**. Based on Muse integration 62899b5b629181a3691fa24fdc5ab6c85cc6f1b1 in this isolated branch. Originating branches are read-only. No checkpoint, dataset, bank, expansion block, scheduler, authorization, main, or deployment edits.

## Immutable comparison pins

- `research/vincent-unified-intelligence-20261219`: `a592a43509e45e59328d7ca5bc8c3235354b4ccb`
- `research/vincent-learning-core-20261219`: `a379b2e082c2e36018a102839096c38435df6ec8`
- `research/codex-adaptive-neural-intelligence`: `e15b41879a89d73a1938bf409f67b4f3b696b835`
- `research/gemini-recursive-adaptive-intelligence`: `cb52f2e95b755e460a62f68dc552e224d80c8e72`
- `research/muse-cross-system-integration`: `62899b5b629181a3691fa24fdc5ab6c85cc6f1b1`
- `research/native-representation-diagnostic-20261219`: `0460e050b5f350febf229dbc0a5f0ed69af3a503`
- `research/native-autonomous-bridge-20261219`: `16942aaddf14896dca6aeb4dda0f936730d0e01c`
- `bridge/local-execution-20261216`: `6c5ae641b7407c78d977dc7c8576402de9e6bced`
- `research/unified-full-state-custody-20261218`: `18c5a7ba0ef19161211c4759e8157fc4f866bcf1`

## Initial source-confirmed defects

- Muse global 27-bank routing adapter rejects per-layer native peer counts and native rank-three hidden tensors. Explicit layer-level delegation is required; standalone softmax is not native disabled parity.
- Alignment adapter never passes `enabled=True` or configured strength to Codex. Identity-anchor tests could pass while the adapter does nothing. Codex parameter-utilization delegation targets the wrong module. Retention policy must not be overridden by caller kwargs.
- The old native 617M diagnostic invokes a plain architecture loader, not the reviewed expanded V9B loader and semantic promotion path; summing all buffers includes scales and nonpersistent caches, and freezing before measuring destroys the original trainability observation. It must not be treated as a validated native receipt.
- The discrepancy 617,426,443 − 73,586,059 = 543,840,384 reflects semantic frozen/quantized coefficients vs registered trainable coefficients before disposable promotion, not 543M missing parameters. Exact reconstruction of the frozen coefficients and post-promotion total is native validation pending. Actual scope-specific optimization receipts are not evidence that all 617M were trained.
- Existing Muse JSON interchange is not native sharded checkpoint custody. Its embedded manifest alone is not an externally pinned trust root. Hashes before/after alone do not prove optimizer restore, RNG continuity or next-update parity.
- Parked Muse workflow is not a GitHub Actions receipt. New regression-only CPU CI must fail on unexpected skips; prior scientific screens should not be repeated.

## Next edits

Deterministic pinned-module binding, layer-local routing and feature-switch corrections; strict interchange and immutable custody guard; native admission hold; regression-only CPU workflow and compatibility matrix. All actual-model claims remain pending independently reviewed native receipts.

## Independent corroboration: actual native evidence

The immutable native receipt `docs/research/vincent-b/actual-inventory.json` at 0460e050b5f350febf229dbc0a5f0ed69af3a503, run **923476147549780** (task 850008320566216, source 86e25656f1289f8504816cd88037b92f47147af0), is terminal SUCCESS **and** report status VINCENT_B_FULL_PARAMETER_INVENTORY_COMPLETE, actual_model=true, CPU-only. It records:

| Coefficients | Count | Tensors |
|---|---:|---:|
| Existing FP32 registered | 73,586,059 (11.918%) | 395 |
| Frozen INT8 independent neural elements | 543,840,384 | 125 |
| Frozen FP32 semantic coefficients at this parent | 0 | 0 |
| Full semantic network | 617,426,443 | 520 |
| Encoding scales (excluded from semantic count) | 177,957 | — |

27 banks and 56 expansion blocks recorded; 29 dataset registrations are a **separate registry**, not a graph property. The receipt was zero optimizer steps, parent unchanged, no persistent candidate and quality_claim_allowed=false. The original loader registers int8 peer weights as buffers; the expanded loader reconstructs expansion blocks. `experiments/vincent_b/convert.py:promote_disposable` dequantizes only on a separately restored graph and registers those coefficients. Never use this conversion on the parent or conflate parameter inventory with optimizer scope. The audit does not download weights.

Additional existing actual-model receipts at the same native pin:

- Run 82693068350132: platform SUCCESS, **VINCENT_B_LEARNING_HOLD_SPOOLED_ACTUAL_PARITY_ValueError**; no scientifically admitted update/candidate. Reference two steps produced gradients on all 520 tensors, including 125 formerly frozen. Platform terminal SUCCESS is not scientific success.
- Run 619754456206841: platform SUCCESS, **VINCENT_B_RECOVERY_HOLD_SPOOL_RESTORE_CAPACITY_ValueError**; restoration memory gate blocked; no promotion, no candidate.
- Run 815314181418037: **VINCENT_B_ACTUAL_TRAIN_ONLY_LEARNING_COMPLETE**, actual two-step exact reference/spool parity, eight actual optimizer steps with all 520 tensors changed. Fit 0/13 to 5/13, calibration 0/9 to 2/9; generated answers 0/2 before and after, acceptance unopened, no persistent candidate, no promotion. This is engineering proof of possible full-graph learning, not evidence of general intelligence. Full FP32 Adam weights+gradients+moments theoretical 9,878,823,088 bytes before activations. Separate-process spooling reduced measured peak RSS, but compute/time and output quality remain bottlenecks. Do not repeat these exact experiments.
- Previous native scoped discrimination updates covered a small named scope, not all parameters. No broad scientific claim established by any reviewed receipt.

## Source provenance

All 19 files in Muse's vendored source lock matched source Git *blob identities* at the observed originating branch heads at review time. Claude's newer a592a435 documentation head does not change any of the six (and related helper) vendored files; the old executable pin remains correct. Native vendored architecture pin 11b6371320d340593e0b06bd3ea1bd15edc9ce4b is **not** the expanded V9B validation lineage. See `configs/independent_integration_source_comparison.json`. Provenance is immutable, not proof of cross-mechanism quality. No source imports from arbitrary upstream shadow packages.

## Unified compatibility matrix (status before audit CI completes)

| Component | Implementation / evidence | Integration disposition |
|---|---|---|
| Claude verified learning / correction / curation | Real vendor modules, source-locked; Claude CI 50486966018 green at a9b35c24; native branch CI stand-in only | Fixture interface retained; native admission and independent held-out performance pending |
| Claude learning core | Source-pinned tasks; historical uniform-loop compute-matched negative delta | No competing learning pipeline; same verifier/provenance; native outcome pending |
| Codex routing / dispatch | Source-locked fusion and public run 50477861944 (28 contracts); select count vs execution not FLOPs | Repaired layer-local rank-3/native feature-off path; rowwise certification explicit; native parity and quality pending |
| Codex bridge / gradient | Source-locked. Alignment proximity does not establish task lift; retention tradeoff in prior screen | Corrected strength, switch and utilization delegation; projection not enabled by default; native quality pending |
| Gemini recursion / adaptive halting | Stage A engineering parity; direct and trace screens rejected (−4.4 to −4.8 pp matched compute, high false confidence) | Explicit acknowledgement required, adaptive without recursion rejected, config translations fixed; disabled default |
| Muse combined mechanism | Prior synthetic combined interferes with retention; calibration 2/3 seeds insufficient | Rejected for promotion, all mechanisms off, integration reference only |
| Expanded 617M restore | Actual inventory receipt and isolated procedural parity available | Use reviewed `restore_expanded_checkpoint`, never plain vendored loader; retired direct Muse diagnostic on this branch |
| Full-native FP32 training | Actual train-only 8-step receipt; all 520 tensors updated | Scientific acceptance unopened; no persistent candidate or native intelligence claim |
| Native Journal + RNG envelope | V9B Journal verified identity, per-tensor shapes/dtypes/hash, clock coverage, native torch RNG; wrapper covers Python, NumPy and registered CPU streams | Continue only with externally bound cursor/schedule and manifest, isolated fresh restore, update parity |
| CAS v2 | Content-addressed immutable chunks and manifests, private owner ACLs, budget, fallback ordered roots; no model mutation | Transport/reconstruction not optimizer semantic restore; native Journal must verify after readback |
| Muse JSON interchange | Tiny fixture state, Adam-style JSON, not safetensors/native Journal | Repaired strict metadata, moments, clock, externally pinned manifest option, exclusive publication; cannot be used as actual checkpoint |
| Public Actions | Branch-only workflow activated; run 50493521420 failed before tests (duplicate inherited entrypoint); fixed at f5559eb8465f38572e7e5e73d6035a47b7b6a959 | Retry in progress; no native execution or science screen |
| MCP V2 | Read capability call returned UNAUTHORIZED / oauth_refresh_token_missing | Reauth elicitation issued; no credentials read or execution attempted; no live policy edits |

## Native custody: remaining required work

1. External parent manifest root, index, config, tokenizer and shard hashes must be pinned from the protected registry, not a self-issued manifest. Validate regular files, no symlinks, bounded sizes, exact tensor and topology identity before opening private data. Standalone environment variables do not authorize execution.
2. Preserve original parent, separate candidate roots. V9B Journal's identity includes parent persistent state, tokenizer/data/seed, engine sources, config, policy, torch and CPU profile; verifies step coverage and moments, shapes, dtype, hashes; fallback only to verified generations; once mutation starts, poison and discard on failure. CAS v2 only proves bytes and lineage, not correct restoration of weights or optimizer state.
3. B full-FP32 checkpoint format `vincent-b-full-fp32-adam-v1` is a distinct training format. It binds parent, LR and positive step and checks exact named state, but no full RNG or external schedule envelope. Do not load it as A/V9B scoped optimizer state, invent new optimizer states, silently restart, or assume all hyperparameters preserved. An independently reviewed B-native continuation must bind optimizer hyperparameters, RNG, sampler/data cursor, state schema and exact source, then compare next update in separate disposable workers. No private file paths/raw state in public receipts.
4. Native RNG wrapper covers Python, NumPy, torch and named independent generators, verifies with independent generators before applying. It cannot cover unregistered samplers or external nondeterminism. Its restore is after native Journal restore; on mismatch engine marked bad, discard. Bind data cursor and schedule, verify all streams registered, compare deterministic next batch and update.
5. The retired Muse notebook used plain model construction, counted scales/caches and froze before measuring; its hashes are intentionally invalidated on this branch. No new native notebook gets an authorization trailer, no broker review or submit. `native_audit.py` is a read-only metadata/receipt *contract*, not loader or attestation. It requires separate approved expanded loader and independent signature/binding verification.
6. Existing broker source `infra/vincent-general-mcp/cpu-research-runtime.mjs` defines `research-cpu-v1`, exact parameter schema, request ID derived from reviewed digest, free CPU enrollment, owner-standing review, exact Git commit/path/digest/CI, shared IDLE lease, source deduplication and uncertain submission reconciliation. The connector description uses `research-v1` (different contract). Do not guess or fall back to a different workload; obtain live capabilities after reconnect and match deployed contract. A parked workflow or public regression success does not satisfy protected native review. No changes to live authorization, scheduler, workflow admission, compute caps or MCP deployment.

## Remaining scientific bottlenecks

Measured: output exact-match still 0/2 in tiny full-graph learning diagnostic; former-frozen gradients possible; full training has high CPU/memory cost; recursion and combined arms lose matched controls; representation similarity can improve independently of answers. Hypotheses, not yet established: ineffective credit assignment, token/latent incompatibility, weak verified-answer supervision, bank redundancy, limited effective trainable scope and optimization interference. Disentangle with independent unseen exact-match, retention, OOD, matched CPU and checkpoint continuity. Avoid new parameters and new experiments until original native queue and review gates allow specifically authorized work.


## Final independent audit verification — 2026-12-19 19:50 IST

### Public CI evidence

- Current audit branch head before this documentation update: `8bf4cdfb33165c62b1d76083c3c7a349bc3e12ab`.
- GitHub Actions run **50494047752**, workflow `Independent integration audit regressions`, completed **SUCCESS** against that exact head.
- Job `public-regressions`: all steps passed, including CPU admission, source reconstruction, mandatory regressions and artifact upload.
- JUnit result: **69 passed, 0 failed, 0 skipped**. Sanitized artifact `independent-integration-tests`, SHA-256 `ef2f593125561e046b12ee0538f10c964e705a7af4b4a433d09f274e01bfb896`.
- This is public CPU compatibility evidence only. No native weights were read, no Databricks workload submitted, and no actual-model quality claim is authorized.

### Source pin refresh check

The Claude unified branch advanced from `a9b35c24` to `f486f915492f96f3f8f202c423d3051dec8cd084` (five commits); changed files are documentation, queue registry, queue script and tests. No vendored executable source file changed. Gemini advanced from `cb52f2e9` to `28dbbfd3786f0d641d020ce5e19bbb6aeeccf88c` (one HANDOFF-only commit). Codex remains at `e15b41879a89d73a1938bf409f67b4f3b696b835`; native source remains at `11b6371320d340593e0b06bd3ea1bd15edc9ce4b`; learning-core remains at `a379b2e082c2e36018a102839096c38435df6ec8`. Existing source-lock pins remain valid for the executable files compared.

### MCP / execution gate read-only probe

- Databricks OAuth and read-only run-status access verified; visible probe run was terminal and no workload was registered.
- Capabilities expose a distinct free-CPU route `research-cpu-v1` and a separate generic `research-v1` route. Do not confuse the generic GPU-labelled route with the CPU route.
- Current connection probe reports `standing_policy_valid=false` and missing attestations: reviewed, CPU tests passed, runner ACL verified, free compute verified, legacy launches retired, inventory scope attested. No submission was attempted. The CPU route's capability description says generic standing-policy and checkpoint-claim flags do not gate that route, but exact reviewed source/CI and owner authorization still apply.
- Cloudflare connector identity is authenticated. No deployed Worker was inspected or modified in this audit; no live authorization, scheduler, Worker or deployment settings were changed.
- The historical MCP V2 read failure (`oauth_refresh_token_missing`) should be treated as superseded for Databricks read-only access by the successful current OAuth probe, not as proof that native execution is authorized.

### Final disposition

Public source reconstruction and compatibility regressions pass. The independent branch is not merged. Actual expanded V9B restore, optimizer/RNG/cursor continuity, native acceptance, and quality improvement remain **awaiting separately authorized native validation**. Preserve the private checkpoint and all source branches; do not repeat the already completed 8-step native train-only diagnostic.


### Parameter-count qualification

The immutable inventory JSON explicitly reports `data.trainable_params=null`. Therefore **73,586,059 is verified as registered FP32 parameter elements, not independently attested as the trainable count by that inventory receipt**. The 543,840,384 INT8 elements are registered as frozen buffers in the parent loader and are not PyTorch Parameters at that stage; 177,957 quantization-scale elements are encoding metadata and excluded from the semantic total. The total is the sum of semantic coefficients, not a count of optimizer-visible parameters in the parent state. The separate eight-step training receipt reports updates to all 520 tensors after its reviewed expanded/promoted graph path, but that does not retroactively prove the inventory receipt's trainable field or establish quality improvement.
