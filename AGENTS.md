## Owner directive - initial phase bounded cycles (2026-12-19 IST)

Supersedes only the prior removal of the public research-cycle time boundary: external cron owner-set to 15 minutes; public research target 10–12 minutes (11-minute cooperative research deadline), 15-minute GitHub cycle job timeout including setup and finalization. Save each completed trial, preserve optimizer/checkpoint continuity, serialize runs, defer longer research. No daily experiment or native attempt cap reinstated. Native Databricks execution unchanged. Runtime verification pending.

## Owner directive - remove artificial research throughput caps (2026-12-19 IST)

No artificial daily public experiment or training-time cap, fixed experiments-per-run count, custom research-cycle time boundary, or native CPU daily attempt cap. Preserve actual provider quotas/terms, free-only cost admission, scientifically justified individual experiment definitions, exact source reviews and time-limited owner authorization, one active native CPU execution lease, duplicate prevention, unknown-submission holds, private checkpoint/optimizer custody, and production/promotion isolation. A completed eligible native job may be followed on the next controller tick by a distinct eligible reviewed translation; never force a failed or unqualified result into native training. Public Actions remain repository-related non-sensitive research and not unrestricted paid or private training; stop on provider quota or owner pause. No artificial limit additions without owner approval. Provider limits, safety gates and authorization expiry are not throughput caps.

# Vincent AI operating rules

## Permanent GitHub CPU memory profile - 2026-12-16

For eligible public standard GitHub-hosted Linux CPU jobs use `VINCENT_CPU_PROFILE=github-public` with the native resource admission implementation in Round 5 commit [aaa5a47](https://github.com/ahmednabeelshah/vincent-ai/commit/aaa5a4787d5a80e222296c9be4973e85b35de8ea) or a reviewed descendant. Round 4 contains the identical native resource and regression-test blobs. Up to four CPU cores and up to 13 GiB address space, bounded by 85% of measured available memory, available memory minus 2 GiB, cgroup and OS limits; preserve the 4 GiB local default. Adopt the reviewed public CPU workflow and record actual runner memory admission, not nominal specifications. Private model and data access remains prohibited from public jobs. No model accuracy or throughput gain is implied. Do not change production application resources.

## Permanent GitHub-first CPU testing and research execution policy - 2026-12-16

Owner directive: all Vincent agents (normal ChatGPT, Codex, Claude, Gemini and future coordinators) MUST read the latest main AGENTS.md and current branch AGENTS.md/HANDOFF.md before execution. This policy supersedes older instructions that default to agent-local training, evaluation, parity checks or tests, including older "no new Actions" instructions for public, non-sensitive, bounded CPU engineering jobs. It does not supersede private checkpoint, cost, provider usage, deployment or scientific safety gates.

- Agents design research, implement code, review diffs, commit and push; GitHub Actions standard Linux CPU runners are the default execution environment for eligible repository-related tests, regression, numerical parity, synthetic fixtures, performance benchmarks and bounded non-sensitive research. Do not run these compute-heavy tests inside ChatGPT/Codex local environments merely because they are available. Agent-local work is limited to source inspection, editing, lightweight static validation and essential transport/diagnostics; actual local compute is an exception only with explicit owner authorization.
- Use a reviewed, isolated research branch and exact commit, pinned dependencies/action revisions, least-privilege permissions, no credential persistence, explicit time/resource/concurrency bounds and no deployment. Prefer small independent jobs and durable, sanitized machine-readable receipts. Record run ID, head SHA, conclusion, configuration, timings, resource use, data/fixture identity and parity/accuracy evidence; verify logs and receipts before claiming success. Commit sanitized results and handoffs incrementally. Do not keep the agent session open doing the compute or repeatedly poll it. Resume from GitHub evidence in the next turn.
- Public repository and standard public runners are for PUBLIC/NON-SENSITIVE inputs only. NEVER access private V9B weights, private candidate states, private corpus/acceptance data or checkpoint credentials from a public workflow, public artifact, log, cache or source tree. Do not attach a sensitive self-hosted runner to this public repository. Genuine private-model training/evaluation requires a separately admitted private execution environment (private repository/runner or other authorized dedicated compute), verified zero-cost/authorized budget and private checkpoint custody. Existing private Actions quota exhaustion and binary access limitations remain unresolved until verified. If private execution is unavailable, report the exact blocker and ask for explicit authorization before any local execution exception; never substitute synthetic results for actual weights.
- Public standard runner minutes are free subject to GitHub terms, service limits and fair use, not an entitlement to unlimited sustained compute. Use bounded repository-related development/testing only; do not use public Actions as an unrestricted training cluster, circumvent quotas, run paid/larger runners or generate excessive workloads. No GPU, paid compute, Databricks jobs, Vercel deployments or production changes without separate explicit authorization. Preserve git.deploymentEnabled=false and all release guards.
- Prefer an existing reviewed test workflow or a narrowly scoped push-triggered/manual workflow for eligible tests. If the current connector cannot dispatch, use a reviewed normal push trigger where appropriate or provide the exact manual dispatch link; never claim a workflow ran without a run ID and verified result. Do not rerun completed jobs or experiments unnecessarily. Respect current research ownership; do not reset or overwrite active branches.
- Every future execution prompt and handoff must explicitly distinguish agent code/research work from GitHub CPU execution, public/synthetic versus private/actual-model evidence, and approved exceptions. The coordinator verifies GitHub results. GitHub compute does not consume the agent's local compute, but coding, tool calls and review still consume agent usage. Existing immutable checkpoint recovery procedures are preserved for explicitly authorized private execution, not a reason to default to agent-local training.

## Permanent Vercel quota and deployment isolation policy - 2026-12-16

Owner explicitly authorizes this deployment-quota repair only. Vincent and Rupaiyya share one Vercel Hobby deployment allowance. Research, notebooks, tests, training jobs, checkpoint receipts, MCP development, monitoring, documentation, GitHub pushes and handoff synchronization must NEVER trigger Vercel deployments. Maintain project-level preview suppression and `git.deploymentEnabled: false` in every branch's effective vercel.json, including main and any new branch before first push; preserve runtime settings and the existing production aliases. Do not enable automatic deployment, add deploy hooks, schedule redeployments, or use ignored-build commands as a quota workaround. Leave existing live services, MCPs and native training/monitoring untouched. GitHub Actions may run offline tests only; they must not deploy as a side effect.

Only a materially changed, explicitly owner-approved application release from exact reviewed main HEAD is eligible. Use scripts/vercel_release_guard.py on main, in a full updated checkout with existing authorized read access, before ANY manual Vincent release. The guard compares canonical runtime-input fingerprints (not commit SHA alone), validates the actual production alias and complete recent team deployment history, blocks identical source, unknown source, unreviewed build layout, duplicate recent production inputs, concurrent deployment, and missing evidence. Re-review and extend the runtime-input dependency closure when application imports/build layout change. No release at 80 or more shared deployment attempts in a rolling 24 hours, or two or more Vincent attempts; count failures/cancellations, reserve capacity for Rupaiyya. These are conservative local caps, not a promise of provider quota availability. Require fresh passing guard output, exact SHA, current CI and explicit owner authorization; serialize releases and refresh quota/alias evidence immediately before a single submission. No force-redeploy, blind retry, quota bypass, plan upgrade or test deployment. The guard is read-only and cannot itself deploy; no credential changes or automatic release workflow are authorized. If the connected read interface omits project settings or quota evidence, record uncertainty and fail closed for release. Offline guard tests must pass before modifications to this policy. Do not claim live quota reset or post-reset suppression from an empty history while quota is exhausted.


## Permanent local checkpoint recovery (2026-12-16)

For every normal ChatGPT Vincent research/training task, automatically read the current owner-authorized private checkpoint repository's [README](https://github.com/ahmednabeelshah/vincent-checkpoints/blob/main/README.md) through the GitHub connector before requesting any files. It is the controlling version/custody and runtime-recovery handoff, superseding old pending-transfer instructions. The current trained checkpoint is already published privately and its ZIP copies are already in the owner's ChatGPT Library. Discover the existing native Library files by name, materialize them with actual returned file IDs into the local runtime, and verify against the pinned immutable release before reconstruction. Never ask the owner to upload the same files again, use Termux again, return to Drive or repeat OAuth consent. No private data, account-specific file identifiers, signed URLs or credentials belong in this public repo. If Library access is unavailable, report the exact limitation rather than pretending direct binary retrieval works. Preserve existing source pins, native architecture, resource/cost gates, deployment isolation and test requirements. Do not start GitHub Actions or Databricks jobs merely to retrieve the existing checkpoint. Library recovery was demonstrated at expected file sizes; recheck checksums in each fresh runtime. This is an automatic agent procedure, not a guarantee of persistent filesystem or provider tool availability.


## Qwen3-Coder-480B streaming research branch rules (2026-12-19, branch research/qwen3-coder-480b-streaming-20261219 only)

Scope: research code under experiments/qwen480, workflow .github/workflows/qwen480-streaming.yml, receipts under docs/qwen480. Isolated branch; main, production and Vercel are untouched (git.deploymentEnabled stays false).

- Use only public Hugging Face weights at pinned revision 9d90cf8fca1bf7b7acca42d3fc9ae694a2194069 through HTTP Range reads. Never substitute a smaller or quantized model, never prune, quantize or remove experts, and never claim lossless output without a numerical receipt. State exactly what was compared (per-layer, identical inputs, eager or sdpa) and what was not (no end-to-end official 960 GB forward exists).
- Execution is GitHub Actions only, triggered by committing a request file under experiments/qwen480/requests (the plan job runs the last changed request; ci_run.py validates a flag whitelist and posts a receipt comment per step to issue 19). No GPU, paid runner, Databricks or paid API. Report a result only with a run id and the bot receipt.
- Weight-streaming runs move large volumes (about 69 GB per generated token, about 785 GB for the 10-token benchmark). Treat this as bounded, owner-visible research on public non-sensitive weights. Do not run the 100-token benchmark (about 6.9 TB), long evaluations, concurrent multi-runner clusters or repeated large runs without explicit owner authorization. Do not use public Actions as an unrestricted cluster.
- Measured verdict to preserve in future prompts: Qwen3-Coder-480B on free GitHub CPU runners is network bound (about 363 MB/s, 190 s per decode token, at least 44 min prefill for a realistic prompt). The 15 minute Vincent cycle is infeasible and a 30 minute cycle is infeasible for realistic prompts. Do not wire it into the production controller; do not downgrade quality to meet the interval. See docs/qwen480/RESULTS.md.

## Lossless-cache follow-up scope (2026-12-20, research/qwen480-lossless-cache-20261220 only)

This derivative branch preserves the Qwen streaming branch's pinned model, architecture,
cost, public-only data, and no-deployment rules. The cache is opt-in and does not
authorize a large weight download, recurring inference, private checkpoint access,
production controller integration, or activation of the original request workflow.
Run only the bounded synthetic cache and tiny-model contracts on this branch until
a separately reviewed actual-weight experiment is authorized. Report synthetic parity
and actual-weight performance separately. Do not claim a speedup without a new actual
model receipt, and do not treat a partial disk cache as a resident full model.

## Single bounded actual-weight cache experiment (2026-12-20)

Following the owner's request to perform actual-model validation after synthetic
CI passed, permit exactly one isolated real-weight probe with the committed request
docs/qwen480/probes/001-real-layer-cache.json and the dedicated push workflow
qwen480-bounded-real-probe.yml. Model source/revision remain pinned; isolated layer
31 uses all original attention and router-selected expert weights for each input.
The experiment uses two deterministic synthetic hidden inputs, a cold-cache pass,
a warm-cache pass and the matching uncached pass. It measures cache behavior and
checks exact layer output, KV state, routing and used tensor digests; this is not
a full model forward or a coding benchmark. A conservative 4 GiB source-read
ceiling, no transport retries, one standard public CPU job, and 12-minute job
timeout bound the probe. No automatic or manual retry, recurring weight streaming,
multi-runner cluster, private checkpoint access, GPU, paid compute, or deployment.
No controller activation based on layer-level evidence. Keep full-weight
inference blocked until a realistic end-to-end coding cycle is shown feasible
under authorized zero-cost resources. This approval is only for this probe.

## Single bounded shared-RAM probe (2026-12-20)

Following the owner's request to continue fixing actual Qwen acceleration after
the selective-admission CI passed, conduct one distinct experiment
docs/qwen480/probes/002-real-layer-shared-ram.json. This is not a rerun of
001: it uses a 512 MiB bounded immutable shared-RAM tier, no disk cache writes,
and the same paired synthetic hidden inputs and actual pinned layer 31 weights.
The dedicated push workflow first passes offline parity, cache and budget
contracts. Limit one public standard CPU job, 4 GiB source-read charge, no
transport retries, same isolation and timeouts. No repeat or full 480B run,
no scheduler activation; no production/main/native changes, GPU or paid compute.
RAM capacity is an allocation budget (not total process memory); check measured
peak RSS and actual headroom. Only claim measured layer-level changes.

## Qwen480 adaptive block verification update — 2026-12-20 IST

- Current Qwen branch: `research/qwen480-lossless-cache-20261220`; latest verified code commit `6ad1805d7d4f17c511d60f3ad6033e635ba40cf3`. Keep this branch isolated from `main`, production and native migration. Native architecture/checkpoint invariant 617,426,443 semantic coefficients is unchanged.
- User-specified prior speculative CI `50569461841` was already SUCCESS at `de8552773aa92702af3a02cac3f682d17f32e3ec`: 12 dedicated cache contracts and 48 pytest / 7 subtests, synthetic tiny-model eager/SDPA exact parity only.
- Adaptive speculative helper added at commit `6ad1805d7d4f17c511d60f3ad6033e635ba40cf3`. CI `50570014483` is SUCCESS: contract 12 tests; parity 64 pytest tests and 7 subtests. Exact logits/KV passed for block inputs 1–8 in eager and SDPA; acceptance/rejection/resume, EOS, prefix immutability and validation guards passed. Synthetic logical tensor-read savings are documented in `docs/qwen480/BLOCK_DECODE.md` and receipt `docs/qwen480/receipts/cache-contract-adaptive-50570014483.json`. They are not network/latency/full-model measurements. Perfect-oracle predictions are not a measured acceptance rate. The adaptive sizing helper is not wired into the actual Qwen480 stage runner.
- Original full-model measurement remains 190.3 s/decode token and 69.08 GB/token at ~363 MB/s; realistic prompt prefill at least 44 minutes. No fresh end-to-end forward or coding benchmark exists; 15-minute and 30-minute cycles remain infeasible on current free CPU evidence.
- Actual layer-only evidence remains: disk cache probe `50566334113` saved ~329 MB transfer but elapsed warm B was 4.634 s vs 4.078 s uncached (+13.6% slower); RAM-only probe `50568129111` warm B 5.2904 s vs 6.2238 s uncached (15.0% faster, 1.176x), exact within-run parity, 329 MB saved and zero disk writes. Neither is full-model inference.
- Cross-run investigation: 33 used B tensor digests, router logits, selected experts and K-cache SHA matched across the two layer probes, but V-cache and output hashes differed. The receipts omit hidden-input/V-projection hashes and CPU backend metadata, so root cause remains unproven. Both one-time probes are consumed; **do not rerun**. No cross-run bitwise determinism claim.
- Existing mechanisms remain: lossless original-BF16 HTTP Range fetch, pinned revision, coalesced parallel range workers, asynchronous next-layer/expert prefetch, exact-byte disk/shared-RAM cache, SHA checks, KV-prefix reuse and checkpoint identity validation. No quantization/pruning/model change, no new real-weight run, no 100-token request, no GPU/paid/Databricks/local heavy work, no Vercel/production/main merge, no autonomous scheduler activation.

## Qwen480 diverse-token expert-union verification — 2026-12-20 IST

- New test commit `98a6621f3ca3b824c442eb5c640ef180ce04f0c4`; Actions run `50570450533` SUCCESS (contract 12 tests; parity 67 pytest, 7 subtests). The additional distinct-token fixture uses IDs `[4,9,27,38,13,21,32,48]`, and verifies eager/SDPA exact logits/KV and immutable caller prefix.
- Synthetic distinct-token block mode issued 33 expert tensor reads for 11 selected `(layer,expert)` pairs (gate/up/down each once), versus 144 serial expert tensor reads; total logical tensor bytes 1,377,792 -> 234,560 (-82.98%). See `docs/qwen480/BLOCK_DECODE.md` and `docs/qwen480/receipts/cache-contract-diverse-union-50570450533.json`. Not HTTP bytes or actual 480B route statistics.
- This complements, but does not replace, the 1–8 block-size repeated-pattern sweep at `50570014483`. Neither fixture establishes a real-model acceptance rate or full-model speed.
- No real weight read, model stage run, real-layer probe, main merge, deployment, or controller change was made.

## Qwen480 TensorStore speculative-prefetch integration — 2026-12-20 IST

- Latest tested code commit: `331e3db498d30254c8d90bbf0864b298b478af30`; CI `50571059607` SUCCESS (12 contract tests, 69 pytest tests, 7 subtests).
- The async block decoder schedules next-layer attention weights, the bounded selected-expert window, one look-ahead expert and final norm/head through existing `TensorStore.prefetch`. Model arithmetic/order and weights are unchanged.
- The integration test is genuinely collected in `test_range_cache_integration.py`: generated tiny BF16 Qwen-MoE checkpoint served via local HTTP Range, two actual `RangeClient`/`TensorStore` instances, four workers/window two. Eight distinct token IDs produce exact serial/block logits and KV; caller-owned prefix remains unchanged; prefetch futures resolved with pending count zero.
- This proves synthetic local-range integration, not external CDN concurrency or Qwen480 full-model speed. No Qwen480 real-weight run was started. See `docs/qwen480/OPTIMIZATION_STATUS.md`.
- Compression remains unimplemented: source range client explicitly requests identity encoding and validates exact Content-Range offsets; any useful compression needs precompressed original-BF16 artifacts and an index plus exact decompression/checksums. No authorized full-weight transformation exists.
- Preserve the two one-time actual layer receipts and unresolved cross-run V/output hash discrepancy; no repetitions. No GPU/paid/Databricks/local heavy work, Qwen model/checkpoint mutation, native changes, main merge, production deploy or autonomous controller activation.

## Qwen480 execution update — 2026-12-20 IST

- Current research branch remains research/qwen480-lossless-cache-20261220. Latest CI-validated code commit: f52bf1439e59e954cba56fcece81d749dece0705. Actions 50573416960 SUCCESS: 12 cache-contract tests, 90 pytest tests and 7 subtests. Only generated tiny BF16 fixtures and in-memory contracts were exercised; no Qwen480 weights were read.
- Task 1 benchmark 50571855787 verified at exact requested commit 5bddb99d3218e13b3f791a2805666234e3cfb8ea; receipt docs/qwen480/receipts/synthetic-combined-block-benchmark-50571855787.json. Combined serial/block results include expert-union/shared-weight reuse and prefetch; not prefetch-isolated.
- Isolated prefetch benchmark 50573037490: same block workload with explicit look-ahead on/off, 4 workers, expert window 2, 2 ms injected local Range-server delay. Median ratio 1.3867x eager and 1.3963x SDPA; bytes equal at 304,192 per mode, requests 40 vs 39, exact logits/KV, unchanged prefix and zero pending futures. Synthetic/local only; no external bandwidth or Qwen480 speed claim.
- Synthetic generation integrates prompt lookup, target-model greedy verification, adaptive block sizing, rejection recovery and a bounded identity-bound prefix KV cache. Prefix entries are cloned on insertion and retrieval; cache identity binds model revision, config/tokenizer hashes, attention and prompt IDs. Serial-generation parity and rejected-draft recovery pass.
- decode_block batches the embedding-row lookup and uses token views instead of repeated embed calls; expert-union processing replaces one-hot route masks with selected-slot indices while retaining per-token expert math/order.
- Opt-in activation tracing records hidden input, V projection, V cache, attention context and layer output plus CPU/Torch backend/thread/matmul settings. Synthetic repeats are exact. Historical actual-layer V-cache/output discrepancy remains unexplained; both one-time real-weight probes remain consumed and must not be rerun.
- CPU thread sweep in 50573416960: same tiny in-memory fixture at 1/2/4 Torch threads; repeated and cross-thread logits/KV digests identical for eager and SDPA. Timing is fixture-scale and does not establish 480B CPU scaling or a best full-model thread count.
- Experimental independent zlib block codec verifies exact synthetic BF16 byte round-trip and corruption detection (8,192 -> 6,586 bytes; ratio 0.804 for one random tiny fixture). It is not connected to RangeClient and is not pretrained-weight compression evidence. Full original artifact conversion remains blocked by the no-weight-transform/no-extra-real-weight authorization boundary.
- Offline agentic primitives, repository context security, task decomposition, test-driven correction/rollback, persistent research memory, task/result envelopes, checkpoint continuity and knowledge-transfer gates pass. Durable queue, duplicate suppression, resumable leases, failure recovery, CPU/$0/resource admission and promotion-gate tests pass. They are contract/test infrastructure, not a real Qwen agent or activated controller.
- No native paths, private checkpoints, production files, Vercel configuration, or main were modified. No Qwen-to-native integration or controller activation. Preserve the 617,426,443 native semantic-coefficient invariant.


## Qwen480 repository handoff contract extension — 2026-12-20

- Branch research/qwen480-lossless-cache-20261220 adds strict task/result envelopes and checkpoint-continuity validation in experiments/qwen480/q480/integration.py; this is a repository protocol boundary, not activation of a Qwen480 executor or native model integration.
- Research tasks must bind a canonical repository, safe isolated research/ branch, full 40-character source SHA, allowlisted operation and isolated target. Production/main aliases, unsafe ref syntax, traversal, control characters, noncanonical repository values and coercible/malformed hashes fail closed.
- Results bind the exact task and commit, evidence references, tests and independent review. Knowledge transfer requires public-synthetic provenance, pinned commit/artifact hashes, passed tests and human review. Checkpoint continuation requires exact nonempty model revision/config/tokenizer/prompt/attention identity and valid bounded layer/token cursors.
- experiments/qwen480/tests/test_integration_contracts.py adds 11 tests; .github/workflows/qwen480-cache-contract.yml runs them alongside 12 cache contracts and CPU parity. Latest verified workflow 50580307839 SUCCESS at commit 5238952e0af29dd5d37c6017471d7bccc869cb7f: contract job 156071766133 SUCCESS; parity job 156071818333 SUCCESS; full pytest reports 101 passed and 29 subtests passed.
- The first expanded parity attempt 50580126609 failed only because an existing test expected the diagnostic word production; the validator still rejected the production ref. Commit 5238952 restored the specific diagnostic; no policy was relaxed. Subsequent run 50580307839 passed.
- Preserve existing Qwen480 no-repeat/full-model boundaries: no new real-weight reads, no model/checkpoint changes, no full 480B inference, no production/main deployment, no GPU/paid resources. The envelope validator does not access weights, run code, or grant task authorization.

## Qwen480 full-model cache benchmark — 2026-12-20
New isolated branch research/qwen480-full-cache-20261220 from ef8672a43f1e37554502d89b2cf98575b4acd10e. Owner explicitly requested one distinct full-model optimization/benchmark, not another consumed isolated layer run. The exact pinned Qwen480 BF16 architecture and routing remain unchanged. TieredRangeCache adds dedicated stable shared and original expert partitions, first-fit pinned expert ranges (avoids next-token sequential eviction), concurrent exact-range single-flight with independent writable buffers, and metrics. Existing async next-layer attention and expert lookahead, bounded parallel HTTP readers and TensorStore pending-future dedup remain active. No multi-runner cluster. The benchmark uses the official tokenizer, single-token prompt "def" and two full 62-layer passes with per-layer official eager comparison including logits, expert order and router; bounded one-off public standard CPU runner, source reservation cap 150 GiB, 660-second cooperative deadline, 15-minute job incl setup/finalization, 4 GiB shared + 2 GiB expert disk and 512 MiB shared RAM, 16 range workers. No retry/recurrence, no downgrade, no native/private assets. Exact historical first-token prompt is reused for comparison, new configuration/two-token sweep not previously tested. Completion and speed are unmeasured until real receipt, and two tokens are insufficient to validate coding/controller quality. If only partial or failed, record as such; do not retry automatically. Original consumed runs 50533951985, 50566334113 and 50568129111 remain untouched.
