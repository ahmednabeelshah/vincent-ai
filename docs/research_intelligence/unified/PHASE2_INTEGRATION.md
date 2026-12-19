# Phase 2 integration: reproducibility, queue bridge, actual-model artifacts (2026-12-19)

Nothing in this phase ran on the 617M parent, merged to main, or deployed. Everything below is prepared, reviewed offline, and
proven only at the level stated. Evidence classes are never mixed.

## 1. Branches and exact commits

| branch | role | commits this phase |
| --- | --- | --- |
| research/vincent-unified-intelligence-20261219 (based on main 09b4dd1) | unified loop, torch modules, reproducibility, queue integration, docs | e026103c learning_core arch, autocycle, diagnose, encoding, launch, phases; 30183c9e train, run_arm, report; e4f57386 configs and specs; 5fd00472 e8 spec fix; e5f29d27 ledger; 7fef9634 native source lock; 851f822b fetch script and tests; 0324c5f1 stage-2 smoke and reproduce job; 820adaab reproduce dependency fix; d93edfca queue integration, registry and tests; aea8a8d3 execution handoff and pending receipts; then the receipt correction and documentation commits named in the closing report |
| research/vincent-unified-native-20261219 (based on lab lineage a379b2e) | actual-model notebooks and their contracts | 84bb45bf unified_native and child; 2a611996 generator and contract workflow; 11b63713 notebooks and offline tests (reviewed tip) |

The native branch tip 11b6371320d340593e0b06bd3ea1bd15edc9ce4b is frozen. Any later commit there changes every digest in
`EXECUTION_HANDOFF.md`.

## 2. Why two branches

`vincent/neural_fusion` (the native model source) exists only on the lab lineage, which shares no history with main. A server side
merge is impossible. So: the main-based branch carries everything that does not need the native source, plus a lock
(`scripts/native_source.lock.json`) that pins the native source by commit and git tree and blob hashes and a verifying fetch
script (`scripts/fetch_native_source.py`). The native-lineage branch carries the notebooks, because the private Databricks job
must see the native modules at one immutable commit.

## 3. Independent reproducibility

From a clean checkout of the main-based branch:

```bash
python -m pip install --no-deps --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0+cpu'
python -m pip install --only-binary=:all: -r scripts/native_cpu_requirements.lock 'pytest==9.2.0'
python scripts/fetch_native_source.py
python -m pytest tests/test_fetch_native_source.py tests/test_learning_core.py -q
python -m vincent.unified.stage2_smoke /tmp/stage2_smoke 0
```

The fetch script downloads the pinned commit anonymously, checks every required blob and the `vincent/neural_fusion` tree against
git object hashes, refuses links and path traversal, and never overwrites a differing file. The smoke runs base, mine, three arms
and backtrack at toy sizes and writes a summary labelled `evidence: false`. Offline proof: tree hash 68767ad028d488ef67b302560ea4a0c393db7d17
over 184 files reproduced from a `git archive` tarball. The real codeload download cannot be exercised from the authoring sandbox
(its proxy refuses that host). The CI reproduce job proved it: run 50481253535 at 820adaab downloaded the pinned commit from codeload, verified it, and ran the tests and the smoke.

## 4. Queue integration (scripts/vincent_experiment_queue.py)

Additive and fail closed. The four legacy tasks, the issue 12 ledger, its strict row validation, pause on a closed issue, duplicate
run rejection and the `main` only, schedule or dispatch only entry point are unchanged, and their four original tests pass untouched.

Added: a reviewed registry (`queue_registry.json`) whose sha256 is pinned in the script. A changed registry fails closed. The
script does not import `vincent.unified`; `tests/test_unified_queue_registry.py` proves each registry id equals
`Hypothesis.experiment_id`. Rules: legacy tasks first; only `github_public_cpu` entries are claimable; entries with a terminal
receipt (accepted or rejected) are skipped, which is the shared negative memory; an `after` dependency must be decided first; at
most one unified claim is in flight; at most 8 entries; ledger keys are `unified:<id>` with source `vincent-unified-queue-v1`.

The registry v1 holds three entries and none is claimable: two Databricks private CPU entries and one local CPU replication. They
are listed as handoffs and never claimed, so the queue cannot start an actual-model or private job. No cron, workflow or second
scheduler was added. No workflow on main currently invokes this script, so activation (a reviewed workflow on main) remains an owner
step. The script is in `PROTECTED_GLOBS` of `vincent/unified/selfmod.py`; this edit was made only because the owner authorized it in the
phase 2 brief, by hand, not by the self-modification loop. The live scheduler (Cloudflare 5 minute cycle plus the controller) is untouched.

## 5. Actual-model artifacts

See `EXECUTION_HANDOFF.md` for ids, digests, steps and decision rules. Summary: a zero-step read-only baseline notebook and a
lm_head-only matched acquisition notebook (direct versus digit-atomic scratch2, 2 seeds, 600 steps, KL anchored, in memory, parent
restored, nothing written). Both refuse GitHub Actions, verify 57 pinned source files plus the child by git blob hash, run the child with a hard
deadline, and exit with a status token. No checkpoint is written, so no custody grant is needed, but they are NEW native experiments
and need the owner's separate admission, because only the curriculum source d0764275c5db06eeeedd6ddbcf9e3b32a1648f2a is currently authorized.

## 6. Tests and CI (exact)

| scope | result | evidence |
| --- | --- | --- |
| native branch 2a611996 contracts | failure | run 50479916688. Expected: that commit predates the notebooks and tests. Preserved, not hidden |
| native branch 11b63713 contracts (tests/test_unified_native.py 15 plus tests/test_learning_core.py 16) | success | run 50480112627, receipt comment on issue 19 by github-actions[bot] |
| main-based 0324c5f1 contracts | success | run 50480875254 |
| main-based 0324c5f1 reproduce | failure | same run. Cause: torch was installed with --no-deps and its dependencies were missing. Fixed in 820adaab with a full pinned lock. Preserved, not hidden |
| main-based 820adaab contracts and reproduce (fetch, 11 fetch tests, 16 learning-core tests, stage-2 smoke) | success, success | run 50481253535, receipt comment on issue 19. Covers the code up to that commit, not the queue and docs commits that follow |
| main-based later commits (queue, registry, docs) | read the newest github-actions[bot] comment on issue 19 | not asserted here |
| local, clean tree | queue 15 passed, registry 5 passed, fetch 11 passed, learning core 16 passed, stage-2 smoke ran end to end in 3m49s | not CI evidence |

## 7. Coordination with the parallel workstreams

Ownership follows `docs/research/codex_adaptive_integration.md` on the Codex branch and the Gemini contract. Neither branch was edited.

* Codex (research/codex-adaptive-neural-intelligence, tip e15b4187): fusion, alignment, gradient interference, transfer. Claude owns verified
  acquisition and retention replay and durable optimizer state. Interfaces to call, not to copy: `verified_transfer_loss`,
  `project_retention_gradients`, `apply_gradient_policy`, `temporary_lr_scales`, `route_banks`, `routing_utilization`,
  `fit_ridge_alignment`, `apply_alignment`, `ExecutionInventory`. This phase made no call into them: they need the main-based
  base and, for the native stages, the shared lease. My scoped experiment trains only a detached lm_head copy with a KL anchor and
  is different from the null interventions Codex lists (global projection, direct gate floor, broad merger, frozen-head loss-only
  improvement). It adds no parallel training pipeline and no hooks.
* Gemini (research/gemini-recursive-adaptive-intelligence, tip cb52f2e9, with a reviewed Stage D actual-617M diagnostic notebook at c72ebdc2): recursion
  and adaptive depth. Their ledger rejects recursion at 120 to 300 CPU updates and says the next test needs a converged base (over 1500 updates)
  or a frozen converged backbone. The stage-2 base here trains 3000 steps, so it is a suitable converged stand-in backbone for that
  test through `wrap_vincent_model`; that is Gemini's call and is not done here. Their naive looped-depth rejection matches the
  `looped_depth` rejection in `receipts.jsonl`. No experiment here duplicates theirs.
* One native lease. Candidates now waiting for owner admission, all unsubmitted: this phase baseline and scoped notebooks, the Gemini
  Stage D diagnostic, the Codex Stage E read-only diagnostic. They must be serialized by the existing lease and queue, read-only and zero-step
  runs before training, one at a time, behind the running curriculum job. This document does not order them; the owner admits them.

## 8. Negative results preserved (receipts.jsonl, UNIFIED_RESULTS.md)

Not promoted: frontier weighting (mean +1.46 points, below the 2 point bar), failure-cell weighting (-0.3 and +4.7 on two seeds),
backtracking over restart (+11, +2, -10, +4, mean +1.75, inconsistent). Also rejected: staged curriculum (-8.8), Fisher anchor (-5.1),
failure mining with repeated items (-5.5), looped depth. They stay rejected until the pre-registered replication in the registry
(`stage2_replication_seeds_4_7`) says otherwise.

## 9. Remaining dependencies

1. Owner admission of the two new native experiments, a standing approval for each reviewed digest, and source review roots covering
   notebooks/research and experiments/vincent_unified. Then ChatGPT submission through the authorized MCP.
2. A readable CI result for the final main-based commit (receipt comment on issue 19).
3. The real parent run (nobody has run it).
4. Independent integration review before any merge or release. No merge to main, no production deployment, no claim about the 617M parent.
