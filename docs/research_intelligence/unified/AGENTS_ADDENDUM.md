# Unified loop operating rules (addendum to the root AGENTS.md)

Scope: branch `research/vincent-unified-intelligence-20261219` only. These rules add to, and never relax, the root
`AGENTS.md` on `main`. Where they conflict, the root file wins. They are kept in this file instead of being edited
into the root `AGENTS.md` because that file is owned by several other agents and a rewrite through the available
GitHub tools would have to re-send every other agent's text.

1. **One loop, one scheduler.** The unified loop (`vincent/unified/loop.py`) is orchestration code, not a scheduler.
   Do not add a controller, cron, workflow schedule or queue. Experiment selection goes through
   `vincent/unified/queue_bridge.py`, whose identity matches the existing queue: `experiment_id = sha256(system, config hash, parent checkpoint)[:20]`.
   The owner authorized one controlled integration in `scripts/vincent_experiment_queue.py` (phase 2): a hash-pinned, capped, fail-closed
   registry. It adds no schedule and claims only `github_public_cpu` entries; Databricks and local entries are handoffs that are never claimed.
   That script is still a protected path: any further change needs a new owner authorization, and the self-modification loop must not touch it.
2. **Only strictly verified experience trains a model.** A training example needs a "verified" verdict: canonical
   process equality, solver agreement and independent audit, from at least two verifiers, and a proposer that is not
   its own verifier. Rejected, uncertain and quarantined records never enter `ExperienceStore.trainable()`.
   Failure-mining that repeats failed items is rejected by evidence; do not reintroduce it without a new matched control.
3. **Gate before promotion.** A candidate becomes the research incumbent only through `PromotionGate`: every paired
   seed beats the incumbent and a compute-matched control, retention and correction reliability do not regress,
   evaluation items are disjoint from training items, and the evaluator is independent. `ProductionPointer.set`
   always raises. Production release stays with the owner and the existing release guard.
4. **Evidence classes are never mixed.** Every receipt is `stand_in`, `public_proxy` or `actual_model`. An
   `actual_model` acceptance needs a numeric provider run id; never invent or infer one. Stand-in results do not
   support claims about the 617M model.
5. **Protected paths.** Self-correction may propose patches only under `vincent/research/`, `vincent/agents/`,
   `vincent/unified/` and `experiments/`, and never to security, serving, licensing, verifiers, workflows,
   `vercel.json`, the release guard, scheduler scripts, `AGENTS.md`, `HANDOFF.md`, tests, checkpoints, or the
   promotion, selfmod and provenance modules (full list: `PROTECTED_GLOBS` in `selfmod.py`). Patches are versioned
   (base sha, new sha, diff), refuse stale bases, and roll back exactly.
6. **Checkpoints.** Original checkpoints are registered by sha256 and are never written. Candidates need an unbroken
   lineage and may not be byte-identical to their parent. Private weights and data never enter public workflows,
   artifacts or this repository.
7. **Deployment.** `vercel.json` keeps `git.deploymentEnabled=false`. Releases only from the exact reviewed `main`
   HEAD with a fresh passing guard, current CI and explicit owner authorization. Nothing on this branch is a release candidate.
8. **Provenance.** Vendored upstream trees stay on `research/claude-code-architecture` with pinned commits, tree
   hashes and licences (`SOURCE_PROVENANCE.json`). The leaked proprietary Claude Code source is not used and was never acquired.
9. **Honest reporting.** Never claim a workflow ran, passed or was deployed without a readable run id and result.
   State blockers exactly. No claims of artificial general intelligence or of actual-model gains from stand-in evidence.
10. **Native experiments need separate admission.** The notebooks for the actual parent (`EXECUTION_HANDOFF.md`) are prepared only. Do not
   submit them without the owner's admission, a standing approval for the exact reviewed digest, a live precheck of issue 18 and the lease, and
   no overlap with the running native job. An ambiguous submission is reconciled, never retried blindly.
