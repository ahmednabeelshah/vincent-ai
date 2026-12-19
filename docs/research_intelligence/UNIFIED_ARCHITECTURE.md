# Unified Vincent intelligence loop: architecture

Branch `research/vincent-unified-intelligence-20261219`, based on `main` 09b4dd1f2e15730c36f46c00bb5d44a8cecd7c0f.
Status: isolated research integration. Not merged, not deployed. See "Release status" for the exact blockers.

## 1. What was recovered, and what the topology really is

| System | Where it lives (verified) | Tip |
|---|---|---|
| A. Autonomous research infrastructure | `main`: `scripts/vincent_{controller,continuous,evolution,evolution_runner,experiment_queue,native_feedback}.py`, `.github/workflows/vincent-autonomous-controller.yml`, `vincent-unified-experiment-queue.yml`, `vercel-release-guard.yml`. The Databricks side is the private broker (Vincent General MCP V2, `research-cpu-v1`) and is not in the repository | `09b4dd1` |
| B. Learning core | `research/vincent-learning-core-20261219`, branched from the lab line | `a379b2e` |
| C. Adaptive self-code correction | `research/agentic-self-correction-20261219` (contains `research/claude-code-architecture`, which is its ancestor) | `1ad97d6` |
| Native 617M architecture source (`vincent/neural_fusion`, 182 files) | `research/vincent-unified-autonomous-lab` only | `ee2067b` |

Facts that change the integration plan, found by checking branch locations instead of trusting the brief:

1. **`main` is 15 commits ahead of both system C branches.** Merging C as-is would delete `main`'s scheduler scripts
   (`vincent_continuous.py`, `vincent_evolution*.py`, `vincent_native_feedback.py` and their tests). C must be re-based by
   copying its module, never by merging its branch.
2. **The native model source is on no branch that shares history with `main`.** `git merge-base` between `main` and the
   learning-core/lab line returns nothing ("unrelated histories"). A server-side GitHub merge is therefore impossible, and
   the 182-file `neural_fusion` tree cannot be moved through the available tools. Consequence: everything in
   `vincent/unified/` that needs no model runs on `main` with the standard library only; the torch parts
   (`selfplay.py`, `stage2.py`, learning-core `arch/train/run_arm`) need the lab line's native source and skip cleanly without it. Phase 2 closed this gap for reproduction: `scripts/fetch_native_source.py` pins the native source by commit and git object hashes and fetches it into a clean checkout (CI-proven).
3. **The nine vendored upstream trees stay on `research/claude-code-architecture`** (1,234 files, 178k lines). They are
   not copied here. `docs/research_intelligence/unified/SOURCE_PROVENANCE.json` records, for each of the nine projects,
   the pinned upstream commit, tree SHA, `tree_identical: true` and licence (MIT x8, Apache-2.0 x1; verified from the
   branch's own `provenance.json`). The proprietary Claude Code source was never acquired (0 files); nothing here derives from it.

## 2. The closed loop and where each step lives

| # | Step | Module | Reuses |
|---|---|---|---|
| 1 | generate answer or code | injected `GenerateFn` / `BackendBase.generate` | existing backends |
| 2 | verify, find errors and uncertainty | `unified/verification.py` | `learning_core.tasks` (solver + audit), `adaptive_repair.Verdict` |
| 3 | propose and evaluate alternatives | `unified/correction.py` | `adaptive_repair.repair` for code; backtrack-and-resample for answers |
| 4 | isolated execution, independent tests | `unified/selfmod.py`, caller-supplied verifier callbacks | `adaptive_repair` trust boundary (no execution inside the engine) |
| 5 | provenance-aware experience store | `unified/provenance.py` | n/a |
| 6 | convert to audited training examples | `unified/curate.py` | `tasks.audit_dataset` |
| 7 | retention-aware training of a private candidate | injected `train_fn`; replay mix in `curate.mix_with_replay` | learning-core trainer |
| 8 | independent evaluation vs incumbent and matched control | `unified/promotion.py` | `learning_core.cycle.CheckpointGuard` |
| 9 | promote only genuine improvements (research incumbent only) | `promotion.PromotionGate`, `CheckpointRegistry` | decision rule of `cycle.decide`, generalised |
| 10 | schedule the next experiment | `unified/queue_bridge.py` | experiment identity shared across systems |

`unified/loop.py` runs steps 1-10 once with every stage injected, so the identical orchestration runs on the stand-in
model, on scripted fixtures in public CI, and behind the private broker for the actual backend.

### Rules enforced in code (each has a test in `tests/test_unified.py`)

* **Rejected corrections cannot reach training.** Verdicts route to separate files. The only training export
  (`ExperienceStore.trainable`) reads the verified file, re-validates every record, and drops anything that is also
  quarantined. `Experience.validate` refuses a "verified" record that is not process-strict or has fewer than two verifiers.
* **Final-answer verification is not trusted.** The learning-core `verify` checks only the final number. A generation
  with a wrong scratchpad and a correct final number passes it. `verify_answer` requires three agreeing checks
  (canonical process, solver, audit); a right number with an unfaithful process is `uncertain` and quarantined.
* **No self-verification.** A proposer id equal to the verifier id raises.
* **Tamper evidence.** Each record is hash-chained; an edited line fails on load.
* **No answer leakage into self-correction.** Backtracking feedback is only "this prefix is verified"; the continuation is never revealed.
* **Code patches are proposals.** `correct_code` returns a versioned `Patch` (base sha, new sha, unified diff). A patch
  counts as verified only after both the repair verifier and a second independent verifier pass.
* **Protected paths.** Security, serving, licensing, verifiers, workflows, `vercel.json`, release guard, the scheduler
  scripts, `AGENTS.md`, `HANDOFF.md`, checkpoints and the promotion/selfmod/provenance modules themselves cannot be patched.
  `apply` refuses stale bases and returns a new tree; `rollback` restores it exactly. Candidate trees can be written only under an explicit research directory.
* **Production is unreachable.** `ProductionPointer.set` always raises; promotion is to the *research* incumbent only.
* **Originals are immutable.** Registered by sha256; a candidate may not equal its parent, must have an unbroken lineage, and cannot be written over an original.
* **Evidence classes.** A receipt is `stand_in`, `public_proxy` or `actual_model`; an accepted `actual_model` receipt must carry a numeric provider run id. Run ids are never invented.

## 3. One identity, one state

`queue_bridge.Hypothesis.experiment_id = sha256(system, config hash, parent checkpoint)[:20]` with seed excluded, so a
repeat across seeds is the same experiment and the same experiment proposed by two systems is detected as a duplicate
only when system and config agree. `SharedResearchState` is an append-only receipt log with negative memory
(`admit` refuses any experiment that already has an accepted or rejected receipt). `propose_next` consumes the
learning-core hypothesis registry unchanged. This is a data contract: it does not schedule anything, and the existing
15-minute GitHub cycle, 5-minute Cloudflare scheduler, single native lease and free-only admission are untouched.
Phase 2 (owner authorized) added a fail-closed registry to `scripts/vincent_experiment_queue.py`: reviewed data pinned by hash, ids equal to the bridge ids,
finite, one in flight, negative memory honoured, and non-public venues listed as handoffs but never claimed. See `unified/PHASE2_INTEGRATION.md` section 4.
It adds no scheduler.

## 4. Weakness register

| Weakness | Status after this work |
|---|---|
| Numerical tokenization | Measured, addressed on the stand-in (digit-atomic encoding). Needs a tokenizer/data-format migration on the 617M model |
| Weak reasoning and generalisation | Process supervision helps in distribution (13.4% to 45.8% stand-in); 5-digit length generalisation still 5% |
| Catastrophic forgetting | Replay removes it on the stand-in; Fisher anchor adds nothing on top |
| Repetitive or ineffective self-correction | Failure-mining with repeated items was harmful (-5.5 points). Safer alternatives (`fail_cell_fresh`, `frontier`, backtrack) were measured over 4 seeds against a matched control and all rejected: sections 3 and 4 of `UNIFIED_RESULTS.md` |
| Unfaithful scratchpads | New finding: final-answer verification hides them. Strict process verification is the training gate |
| Insufficient trainable capacity | Diagnosed (3.3e-6 of parameters trained, 12,288 coefficient-updates). Needs the actual-model runs, not done |
| Gradient interference, LM-head locking, representation misalignment, routing efficiency | Not investigated here: they need the native 617M weights. Existing prior evidence is on the lab line |
| Context management, persistent memory, planning, tool execution, multi-agent verification | Reused, not rebuilt: `vincent/memory`, `vincent/agents`; multi-checker verification added at the verification layer |
| Duplicate controllers | None added; one bridge module over the existing scheduler |

## 5. Release status (exact blockers)

| Step requested | State | Blocker |
|---|---|---|
| Actual-model validation on the 617M model through Databricks | Not done | No Databricks or Vincent broker tool is available in the session that produced this branch, and the private checkpoint is not reachable from public code or workflows. No synthetic result is substituted for it |
| Merge of the validated integration to `main` | Not done | Validation gates cannot pass without actual-model evidence; `main` and the lab line have unrelated histories, so the native source cannot be merged server-side; the scheduler registry is wired (Phase 2) but activation on `main` and any release need review and owner approval |
| One controlled production release | Not done | Requires exact reviewed `main` HEAD, a fresh passing `scripts/vercel_release_guard.py`, current CI and explicit owner authorization. None is satisfied. The currently deployed production version is retained and nothing was submitted to Vercel |
| CI result for this branch | See `unified/PHASE2_INTEGRATION.md` section 6 | Results are read only from github-actions[bot] receipt comments on issue 19; a failing reproduce run is recorded there, not hidden |
| Rollback reference | Unchanged | Production is untouched. Last known production deployment and original commit are recorded in the root `HANDOFF.md` on `main` (`dpl_3281KyUDnkicytipT4PB7muZJsRk`, commit `9c49dbec5aa509264c4ae5f7374f6761a444c37f`). This branch changes no runtime input |
| `vercel.json` | `git.deploymentEnabled` is `false` on this branch (asserted by the workflow's first step) | n/a |

Next owner decisions, in order: (1) run the actual-model stages behind the authorized private broker using
`vincent/unified/loop.py` with injected `train_fn` and `eval_fn`; (2) admit the two new native experiments described in `unified/EXECUTION_HANDOFF.md`; (3) if and only if the gate accepts with an `actual_model` receipt and a numeric run id, review
the diff and reconcile with `main` by copying modules (never by merging this branch's history).
