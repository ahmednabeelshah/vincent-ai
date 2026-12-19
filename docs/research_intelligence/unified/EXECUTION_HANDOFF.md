# Execution handoff for the actual 617M experiments

Status: prepared, reviewed offline, NOT submitted by this line. On 2026-12-19 the owner authorized ChatGPT to verify, review and submit both
notebooks; the wording, limits and run order are in `ADMISSION_AND_COORDINATION.md`, which takes precedence over step 1 and 2 below where they differ. Nothing here has run on the real parent. There is no Databricks or Vincent MCP
tool in the session that prepared this, so every quality or timing number for the 617M parent is unmeasured. Do not infer any.

This is written so ChatGPT (or any operator) with the authorized Vincent General MCP V2 broker can submit it. It changes no
existing safeguard: one native lease, free-only CPU, no GPU, no paid compute, no Vercel deployment, original checkpoints untouched.

## Registry entries (queue_registry.json, pinned in scripts/vincent_experiment_queue.py)

| id | name | venue | after |
| --- | --- | --- | --- |
| c29387db6f629d810557 | actual_617m_baseline_readonly | databricks_private_cpu | none |
| add43f481d2ff7173e78 | actual_617m_scratch2_vs_direct_lm_head | databricks_private_cpu | c29387db6f629d810557 |
| 2ea1fd08c6607fb5754b | stage2_replication_seeds_4_7 | local_exception | none |
| 3ad8588218668f0d461a | codex_native_dispatch_diagnostic | databricks_private_cpu | c29387db6f629d810557 |
| 8f3804d8a056a68fa3a3 | gemini_recursive_adaptive_parity_diagnostic | databricks_private_cpu | 3ad8588218668f0d461a |

The queue lists these as handoffs and never claims them. A receipt in receipts.jsonl with decision accepted or rejected is what
marks one decided; pending and blocked receipts do not.

## Codex and Gemini diagnostic entries (prepared, not admitted, not submitted)

Registry preparation was authorized by the owner on 2026-12-19 strictly on this isolated research branch. It does not authorize Databricks
submission. ChatGPT verifies, admits and runs these independently. Both entries are non claimable handoffs, ordered after the Claude
baseline under the single native lease (Codex, then Gemini). The registry pin in `scripts/vincent_experiment_queue.py` moved from
`c6f03954...` to `02454969e3907903f41da91630f01efab28c4db5fac280ba1c4b56f71c510aa8`; nothing else in the scheduler changed.

| entry | branch | commit | entry sha256 | local bundle digest (pre-check only) |
| --- | --- | --- | --- | --- |
| codex_native_dispatch_diagnostic | research/vincent-unified-native-codex-20261219 | 2b5aa37d8e77655fb60a5bbd876c8190bd736efe | ef327f79c26503fe330b51ba9ac0770449909b8e19815b2c2c64dbb6ab022341 | e89ccf59dcaf318af2a52b1602990d8d13d1abee425806eabcdde8f8972f00b9 |
| gemini_recursive_adaptive_parity_diagnostic | research/gemini-recursive-adaptive-intelligence | c72ebdc2e147b6a887465b5a464b7194a972543c | 50391fafdd751a5c857ebf427ca68cc3da3d722517d4cb9c3b2738a480238ef6 | 0f96354fda2762627cff3edb357e43d825ca026c3c16f1ac610397add0fcbb3f |

- Codex: bundle is the notebook plus `experiments/vincent_unified/codex_native_child.py`; the notebook pins 63 repository files by git blob sha1
  (including the byte identical vendored Codex diagnostic, blob `24320c937d2036135833818b4858c5fa057a1bff`). Offline CI at that commit: run
  50493682479, contracts success, stand-in testbed, actual_model false. The branch must not move; any later commit changes every digest.
- Gemini: the entry only bundle does not pin the imported `vincent.recursive_adaptive` modules and file admission roots cannot cover them. The
  notebook runs six adapter-only optimizer updates in memory (not zero steps; the parent inventory is compared before and after) and asserts
  617426443 as a constant instead of measuring it. The reported Gemini review digest 50391faf... is the file sha256, not the bundle digest.
  Treat the Gemini notebook as needing its own review and approval of its exact digest before any use.
- Muse: no registry entry. Its native notebook uses the generic loader that cannot open the expanded parent and duplicates Gemini parity and
  the Claude custody inventory; see `ADMISSION_AND_COORDINATION.md`.

## Immutable source

- Repository: ahmednabeelshah/vincent-ai
- Branch: research/vincent-unified-native-20261219 (lab lineage, contains the native model source)
- Commit to review and submit: 11b6371320d340593e0b06bd3ea1bd15edc9ce4b
- Offline CI at that commit: run 50480112627, contracts success, stand-in testbed only, actual_model false (receipt comment on issue 19)
- Any later commit changes every digest below. Review again if the branch moves.

| file | git blob sha1 | sha256 |
| --- | --- | --- |
| notebooks/research/cpu_unified_actual_baseline.py | 229fe91f9244bec63d0cffa0a874383ae14d18ac | eb2e3569cd5ed2c2c039ace39a70a577596bee63f512e795b50f71998985070d |
| notebooks/research/cpu_unified_actual_scoped.py | a3e04bd65f71ba4d6a72ce6f475e0b827902b2c0 | b85bf02d7429ea35919cb3c93e8be9d25b79896fec3e8531475fe3bf9b8905f0 |
| experiments/vincent_unified/unified_native_child.py | 84efc5b9d060e46861e699972bcbaa65655164a1 | 0d078d8b732feeb020883decadbd09c4b2f76c9d9898115a6e126cd8d2e91529 |

Each notebook also pins 57 further source files by git blob sha1 inside its own text, so those files are covered by the entry digest.

## File-admission bundles (expected, recomputed offline)

Computed by running the repository's own reviewBundle code (infra/vincent-general-mcp/file-admission.mjs) on these exact bytes with a
policy rooted at notebooks/research and experiments/vincent_unified. Entry first, one dependency, JSON of the ordered file records.

- baseline bundle digest: a8cefccbc121b53999fd7a496523eb64a7c2b05388d61329f9d2cc9c9c5a2db6
- scoped bundle digest: e3ef24d03915d530cf84a3b5ff16dc844c5a33b17b777c573b867003e1d5bb86

These are a pre-check only. The authoritative digest is what vincent_general_review_file returns. If it differs, stop and investigate.

## Steps for the operator

1. Live precheck. Read issue 18 and the lease state. Proceed only if no native job is active. The curriculum job from source
   d0764275c5db06eeeedd6ddbcf9e3b32a1648f2a is preserved and must not be overlapped. The owner has since admitted these two notebooks at the
   commit below (see `ADMISSION_AND_COORDINATION.md`); Codex and Gemini notebooks are not admitted by that statement.
2. Policy. The owner statement is not a broker policy change. Confirm the broker already has VINCENT_GENERAL_SOURCE_REVIEW_POLICY roots that include notebooks/research and
   experiments/vincent_unified for this repository, and a standing approval for each exact reviewed digest with
   operation validate for the baseline and train for the scoped run, platform cpu, maxSeconds at most 14400. An earlier attempt was
   rejected with "Source outside authorized immutable repository scope", which means the roots were missing.
3. Review. Call vincent_general_review_file with the commit above, the entry path, and dependencies
   ["experiments/vincent_unified/unified_native_child.py"]. Compare the digest with this document.
4. Prepare through research-cpu-v1 with that digest. Confirm readiness: resource, runner, zero cost, storage and shared lease verified.
5. Submit exactly once with the digest-bound request id. If the outcome is ambiguous, reconcile; never blindly retry.
6. Run order. Baseline first (zero optimizer steps). Read its forward latency. Only then submit the scoped run, whose steps and
   batch size were chosen without any latency number, so check that 2 arms x 2 seeds x 600 steps fits inside max_seconds 13500.
   If latency says it cannot fit, do not submit; return the numbers so the config can be reduced and re-reviewed (new digest).
7. Parameter counts are resolved, not open. `restore_expanded_checkpoint` returns 395 parameter tensors and 73,586,059 parameters (the int8 body
   is buffers); `promote_disposable` then adds 125 tensors and 543,840,384 coefficients for 520 tensors and 617,426,443 in total (actual run
   483505606876988). The Claude child asserts the restored count; the Codex caller promotes in memory before its diagnostic. Neither is wrong.
   Details are in `ADMISSION_AND_COORDINATION.md`. Return the notebook exit JSON verbatim. Its status is UNIFIED_ACTUAL_BASELINE_COMPLETE, UNIFIED_ACTUAL_SCOPED_COMPLETE, or a
   _HOLD_<stage>_<ErrorType> value. A HOLD is a result, not a failure to hide.

## What the runs do and do not do

- Baseline: native-format exact match and response cross-entropy on a fixed 6-per-family verified panel, plus forward latency. No training.
- Scoped: trains only a detached copy of lm_head.weight on cached frozen-body hidden states, direct versus digit-atomic scratch2,
  matched steps, 2 seeds, KL anchored to the parent on native-format replay. The head is swapped in memory for evaluation and the parent
  bytes are restored. No checkpoint is written, no volume write, no secret read, no network egress.
- The child checks the parent topology (27 peers, 56 blocks, 73,586,059 parameters) and the volume inventory before and after.

## Decision rules (fixed before any run)

The scoped result is exploratory only. promotion_allowed and actual_model_claim_allowed are false in every output. A direction is called
supported only if every paired seed improves, the mean gain is at least 0.02 exact match, and native-format retention drops by at most
0.02. Otherwise it is rejected. Even a supported result needs an independent full-model run before any claim about the parent.
No receipt may be recorded as accepted for actual_model without a real numeric run id.

## Stage-2 replication (local CPU)

Entry 2ea1fd08c6607fb5754b. Run vincent.unified.stage2 for seeds 4 to 7 with the arms control, frontier and fail_cell_fresh, plus backtrack.
Frontier weighting, failure-cell weighting and backtracking stay rejected unless the paired gain is at least 2 points on every new seed
and the pooled 8-seed interval is above zero. The earlier four seeds gave frontier +1.46 mean (below the 2 point bar), fail_cell_fresh
-0.3 and +4.7 on two seeds, and backtracking +1.75 mean with seed results +11, +2, -10, +4. Those rejections are preserved.

## If you cannot submit

Say so plainly and record a blocked receipt. Do not substitute stand-in numbers for the actual parent.
