# Owner admission and native diagnostic coordination (2026-12-19)

Branch `research/vincent-unified-intelligence-20261219`. Nothing here was run on the 617M parent, and no number for the parent exists yet.
Sections 1 to 8 record the first owner admission. Sections 9 to 12 record the second authorization (registry preparation, parameter count
resolution, Codex caller, Muse coordination) and take precedence where they differ from sections 3, 5 and 6. Nothing here is a Databricks
submission and no safeguard was loosened.

## 1. Owner admission, verbatim

The owner wrote in the authoring session, in answer to the question whether the two native notebooks may be treated as admitted for
ChatGPT to submit:

> Yes. I authorize ChatGPT to independently verify, review and submit both native notebooks through Vincent General MCP V2, subject to
> existing free-CPU admission and single-job concurrency safeguards.
>
> Preserve the current curriculum run. Coordinate Claude, Codex and Gemini native diagnostics through the existing queue, reuse the
> shared baseline wherever scientifically compatible, and avoid duplicate experiments.
>
> Keep all original checkpoints immutable. Do not merge main, deploy production or promote any candidate before actual-model
> validation and independent review.

This is a chat statement, not a broker policy change. The author of this document cannot read or edit the broker policy. ChatGPT must
confirm the broker side itself (section 2, item 4).

## 2. Exactly what is admitted, and what is not

| Item | Status |
| --- | --- |
| Submitter | ChatGPT through Vincent General MCP V2. Claude never submits and has no broker tool. |
| Notebooks | The two in `EXECUTION_HANDOFF.md`, at native branch commit `11b6371320d340593e0b06bd3ea1bd15edc9ce4b`, with the one reviewed dependency `experiments/vincent_unified/unified_native_child.py`. |
| Digest binding | Admission covers those exact bytes. A later commit changes the digest and is not admitted. |
| Independent review | ChatGPT reviews and verifies for itself. Treat the offline digests in `EXECUTION_HANDOFF.md` as a pre-check only. The digest returned by `vincent_general_review_file` is authoritative. |
| Concurrency | One active native job. The curriculum run (issue 18, source `d0764275c5db06eeeedd6ddbcf9e3b32a1648f2a`) is preserved and must not be overlapped, delayed, cancelled or restarted. |
| Compute | Free CPU only. No GPU, no paid compute, no Vercel deployment. |
| Checkpoints | All originals stay immutable. Both notebooks write nothing to the volume. |
| Codex and Gemini notebooks | Not admitted by this statement. They need their own reviewed digests and standing approvals (section 4). |
| Merge, deploy, promotion | Still forbidden until actual-model validation and independent review are both complete. |

Pre-submit checks for ChatGPT, in order:

1. Read issue 18 and the lease. If any native job is active, wait. Do not queue behind it by any mechanism other than the existing controller.
2. Confirm the broker source policy roots include `notebooks/research` and `experiments/vincent_unified`, and that standing approvals exist for
   each exact reviewed digest (validate for the baseline, train for the scoped run, platform cpu, maxSeconds at most 14400).
3. If the broker still answers "Source outside authorized immutable repository scope", stop. Record a blocked receipt. Do not widen roots from here.
4. Parameter count basis: resolved (section 10). The Claude notebooks assert the count after restore, which is correct.

## 3. The four native diagnostics

| Owner | Artifact | Where | Steps | Writes | Admission today |
| --- | --- | --- | --- | --- | --- |
| Claude | `cpu_unified_actual_baseline.py` | native branch `11b63713` | 0 optimizer steps | none | Admitted by section 1 |
| Claude | `cpu_unified_actual_scoped.py` | native branch `11b63713` | 2 arms x 2 seeds x 600 steps on a detached `lm_head.weight` copy | none (parent restored in memory) | Admitted by section 1 |
| Codex | `vincent/research/codex_adaptive/native_diagnostic.py` | `research/codex-adaptive-neural-intelligence` at `e15b4187` | 0 optimizer steps, read only | none | A library. Its caller notebook now exists (section 9) and is registered, but is not admitted |
| Gemini | `notebooks/research/cpu_recursive_adaptive_617m_diagnostic.py` | `research/gemini-recursive-adaptive-intelligence` at `c72ebdc2` (tip `cb52f2e9`) | 6 AdamW steps on an adapter only | `/tmp` overlay only, parent inventory checked before and after | Not admitted. Its own Vincent-Review digest is `50391fafdd751a5c857ebf427ca68cc3da3d722517d4cb9c3b2738a480238ef6` |

## 4. No duplicated experiments

Each diagnostic answers a different question. Nothing below should be run twice, and nothing should be re-run to answer another row's question.

| Question | Owner | Not to be repeated by |
| --- | --- | --- |
| What is the parent's native-format exact match, response cross-entropy and forward latency on a fixed verified panel? | Claude baseline | Codex, Gemini |
| Does a digit-atomic scratch2 head acquire faster than a direct head when only `lm_head.weight` trains, KL anchored? | Claude scoped | Codex, Gemini |
| Do native forward, explicit reconstruction, masked top-k and token dispatch agree, and which bank swaps change the output? | Codex dispatch diagnostic | Claude, Gemini |
| Does a disabled recursive adapter match the parent bitwise, and does an adapter overlay round trip with the parent inventory unchanged? | Gemini Stage D | Claude, Codex |

Already rejected on stand-ins and not to be resubmitted as native runs without a new matched control: global projection, direct gate floor,
broad merger, frozen-head loss-only improvement (Codex Stage A), frontier weighting, failure-cell weighting, backtracking over restart,
staged curriculum, Fisher anchor, repeated failure mining, looped depth (this line, `receipts.jsonl`), recursion at 120 to 300 CPU updates (Gemini).

A repeated submission of the same digest after a terminal result is a duplicate. ChatGPT should refuse it unless the owner asks for a replication.

## 5. Shared baseline: what can be reused and what cannot

Reusable by all three lines, because it is a property of the parent and not of a metric:

1. Parent identity: 27 peers, 56 blocks, the tokenizer hash and the 16 file inventory taken before and after. One verified identity manifest from
   the first completed run can serve as the expected identity for the later ones. It must be recorded from the baseline exit JSON, not typed.
2. Restore cost and forward latency from the baseline run. These are the budgeting inputs for the scoped run (2 arms x 2 seeds x 600 steps in
   13500 s) and for the Codex and Gemini notebooks. They are estimates for other workloads, not guarantees.
3. The native-format panel (6 per family, max length 140) exact match and cross-entropy, but only for experiments that score the same panel.

Not reusable, and the reason is scientific, not administrative:

- Codex rows are next-token log probability and accuracy on its own causal prefixes. They are not exact match on the native-format panel.
- Gemini's probe is one 6-token sequence used for parity and step-0 checks. It measures no task accuracy at all.
- Therefore the baseline panel number must not be quoted as a baseline for Codex or Gemini results. Each keeps its own reference computed on the same parent.

Open item 4, parameter count basis: resolved in section 10. 73,586,059 is the count after restore, 617,426,443 the count after in memory promotion.

## 6. Serialization through the existing queue

No new scheduler, cron, daemon or lease is introduced. The protected controller on issue 18 and the broker's shared `research-cpu-v1` lease
remain the only queue owners. The ledger script `scripts/vincent_experiment_queue.py` is protected; its only change is the registry pin (section 9).
Its registry lists five handoff-only entries and zero claimable entries.

Order, one job at a time, each gated on the previous job reaching a terminal state and being reconciled:

| Step | Job | Gate to start |
| --- | --- | --- |
| 0 | Curriculum run (running) | Preserved. Nothing starts until it is terminal and reconciled |
| 1 | Claude baseline (zero steps) | Step 0 terminal. Section 2 pre-submit checks pass |
| 2 | Codex dispatch diagnostic | Caller notebook exists and is registered (section 9). Needs owner admission and a standing approval for its bundle digest. After step 1 so it can reuse the verified identity manifest |
| 3 | Gemini Stage D parity diagnostic | Registered (section 9). Needs owner admission and a standing approval for its exact digest, after a review of the points in section 9. The registry orders it after step 2 |
| 4 | Claude scoped (training) | Steps 1 to 3 terminal. Latency from step 1 shows 2 arms x 2 seeds x 600 steps fits in 13500 s. Otherwise do not submit, reduce and re-review |

Read only and zero step jobs go first because they cannot change anything and they supply the latency and identity inputs. The only training
job goes last. If step 2 or 3 is not admitted yet, steps 1 and 4 proceed without waiting for them, still one at a time, because the owner's
admission for the two Claude notebooks is already given. Wall clock upper bound for the two Claude jobs alone is 7200 s plus 13500 s plus
restore time. That is a configured limit, not a measurement.

The owner has since authorized the registry edit and the pin update, strictly on this isolated branch. It is applied in section 9. The queue still
claims nothing: the new entries are handoff only.

## 7. Returning results

1. Return each notebook exit JSON verbatim. Statuses are `UNIFIED_ACTUAL_BASELINE_COMPLETE`, `UNIFIED_ACTUAL_SCOPED_COMPLETE` or a `_HOLD_<stage>_<ErrorType>` value. A HOLD is a result.
2. Append one receipt per run to `docs/research_intelligence/unified/receipts.jsonl` on a reviewed branch, with a real numeric run id. A pending or blocked receipt is
   non terminal. An `accepted` or `rejected` actual-model receipt without a real run id is invalid.
3. A scoped result is exploratory only: `promotion_allowed` and `actual_model_claim_allowed` are false in every output. A direction is supported only if every
   paired seed improves, the mean gain is at least 0.02 exact match and native-format retention drops by at most 0.02. Even then an independent full-model run is required.
4. Negative and HOLD results are kept. Do not delete or rewrite them.
5. Do not substitute stand-in numbers for parent numbers anywhere.

## 8. Still forbidden

Merging any branch to `main`, activating the queue on `main`, deploying, enabling Vercel deployment, promoting any candidate, writing to or replacing
any original checkpoint, using a GPU or paid compute, starting a second native job, changing the protected queue script or the registry pin outside
the isolated research branch or beyond what the owner authorized, submitting anything to Databricks from this line, and editing the Codex, Gemini or Muse branches.

## 9. Registry preparation (second authorization, applied)

The owner wrote on 2026-12-19: "Authorized to prepare Codex and Gemini registry entries and update the protected registry pin, strictly on the isolated
research branch." and "Registry preparation does not authorize Databricks submission. ChatGPT will independently verify and handle admission and execution."

Applied on this branch only: `queue_registry.json` now has 5 entries (cap 8), `REGISTRY_SHA256` in `scripts/vincent_experiment_queue.py` moved from
`c6f039548f37cad6d26c6974fcde08202bf1922d2af7aa53331dd8517cffc5bb` to `02454969e3907903f41da91630f01efab28c4db5fac280ba1c4b56f71c510aa8`, and that pin line
is the only change in the script. Legacy scheduler behavior and its four legacy tests are unchanged. Two pending receipts with `run_id: null` were appended.
No entry is claimable, so the public queue still claims nothing from the registry.

| Entry | Id | After | Artifact (immutable) |
| --- | --- | --- | --- |
| `codex_native_dispatch_diagnostic` | `3ad8588218668f0d461a` | Claude baseline | branch `research/vincent-unified-native-codex-20261219`, commit `2b5aa37d8e77655fb60a5bbd876c8190bd736efe`, notebook sha256 `ef327f79c26503fe330b51ba9ac0770449909b8e19815b2c2c64dbb6ab022341`, bundle digest pre-check `e89ccf59dcaf318af2a52b1602990d8d13d1abee425806eabcdde8f8972f00b9` (notebook plus `codex_native_child.py`), 63 repository files (including the child and the vendored diagnostic) pinned by blob sha1 inside the notebook |
| `gemini_recursive_adaptive_parity_diagnostic` | `8f3804d8a056a68fa3a3` | Codex entry | branch `research/gemini-recursive-adaptive-intelligence`, commit `c72ebdc2e147b6a887465b5a464b7194a972543c`, notebook sha256 `50391fafdd751a5c857ebf427ca68cc3da3d722517d4cb9c3b2738a480238ef6`, entry only bundle digest pre-check `0f96354fda2762627cff3edb357e43d825ca026c3c16f1ac610397add0fcbb3f` |

The bundle digests were computed offline with the repository's own `reviewBundle` and are a pre-check. The digest returned by `vincent_general_review_file` is authoritative.

Codex caller (new, on the native lineage branch, built from the frozen native tip `11b63713`): `codex_native_diagnostic.py` is Codex's file vendored byte for byte
(git blob `24320c937d2036135833818b4858c5fa057a1bff`, sha256 `c643dec237fcd060c2dc520bcfe52d32c67727db580d1c31eb375604e7b0a4af`, from commit `e15b4187`) with a lock file.
The private child restores with `restore_expanded_checkpoint`, checks 395 tensors and 73,586,059 parameters, promotes in memory with `promote_disposable`, checks 520 tensors and
617,426,443 parameters, builds verified development rows from the same task panel as the Claude baseline, then calls Codex's `run_private_diagnostic` with a custody callback bound to
the pinned parent manifest and the 16 file volume inventory. Zero optimizer steps, nothing written, counts and rates only. It refuses GitHub Actions and any stand-in inventory.
Offline CI at that commit: run 50493682479, contracts success (21 caller tests plus the existing native and learning core tests), stand-in weights only, `actual_model: false`.
The Codex caller branch must not move: any later commit changes every digest above.

CI for this section, read from github-actions[bot] comments on issue 19: run 50494142177 at `7640b779b201cb6e3bf12730081f6a7b101f27da` passed contracts and reproduce (64 unittest tests when
run locally). The preceding commit `477874475ebe4c539bed16738399c36c86184dca` moved the pin one commit before the registry and failed contracts (run 50494018661); it stays in the record.

Review points for ChatGPT before admitting Gemini (nothing was changed on the Gemini branch):

1. The notebook runs six `AdamW` updates on adapter parameters in memory. It is not a zero step diagnostic. The parent inventory is compared before and after.
2. `metrics["full_parameters"] = 617426443` is a constant, not a measurement. After a plain restore the loader reports 73,586,059 (section 10).
3. The notebook imports `vincent.recursive_adaptive`, which is outside the file admission roots (`notebooks/research`, `experiments/vincent_unified`), so the entry only bundle does not bind those modules.
4. The reported Gemini review digest `50391faf...` equals the notebook's sha256. The bundle digest is a different value (table above).

## 10. Parameter count discrepancy resolved by loader semantics

Both numbers are correct and describe different stages of the same loader path.

| Stage | Tensors | Parameters | How |
| --- | --- | --- | --- |
| After `restore_expanded_checkpoint(parent)` | 395 | 73,586,059 | The 125 int8 `*_q` body weights, their scales and the float coefficient vectors are buffers, so `model.parameters()` does not count them |
| After `experiments/vincent_b/convert.py::promote_disposable` | 520 | 617,426,443 | Adds 125 FP32 tensors with 543,840,384 coefficients; scales and rope caches stay non neural |

Real evidence is the repository file `actual-step-terminal.json` (Databricks run 483505606876988, task 239662314830581, status `VINCENT_B_ACTUAL_STEP_COMPLETE`):
existing 73586059, added 543840384, added tensors 125, total 617426443, restore 3.04 s, conversion 2.54 s, one actual step 93.6 s on 4 threads.
Offline tests on the real native classes with stand-in weights show the same mechanics (int8 body as buffers, promotion adds parameters, the generic
`load_vincent_checkpoint` raises on an expanded checkpoint, production constants fail closed on a stand-in). The stand-in counts differ from the real ones and prove only the mechanism.

Consequences: the Claude baseline and scoped notebooks assert the restored count and are correct. Codex's diagnostic requires the promoted graph and the new caller promotes first.
Gemini hard codes the promoted total without promoting. A loader notebook must use `restore_expanded_checkpoint`; the generic `load_vincent_checkpoint` cannot open the parent.

## 11. Muse coordination (read only; no change to the Muse branch)

Muse branch `research/muse-cross-system-integration` (tip `62899b5b`) holds a dependency free compatibility layer, vendored copies of the Claude, Codex, Gemini and native modules,
a source lock, synthetic screens, a parked workflow and a MCP V2 artifact manifest for `notebooks/research/cpu_muse_cross_system_617m_diagnostic.py` (sha256
`c5f5181f7d3c660281f6cd81a9ff0a26e3eb301a4817e1ba6e611a766c56c678`). Decision: Muse gets no registry entry and is not scheduled.

| Muse element | Disposition |
| --- | --- |
| Public synthetic contract tests, vendored layer, source lock | Kept as compatibility evidence only. Not an actual-model result |
| Native notebook loader | Uses the generic `load_vincent_checkpoint`, which cannot open the expanded parent. Defect, to be fixed by Muse before any review |
| Parameter invariant | Sums `parameters()` and `buffers()`, over counting against 617,426,443 after a plain restore; expansion blocks and registrations fall back to defaults instead of being measured |
| Disabled feature parity and custody hashing | Duplicates Gemini Stage D parity and the 16 file inventory check already in the Claude child. Not to be repeated |
| Invocation | Needs `--checkpoint-dir` and an environment flag, while broker notebooks run argument-less with fixed volume paths |

Muse's native notebook becomes schedulable only after correction and a written statement of a question none of the other diagnostics answers.

## 12. Existing upstream diagnostic and the full non duplication map

An earlier reviewed diagnostic exists on `research/native-representation-diagnostic-20261219` (commit `9768cf19`, `notebooks/research/cpu_native_upstream_diagnostic.py`, digest prefix `2313d6e4`; its
prepare step returned HOLD_READINESS with one active job). It measures zero update upstream layer separation, tokenizer boundary, router gate and LM-head versus router gradient cosines on
Y/N pair prompts. It is not repeated by any entry here.

| Question | Owner |
| --- | --- |
| Exact match, cross entropy, latency on the verified panel | Claude baseline |
| lm_head only acquisition, scratch2 versus direct | Claude scoped |
| Bank dispatch agreement and counterfactual bank swaps | Codex caller |
| Disabled adapter parity, step zero parity, overlay round trip | Gemini Stage D |
| Upstream layer separation, router gate, gradient cosines | Existing upstream diagnostic (`9768cf19`) |
| Source compatibility of the four lines | Muse (synthetic, public CI only) |
