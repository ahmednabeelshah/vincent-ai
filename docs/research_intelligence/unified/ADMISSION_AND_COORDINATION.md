# Owner admission and native diagnostic coordination (2026-12-19)

Branch `research/vincent-unified-intelligence-20261219`. Documentation only. Nothing here was run on the 617M parent, and no
number for the parent exists yet. This file changes no safeguard, no registry entry, no pin and no queue script.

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
4. Reconcile the parameter count basis before the first submit (section 5, item 4). A mismatch makes the notebook end in a HOLD, which is a
   safe outcome but wastes a lease slot.

## 3. The four native diagnostics

| Owner | Artifact | Where | Steps | Writes | Admission today |
| --- | --- | --- | --- | --- | --- |
| Claude | `cpu_unified_actual_baseline.py` | native branch `11b63713` | 0 optimizer steps | none | Admitted by section 1 |
| Claude | `cpu_unified_actual_scoped.py` | native branch `11b63713` | 2 arms x 2 seeds x 600 steps on a detached `lm_head.weight` copy | none (parent restored in memory) | Admitted by section 1 |
| Codex | `vincent/research/codex_adaptive/native_diagnostic.py` | `research/codex-adaptive-neural-intelligence` at `e15b4187` | 0 optimizer steps, read only | none | Not admitted. It is a library, not a notebook: a loader notebook that supplies `load_admitted_model`, rows, custody check and expected identity does not exist yet |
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

Open item 4, parameter count basis: this line's child asserts `sum(p.numel() for p in model.parameters()) == 73586059` after
`restore_expanded_checkpoint`, matching the existing `verification/` scripts on the lab lineage. Codex's diagnostic asserts 617426443 parameters
and 520 tensors. The repository's `actual-step-terminal.json` lists 73,586,059 as existing and 617,426,443 as total after conversion, so the two
numbers may describe different objects (the registered tensors versus the expanded coefficient count). ChatGPT should compare what the loader
returns against both assertions before the first submit. If this line's assertion is the wrong basis, the baseline ends in
`UNIFIED_ACTUAL_BASELINE_HOLD_*` at the topology check, which is fail closed and harmless, and a corrected notebook needs a new digest and a new review.

## 6. Serialization through the existing queue

No new scheduler, cron, daemon or lease is introduced. The protected controller on issue 18 and the broker's shared `research-cpu-v1` lease
remain the only queue owners. The ledger script `scripts/vincent_experiment_queue.py` is protected and unchanged. Its registry still lists three
handoff-only entries and zero claimable entries.

Order, one job at a time, each gated on the previous job reaching a terminal state and being reconciled:

| Step | Job | Gate to start |
| --- | --- | --- |
| 0 | Curriculum run (running) | Preserved. Nothing starts until it is terminal and reconciled |
| 1 | Claude baseline (zero steps) | Step 0 terminal. Section 2 pre-submit checks pass |
| 2 | Codex dispatch diagnostic | Needs a reviewed caller notebook, owner admission and standing approval. After step 1 so it can reuse the verified identity manifest |
| 3 | Gemini Stage D parity diagnostic | Needs owner admission and a standing approval for digest `50391faf...`. Order relative to step 2 is free, smaller first |
| 4 | Claude scoped (training) | Steps 1 to 3 terminal. Latency from step 1 shows 2 arms x 2 seeds x 600 steps fits in 13500 s. Otherwise do not submit, reduce and re-review |

Read only and zero step jobs go first because they cannot change anything and they supply the latency and identity inputs. The only training
job goes last. If step 2 or 3 is not admitted yet, steps 1 and 4 proceed without waiting for them, still one at a time, because the owner's
admission for the two Claude notebooks is already given. Wall clock upper bound for the two Claude jobs alone is 7200 s plus 13500 s plus
restore time. That is a configured limit, not a measurement.

To make Codex and Gemini entries claimable ledger items the registry would need three additional entries. That needs a registry edit and a new pin in the
protected script, which needs separate owner authorization. Proposed, not applied: `codex_native_dispatch_diagnostic` (after the Claude baseline),
`gemini_recursive_adaptive_parity_diagnostic` (after the Claude baseline), both with venue `databricks_private_cpu` and rule "every identity and parity
check passes, otherwise record the failing stage". Ids would come from `Hypothesis.experiment_id` through `vincent.unified.queue_bridge`.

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
any original checkpoint, using a GPU or paid compute, starting a second native job, changing the protected queue script or the registry pin without new
owner authorization, and editing the Codex or Gemini branches.
