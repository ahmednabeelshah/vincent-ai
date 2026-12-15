# V10 independent root-cause audit

Audit branch **dev/codex-v10-root-cause-audit**, based on the exact [CPU recovery commit e2fb991](https://github.com/ahmednabeelshah/vincent-ai/commit/e2fb99124df80d7e1f564031101f382a9de1d867), one commit after [training b700679](https://github.com/ahmednabeelshah/vincent-ai/commit/b7006799d2ff00c1ef1abcc68debd0bcb98eca97). The audited training and evaluation source files are unchanged on this branch.

## What the evidence establishes

| Evidence | Result |
| --- | --- |
| V9B provider receipt, run 751481939634951 | 27 peers, 56 blocks, 256 steps. Item-for-item parity with V7 on fixed 176. Scanner 8/20. Transfer diagnostic 0/24. |
| V10 training receipt, run 486702915634907 | Resumed from 128 to 1,024 steps. Candidate manifest **482adcf4a2c7d661bea4b181df4b62d0df9288f9cffd938bd182b5c6335e3566**, private copy 839,101,659 bytes, exact short-probe reload. |
| V10 evaluation receipt, run 24405354338342 | Provider SUCCESS, notebook **V10_STAGE_PAUSED** at **ablate-blocks-0004**, 267 saved stage records, quality acceptance false in the pause report. This execution receipt omits the fixed/fresh scores. |
| Scores supplied for this audit | Fixed V7 **12/176** → V10 **1/176**. Scanner **8/20** → **1/20**. V10 fresh **1/168**. The cache profile independently checks coverage, scores and decoding artifacts when run against the private volume. |

Sources [V9B provider receipt](https://github.com/ahmednabeelshah/vincent-ai/blob/e2fb99124df80d7e1f564031101f382a9de1d867/vincent/neural_fusion/V9B_RECOVERY_LIVE_RECEIPT.json), [V10 training receipt](https://github.com/ahmednabeelshah/vincent-ai/blob/dev/neural-fusion/vincent/neural_fusion/V10_CONTINUATION_SLOT2_LIVE_RECEIPT.json), [V10 evaluation pause receipt](https://github.com/ahmednabeelshah/vincent-ai/blob/dev/neural-fusion/vincent/neural_fusion/V10_EVALUATION_SLOT1_LIVE_RECEIPT.json).

The reported fixed scores show a severe regression on the evaluated behavior. The paired item changes, free generation versus teacher-forced gap, and the causal contribution of individual interventions require the private artifacts. Fresh tasks are locally generated, screened for exact prompts and 8-grams, and lack independent external validation. V7 and V9B start near the benchmark floor. The scanner's 11/20 majority comparator makes clear how little usable skill the 8/20 baseline demonstrated. The **1/168** alone cannot measure forgetting because it lacks a paired predecessor result.

## Confirmed code defects and limitations

| Area | Verified finding | Scope |
| --- | --- | --- |
| Evaluation labels | V10 passes its outputs into the V8-era scorer and consumes **v8_correct**, **v8_parsed** and **v8_reply_sha256**. V7's reference data and V10's generated outputs are passed into that scorer. The audit labels the latter **candidate_correct**. | Reporting defect. The key name cannot explain wrong generated answers. |
| Parser inconsistency | Fixed scoring requires exactly one anchored numeric **ANSWER:** match and compares Decimals. Fresh scoring accepts the last matching substring, normalizes a trailing period/case/spaces, and compares strings. A reply with two matching lines can fail fixed and pass fresh. The fixed regex counts matching numeric lines, so malformed extra answer lines can also escape its ambiguity check. | Confirmed sensitivity. Aggregate impact requires cache data. Original and alternate counts stay separate. |
| CPU recovery | The overlay reserves all predecessor fresh-output keys for the GPU cache and raises on a missing GPU key before it can produce CPU evidence. Missing required records can prevent recovery even though a verified checkpoint exists. Recorded GPU pause is consistent with intact and predecessor work having reached the ablation stage. | Conditional recovery defect. No missing key or provider error from this defect has been established for run 74001960338856. |
| Restoration check | Original CPU/GPU recovery checks a correctness vector after restoring gains. Two distinct wrong generations can satisfy the check. Exact CPU/GPU parity is independently required for the original fresh intact candidate before mixing evidence, a separate check. | The diagnostic compares full logits after every intervention and reports sampled token/text parity separately. |
| Operand supervision | **encode_curriculum_row** assigns offsets from prefix-token counts. BPE merges revise prior tokenization, and the first byte of a merged token can leave its trailing bytes attached to the following token's estimated span. A merged **12** can tag the following space as operand 1. In addition, four-operand PnL and compose3 rows have only three auxiliary operand slots, so operand 4 receives no positive tag. | Confirmed encoding failure on a fixture and confirmed label coverage gap in source. Historical frequency and impact remain unmeasured. |
| Routing telemetry and loss | **router_entropy** always uses dense softmax, while the model uses sigmoid for a single peer and can use renormalized top-k. Its historical probes use a short random input or the first training batch, and it reduces per-layer patterns to two aggregates. The router balance term averages across all positions, including batch padding. Assistant CE and replay KL mask those positions. Training history logs CE, KL, operand/operation auxiliary loss and composite loss before the separate **0.01 × router_aux** term. | Confirmed measurement gaps and objective sensitivity to padding. No measured collapse, interference or material pad effect yet. |
| Claimed alignment | The anchor fitting helper exists. The executed notebook directly loads V9B and enters V10 joint optimization without invoking it. | V10 tests adaptation of inherited interfaces. This run cannot validate paired-anchor alignment. |

Source anchors [training call and input identity](https://github.com/ahmednabeelshah/vincent-ai/blob/b7006799d2ff00c1ef1abcc68debd0bcb98eca97/notebooks/51_vincent_v10_resumable.py#L133), [optimizer and loss loop](https://github.com/ahmednabeelshah/vincent-ai/blob/b7006799d2ff00c1ef1abcc68debd0bcb98eca97/vincent/neural_fusion/v10_joint.py#L186), [original fixed scorer](https://github.com/ahmednabeelshah/vincent-ai/blob/b7006799d2ff00c1ef1abcc68debd0bcb98eca97/vincent/neural_fusion/v8_progressive.py#L193), [original fresh scorer](https://github.com/ahmednabeelshah/vincent-ai/blob/b7006799d2ff00c1ef1abcc68debd0bcb98eca97/vincent/neural_fusion/v10_fresh_eval.py#L245), [CPU recovery overlay](https://github.com/ahmednabeelshah/vincent-ai/blob/e2fb99124df80d7e1f564031101f382a9de1d867/vincent/neural_fusion/v10_cpu_recovery.py#L19).

## V9B versus V10

| Setting | V9B recovery | Executed V10 |
| --- | --- | --- |
| Starting model and teacher | V9 expansion evolved from the V7–V9 chain, V7 teacher | V9B candidate parent (27 peers and 56 blocks), frozen V7 teacher (27 peers and 29 blocks). Same V9B student structure expected. |
| Training schedule | 256 steps, five rows per step. One replay row per source, two generated rows and one reasoning trace. | 1,024 steps, eight rows per step. Two pooled replay draws and six curriculum draws, both with replacement. |
| LR and optimization | AdamW default weight decay, nominal 2e-6 peak with KL-dependent backoff, recorded final 2e-7 | AdamW zero weight decay. 2e-5 trunk and 3e-4 bridges/gains/aux, 32-step linear warmup, cosine to approximately 10% of peak, global clip 1.0. Embed, untied head and router are trainable at trunk rate. The bridge grouping is name-based, and other trainable peer tensors such as a separate latent **kv_norm** fall into the trunk bucket. |
| Objective | Next-token CE and native router balance, aggregate per-peer gain RMS dispersion, 0.35 numeric-token CE, 4.0 V7 KL on every supervised row | Joint CE weighted per assistant token, 0.5 V7 KL only on replay assistant tokens at temperature 2, 0.3 operation/operand heads, native router balance at 0.01. Removed the explicit digit objective and gain-dispersion term. The joint loop shifts causal targets once. Source experts stored as buffers have no optimizer gradients. |
| Data exposure | 512 registered presentations and 768 generated presentations. 256 reasoning traces use two templates. | 2,048 registered presentations and 6,144 synthetic presentations. The 8,192-row curriculum has 11 operations. Presentation counts include repeats. Pooled replay no longer guarantees one row from each source per step. CE gives long completions more token weight. |
| Coverage | Same 29 registered datasets, zero external admissions in the V9B receipt | Registered replay from the two approved source kinds plus synthetic arithmetic and trading traces. Logic, code, language and scanner behavior lack comparable explicit V10 curriculum coverage. |

Sources [V9B objective and schedule](https://github.com/ahmednabeelshah/vincent-ai/blob/b7006799d2ff00c1ef1abcc68debd0bcb98eca97/vincent/neural_fusion/v9_retention.py#L51), [V10 parameter groups and objective](https://github.com/ahmednabeelshah/vincent-ai/blob/b7006799d2ff00c1ef1abcc68debd0bcb98eca97/vincent/neural_fusion/v10_fusion.py#L279), [V10 curriculum](https://github.com/ahmednabeelshah/vincent-ai/blob/b7006799d2ff00c1ef1abcc68debd0bcb98eca97/vincent/neural_fusion/v10_curriculum.py#L28).

The 0.5 versus 4.0 coefficient comparison concerns the scalar multipliers. Effective protection also depends on supervised token selection, gradients and parameter sensitivity. Higher V10 learning rates and four times as many updates increase the opportunity for drift. Actual tensor drift and historical per-component gradients require evidence. The stage history does not preserve per-step gradients or the amount of clipping.

## Ranked root-cause hypotheses

1. **Retention and objective imbalance.** The scope and weight of KL fell, the trunk and untied output head trained at a higher rate, and synthetic rows dominated presentations. Replay samples registered rows but provides no guarantee of protection on the V7-correct scanner examples or their prompt families. Compare replay and curriculum CE gradients with the actual V7 teacher KL. Compare exact historical draw/token counts and source balance. Restore V9B output head, embedding and trunk independently. Recovery on V7-correct probes with stable CPU decode would support localized behavioral forgetting.
2. **Bridge or gain interference.** Inherited interfaces received up to 3e-4, their gains no longer had the V9B dispersion penalty, and no new anchor fit ran. Quantify weight drift by layer/parameter group. Restore V9B bridge/gain tensors or silence expansion, then test individual high-gate peers and the joint drop. A joint benefit larger than the sum of individual benefits is a candidate interference signal. Confirm it on held-out paired outcomes. A logit change alone measures functional sensitivity.
3. **Narrow synthetic supervision and noisy operand tags.** Arithmetic trace fluency can improve without scanner retention, broader reasoning, or exact answer formatting. Audit actual presentation-weighted distributions, arithmetic targets, template concentration and real BPE label errors. Compare restored teacher-forced target likelihood and free generation. Correct byte offsets and operand capacity before treating the auxiliary weight as a useful control.
4. **Router concentration or dilution.** The dense architecture can dilute individual peers. A collapsed router can also starve branches of useful gradients. Historical summaries cannot discriminate. Compare per-layer entropy, mean gates and top-one share on the same labeled positions for V9B and V10. Distinguish restoring router weights from uniform routing and from removing branch residuals. Both high and low entropy can coexist with low utility.
5. **Output format, checkpoint or backend mismatch.** The immutable candidate passed byte-copy checks and an exact eight-random-token forward reload. Reload also generated a short **Margin?** probe without a parity requirement for that generation. There is no direct evidence of corrupt checkpoint bytes, token-ID remapping or a bad head shape. Verify full manifest/shard/index, tokenizer fingerprint, dimensions, untied head, tensor finiteness, integer buffers and snapshot-to-candidate equality. Compare identical prompts, exact batched/unbatched token IDs, stop behavior, parser sensitivity and sampled CPU/GPU token parity. Strong teacher-forced recovery with persistent exact-match failure would support a decoder/format mechanism. Mixed-backend quality conclusions require the original acceptance protocol.

## Bounded diagnostic notebook

Each invocation is CPU-only, one task, at most four Torch intra-op threads, 900-second cooperative budget with a 30-second reserve, and provider timeouts of 1,050 seconds for the task and 1,080 seconds for the run. Cooperative deadline checks cannot interrupt a single ongoing forward or file read. The provider timeout caps those operations. The diagnostic reads existing artifacts and emits aggregate JSON through notebook output. Interventions affect only memory and revert on exceptions. **DIAGNOSTICS_PAUSED** reports completed results so far and the stopping stage. Probe slices and token caps limit work. The notebook preserves the existing quality gates and never treats a diagnostic result as acceptance.

| Profile | Evidence requested |
| --- | --- |
| **cache**, start here | Original GPU cache ordering, available fixed/fresh coverage, paired V7 regressions, **V10** metric labels, parser sensitivity, existing ablation restore parity for available items. No model initialization. |
| **data** | Reconstruct the historical 1,024-step RNG draw schedule from the pinned pools. Count actual replay/curriculum presentations, distinct rows, supervised token fractions via group totals, within-step source representation, operand offset discrepancies and arithmetic/template quality. |
| **snapshot** | Read the final checksummed training snapshot with CPU **weights_only**. Check optimizer state coverage/final rates, objective-history fields and exact trained tensors against the strict checkpoint reload. |
| **restore** | Strictly load V9B and V10. Compare tensor schemas, relative drift, integer buffer hashes and parameter counts. Test in-memory restoration of untied head, embedding, final norm, trunk, routers, bridges and gains. Test no expansion, no peer residuals and uniform dense routing. Evaluate the same eight fixed items plus one sampled item per cached fresh family using teacher-forced answer likelihood, accuracy, early stop probability and exact reversion. |
| **layers** | Target one layer index per run. Restore the full layer, its shared trunk, its router and its peer parameter subset independently. Start at layer 0 and repeat for the other layers reported by **restore**. |
| **peers** | Target one layer index per run. Zero the leading one and two peers by measured gate mass independently and jointly, then all expansions or all peer contributions in that layer. Use the same diagnostic slice and intact control. |
| **decode** | Four fixed items split between V7-correct and V7-incorrect scanner prompts. Compare intact CPU V9B/V10 and selected restoration variants under exact greedy decoding, 64 tokens max, original fixed parsing, stop counts, a sampled batched/unbatched check, and sampled intact CPU/GPU token parity. |
| **gradients** | Four real encoded rows, two replay sources and two curriculum operations, max 192 input tokens per row. Read-only autograd at V10 with a V7 teacher. Compare component gradient L2 norms and cosine against the replay part of joint CE on representative tensors. Compare the historical router loss with the same loss after excluding padding. Verify KL support. The auxiliary head uses deterministic fresh initialization, so that component is a proxy for possible gradient flow. |

Interpret restoration gains relative to intact V10 on identical items and check them against intact V9B. One-layer swaps mix interfaces from two separately trained states. Preserve a negative control and the exact reversion check. The sample is diagnostic and enriched for known V7 behavior. Confirm any apparent recovery on a larger held-out set before changing training, the checkpoint or production.

## Termux with the saved OAuth profile

Run after checking the original CPU recovery and confirming access to the original Vincent Free Edition workspace. The wrapper queries run **74001960338856**, requires a terminal state under the original CPU job, and never edits its job settings. Inspect the recovery task output before spending a new slot. Use the verified CI source commit as the fourth argument for an immutable submission. Each commit, profile and layer has a stable idempotency key. Use one diagnostic at a time.

From Termux, enter the same Debian shell used for the original OAuth login.

~~~sh
proot-distro login debian --bind "$PREFIX/bin/databricks:/usr/local/bin/databricks"
~~~

In Debian, from a checkout of the audit branch, inspect the one-time request first. The command below pins the CI-tested executable revision.

~~~sh
export DATABRICKS_AUTH_STORAGE=plaintext
databricks jobs get-run 74001960338856 --profile vincent-secondary
bash scripts/submit_v10_diagnostics.sh --plan cache 0 01dcdcfcb7b77934934859453caf736f542ee04e
bash scripts/submit_v10_diagnostics.sh --submit cache 0 01dcdcfcb7b77934934859453caf736f542ee04e
~~~

Then use **databricks jobs get-run RUN_ID --profile vincent-secondary** and **databricks jobs get-run-output TASK_RUN_ID --profile vincent-secondary**. Use the task's run ID from the parent response. The provider installs the declared serverless dependencies ahead of notebook execution. The original owner's serverless dependency retry and this new environment resolution are separate. [Repository OAuth route](https://github.com/ahmednabeelshah/vincent-ai/blob/dev/neural-fusion/docs/TERMUX_DATABRICKS_RECOVERY.md) · [Databricks CLI reference](https://docs.databricks.com/aws/en/dev-tools/cli/reference/jobs-commands) · [Jobs request reference](https://docs.databricks.com/api/workspace/jobs/submit).

## Corrective actions after diagnostics

- Correct versioned metric names additively and bind each outcome to model manifest, panel and backend. Test parser behavior and exact token/logit restore before changing scoring policy. Use separate CPU caches with explicit missing coverage and strict provenance if recovery needs to generate missing items.
- Fix operand offsets with final-token byte spans and support four supervised operands. Add tests for merged digits, operator semantics and role boundaries. Mask padding in router balance and log the actual routing distribution, both tasks' token losses, KL, component gradient norms and clipping.
- If restoration localizes damage, use that component as the first controlled change in a separately authorized future run. Calibrate registered replay by source, task family and assistant token mass. Test head/router freezes, lower trunk and bridge rates, explicit replay weight, and useful peer behavior one change at a time under pinned V9B/V7 retention and scanner gates.
- If checkpoint equality or decode parity fails, investigate the loader/backend with the same prompt IDs before assigning weight to training hypotheses. Keep quality acceptance false while full evaluation is unresolved.

GitHub CI passed **18 tests** on executable revision **01dcdcfcb7b77934934859453caf736f542ee04e**, including 15 audit tests and 3 existing CPU recovery tests. The tests use synthetic checkpoints and verify the original source fingerprint. [GitHub Actions run 49506281473](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49506281473). Real checkpoint ablation, training-history inspection, replay measurement and aggregate score re-read require the private Databricks volume. This audit does not launch a provider run.
