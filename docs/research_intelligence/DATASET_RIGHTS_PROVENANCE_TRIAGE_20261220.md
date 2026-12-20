# Dataset rights/provenance triage — 2026-12-20

## Scope and decision boundary

Source of truth: `vincent/neural_fusion/frontier_dataset_registry.json` (29 unique entries) and `vincent/neural_fusion/dataset_evidence_receipt_2026-12-13.json` (pinned-card evidence snapshot). This is a review of existing evidence, not a fresh upstream legal opinion. No dataset payloads were downloaded, no rows were inspected, no training or evaluation split was created, and no admission signatures were issued.

**Decision: 0/29 admitted.** The existing evidence receipt is metadata/card-level evidence only. A pinned card, public repository, declared license, publisher identity, or dataset name does not establish rights in upstream model-generated traces, redistribution rights, commercial training permission, privacy/security clearance, benchmark contamination, or row-level suitability. The signed evidence schema requires independent owner/evaluator reviewers and a trusted external signature verifier. The current trust root and signing authority are not connected.

## Inventory

| Existing triage | Count | Decision |
|---|---:|---|
| `REVIEW_UPSTREAM_RIGHTS` | 16 | Hold pending source-by-source upstream rights, teacher/output provenance and commercial-training review |
| `HOLD_CUSTOM_OR_MIXED_TERMS` | 7 | Hold; obtain itemized licenses and rights for every component/source |
| `HOLD_LICENSE_MISSING` | 3 | Hold; no verified usable license |
| `HOLD_UNAVAILABLE` | 1 | Hold; no pinned accessible source |
| `HOLD_ACCESS` | 1 | Hold; gated/access rights unresolved |
| `HOLD_NONCOMMERCIAL` | 1 | Exclude from commercial training unless explicit rights change |
| **Total** | **29** | **0 admitted** |

## Per-dataset decisions

### Hold — upstream rights review (16)

All have prior pinned card evidence, but it does not resolve upstream rights or provenance:

1. `Manusagents/GPT-5.5-Gemini-3.1-Pro-Grok-4-Claude-Fable-5-Mythos-5-Qwen-3.7-Max-and-more-Distillation-Dataset`
2. `open-thoughts/OpenThoughts3-1.2M`
3. `nvidia/OpenMathReasoning`
4. `nvidia/OpenCodeReasoning`
5. `nvidia/Llama-Nemotron-Post-Training-Dataset`
6. `open-r1/OpenR1-Math-220k`
7. `nvidia/Nemotron-Post-Training-Dataset-v1`
8. `open-r1/OpenR1-Math-Raw`
9. `Jackrong/Agent-SWE-Traces-Qwen3.8-Flash`
10. `MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x`
11. `GenueAI/Matrix2-FineTune`
12. `GenueAI/Matrix2-Pretrain-25k`
13. `greghavens/glm-5.2-coding-and-debugging-traces`
14. `greghavens/kimi-k3-coding-and-debugging-traces`
15. `greghavens/fable-5-coding-and-debugging-traces`
16. `PrimeIntellect/NuminaMath-QwQ-CoT-5M`

### Hold — custom/mixed terms (7)

1. `r0b0tlab/qwen3.8-max-glm5.2-kimi-k3-distillation`
2. `Manusagents/Omni-Frontier-Distillation-SFT-Cyber-security-Coding-dataset-collection-v2`
3. `SHSLabs/Omni-Frontier-Distillation-SFT-Cyber-Coding-Med-dataset-collection`
4. `Jackrong/DeepSeek-V4.1-Flash-Nemotron-Competitive-Coding-Distill`
5. `Jackrong/Qwen3.8-Flash-Next-Distill`
6. `xtools-at/Gemini-4-Hydrogen-Finance-2350x`
7. `Avtrkrb/combined-reasoning-opus-4.6-opus-4.7-kimi-k2.5-kimi-k2.6-glm-5.1`

### Hold — license missing (3)

1. `attentionAllYouNeed/Vibe-Coding-Claude-Fable-5` — card unavailable in prior receipt; no verified license.
2. `open-r1/Mixture-of-Thoughts` — prior triage reports license missing.
3. `TeichAI/deepseek-v3.2-speciale-openr1-math-3k` — prior triage reports license missing.

### Hold — unavailable/access/noncommercial (3)

1. `RESMP-DEV/Fable-GPT-5.5-Distillation-Traces` — `NO_PINNED_ACCESS`; no immutable revision evidence.
2. `TheFinAI/Fino1_Reasoning_Path_FinQA_v2` — `HOLD_ACCESS`; gated access and upstream sources/terms need resolution.
3. `TheFinAI/FinCoT` — `HOLD_NONCOMMERCIAL`; existing card notes CC BY-NC-SA 4.0 and upstream GPT-4o traces. Not eligible for commercial training absent an explicit rights grant.

## Required admission evidence

For each dataset and each intended phase, independently establish:

- Exact immutable revision, complete shard/file inventory, source URLs and SHA-256 evidence.
- License text, terms of service, access grant, commercial-training rights and redistribution/derivative restrictions.
- Full upstream source/teacher provenance and permission for every included component; community labels are not proof of teacher origin.
- Content integrity, schema, privacy, sensitive-data, security and malware review.
- Deduplication and contamination review against protected acceptance/evaluation sets, with row-level verifier readiness.
- Training and evaluation suitability, domain scope, phase-specific acceptance and retention policy.
- Two independent reviewers (owner and evaluator roles) and fresh Ed25519 signatures rooted in a separately provisioned trusted authority.

Until the evidence verifier, external trust root and authoritative signed registry are live, no evidence envelope can be treated as admitted. Do not use test-only keys or the offline test verifier.

## Next actions that are safe now

1. Keep all 29 quarantined and excluded from every training/evaluation loader.
2. Ask dataset publishers/rightsholders for written upstream provenance and commercial-training grants, starting with the 16 upstream-rights holds.
3. For the seven mixed/custom datasets, obtain component-by-component rights schedules; do not assume the top-level card license covers all sources.
4. Keep the three license/access blockers excluded until resolved.
5. Once independent authority exists, create immutable per-dataset evidence envelopes and have the separate owner/evaluator sign them. Then admit only the specific rows/splits/phase supported by the evidence.

No admission or training permission is implied by this report.


## Individual public-card checks — 2026-12-20

This follow-up checks the currently visible publisher cards/README material for each entry where a matching public result was found. It is **metadata and provenance triage**, not a legal opinion, a verified immutable-revision audit, or an admission. Card license fields do not override component licenses, model-provider terms, upstream source rights, privacy restrictions or access conditions. No payloads were downloaded.

| Registry entry | Publicly visible evidence checked | Remaining rights/provenance blocker | Disposition |
|---|---|---|---|
| Manusagents/GPT-5.5-Gemini-3.1-Pro-Grok-4-Claude-Fable-5-Mythos-5-Qwen-3.7-Max-and-more-Distillation-Dataset | [Card](https://huggingface.co/datasets/Manusagents/GPT-5.5-Gemini-3.1-Pro-Grok-4-Claude-Fable-5-Mythos-5-Qwen-3.7-Max-and-more-Distillation-Dataset) declares MIT; its README says component datasets retain their original licenses and names heterogeneous upstream sources including AGPL-3.0 and CC BY-SA. | Need per-row source_dataset/license mapping, upstream grants and model-output terms. The aggregate MIT label cannot relicense upstream rows. | HOLD — mixed upstream rights |
| open-thoughts/OpenThoughts3-1.2M | [Card](https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M) declares Apache-2.0; 1.2M-row training corpus. | Need exact pinned revision, source composition and upstream data/trace rights; card alone does not prove every component. | REVIEW — candidate for owner packet only |
| nvidia/OpenMathReasoning | [Card](https://huggingface.co/datasets/nvidia/OpenMathReasoning) declares CC BY 4.0. | Need source provenance, source-level rights and immutable revision/file inventory; attribution obligations must be preserved. | REVIEW — candidate for owner packet only |
| nvidia/OpenCodeReasoning | [README](https://huggingface.co/datasets/nvidia/OpenCodeReasoning/blob/main/README.md) declares CC BY 4.0 and explicitly assigns users responsibility for checking each selected source dataset's license; rows expose source/license fields. | Must filter and validate row-level source/license fields and upstream code/problem rights; aggregate license is not enough. | HOLD — per-row license mapping required |
| nvidia/Llama-Nemotron-Post-Training-Dataset | [README](https://huggingface.co/datasets/nvidia/Llama-Nemotron-Post-Training-Dataset/blob/main/README.md) says predominantly CC BY 4.0 but includes ODC-BY and CC BY-SA subsets; also identifies Llama model license obligations when using the dataset to improve a model. | Need row-level license/source map and a separate Llama license assessment for intended distribution/use. | HOLD — mixed terms and model-license review |
| nvidia/Nemotron-Post-Training-Dataset-v1 | [Card](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v1) declares CC BY 4.0. | Need source/teacher provenance, source dataset rights, immutable revision and attribution controls. | REVIEW — candidate for owner packet only |
| open-r1/OpenR1-Math-220k | [Card](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k) declares Apache-2.0. | Need full source lineage, generated-trace teacher terms, immutable revision and provenance of source problems. | REVIEW — candidate for owner packet only |
| open-r1/OpenR1-Math-Raw | [README](https://huggingface.co/datasets/open-r1/OpenR1-Math-Raw/blob/main/README.md) declares Apache-2.0; says 516k problems are sourced from AI-MO/NuminaMath-1.5 and reasoning traces are generated by DeepSeek R1. | Need NuminaMath upstream terms and applicable DeepSeek model/service terms, plus immutable revision and exact source inventory. | REVIEW — candidate for owner packet only |
| Jackrong/Agent-SWE-Traces-Qwen3.8-Flash | [Card](https://huggingface.co/datasets/Jackrong/Agent-SWE-Traces-Qwen3.8-Flash) declares CC BY 4.0; says it adapts NVIDIA Open-SWE-Traces v2.0 at a named revision and preserves per-trajectory upstream license metadata. | Need validate the claimed source revision, complete row-level license metadata and code-repository rights for each trace. | HOLD — upstream row rights |
| Jackrong/DeepSeek-V4.1-Flash-Nemotron-Competitive-Coding-Distill | [Card/tree](https://huggingface.co/datasets/Jackrong/DeepSeek-V4.1-Flash-Nemotron-Competitive-Coding-Distill/tree/main) declares CC BY-SA 4.0. | Share-alike obligations and source problem/code rights need compatibility review against intended model and derivative distribution. | HOLD — share-alike/source rights |
| Jackrong/Qwen3.8-Flash-Next-Distill | [Card](https://huggingface.co/datasets/Jackrong/Qwen3.8-Flash-Next-Distill) lists mixed upstream licenses (Apache-2.0, CC BY 4.0, ODC-BY, MIT) and names NVIDIA Nemotron, OpenCodeReasoning and a Jackrong dataset as sources; it says teacher outputs are Qwen3.8-Flash-Next. | Need per-row license mapping, upstream dataset revisions/rights and applicable Qwen terms. | HOLD — mixed upstream rights |
| xtools-at/Gemini-4-Hydrogen-Finance-2350x | [Card](https://huggingface.co/datasets/xtools-at/Gemini-4-Hydrogen-Finance-2350x) states traces are synthetic and expressly warns that Gemini terms may independently restrict use/redistribution. | Need exact license text and applicable Google Gemini terms/permission for commercial model training and redistribution. | HOLD — teacher terms |
| GenueAI/Matrix2-FineTune | [Card](https://huggingface.co/datasets/GenueAI/Matrix2-FineTune) declares Apache-2.0 but identifies three source datasets (Spakie/DeepSeek-V4-Pro-distilled, trjxter/Kimi-K2.6-Reasoning-3300x-WandB, WithinUsAI/Qwen3.7_Max_Thinking_dataset_5K). | Need itemized source licenses and DeepSeek/Kimi/Qwen teacher terms; aggregate Apache label does not clear components. | HOLD — mixed upstream rights |
| GenueAI/Matrix2-Pretrain-25k | [Card](https://huggingface.co/datasets/GenueAI/Matrix2-Pretrain-25k/tree/main) declares Apache-2.0. | Need source/teacher provenance, upstream rights and immutable file/revision manifest. | REVIEW — candidate for owner packet only |
| greghavens/glm-5.2-coding-and-debugging-traces | [README](https://huggingface.co/datasets/greghavens/glm-5.2-coding-and-debugging-traces/blob/main/README.md) declares CC BY 4.0 and describes GLM 5.2-generated traces, deterministic verification and Codex acceptance review. | Need verify teacher-service terms, task/repository source rights, data-subject/privacy review and pinned revision. | REVIEW — candidate for owner packet only |
| greghavens/kimi-k3-coding-and-debugging-traces | [Card/README](https://huggingface.co/datasets/greghavens/kimi-k3-coding-and-debugging-traces/blob/main/README.md) declares CC BY 4.0. | Need inspect complete README and manifest, validate teacher/provider terms and underlying task/repository rights. | HOLD — provenance packet incomplete |
| greghavens/fable-5-coding-and-debugging-traces | [README](https://huggingface.co/datasets/greghavens/fable-5-coding-and-debugging-traces) declares CC BY 4.0 and says Claude Fable 5 generated traces, with deterministic filtering and Codex acceptance review. | Need verify Anthropic service terms, underlying repository/task rights, and privacy/security review. | REVIEW — candidate for owner packet only |
| r0b0tlab/qwen3.8-max-glm5.2-kimi-k3-distillation | [LICENSE](https://huggingface.co/datasets/r0b0tlab/qwen3.8-max-glm5.2-kimi-k3-distillation/blame/main/LICENSE) labels the package `other` and explicitly describes heterogeneous upstream licenses, attribution, share-alike, noncommercial and teacher-service terms. | Component-level terms are unresolved and cannot be collapsed to a single permissive license. | HOLD — mixed/custom terms |
| TheFinAI/FinCoT | Existing registry note identifies CC BY-NC-SA 4.0 and GPT-4o traces; [card](https://huggingface.co/datasets/TheFinAI/FinCoT) must be rechecked against current immutable revision. | Noncommercial restriction and upstream teacher terms block commercial training absent a specific written grant. | HOLD — noncommercial |
| PrimeIntellect/NuminaMath-QwQ-CoT-5M | [Card](https://huggingface.co/datasets/PrimeIntellect/NuminaMath-QwQ-CoT-5M) declares MIT. | Need source problem rights and QwQ teacher/output provenance and terms; card label alone does not clear those sources. | REVIEW — candidate for owner packet only |

The following entries did not receive a sufficiently reliable current source-level public-card verification in this pass. Their existing registry/evidence-receipt holds remain unchanged; no permissive license is inferred:

- `RESMP-DEV/Fable-GPT-5.5-Distillation-Traces` — immutable access/revision not established.
- `attentionAllYouNeed/Vibe-Coding-Claude-Fable-5` — prior card unavailable; license missing.
- `open-r1/Mixture-of-Thoughts` — prior evidence says license missing.
- `Manusagents/Omni-Frontier-Distillation-SFT-Cyber-security-Coding-dataset-collection-v2` — mixed/custom source collection; itemized component terms absent.
- `SHSLabs/Omni-Frontier-Distillation-SFT-Cyber-Coding-Med-dataset-collection` — mixed/custom source collection; itemized component terms absent.
- `MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x` — upstream teacher/service and source terms not independently verified.
- `Avtrkrb/combined-reasoning-opus-4.6-opus-4.7-kimi-k2.5-kimi-k2.6-glm-5.1` — mixed teacher terms and upstream rights not independently verified.
- `TheFinAI/Fino1_Reasoning_Path_FinQA_v2` — gated access and upstream source terms unresolved.
- `TeichAI/deepseek-v3.2-speciale-openr1-math-3k` — prior evidence says license missing.

### Owner-admission shortlist — packet preparation only

The following card labels appear potentially compatible with commercial training at a superficial license-field level, but **none is admitted**: OpenThoughts3-1.2M (Apache-2.0), NVIDIA OpenMathReasoning (CC BY 4.0), NVIDIA Nemotron-Post-Training-Dataset-v1 (CC BY 4.0), OpenR1-Math-220k and OpenR1-Math-Raw (Apache-2.0), GenueAI Matrix2-Pretrain-25k (Apache-2.0), and PrimeIntellect NuminaMath-QwQ-CoT-5M (MIT). Before owner admission, prepare one immutable source manifest per candidate, capture full license/terms text and upstream revisions, verify teacher/service rights, and produce row-level attribution/provenance. For OpenCodeReasoning, OpenR1, NuminaMath and all model-generated reasoning traces, source and teacher restrictions remain material.

**Current decision remains 0/29 admitted.** A shortlist means only “prepare a rights packet for owner/evaluator review”; it does not authorize downloading data, unquarantining loaders, or training.


## Additional source checks — 2026-12-20 (supersedes the nine-item "not checked" note above)

Six additional live publisher-card/README checks were completed after the earlier table. The three entries previously described as unavailable/missing-license are now publicly viewable, but their licensing or access blockers remain:

| Registry entry | Newly checked evidence | Remaining blocker | Disposition |
|---|---|---|---|
| RESMP-DEV/Fable-GPT-5.5-Distillation-Traces | [README](https://huggingface.co/datasets/RESMP-DEV/Fable-GPT-5.5-Distillation-Traces/blob/main/README.md) declares CC BY 4.0 for curation/normalization/merge, but says upstream sources retain their original licenses; explicitly marks Personal Codex traces as personal use, not redistribution; lists mixed NVIDIA/Open-R1/OpenThoughts/OpenHermes and opencode/pi-cli sources. | The registry still has no pinned revision. Need exact per-row source mapping, exclude non-redistributable personal traces, and verify upstream rights for every row. | HOLD — mixed/custom terms and revision missing |
| open-r1/Mixture-of-Thoughts | [README](https://huggingface.co/datasets/open-r1/Mixture-of-Thoughts/blob/main/README.md) identifies 350k DeepSeek-R1-distilled traces across OpenR1-Math-220k, Codeforces-CoTs and NVIDIA Llama-Nemotron. Metadata shown in the README does not declare a dataset license. | Missing aggregate license and source-specific rights; teacher-generated reasoning and each source's license must be cleared separately. | HOLD — license/provenance |
| MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x | [README](https://huggingface.co/datasets/MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x/blob/main/README.md) declares Apache-2.0 and says 10,000 agentic reasoning traces were generated by Fable 5.1. | Need applicable teacher/provider terms and rights to the underlying tasks, code and repository content. | HOLD — upstream teacher/source rights |
| Avtrkrb/combined-reasoning-opus-4.6-opus-4.7-kimi-k2.5-kimi-k2.6-glm-5.1 | [README](https://huggingface.co/datasets/Avtrkrb/combined-reasoning-opus-4.6-opus-4.7-kimi-k2.5-kimi-k2.6-glm-5.1/blob/main/README.md) labels license as other and directs users to each source dataset's license; notes no manual row verification. | Source list, row-level provenance and each teacher/source license must be inventoried; current card is not an aggregate commercial grant. | HOLD — mixed/custom terms |
| TheFinAI/Fino1_Reasoning_Path_FinQA_v2 | [README](https://huggingface.co/datasets/TheFinAI/Fino1_Reasoning_Path_FinQA_v2/blob/main/README.md) and [card](https://huggingface.co/datasets/TheFinAI/Fino1_Reasoning_Path_FinQA_v2) show CC BY 4.0 for the curation, with source components FinQA/ConvFinQA (MIT), TAT-QA (CC BY 4.0), DocMath-Eval/DocFinQA (MIT), BizBench-QA (Apache 2.0). GPT-4o generated reasoning paths; access requires a request and the card describes research use. | Need the access grant, source revisions, source-level attribution, and applicable OpenAI terms for GPT-4o outputs; research-use framing is not a commercial training grant. | HOLD — gated access and teacher terms |
| SHSLabs/Omni-Frontier-Distillation-SFT-Cyber-Coding-Med-dataset-collection | [Card](https://huggingface.co/datasets/SHSLabs/Omni-Frontier-Distillation-SFT-Cyber-Coding-Med-dataset-collection) labels the collection mixed-per-source; it lists Apache-2.0, MIT, CC BY 4.0, CC BY-NC 4.0 and unspecified sources. | Explicit noncommercial subset and unspecified components must be excluded or cleared; requires row-level source/license filtering and security-domain suitability review. | HOLD — mixed/custom terms |

Direct card opens also confirmed that `attentionAllYouNeed/Vibe-Coding-Claude-Fable-5` and `TeichAI/deepseek-v3.2-speciale-openr1-math-3k` are visible, but the inspected public pages do not expose a usable license grant. Both remain `HOLD_LICENSE_MISSING`. The Manusagents Omni-Frontier v2 URL could not be reliably accessed in this pass and remains `HOLD_CUSTOM_OR_MIXED_TERMS`.

No immutable revision was pinned for any of these six additional entries, no payloads were downloaded, and no signatures or admission decisions were made. The original receipt classification is a historical triage count, not a current legal determination. **Final admission remains 0/29.**


## Final remaining public-card checks — 2026-12-20

This closes the previously unresolved public-card lookup. The count is now **29/29 entries individually located and checked at the card/README level**. It does not mean 29 legal clearances: 0/29 admitted.

| Registry entry | Public evidence | Finding and disposition |
|---|---|---|
| `Manusagents/Omni-Frontier-Distillation-SFT-Cyber-security-Coding-dataset-collection-v2` | [Current card](https://huggingface.co/datasets/Manusagents/Omni-Frontier-Distillation-SFT-Cyber-security-Coding-dataset-collection-v2) and [README](https://huggingface.co/datasets/Manusagents/Omni-Frontier-Distillation-SFT-Cyber-security-Coding-dataset-collection-v2/blob/main/README.md). | Card explicitly says `mixed_per_source`; README describes 19,096,153 parquet rows, 80+ source datasets / 15 source repos, and per-file provenance map. License summary lists Apache-2.0, MIT, CC-BY-4.0, CC-BY-NC-4.0 and unspecified sources. A large mixed corpus with noncommercial and unspecified components cannot be admitted as one Apache dataset. Require immutable revision + complete source_map.json + row/file-level mapping; exclude NC and unspecified components or obtain explicit rights. **HOLD_CUSTOM_OR_MIXED_TERMS**. |
| `attentionAllYouNeed/Vibe-Coding-Claude-Fable-5` | [Current card](https://huggingface.co/datasets/attentionAllYouNeed/Vibe-Coding-Claude-Fable-5) and [file tree](https://huggingface.co/datasets/attentionAllYouNeed/Vibe-Coding-Claude-Fable-5/tree/main). | Public card shows a 1.1M-row JSON dataset; tree shows one commit and the 459 MB `dataset.jsonl`, but no declared license or README grant was surfaced. **HOLD_LICENSE_MISSING**. |
| `TeichAI/deepseek-v3.2-speciale-openr1-math-3k` | [Current card](https://huggingface.co/datasets/TeichAI/deepseek-v3.2-speciale-openr1-math-3k), [README](https://huggingface.co/datasets/TeichAI/deepseek-v3.2-speciale-openr1-math-3k/blob/main/README.md), [file tree](https://huggingface.co/datasets/TeichAI/deepseek-v3.2-speciale-openr1-math-3k/tree/main). | Card shows 3,317 rows / 71.5 MB. README says the questions come from the first 3.3k prompts of OpenR1-Math-220k; the inspected dataset README contains no license grant. The source dataset card says Apache-2.0, and DeepSeek-V3.2-Speciale model card says MIT, but neither automatically grants rights to this redistributed derivative or proves the teacher-generation terms. Require explicit dataset license, exact source revision/attribution, and provider terms for the generated traces. **HOLD_LICENSE_MISSING**. |

The previous “one URL inaccessible” item is therefore resolved as a source-discovery issue, not a rights clearance. The two no-license entries remain blocked. No dataset payload was downloaded, no immutable revision pinned, and no loader or admission state changed.
