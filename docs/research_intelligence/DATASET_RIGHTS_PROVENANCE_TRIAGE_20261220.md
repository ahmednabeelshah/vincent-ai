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
