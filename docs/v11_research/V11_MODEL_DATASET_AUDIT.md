# Vincent AI V11 — 27-Model & 29-Dataset Governance & Knowledge-Transfer Audit

- **Ledger SHA-256**: `39632d21204e3bbda0bb4f557d601d0659e28b30ced674e0244dc28621ad15ee`
- **Registered Models Audited**: `27` (Muse excluded; admitted today: `0`)
- **Registered Datasets Audited**: `29` (`training_approved=true`: `0`; admitted today: `0`)
- **Core Governance Rule**: Registration and declared license labels are **never** admission. Zero external downloads or unauthorized dataset admissions are performed.

## 1. Executive Transfer Opportunities Summary

| Cohort | Count | Status | Recommended Transfer Mechanism |
|---|---:|---|---|
| Models — Permissive Declared (`mit` / `apache-2.0`) | 12 | Pending full terms + artifact audit | Offline cached `sequence_level` or verified `top_k_logits` shard |
| Models — Custom (`other`) Declared License | 15 | Hold — legal/terms review required | Blocked until signed distillation-clause approval |
| Datasets — Priority 1 First-Party (`REVIEW_UPSTREAM_RIGHTS`) | 8 | Pending upstream rights sign-off | Verifier-filtered sequence-level supervision (`train` split only) |
| Datasets — Priority 2 Community (`REVIEW_UPSTREAM_RIGHTS`) | 8 | Pending provenance & rights audit | Sequence-level supervision only after independent teacher lineage proof |
| Datasets — Hard Hold (`HOLD_*`) | 13 | Blocked | Prohibited until hold resolved |

### Critical Finance/Trading Finding

All 3 finance-tagged datasets (xtools-at/Gemini-4-Hydrogen-Finance-2350x, TheFinAI/Fino1_Reasoning_Path_FinQA_v2, TheFinAI/FinCoT) are currently on HOLD (custom/mixed terms, access hold, or noncommercial hold). Trading supervision must rely exclusively on Vincent's verified internal trading corpus (30,509 retained rows, split SHA de12fa2b...) until legal clearance is obtained.

## 2. Complete 27-Model Candidate Ledger

| # | Repository | Declared License | Family | Est. Scale | A10G Live Logits | Governance Tier |
|---:|---|---|---|---|---|---|
| 1 | `zai-org/GLM-5` | `mit` | `moe_transformer` | Frontier / Unspecified | No (24 GiB cap) | `PRIORITY_1_PENDING_FULL_LICENSE_AND_ARTIFACT_AUDIT` |
| 2 | `deepseek-ai/DeepSeek-V3.2` | `mit` | `mla_moe_transformer` | 671.0B (A37.0B) | No (24 GiB cap) | `PRIORITY_1_PENDING_FULL_LICENSE_AND_ARTIFACT_AUDIT` |
| 3 | `moonshotai/Kimi-K2-Thinking` | `other` | `mla_moe_transformer` | 1000.0B (A32.0B) | No (24 GiB cap) | `HOLD_CUSTOM_LICENSE_TERMS_REVIEW_REQUIRED` |
| 4 | `openai/gpt-oss-120b` | `apache-2.0` | `moe_transformer` | 120.0B | No (24 GiB cap) | `PRIORITY_1_PENDING_FULL_LICENSE_AND_ARTIFACT_AUDIT` |
| 5 | `zai-org/GLM-4.7` | `mit` | `transformer` | Frontier / Unspecified | No (24 GiB cap) | `PRIORITY_1_PENDING_FULL_LICENSE_AND_ARTIFACT_AUDIT` |
| 6 | `deepseek-ai/DeepSeek-V3.1` | `mit` | `mla_moe_transformer` | 671.0B (A37.0B) | No (24 GiB cap) | `PRIORITY_1_PENDING_FULL_LICENSE_AND_ARTIFACT_AUDIT` |
| 7 | `Qwen/Qwen3-235B-A22B-Instruct-2507` | `apache-2.0` | `moe_transformer` | 235.0B (A22.0B) | No (24 GiB cap) | `PRIORITY_1_PENDING_FULL_LICENSE_AND_ARTIFACT_AUDIT` |
| 8 | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` | `other` | `hybrid_mamba_moe` | 120.0B (A12.0B) | No (24 GiB cap) | `HOLD_CUSTOM_LICENSE_TERMS_REVIEW_REQUIRED` |
| 9 | `zai-org/GLM-4.6` | `mit` | `transformer` | Frontier / Unspecified | No (24 GiB cap) | `PRIORITY_1_PENDING_FULL_LICENSE_AND_ARTIFACT_AUDIT` |
| 10 | `Qwen/Qwen3-Coder-480B-A35B-Instruct` | `apache-2.0` | `moe_transformer` | 480.0B (A35.0B) | No (24 GiB cap) | `PRIORITY_1_PENDING_FULL_LICENSE_AND_ARTIFACT_AUDIT` |
| 11 | `mistralai/Devstral-2-123B-Instruct-2512` | `other` | `dense_transformer` | 123.0B (A123.0B) | No (24 GiB cap) | `HOLD_CUSTOM_LICENSE_TERMS_REVIEW_REQUIRED` |
| 12 | `MiniMaxAI/MiniMax-M2.5` | `other` | `lightning_moe` | Frontier / Unspecified | No (24 GiB cap) | `HOLD_CUSTOM_LICENSE_TERMS_REVIEW_REQUIRED` |
| 13 | `MiniMaxAI/MiniMax-M2.1` | `other` | `lightning_moe` | Frontier / Unspecified | No (24 GiB cap) | `HOLD_CUSTOM_LICENSE_TERMS_REVIEW_REQUIRED` |
| 14 | `MiniMaxAI/MiniMax-M2` | `other` | `lightning_moe` | Frontier / Unspecified | No (24 GiB cap) | `HOLD_CUSTOM_LICENSE_TERMS_REVIEW_REQUIRED` |
| 15 | `moonshotai/Kimi-K2.5` | `other` | `mla_moe_transformer` | Frontier / Unspecified | No (24 GiB cap) | `HOLD_CUSTOM_LICENSE_TERMS_REVIEW_REQUIRED` |
| 16 | `mistralai/Mistral-Large-3-675B-Instruct-2512` | `apache-2.0` | `moe_transformer` | 675.0B | No (24 GiB cap) | `PRIORITY_1_PENDING_FULL_LICENSE_AND_ARTIFACT_AUDIT` |
| 17 | `Qwen/Qwen3-VL-235B-A22B-Instruct` | `apache-2.0` | `vlm_moe_transformer` | 235.0B (A22.0B) | No (24 GiB cap) | `PRIORITY_1_PENDING_FULL_LICENSE_AND_ARTIFACT_AUDIT` |
| 18 | `moonshotai/Kimi-K3.1-Pro` | `other` | `mla_moe_transformer` | Frontier / Unspecified | No (24 GiB cap) | `HOLD_CUSTOM_LICENSE_TERMS_REVIEW_REQUIRED` |
| 19 | `moonshotai/Kimi-K3` | `other` | `mla_moe_transformer` | Frontier / Unspecified | No (24 GiB cap) | `HOLD_CUSTOM_LICENSE_TERMS_REVIEW_REQUIRED` |
| 20 | `zai-org/GLM-5.3` | `other` | `moe_transformer` | Frontier / Unspecified | No (24 GiB cap) | `HOLD_CUSTOM_LICENSE_TERMS_REVIEW_REQUIRED` |
| 21 | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | `mit` | `mla_moe_transformer` | Frontier / Unspecified | No (24 GiB cap) | `PRIORITY_1_PENDING_FULL_LICENSE_AND_ARTIFACT_AUDIT` |
| 22 | `Amazon-FMR/Ergo-bf16` | `other` | `transformer` | Frontier / Unspecified | No (24 GiB cap) | `HOLD_CUSTOM_LICENSE_TERMS_REVIEW_REQUIRED` |
| 23 | `mistralai/Mistral-Large-4-1T-A52B` | `other` | `moe_transformer` | 1000.0B (A52.0B) | No (24 GiB cap) | `HOLD_CUSTOM_LICENSE_TERMS_REVIEW_REQUIRED` |
| 24 | `reflection/Beam-1.0-501B-A23B` | `apache-2.0` | `moe_transformer` | 501.0B (A23.0B) | No (24 GiB cap) | `PRIORITY_1_PENDING_FULL_LICENSE_AND_ARTIFACT_AUDIT` |
| 25 | `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16` | `other` | `hybrid_mamba_moe` | 550.0B (A55.0B) | No (24 GiB cap) | `HOLD_CUSTOM_LICENSE_TERMS_REVIEW_REQUIRED` |
| 26 | `MiniMaxAI/MiniMax-M3.1-Flash` | `other` | `lightning_moe` | Frontier / Unspecified | No (24 GiB cap) | `HOLD_CUSTOM_LICENSE_TERMS_REVIEW_REQUIRED` |
| 27 | `MiniMaxAI/MiniMax-M3` | `other` | `lightning_moe` | Frontier / Unspecified | No (24 GiB cap) | `HOLD_CUSTOM_LICENSE_TERMS_REVIEW_REQUIRED` |

## 3. Complete 29-Dataset Candidate Ledger

| # | Repository | Domains | Triage | Evidence | Approved | Eligibility Classification |
|---:|---|---|---|---|---|---|
| 1 | `Manusagents/GPT-5.5-Gemini-3.1-Pro-Grok-4-Claude-Fable-5-Mythos-5-Qwen-3.7-Max-and-more-Distillation-Dataset` | reasoning, math, code | `REVIEW_UPSTREAM_RIGHTS` | `PINNED_CARD_EVIDENCE` | `False` | `ELIGIBLE_CANDIDATE_PRIORITY_2_COMMUNITY_LINEAGE_AUDIT` |
| 2 | `RESMP-DEV/Fable-GPT-5.5-Distillation-Traces` | reasoning | `HOLD_UNAVAILABLE` | `NO_PINNED_ACCESS` | `False` | `BLOCKED_HOLD_UNAVAILABLE` |
| 3 | `attentionAllYouNeed/Vibe-Coding-Claude-Fable-5` | code | `HOLD_LICENSE_MISSING` | `CARD_UNAVAILABLE` | `False` | `BLOCKED_HOLD_LICENSE_MISSING` |
| 4 | `open-thoughts/OpenThoughts3-1.2M` | math, code, science | `REVIEW_UPSTREAM_RIGHTS` | `PINNED_CARD_EVIDENCE` | `False` | `ELIGIBLE_CANDIDATE_PRIORITY_1_AFTER_RIGHTS_SIGNOFF` |
| 5 | `nvidia/OpenMathReasoning` | math | `REVIEW_UPSTREAM_RIGHTS` | `PINNED_CARD_EVIDENCE` | `False` | `ELIGIBLE_CANDIDATE_PRIORITY_1_AFTER_RIGHTS_SIGNOFF` |
| 6 | `nvidia/OpenCodeReasoning` | code | `REVIEW_UPSTREAM_RIGHTS` | `PINNED_CARD_EVIDENCE` | `False` | `ELIGIBLE_CANDIDATE_PRIORITY_1_AFTER_RIGHTS_SIGNOFF` |
| 7 | `nvidia/Llama-Nemotron-Post-Training-Dataset` | reasoning, math, code, instruction | `REVIEW_UPSTREAM_RIGHTS` | `PINNED_CARD_EVIDENCE` | `False` | `ELIGIBLE_CANDIDATE_PRIORITY_1_AFTER_RIGHTS_SIGNOFF` |
| 8 | `open-r1/OpenR1-Math-220k` | math | `REVIEW_UPSTREAM_RIGHTS` | `PINNED_CARD_EVIDENCE` | `False` | `ELIGIBLE_CANDIDATE_PRIORITY_1_AFTER_RIGHTS_SIGNOFF` |
| 9 | `open-r1/Mixture-of-Thoughts` | math, code, reasoning | `HOLD_LICENSE_MISSING` | `PINNED_CARD_EVIDENCE` | `False` | `BLOCKED_HOLD_LICENSE_MISSING` |
| 10 | `nvidia/Nemotron-Post-Training-Dataset-v1` | math, code, reasoning | `REVIEW_UPSTREAM_RIGHTS` | `PINNED_CARD_EVIDENCE` | `False` | `ELIGIBLE_CANDIDATE_PRIORITY_1_AFTER_RIGHTS_SIGNOFF` |
| 11 | `open-r1/OpenR1-Math-Raw` | math | `REVIEW_UPSTREAM_RIGHTS` | `PINNED_CARD_EVIDENCE` | `False` | `ELIGIBLE_CANDIDATE_PRIORITY_1_AFTER_RIGHTS_SIGNOFF` |
| 12 | `r0b0tlab/qwen3.8-max-glm5.2-kimi-k3-distillation` | math, code, reasoning | `HOLD_CUSTOM_OR_MIXED_TERMS` | `PINNED_CARD_EVIDENCE` | `False` | `BLOCKED_HOLD_CUSTOM_OR_MIXED_TERMS` |
| 13 | `Manusagents/Omni-Frontier-Distillation-SFT-Cyber-security-Coding-dataset-collection-v2` | math, code, reasoning | `HOLD_CUSTOM_OR_MIXED_TERMS` | `PINNED_CARD_EVIDENCE` | `False` | `BLOCKED_HOLD_CUSTOM_OR_MIXED_TERMS` |
| 14 | `SHSLabs/Omni-Frontier-Distillation-SFT-Cyber-Coding-Med-dataset-collection` | math, code, reasoning | `HOLD_CUSTOM_OR_MIXED_TERMS` | `PINNED_CARD_EVIDENCE` | `False` | `BLOCKED_HOLD_CUSTOM_OR_MIXED_TERMS` |
| 15 | `Jackrong/DeepSeek-V4.1-Flash-Nemotron-Competitive-Coding-Distill` | code | `HOLD_CUSTOM_OR_MIXED_TERMS` | `PINNED_CARD_EVIDENCE` | `False` | `BLOCKED_HOLD_CUSTOM_OR_MIXED_TERMS` |
| 16 | `Jackrong/Agent-SWE-Traces-Qwen3.8-Flash` | code | `REVIEW_UPSTREAM_RIGHTS` | `PINNED_CARD_EVIDENCE` | `False` | `ELIGIBLE_CANDIDATE_PRIORITY_2_COMMUNITY_LINEAGE_AUDIT` |
| 17 | `Jackrong/Qwen3.8-Flash-Next-Distill` | reasoning, code | `HOLD_CUSTOM_OR_MIXED_TERMS` | `PINNED_CARD_EVIDENCE` | `False` | `BLOCKED_HOLD_CUSTOM_OR_MIXED_TERMS` |
| 18 | `xtools-at/Gemini-4-Hydrogen-Finance-2350x` | finance | `HOLD_CUSTOM_OR_MIXED_TERMS` | `PINNED_CARD_EVIDENCE` | `False` | `BLOCKED_HOLD_CUSTOM_OR_MIXED_TERMS` |
| 19 | `MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x` | reasoning | `REVIEW_UPSTREAM_RIGHTS` | `PINNED_CARD_EVIDENCE` | `False` | `ELIGIBLE_CANDIDATE_PRIORITY_2_COMMUNITY_LINEAGE_AUDIT` |
| 20 | `GenueAI/Matrix2-FineTune` | reasoning | `REVIEW_UPSTREAM_RIGHTS` | `PINNED_CARD_EVIDENCE` | `False` | `ELIGIBLE_CANDIDATE_PRIORITY_2_COMMUNITY_LINEAGE_AUDIT` |
| 21 | `GenueAI/Matrix2-Pretrain-25k` | reasoning | `REVIEW_UPSTREAM_RIGHTS` | `PINNED_CARD_EVIDENCE` | `False` | `ELIGIBLE_CANDIDATE_PRIORITY_2_COMMUNITY_LINEAGE_AUDIT` |
| 22 | `Avtrkrb/combined-reasoning-opus-4.6-opus-4.7-kimi-k2.5-kimi-k2.6-glm-5.1` | reasoning | `HOLD_CUSTOM_OR_MIXED_TERMS` | `PINNED_CARD_EVIDENCE` | `False` | `BLOCKED_HOLD_CUSTOM_OR_MIXED_TERMS` |
| 23 | `TheFinAI/Fino1_Reasoning_Path_FinQA_v2` | finance, math | `HOLD_ACCESS` | `PINNED_CARD_EVIDENCE` | `False` | `BLOCKED_HOLD_ACCESS` |
| 24 | `TheFinAI/FinCoT` | finance | `HOLD_NONCOMMERCIAL` | `PINNED_CARD_EVIDENCE` | `False` | `BLOCKED_HOLD_NONCOMMERCIAL` |
| 25 | `greghavens/glm-5.2-coding-and-debugging-traces` | code | `REVIEW_UPSTREAM_RIGHTS` | `PINNED_CARD_EVIDENCE` | `False` | `ELIGIBLE_CANDIDATE_PRIORITY_2_COMMUNITY_LINEAGE_AUDIT` |
| 26 | `greghavens/kimi-k3-coding-and-debugging-traces` | code | `REVIEW_UPSTREAM_RIGHTS` | `PINNED_CARD_EVIDENCE` | `False` | `ELIGIBLE_CANDIDATE_PRIORITY_2_COMMUNITY_LINEAGE_AUDIT` |
| 27 | `greghavens/fable-5-coding-and-debugging-traces` | code | `REVIEW_UPSTREAM_RIGHTS` | `PINNED_CARD_EVIDENCE` | `False` | `ELIGIBLE_CANDIDATE_PRIORITY_2_COMMUNITY_LINEAGE_AUDIT` |
| 28 | `TeichAI/deepseek-v3.2-speciale-openr1-math-3k` | math | `HOLD_LICENSE_MISSING` | `PINNED_CARD_EVIDENCE` | `False` | `BLOCKED_HOLD_LICENSE_MISSING` |
| 29 | `PrimeIntellect/NuminaMath-QwQ-CoT-5M` | math | `REVIEW_UPSTREAM_RIGHTS` | `PINNED_CARD_EVIDENCE` | `False` | `ELIGIBLE_CANDIDATE_PRIORITY_1_AFTER_RIGHTS_SIGNOFF` |

## 4. Historical Baseline & Structured Split Provenance Anchor

- **Historical V7–V9B Evidence (`v10_evidence_stats.json`)**: V7 `12/176`, V8 `9/176`, V9 `10/176`, V9B `12/176`. Scanner majority always-0 is `11/20` (chance `10/20`); no historical model exceeded majority. Seven families scored `0`: `add, funding, margin, microstructure, multiply, research, sizing`.
- **V10 Candidate Receipt**: `1024/1024` steps completed; manifest SHA-256 `482adcf4a2c7d661bea4b181df4b62d0df9288f9cffd938bd182b5c6335e3566`. Live V10 accuracy is **not** assumed.
- **Structured Reference Split (`structured_split_receipt_2026-12-13.json`)**: `30,509` retained rows (`SHA-256 de12fa2bb561a5d7d753b5167fe18cbaac0ce2ebd53b90fd96dbf40376245a3c`), `4,718` held-out parameter signatures, `57` held-out trade IDs, `arbitrary_semantic_equivalence_verified=false`.
