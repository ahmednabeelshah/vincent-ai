# Dataset owner-admission packet — candidate shortlist

**State: PREPARATION ONLY — 0/29 datasets admitted.** This document is a rights-review checklist, not a license grant, legal opinion, download authorization or loader-unquarantine instruction. No dataset payload has been downloaded.

## Candidate packets

The card-level license labels below are preliminary. A dataset must not be admitted until all upstream sources, teacher/model terms, immutable revisions, intended commercial-training rights and row-level restrictions are verified.

| Candidate | Public card label | Evidence still required before owner approval |
|---|---|---|
| open-thoughts/OpenThoughts3-1.2M | Apache-2.0 | Immutable revision + full license text/hash; exact source dataset inventory; row-level source attribution; rights to source prompts and generated traces; teacher/provider terms. |
| nvidia/OpenMathReasoning | CC BY 4.0 | Immutable revision + license text/hash; upstream problem/data sources; teacher/provider terms; attribution/NOTICE generation and retention. |
| nvidia/Nemotron-Post-Training-Dataset-v1 | CC BY 4.0 | Immutable revision + license text/hash; source/teacher provenance; upstream dataset rights; attribution/NOTICE obligations; model/provider restrictions. |
| open-r1/OpenR1-Math-220k | Apache-2.0 | Immutable revision + license text/hash; source-problem provenance and rights; teacher model/service terms; duplicate/contamination and privacy review. |
| open-r1/OpenR1-Math-Raw | Apache-2.0 | Immutable revision + license text/hash; NuminaMath source revision and terms; DeepSeek R1 teacher/service terms; row-level provenance and attribution. |
| GenueAI/Matrix2-Pretrain-25k | Apache-2.0 | Immutable revision + license text/hash; exact source dataset list; per-source license compatibility; teacher terms; remove/hold all uncleared rows. |
| PrimeIntellect/NuminaMath-QwQ-CoT-5M | MIT | Immutable revision + license text/hash; source problem rights; QwQ teacher/model terms; trace provenance and attribution. |

## Mandatory packet fields

For each candidate, owner/evaluator must complete and sign all fields:

1. **Identity:** canonical dataset ID, publisher, immutable commit/revision SHA, file list, total bytes, row count, split names.
2. **License evidence:** exact LICENSE text, SPDX identifier where valid, SHA-256 of license text, card/README snapshot URL and retrieval date, explicit commercial model-training and derivative-distribution permission.
3. **Source lineage:** every upstream dataset/repository/model/service, immutable revision, row/file-to-source mapping, license per source, exclusions and filter rules. Aggregate card labels do not replace component licenses.
4. **Teacher provenance:** model/provider, exact model version, applicable terms at generation time, permission for commercial training and output use, generation method and date.
5. **Attribution:** required citations, NOTICE content, attribution propagation, share-alike or source-code obligations, and how those obligations are retained in model documentation.
6. **Data governance:** personal/sensitive data review, PII and secrets scan, privacy/consent basis, security-domain suitability, deletion/takedown process.
7. **Dataset quality:** deduplication, benchmark contamination, split leakage, schema validation, row count after filtering, rejected-row counts and reproducible filter hash.
8. **Use scope:** exact training objective, model family, commercial/noncommercial use, redistribution/distribution plan and geographic or field-of-use restrictions.
9. **Custody:** source manifest hash, admitted filtered-manifest hash, storage location, retention policy, checkpoint/run ID and monotonic fence reference.
10. **Approvals:** rights-owner approval, independent evaluator approval, external signer key IDs, signature timestamps/expiry and revocation status.

## Admission rule

- A missing field, missing license, inaccessible upstream source, noncommercial restriction, unresolved share-alike term, missing teacher permission, gated access without an explicit grant, or unknown row provenance means **HOLD**.
- Exclude restricted rows only when a reproducible row-level filter can prove that every remaining row is cleared; otherwise hold the entire dataset.
- The evaluator independently recomputes the filtered manifest hash and verifies license/source mapping.
- Owner and evaluator signatures must be externally rooted and role-separated. Do not self-sign, generate test keys, or store private keys in this repository.
- Only after both signatures validate may the owner issue a scoped admission receipt for the exact immutable filtered manifest. Admission of one dataset does not admit another revision or split.

## Current disposition

- Public card/README checks: 29/29.
- Owner-admission candidates prepared: 7.
- Fully cleared datasets: 0.
- Admitted datasets: 0.
- Payload downloads: 0.
- Loader unquarantines: 0.
