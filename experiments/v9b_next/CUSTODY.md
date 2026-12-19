# Independent evaluation contract

**Unopened.** This repository contains only scheduling coordinates, validators and software tests. No independent author, signing authority, private data access or benchmark outcomes are asserted. Never create signing keys in the training process. Test keys exist only in unit-test memory.

## Roles and timeline

1. An external science reviewer checks the actual participant identities, private readbacks, separate matched development measurements, absence of label exposure, and independently delivered evidence for diagnostic 1079540832992874. An unresolved run, wrong task, provider success with a failed science report, unverified identities or incomplete coverage blocks admission. Preserve the exact 176 task hash and digest of the 12 original success IDs.
2. Freeze one eligible private derivative, decoder, scorer, parent, tokenizer, budget, all control hashes, code, exposure history and old-skill set. The reviewer signs that freeze. No candidate is frozen in this release.
3. A different custodian creates the private panel **after** freeze. The author and reviewers see no candidate outputs. For each domain use four topics, eight solution families per topic, eight related variants per family. Use variants in slots() and keep each family together when resampling. Do not count training seeds or variants as independent replicates.
4. The custodian verifies provenance and signs the panel commitment, answer-key commitment and exclusion audit. Keep the key and answers separated from generation. The external system owns the trust anchors, timestamps, immutable storage and execution environment. Never accept keys supplied by the candidate. Ed25519 signatures are over message(kind, body), which domain-separates the role of each object and uses canonical sorted JSON digests.
5. On a durable, private filesystem with exclusive create and fsync support call consume before first inference. The freeze and each normalized item become spent, even after partial failure. Never delete markers or retry an exposed set. The ledger must remain the same across evaluator processes. It is a local file protocol and requires a single authoritative mount. It does not enforce access control on the host.
6. Blind the order and give each arm the same context, no tools, one greedy answer and identical token limits. The second evaluator must run an independent repeat from the same frozen source. Both reviewers verify the raw artifacts separately before signing the same results manifest, with distinct execution IDs. The signed aggregate includes the repeat. Use evaluate only inside custody. Publish aggregate statistics exclusively. Preserve the exact repeat and disabled-path output digest for every test.

## Independent grading

| Domain | Eight families in each of four topics | Oracle |
|---|---|---|
| Reasoning | Partial orders, constraints, reachability, planning | Enumerated solutions or independently verified witnesses |
| Mathematics | Rational arithmetic, geometry, counting, integers | Independently derived symbolic or exact rational results |
| Coding | Parsing, intervals, state machines, transformations | Hidden tests and invariants in an independently administered offline sandbox |
| Financial intelligence | Settlement, exposure, reconciliation, units | Fictional as-of records with explicit timing and rounding, checked independently in decimal and rational arithmetic |

Use up to 320 input plus 192 output tokens for coding and 384 plus 128 elsewhere. Admit only untruncated items before sealing. Malformed or timed-out answers fail. Do not omit rows. Historical replay retains original scoring and 64-token greedy decoding. Require a separate old-skill bank with previously correct cases in each domain plus 32 unsupported cases per domain. Do not put the original 12 into training or the old-skill data.

Check normalized, digit-masked, eight-token and trigram overlap against all known prior prompts, outputs, solutions, teacher caches, prior benchmarks and competing training inventories. The code requires the reconstructed public exposures, including calibration and intervention prompts, and signed private coverage. Manually reject generator, derivation, equivalent-program, translation or paraphrase overlap. Reject unresolved lineage. Numeric and textual screening cannot certify semantic independence.

## Private interfaces

- trust maps science, custodian and repeat to three different externally pinned Ed25519 public keys in lowercase hex. packet contains diagnostic, lock, seal, freeze_signature and seal_signature. validate_diagnostic and preflight define the exact required fields. Evidence timestamps are integer UTC seconds. Digest values are SHA-256 hex. Identifiers are case-sensitive.
- private contains historical in original task order, items, old, unsupported and exposures. Each new row carries id, prompt, family, source and derivation digests where applicable, plus domain. Primary rows also provide topic, cluster and variant. Slots fix the allowed coordinates. Author family IDs must be globally unique across unrelated solution families.
- grades contains raw per-ID digests for parent, off, candidate and repeat across all four panels. For historical_before and historical_after provide the original scorer response dictionaries by ID with their digests in raw. Other entries are Boolean maps indexed by ID. Supply old_before, old_after, assertions, candidate and controls. A true assertions flag is unsafe. Reviewers must bind all grades to raw evidence, protected answer keys and the scorer. The library validates bindings and does not execute untrusted submissions.
- first and repeat sign the aggregated raw and grade hashes separately. Their signature kinds are grading. A second finalization for the same seal is rejected. The existing R3 base controls and the ten fixed additional controls in custody.py are mandatory. No peer soft targets are admitted in this protocol. Exact control budgets and permitted information must be signed and audited before evaluation.

## Gates

Require 176/176 including the exact twelve historical successes, 1,024/1,024, zero previously correct items lost, zero unsupported assertions, complete native CPU identity and unchanged parent bytes. Require at least 52 net new correct on the primary panel against the frozen parent, no domain declines and a positive one-sided lower bound against every control using 10,000 paired whole-family draws within domain, seed 271828, adjusted quantile 0.05/17. A perfect tie still fails the matched superiority gate. No automated release or training selection follows even a passing result.
