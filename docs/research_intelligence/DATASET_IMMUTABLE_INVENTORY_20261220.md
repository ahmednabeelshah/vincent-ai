# Immutable dataset metadata verification — 2026-12-20

Commit d5cf9c28e342d78a40bc00c576cad675d34c844e; CI [50658097269](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50658097269), job 156314521050, success: 13 synthetic checks and 36 actual public metadata targets. Inherited frozen review [50658097114](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50658097114), job 156314520647 passed. Payload bytes 0, model weights bytes 0, admitted 0. 26/29 registered candidates and 5/7 initially named possible upstream repositories had complete immutable metadata inventories. Inventory digest covers sorted path, byte count, Git blob id and LFS SHA-256 from the publisher API. It is not proof of downloaded content or rights.

| Candidate | Reverified historical 40-char revision | Files | Dataset inventory bytes | Declared label |
|---|---|---:|---:|---|
| GenueAI/Matrix2-Pretrain-25k | `7ba18459547d0defa74517adc41d44527d3bf083` | 3 | 47179838 | apache-2.0 |
| PrimeIntellect/NuminaMath-QwQ-CoT-5M | `ba3b9e4083982f67a2140bddb098d9e6678cbf77` | 90 | 18047336054 | mit |
| nvidia/Nemotron-Post-Training-Dataset-v1 | `74e23eb6f830fef4a9e96a92f6f6262214cbb9a8` | 1025 | 203392492791 | cc-by-4.0 |
| nvidia/OpenMathReasoning | `d3d08664755704f422af97d43a7ff0ded4bd95df` | 234 | 49525388931 | cc-by-4.0 |
| open-r1/OpenR1-Math-220k | `e4e141ec9dea9f8326f4d347be56105859b2bd68` | 63 | 12649350862 | apache-2.0 |
| open-r1/OpenR1-Math-Raw | `8d393c2b3e26e522ba5a9f57ded43211a55e65c7` | 41 | 8028054233 | apache-2.0 |
| open-thoughts/OpenThoughts3-1.2M | `61bcf9d4eb38b30295efc2021227a63cc5bb34c8` | 123 | 28188906161 | apache-2.0 |

No shortlisted dataset's inventory listed a standalone root LICENSE/NOTICE filename covered by this probe. Card licenses alone remain insufficient. Teacher repositories Qwen/QwQ-32B and deepseek-ai/DeepSeek-R1 had current observed revisions and LICENSE document SHA-256 recorded in the attached JSON. These are not asserted to be generation-time teacher revisions or service/output terms. The old AI-MO/NuminaMath-1.5 path returned HTTPError; official publisher's canonical public path is now https://huggingface.co/datasets/project-numina/NuminaMath-1.5. Its card reports an Apache-2.0 aggregate label, with problems from contests, forums, K12 collections and synthetic/math corpora; underlying problem permissions must be resolved, not inferred from the aggregate label. Source: https://huggingface.co/datasets/project-numina/NuminaMath-1.5/blob/main/README.md ; https://huggingface.co/datasets/open-r1/OpenR1-Math-Raw/blob/main/README.md. Probe canonical source separately; never repeat the 36 target audit simply for a redirect.

Five holds: Fable (no previous pin; HTTPError), TheFinAI FinCoT and Fino1 (historical pins retained, metadata validation failed; do not infer why), old NuminaMath upstream and WithinUsAI upstream (HTTPError). All 29 remain quarantined. Existing mixed/source and teacher rights holds unchanged.

New evaluator-side screening requires explicit expected row counts, rejects duplicate IDs, exact/normalized overlap, contiguous 13-gram (and shorter protected prompts), exhaustive nonzero five-gram Jaccard candidates (no top-k cap), duplicate candidate prompts and partial/budget-exhausted runs. Hashes bind candidate, filtered and independently protected streams; no row content emitted. This is not semantic/paraphrase-proof; independent evaluator must review provenance, privacy/security and residual contamination. No real data screening until lawful authorized access and protected evaluation boundary exist. The v2 gate is not connected to an actual loader; root-signed registry, dual independently controlled approvers, private replay ledger and independent receipt verifier remain external dependencies.
