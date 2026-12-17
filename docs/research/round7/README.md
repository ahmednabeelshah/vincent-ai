# Round 7 research recovery and initial hypotheses — 2026-12-17
No intelligence gain, private training, or actual checkpoint restore established in this round. Scope: isolated branch. Sources: Round6 cbd85b42780516a0a85d28be1201f4493a051853, checkpoint sync 881fc17b31c7be71a11beb0a97deb87126c710f9; imported exact custody and engineering blobs; no existing branches changed.

## Verified live evidence
- MCP 714923364540411: ROUND45_TRAINING_PARITY_COMPLETE; 3 matched rows lengths 179/221/242, 9 total updates across three arms; exact fused/paged vs reference; 40.198/38.524/41.796 s training; cumulative peak RSS 3707445248. Do not repeat parity or claim general acceleration.
- MCP 403391686720982: 27/27 exact decoding, 218.705/56.166 s; one fallback; 0 updates due to row selection. Previous 9/9 exact. 
- MCP 63575618950569: R6_DIAGNOSTIC_COMPLETE; 1065.2 s provider; 0 updates, parent unchanged; 22/27 conflicting groups, 13/14 and 16/11 helpful/harmful bank counts, 395 nonzero tensors, first-error margin -2.42964. Per-bank details redacted. 30485/30509 over 140 tokens, 30509 unverified answers, 24 conflicting copies, 69 duplicate copies, 30 validation template matches, replay only other domain. At width 256 parity reported 21622 too long, 8782 widened, only one selected domain. Engineering parity is not learning.
- Eight immutable model releases, 77 assets, SHA-256 provider metadata; additional immutable release 485724243 is a 1190-byte synthetic transport smoke, NOT a ninth model. No current byte-level retrieval. Native Journal adapter staged; R6 Lineage distinct and still unintegrated. No repeated backup or credential operation.
- Historical 12/176 and development 1/36; R6 synthetic head/guard 16/24 vs control 15/24, lost a case seed 47. Do not scale or rerun. 29 dataset registrations are not 29 admitted datasets.

## New hypothesis ledger
| ID | Hypothesis | Status |
| --- | --- | --- |
| R7-H1 | Native complete-chat width audit at 140/256/384/512; count semantically verified survivors and domains independently of length | implemented audit, unvalidated; no training admission |
| R7-H2 | Token-local low-rank cross-bank multiplicative residual exchange improves compositional transfer beyond self-interaction | implemented public toy, fixture CI pending |
| R7-H3 | Conflict-aware routing with signed per-bank utility estimated only on training, compared to matched random/shuffled utility and ordinary routing | proposed; no pruning |
| R7-H4 | Shared residual vs selective sparse activation, exact cost and reference decode gate | proposed |
| R7-H5 | Representation/output alignment vs head-only and backbone-only matched updates | proposed; prior R6 head screen not conclusive |
| R7-H6 | Retention guard with semantically verified diverse replay and exact optimizer displacement | proposed; prior guard not conclusive |
| R7-H7 | Multi-step hierarchical composition vs equal-token flat training | proposed |
| R7-H8 | Separate R6 Lineage backup, verify chain and per-object SHA, immutable release and actual job principal | pending; do not adapt native format by renaming |

R7-H2 uses five seeds, same parent and draw sequence, 120 updates, off and parameter-matched self controls, no held-out operand pairs in any training task, three panels (old addition, new multiply, composition). Greedy one-token exact accuracy is a toy diagnostic, not general text reasoning. Report paired wins/losses, per-arm elapsed time and cumulative RSS, no promotion. Off does less compute; self is the primary matched comparison. No actual V9B integration until fixture evidence and independent review. H1 exact existing verifier leaves unrecognized grammar unverified; reports fixed labels only. It is a width audit, not full leakage clearance (R6 protected-panel fuzzy screen still mandatory).

## Literature anchors
- Dai et al., DeepSeekMoE, ACL 2024, https://aclanthology.org/2024.acl-long.70/ — shared/routed specialization, not directly transferable to dense 9-of-9 V9B.
- Puigcerver et al., From Sparse to Soft Mixtures of Experts, ICLR 2024, https://proceedings.iclr.cc/paper_files/paper/2024/hash/79fea214543ba263952ac3f4e5452b14-Abstract-Conference.html — differentiable assignment; bidirectional token mixing must not be copied into causal decoding.
- Zhou et al., What Algorithms Can Transformers Learn?, ICLR 2024, https://machinelearning.apple.com/research/transformers-learn — separate algorithmic length generalization from template interpolation.
- Prior literature and negative experiments preserved at docs/research/round6/literature.md and protocol.md. New review is initial, not systematic.

## Execution
Public standard GitHub CPU only, existing adaptive profile, no private inputs. One bounded branch-specific public screen; if quota blocks it do not retry or circumvent. Read actual job conclusion/logs before claiming tests passed. H1 private notebook wiring, broader semantic grammar validation and separate Lineage transport implementation remain outstanding. Do not submit any new private job until exact reviewed CI, free admission, idle registry and custody gates. No main merge or Vercel deployment.
