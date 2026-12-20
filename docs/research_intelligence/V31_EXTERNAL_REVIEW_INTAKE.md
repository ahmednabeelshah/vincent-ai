# V3.1 external review intake — start here

Status: **HOLD — unsigned reviewer intake, not an admission or launch plan.**

## First candidate for review

NVIDIA OpenCodeReasoning is already one of the 29 quarantined registrations. Review a bounded subset of `split_0/train-00000-of-00030.parquet` first. The publisher's [dataset card](https://huggingface.co/datasets/nvidia/OpenCodeReasoning) declares CC BY 4.0 and describes R1-generated reasoning/solutions for competitive programming questions. The [first shard pointer](https://huggingface.co/datasets/nvidia/OpenCodeReasoning/blob/main/split_0/train-00000-of-00030.parquet) advertises SHA-256 `e4f4ee6da02d2b590e4746056e23c3ebabba638f1033a7263530a399938513f2` and a rounded 242 MB size. This is not an independently verified hash; the page uses mutable main. The [historical card](https://huggingface.co/datasets/nvidia/OpenCodeReasoning/blob/b081def4a581b46467079e3a346ff8b7ea3e0c6d/README.md) is pinned as documentation only, not as the data revision. Do not download its whole tree (it contains unrelated files).

The [CC BY 4.0 legal code](https://creativecommons.org/licenses/by/4.0/legalcode) permits use within the rights the licensor actually controls and requires attribution when sharing. It does not clear separate third-party rights. Review original sources individually: [TACO](https://huggingface.co/datasets/BAAI/TACO), [APPS](https://huggingface.co/datasets/codeparrot/apps), [CodeContests](https://github.com/google-deepmind/code_contests), [open-r1/codeforces](https://huggingface.co/datasets/open-r1/codeforces), and original contest platforms. TACO describes mixed licenses and crawled content; APPS lists MIT; Codeforces dataset declares an attribution database license. These are publisher metadata, not independent legal determinations.

Resolve a complete immutable data revision and exact file size through an authorized upstream resolver before downloading the selected shard. Use the existing `v31_completion.verify_snapshot` on the exact file in authorized private custody. Evaluate individual row provenance and rights; retain only rows with verified compatible rights and attribution. Exclude upstream test/validation rows, duplicate problem families, unsafe/private data, training/evaluation overlap and untraceable rows. Document counts and SHA-256 evidence privately. Do not execute solution text or include benchmark material in training. Keep the registry quarantined until real reviewers sign and the existing admission check accepts it.

## What each real person should do

The current contract expects six distinct trusted identities. The owner can occupy only the execution-owner slot. An AI assistant or another key controlled by the owner is not a substitute for independent people.

| Evidence kind | Who signs | Actual deliverable (in protected custody) |
| --- | --- | --- |
| dataset_rights | Independent rights reviewer | Exact selected row/snapshot rights, attribution, source terms and permitted-use report; reject unclear records. |
| dataset_provenance | Different independent dataset reviewer | Independently verify revision, byte inventory, schema, row lineage, deduplication, contamination, privacy/security, and row eligibility. |
| custody_restore | Independent checkpoint custodian | Protected CAS root, separate fenced leases, authorized isolated restore and verified byte/object/manifest readback; no live-parent mutation. |
| isolated_evaluation | Independent evaluator | Sealed coding, debugging, reasoning and retention tasks, network-isolated language runner, pinned expected outputs, checkpoint/runner/seed bindings, native forward measurements, paired results. |
| cpu_workspace | Authorized workspace administrator | Actual scoped CPU/identity/ACL/inventory/cost and policy evidence; no GPU or paid compute. |
| execution_owner | Repository/research owner | Review exact stage/source/data/task/checkpoint/limits, evidence expiry, owner execution approval after remaining gates. |

Trusted role assignments and verifier root must be created and controlled independently. Never share or commit private keys, sensitive artifacts, checkpoint bytes, private identifiers, sealed prompts or raw dataset contents to the public repository or Actions. The public JSON companion intentionally leaves identities, approvals and private evidence null. Obtain only public verification material and authenticated evidence via protected channels.

## Workflow for the authorized operators

1. Owner nominates real, distinct reviewers/custodian/evaluator/admin who agree to perform the checks; the independent trust administrator enrolls verified public keys and role constraints.
2. Dataset reviewers collect and review the immutable selected snapshot; record signed source-specific disposition and row verifier. Admission must pass the existing dataset registry gate.
3. Custodian provisions protected persistent CAS/root and fenced lease ownership; perform an isolated real restore drill only with the correct authorization. Reuse the earlier verified baseline and inventory runs instead of rerunning them.
4. Evaluator provisions an isolated runner and keeps sealed tests separate from training. Use the existing V3.1 case check/scorer and native measurements. Synthetic CI fixtures are not native evidence.
5. On protected storage, put six independently verified evidence digests into `evidence_pins`, pin `admission_evidence_sha256 = v31_completion.digest(evidence_pins)` in an exact held A0-A4 stage manifest, and call `build_approval_request`. Each authorized signer signs its exact canonical payload, including request digest, kind, role, verified identity, evidence hash, issue/expiry times and decision. `audit_approvals` requires independently verified signatures. No placeholder hash, key or unsigned approval is acceptable.
6. Obtain exact-stage approved-plan registration and fresh source-reviewed CPU PREPARE=READY; only then submit an independently authorized stage once, respecting existing leases and cost policy. Review each stage before moving to the next. No promotion without measured independent improvement.

The live controller reports an empty approved-plan list and exposes a CPU-only, no-paid-compute route. Its connected API does not expose reviewer enrollment, independent trust provisioning or administrative approved-plan registration. No new compute was submitted. A0-A4 remain held. When genuinely admitted evidence arrives, use the current source and workflow rather than repeat old runs.

**Owner's immediate action:** find and invite the real independent people in the table. No paid service is requested or required by this intake; free infrastructure availability still needs actual verification. The existing 80 passing CPU engineering tests remain the verified baseline.
