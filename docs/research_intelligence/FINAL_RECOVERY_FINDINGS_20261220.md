# Final recovery execution findings — 2026-12-20

## Scope and integrity
- Recovery base: `f3043a2e14e72056efef13c18dbe45d5fe541250`; isolated branch: `research/final-recovery-execution-20261220`.
- This is a documentation-only evidence update. No model, checkpoint, production Worker, Databricks permission, dataset payload, authorization policy, or protected runtime was modified.
- Existing independent owner/evaluator/provider authorization requirements remain unchanged. No approval to replace or weaken them was inferred.

## Qwen480 request 004 — failure analysis from the original Actions job
- Existing run: [50651448167](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50651448167), real job 156294169708. Unit and plan jobs succeeded; real stage failed at the 1,500-second outer timeout (exit 124).
- The committed request `experiments/qwen480/requests/004.json` sets `timeout_minutes: 25` and `--deadline-minutes 25`, but does not pass `--checkpoint`.
- `ci_run.py` gives the subprocess the same 25-minute timeout. The outer process therefore kills the stage at the same boundary at which the inner stage would only check its deadline after a completed layer. This prevents a normal deadline receipt.
- `run_stage.py` creates the resumable per-layer `Checkpoint` only when `--checkpoint` is supplied. With the flag absent, the run has no per-layer checkpoint recovery. The upload step confirmed that `experiments/qwen480/work_q480/ckpt` did not exist.
- Ten of 62 official layer comparisons were recorded by the terminal receipt; no generated token, final meter, complete transfer, or valid speedup measurement exists. This is a bounded CPU/network execution timeout, not evidence of a numerical mismatch.
- Do not repeat request 004 or any full-model transfer. Before any new benchmark authorization, implement and test: (1) checkpoint-enabled, identity-bound resume; (2) outer timeout strictly greater than the inner deadline plus finalization margin; (3) durable layer-level progress/telemetry; (4) explicit per-attempt byte and wall-clock budgets; and (5) resume from the last verified checkpoint without re-fetching completed work. A fresh bounded transfer still requires separate owner approval.

## Single-owner custody assessment
- Existing evidence shows one human workspace/account administrator and six service principals, but no proof that any service principal is separately administered. Cloudflare also had only one accepted account-level administrator in the recovered evidence.
- Isolated service identities, least-privilege scopes, short-lived credentials, non-exportable signing keys, Ed25519 verification, immutable audit receipts, and revocation can materially reduce accidental misuse and blast radius.
- They do **not** create independent authorization if the same sole administrator can create/impersonate all identities, rotate every key, alter policies, deploy the signer, or recover all secrets. A sole operator cannot honestly be represented as independent owner, evaluator, provider, root custodian, and receipt signer.
- A single-owner mode is therefore a policy change, not a routine implementation detail. Existing multi-party authorization remains in force. Do not create production keys, deploy a signer, seed a root, grant a writer, or change policy until the owner explicitly approves a revised threat model and an independent external trust anchor is identified.
- A viable constrained design may let the sole owner initiate work while an external provider-controlled signer attests capacity/leases and an independently controlled evaluator signs held-out quality and contamination evidence. Owner-controlled service identities remain scoped execution agents, not independent human authorities. If independent external roles cannot be obtained, keep protected writes and training disabled.

## Dataset rights evidence — metadata only
- OpenR1-Math-220k publicly declares Apache-2.0 and describes DeepSeek-R1-generated traces over NuminaMath 1.5 prompts. Its card describes a mixture of prompt sources and use of Llama-3.3-70B-Instruct as judge for a subset. This is useful provenance but does not establish rights for every upstream row or all judge/model terms.
- OpenR1-Math-Raw likewise declares Apache-2.0, identifies AI-MO/NuminaMath-1.5 as its source, and identifies DeepSeek-R1-generated traces. The source card alone does not resolve source-problem rights or row-level provenance.
- NuminaMath-1.5 declares Apache-2.0, but its own card lists heterogeneous sources including online exam PDFs, forums, contest material, and synthetic data. Aggregate licensing is not a substitute for source-level rights and attribution review.
- DeepSeek's official R1 materials state MIT licensing and permit commercial use/distillation; this helps resolve the teacher model/output side for DeepSeek-R1 traces, but does not clear the source prompts or unrelated judge models.
- PrimeIntellect NuminaMath-QwQ-CoT-5M declares MIT on its card and lists 5.14M rows; exact source lineage and QwQ teacher terms still require itemized verification.
- Public metadata sources: https://huggingface.co/datasets/open-r1/OpenR1-Math-220k ; https://huggingface.co/datasets/open-r1/OpenR1-Math-Raw ; https://huggingface.co/datasets/project-numina/NuminaMath-1.5 ; https://huggingface.co/deepseek-ai/DeepSeek-R1 ; https://www.deepseek.com/en/news/deepseek-r1/ ; https://huggingface.co/datasets/PrimeIntellect/NuminaMath-QwQ-CoT-5M .
- These findings do not admit any dataset. Keep all 29 quarantined, with 0 admitted and 0 payload bytes downloaded, until immutable revision pins, source-level rights, row lineage, teacher/judge terms, contamination and independent signatures are complete.

## Current execution disposition
- Native training and checkpoint mutation: HOLD.
- Live Cloudflare custody deployment and signing: HOLD.
- Databricks storage capacity: unverified; the managed volume's blank storage location and successful 4 KiB fixture do not establish provider quota or remaining capacity.
- Dataset admission: 0/29.
- Qwen480 full-model acceleration: synthetic parity/transport results only; actual full-model speedup unproven.
- No paid resources, GPU, local training, main merge, production modification, authorization-policy revision, or repeated full-model transfer.
