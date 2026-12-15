# V11 AI Studio research integration

The original AI Studio handoff, report, numeric results and checksums are retained in this directory. The source ZIP contained 27 regular files, including the manifest. All 26 payload checksums and byte counts matched, with 304,607 payload bytes. ZIP SHA-256 is `21581bfa47c1414e6df4ecc40ca58385406b89f42cb81c86060007dc5bfdd17f`. The manifest is unsigned. Verification establishes internal integrity. The archive includes neither real model checkpoints nor cached external teacher outputs.

| Surface | Integration result |
|---|---|
| Source archive and dependencies | Audited import paths, packaging, JSON, notebooks, subprocesses, and declared requirements. The CPU experiment uses the standard library. PyTorch and safetensors are exercised by the CPU job fixture. The notebooks use the Databricks ML runtime and avoid runtime package installation or a Python restart. |
| Cache and governance | Cache schema v2 hashes the full vocabulary map and exact weights and probabilities. Reviewed jobs additionally pin the complete file and an independently reviewed rights-receipt hash in the plan. The registry still contains 27 models and 29 datasets with zero external admissions. |
| Token alignment | The compact tokenizer verifies exact UTF-8 round trips. Byte-level BPE decodes the reversible GPT-2 alphabet. A student token longer than the aligned teacher span has no KD target. Sequence-only cache conversion exposes no logit vocabulary. |
| Learning rate and resume | The standalone compact trainer owns its adaptive schedule and state. Fixed-budget comparison arms disable adaptive selection. The Databricks adapter uses the core trainer's global per-group cosine schedule and the execution branch's append-only Volume journal. |
| Evaluator | The research evaluator scores six domains and records the three coding tasks as unscored pending a separately isolated code runner. The seven-domain task set remains intact. The compact student measures answer-token CE on independent probes. |
| Databricks notebooks | Notebook 01 runs the bounded synthetic CPU experiment and accepts an optional dedicated private Volume directory for state. Notebook 02 reads A10G hardware and can preflight a reviewed plan. The existing Jobs entrypoint owns training and evaluation. |

## Historical and independent experiments

The historical report was reproduced from commit `10767349f6ecab69ae1d7ae5e9bba846c2e98311` on GitHub Actions run [49454608582](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49454608582). The 3-seed original tokenizer learned merges from the full fixture including held-out text. Its reported replay CE used warm-up/training rows.

The five-seed follow-up fits tokenization only on 12 training and four replay sequences. The teacher caches contain the 12 training rows. Four validation rows are monitored at fixed steps. Final CE is measured on 24 capability probes and four distinct retention prompts. Each trained arm uses 24 updates, 72 training and 72 replay sequences, and the same per-seed sampling schedule. KD adds objective arithmetic. The synthetic parent receives eight replay warm-up updates. The scratch SFT arm starts before warm-up and uses its own initial replay prior. The sequence-CE and supervised arms share verified targets and are expected to match on this fixture. The shuffled control preserves the recipient positions eligible for KD. A paired bootstrap across seeds uses a fixed practical threshold of 0.05 CE in either direction. The small synthetic fixture limits uncertainty and scope to this recipe.

## Reviewed job inputs

In an interactive notebook, set `vincent_git_root` if the working directory is outside the Vincent Git checkout. Databricks documents that the [serverless working directory is not guaranteed](https://docs.databricks.com/aws/en/files/workspace-modules).

Use the existing plan and pin the source and the plan through the execution infrastructure described in [V11 execution](../research/v11_execution.md). A teacher entry can specify `format: "research-cache"`, the sibling JSON `file`, the complete file's `sha256` and the reviewed `license_receipt_sha256`. Core-format teacher inputs retain their existing contract. Both require authorized input provenance. The research cache format accepts only training and replay rows. An evaluation entry with `format: "research-seven-domain"` uses the research verifier and explicitly records unscored coding task IDs. The synthetic fixture cache exists for CI and screening.

Live Databricks, the private V10 candidate, real teacher caches, CUDA numerical parity, and production capability remain outside the validation evidence from GitHub CI.

## Verified GitHub results

| Experiment | SFT held-out CE | Multi-teacher held-out CE | Evidence |
|---|---:|---:|---|
| Original protocol, 3 seeds | 1.90184 | 2.21480 | [Reproduction job](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49454608582/job/152236339907) |
| Independent protocol, 5 seeds | 2.185941 | 2.594406 | [Screening job](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49456114320/job/152241427817) |

Mean paired KD-minus-SFT difference was +0.40847 CE, with a 95% seed-bootstrap interval of +0.27443 to +0.56894. KD-minus-shuffled was −0.01422 CE, with interval −0.03508 to +0.00625. Independent retention CE was 2.842075 for the synthetic parent, 1.945185 for SFT and 2.387030 for multi-teacher KD. Both trained arms improved on the parent on the retention panel. SFT performed better than KD there as well.

GitHub Actions [49456114320](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49456114320) passed both jobs for source `bb7d95bff4b7d526a15ecd7d7e4c8da41d1d7b7c`. Regression job 152241428203 passed 149 tests with one existing V10 tensor-conversion warning. It exercised real PyTorch CPU training and checkpoint reload on fixtures, the reviewed plan bridge, and both notebook sources. The [artifact](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49456114320/artifacts/16840840212) ZIP SHA-256 is `422898dccda48f12ea31d6512d9753630e0a5d75b65a672518a624bbced642aa`. The [exact JSON result](independent_cpu_screening_results.json) is retained here.

The model and dataset identities match the canonical inventories exactly. [Integration source hashes](INTEGRATION_SHA256.json) pin the tested files. The root Claude manifest remains a historical record of the Claude snapshot. The trainer on this branch carries the bounded-execution changes from the Codex execution branch.
