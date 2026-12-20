# Qwen480 infrastructure eligibility check — 2026-12-20

## Persistent storage

The original checkpoint is 960,309,750,784 bytes (about 960.3 GB decimal / 894.3 GiB), before indexes, decompression buffers, cache overhead or replicas.

| Service / allowance | Published free capacity | Finding |
|---|---:|---|
| GitHub Actions cache | 10 GB per repository | Not a persistent mounted volume; far below checkpoint size. Public standard GitHub-hosted runners are free for eligible public-repository jobs, but they do not provide a free 1 TB persistent model disk. |
| Google Cloud Storage Always Free | 5 GB-months | Not suitable for full checkpoint persistence. |
| RunPod Global Volume | First 100 GB free per account; above that billed | Still far below checkpoint size; compute is outside the GitHub-CPU-only execution rule. |

Sources: [GitHub Actions billing and cache allowance](https://docs.github.com/en/billing/concepts/product-billing/github-actions), [Google Cloud Storage pricing](https://cloud.google.com/storage/pricing), [RunPod storage overview](https://docs.runpod.io/storage/overview).

No verified legitimate free persistent storage option satisfies both the model size and execution restrictions. Do not split the checkpoint across accounts or use free tiers as an unrestricted storage cluster.

## Hosted inference

QwenCloud's current model catalogue includes qwen3-coder-480b-a35b-instruct. Its published quota policy says quotas are typically valid for 90 days, are Singapore-region-only, require payment information to activate, and inference becomes chargeable after quota expiry or depletion. The general policy describes per-model free quotas (typically 1 million tokens); it does not establish a guaranteed zero-cost, perpetual, BF16-specific endpoint for this project.

Sources: [QwenCloud free quota](https://docs.qwencloud.com/resources/free-quota), [QwenCloud documentation](https://docs.qwencloud.com/).

This is not admitted under the current rules: Qwen research is restricted to free GitHub Actions CPU execution, external API execution is not authorized, the quota is temporary/payment-profile-dependent, and the hosted numerical precision is not evidenced as the exact original BF16 path.

## Decision

- Persistent 960 GB free storage: BLOCKED.
- Free full-precision hosted inference satisfying the current execution policy: NOT VERIFIED / BLOCKED.
- No accounts, payment details, external services, or model weights were accessed or used during this investigation.
