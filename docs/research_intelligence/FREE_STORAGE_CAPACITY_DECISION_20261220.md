# Free infrastructure and storage capacity decision — 2026-12-20

## Decision

**Full BF16 Qwen480 storage: BLOCKED under the current free-only/no-GPU policy.** The immutable source checkpoint is 960,309,750,784 bytes (about 960.3 GB decimal / 894.3 GiB), before temporary transfer parts, cache, indexes, optimizer state, candidate generations and rollback retention. The reviewed free storage ceilings are materially smaller: GitHub Actions cache 10 GB/repository, Google Cloud Storage Always Free 5 GB-months, and RunPod Global Volume first 100 GB (and RunPod is outside the GitHub-CPU-only execution route). No compliant free persistent 1 TB allocation has been verified. Do not fragment the checkpoint across accounts or stitch free tiers into an unapproved storage cluster.

## What is verified in the connected Databricks route

- The connected secondary workspace advertises `research-cpu-v1`, accelerator CPU, `paid_compute=false`, automatic run registration and a free CPU review/prepare path. This is a supported execution capability, not a storage quota.
- The general capability response reports `execute_scope_verified=true`, `checkpoint_scope_in_token=true`, but `checkpoint_permission_in_token=false`. It explicitly says checkpoint scope diagnostics do not establish file access.
- Existing history documents a successful 4 KiB persistence fixture in a Unity Catalog volume. That proves only that a 4 KiB write/read round-trip worked at that time.
- The approved-plan list is empty. No new run or compute was submitted in this check.
- The volume's backing storage location, provider byte ceiling, current used bytes, reserved bytes, lifecycle/versioning overhead and quota remain unverified. No storage-capacity API is exposed by the connected Databricks tools used here.

## Practical free-only storage plan

1. Use GitHub repository objects only for public source, small sanitized receipts and manifests. GitHub Actions cache is disposable acceleration cache, not custody storage. Never put private checkpoints or private datasets in public artifacts/cache.
2. Use the existing private Unity Catalog volume only for small research metadata and candidate assets whose complete generation envelope fits a provider-attested allocation. Before use, obtain the exact volume backing location and provider-side quota/usage statement; the existing 4 KiB fixture is not sufficient.
3. For each candidate generation, reserve bytes for current candidate + optimizer + scheduler + RNG + staging upload + previous immutable generation + rollback + metadata + safety headroom. Enforce allocation in the transactional root before writing.
4. Keep original Qwen480 BF16 weights read-only and remote. This does not solve full-model execution: the present CPU throughput/transfer evidence and no-free-1-TB-storage result mean a realistic full-model CPU training or benchmark path is not presently viable.
5. Do not switch to hosted inference, external storage, GPU, paid services or local execution to work around this limit.

## Native training readiness

The free Databricks CPU workload exists, but training is not ready: no approved plan is registered; the storage allocation is not attested; checkpoint permission is not verified for actual file access; dataset admission remains 0/29; and the single-owner policy is draft only. The native CPU route may be used for reviewed, non-sensitive CPU preparation after exact source review and successful pinned research CI, but no training submission is authorized.

## Sources and limits

Prior resource review: GitHub Actions billing/cache, Google Cloud Storage pricing and RunPod storage overview (links in `docs/qwen480/INFRASTRUCTURE_LIMITS.md`). This decision does not claim that the list of providers is exhaustive. It records that no supported free 1 TB allocation satisfying the stated constraints has been verified.


## Native V9B checkpoint distinction

The native V9B private release is materially smaller than Qwen480: six assets totaling 872,249,716 bytes (~872 MB). A prior Databricks CPU read-only baseline successfully read and hash-verified the 16-entry private-volume checkpoint inventory. That is evidence that the existing parent is accessible, not evidence that the volume has enough remaining capacity for a candidate generation plus optimizer/RNG state, staging, rollback and retention. No provider-side allocation statement or remaining-byte quota is available in the connected tools. Therefore native candidate writes remain on HOLD even though the parent read succeeded.
