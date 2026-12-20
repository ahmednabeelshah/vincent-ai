# Practical blocker status — 2026-12-21

## Cloudflare provider facts
- Authenticated account is the connected Vincent account. Existing SQLite-backed Durable Objects include `vincent-general-mcp_VincentGpuJournal` and `vincent-gpu-mcp_VincentRunRegistry`; these are existing live resources and were not modified.
- R2 is not enabled. The account R2 bucket-list API returns HTTP 403 / error 10042: "Please enable R2 through the Cloudflare Dashboard." No bucket, object, ACL, Worker, namespace, key, or production binding was created or changed.
- Cloudflare's current published R2 free tier is 10 GB-month Standard storage, 1 million Class A operations/month, 10 million Class B operations/month, and free egress. It is not a 10 GB entitlement beyond the free allowance; exceeding it can incur charges. Source: https://developers.cloudflare.com/r2/pricing/ (last updated 2026-12-15).
- Native parent checkpoint is 872,249,716 bytes (~0.872 GB). Parent + one candidate + one rollback generation is ~2.617 GB before optimizer/RNG, manifests, staging, other account usage and safety headroom. This fits the published 10 GB-month tier in theory, but the actual free headroom is unknown because R2 is disabled and account usage cannot be read. No allocation is claimed.
- Qwen480 BF16 checkpoint is 960,309,750,784 bytes (~960.3 GB), about 96 times the R2 free storage allowance before additional copies. R2 free tier is not a viable full-checkpoint solution.
- SQLite-backed Durable Objects provide strongly consistent transactional storage. Free-plan account storage limit is 5 GB; per SQL BLOB/row max is 8 MB. Appropriate for nonce/lease/fencing metadata, not 872 MB checkpoint objects. Sources: https://developers.cloudflare.com/durable-objects/api/sqlite-storage-api/ and https://developers.cloudflare.com/durable-objects/platform/limits/.
- Actual single-owner provider integration remains blocked on an isolated Worker/DO deployment, owner public-key fingerprint, and R2 enablement/headroom. Existing live Workers must not be repurposed. No activation or key creation occurred.

## Additive original dataset pathway
- Added `vincent-original-arithmetic-v1`: 360 original deterministic integer-arithmetic examples; 6 skills; 120 train, 120 dev, 120 retention; prompt-disjoint splits.
- No third-party corpus, model-generated annotation, or external text used. Each row carries source provenance and owner-controlled internal-research rights metadata. No open license grant is made.
- Manifest pins examples SHA-256: `4eed589dd51c3633534d3487fbac730019884010467934684324ee3b7f172c40`.
- This is additive. The existing 29 external dataset candidates are preserved. This source is only a candidate pathway, not admitted for native training: model-specific relevance, independent verification, contamination review, and training-plan approval remain required.
- Added deterministic generator and contract tests/workflow. GitHub Actions run `50664654435` SUCCESS on commit `7ef0fb3b0e91edf78371efc384014af35add3280`: 4 tests passed; 360 rows regenerated; committed JSONL and manifest matched generated artifacts byte-for-byte. This verifies deterministic construction and arithmetic/split contracts, not model relevance or training quality.

## Qwen480 continuation
- Created isolated branch `research/qwen480-streaming-followup-20261221` from `research/qwen480-full-cache-20261220`.
- Updated the bounded-prefetch contract workflow to include this follow-up branch. Run `50664494469` SUCCESS on commit `04ed814f6944a2a12a4ae418da57d5834d1b9040`: 14 tests passed (6 prefetch-window, 6 response-byte-budget, 2 timeout-receipt tests), CPU-only, offline fixtures.
- This validates existing bounded prefetch and byte-budget behavior; no new Qwen algorithmic optimization, real-weight reads, full-model benchmark, or speedup claim was produced. No Qwen code, weights, checkpoint, precision, or model revision changed.
- Preserve BF16, original 617,426,443 semantic coefficient count, pinned public revision, bounded cache/prefetch and no full persistent model storage.

## Native execution
- No native training submitted. Existing 16-step pilot remains terminal and must not be repeated.
- New original dataset is not yet admitted; provider-side free storage headroom and fenced writer custody are not verified; independent evaluator and final scope-bound activation are still absent.
- Do not start training or change live authorization until all gates are met and one consolidated final approval is issued.
