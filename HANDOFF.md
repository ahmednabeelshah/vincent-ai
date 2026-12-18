# Vincent Autonomous Scientist Phase 3 — Active Handoff (2026-12-18)

**Branch:** `research/vincent-autonomous-scientist`  
**Canonical / Isolated Policy:** Free CPU only (`allow_gpu=false`, `allow_paid_compute=false`, `allow_external_llm_api=false`, `allow_auto_promotion=false`, `allow_indefinite_scheduling=false`). Canonical `research/vincent-unified` untouched.

## Verified Completed Milestones (DO NOT REPEAT)

| Scope | Run / Commit | Result | Archived Receipt |
|---|---|---|---|
| **Phase 1 VIF CPU Demo** | `50220658280` (`e35f420f`) | Both jobs SUCCESS (single seed; superiority unestablished) | `research/vincent-intelligence-factory`: `docs/intelligence_factory/receipts/50220658280.json` |
| **Phase 2 VRI CPU Demo** | `50222921395` (`9bfe7041`) | Both jobs SUCCESS (matched controls; retention drop 75%->50%) | `research/vincent-research-intelligence`: `docs/research_intelligence/receipts/50222921395.json` |
| **Actual 617M Decision Probe** | Private `428409781880058` | `TERMINATED/SUCCESS` (0/8 top-1, rank 39.375, 0 steps) | `docs/research_intelligence/receipts/private-428409781880058.json` |
| **Actual 617M Content Parity** | Private `697849198775270` | `TERMINATED/SUCCESS` (27 banks/56 blocks, 16,642 ext params, 8/8 argmax, 1.584x/1.827x) | `docs/research_intelligence/receipts/private-697849198775270.json` |
| **Actual 617M Full-Local Continuation** | Private `468794554374217` (`f5b9df72`) | `TERMINATED/SUCCESS` (617.43M / 520 tensors / 7.409 GB / 317 shards / 977 segs, `next_update_exact=true`, 3.347 GB peak RSS, 533.98s) | `docs/autonomous_scientist/receipts/private-468794554374217.json` |
| **Phase 3 8-Arm Retention & Tanh Negative** | `50239783251` (`89396d15`) | 0/8 passed strict retention; `advmath-aceb9c939243` lost to Tanh (0.6524 vs 0.5661 MSE) | `docs/autonomous_scientist/receipts/50239783251.json` |
| **Phase 3 6-Arm Combined Distill+Credit** | `50242479167` (`2a81d8b0`) | Both jobs SUCCESS; `dual_rate_anchor_distill_credit` achieved 0.75->0.75 exact retention (delta=0.0, +0.1667 gain, Holm p=0.0156) but trailed unconstrained controls (0.39583, -0.0625 ret); Cycles 1-2 used retention-violating `first_divergence_credit` | `docs/autonomous_scientist/receipts/50242479167.json` |

## Current Active Round (Round 3 — Retention-Plasticity Frontier)

- Implemented `vincent/scientist/retention_frontier.py` (`RetentionFrontierLab`) with 3 new selective retention mechanisms (`fisher_selective_dual_rate_credit`, `adaptive_kl_lagrange_credit`, `two_phase_plasticity_consolidation`) vs matched controls (`first_divergence_credit`, `dual_rate_anchor_distill_credit`).
- Upgraded `demo.py` mechanism selector to zero-leakage **calibration-retention-feasible** selection (exploratory accuracy subject to `calibration_retention_delta >= -0.02`, strictly disjoint from sealed retention and fresh confirmation panels).
- GitHub Actions `.github/workflows/vincent-autonomous-scientist.yml` (`unit-tests` + `phase3-validate`) triggered on this commit.

## Vincent Research Controller MCP Diagnostic

- Working: `vincent_general_capabilities`, `vincent_general_review_file`, `research_collect_results`.
- Blocked on GitHub fetch routes (`research_recover_project` branches, `research_read_files`, `research_validate_package`): Cloudflare Worker error `Invalid redirect value. Use "follow" or "manual". To use "error", enable the fetch_redirect_error compatibility flag.`
- Workaround: Use `research_collect_results` + `vincent_general_review_file` on Vincent Research Controller and GitHub MCP for repository reads/writes until the Worker compatibility flag or `redirect: "follow"` is fixed.

## Exact Next Executable Task

1. Inspect terminal logs of the GitHub Actions run triggered by this commit (`Vincent Autonomous Scientist Phase 3 public CPU`: `unit-tests` and `phase3-validate`).
2. Archive its `PHASE3_VALIDATION_RECEIPT` JSON under `docs/autonomous_scientist/receipts/<run_id>.json` preserving all positive and negative results honestly.
3. Verify whether any Round 3 mechanism closes the plasticity gap at `retention_delta >= -0.02` AND whether Cycle 1/2 retention regression is resolved under calibration-retention-feasible selection.
4. On `research/vincent-integrated-intelligence`, verify `vincent-decision-credit.yml` passes on `retention_protected_credit_loss`, then keep actual-617M persistent learning HOLD until remote CAS capacity (>=7.41 GB), distinct verifier principal, and dataset rights are explicitly cleared.
