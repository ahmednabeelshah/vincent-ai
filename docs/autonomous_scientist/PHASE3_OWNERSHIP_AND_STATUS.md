# Vincent Unified Phases 1–3 — Transferred Primary Ownership & Operational Ledger

**Primary Owner:** Gemini (Phases 1, 2, and 3 consolidated; ChatGPT Work discontinued)  
**Active Development Branch:** `research/vincent-autonomous-scientist`  
**Canonical Immutable Branch:** `research/vincent-unified` (`bab6139dfe0d347875712c50a7cd6af371dcb041` — untouched)  
**Phase 1/2 Reference Branch:** `research/vincent-integrated-intelligence` (`38ad9107815229d280284eabad781621bb09805e` — preserved)

## 1. Verified Actual 617.43M Private CPU Runs (Do Not Repeat)

| Run ID | Scope | Status | Verified Engineering Findings | Receipt |
|---|---|---|---|---|
| `428409781880058` | Decision diagnostic (0 updates) | `TERMINATED/SUCCESS` | 4 train-only pairs (8 decisions), `0/8` top-1, mean rank `39.375`, largest-grad bank had negative omission contribution | `docs/research_intelligence/receipts/private-428409781880058.json` |
| `697849198775270` | Native content-history engineering (0 updates) | `TERMINATED/SUCCESS` | 27 banks / 56 blocks, `16,642` ext params, bitwise parent equality, `8/8` argmax parity, `1.584x–1.827x` cached speedup on 2 short prefixes | `docs/research_intelligence/receipts/private-697849198775270.json` |
| `468794554374217` | Full-network 617M local exact continuation (3 stress steps) | `TERMINATED/SUCCESS` | `617,426,443` params, `520` logical tensors, `7.41 GB` (`317` shards / `977` segments), bit-exact weights/moments/clocks/RNG & next update, `3.12 GiB` peak RSS, `0` remote bytes | `docs/research_intelligence/receipts/private-468794554374217.json` |

## 2. Archived Public Synthetic Negative Results (`50239783251`)

- **Receipt:** `docs/autonomous_scientist/receipts/50239783251.json` (commit `89396d15`).
- **8-Mechanism Retention Study:** `0/8` mechanisms satisfied the strict retention gate (`retention_delta >= -0.02`). Best single mechanisms: `parent_output_distillation` (`43.75%` acc, `68.75%` ret, `-0.0625`) and `first_divergence_credit` (`41.67%` acc, `68.75%` ret, `-0.0625`, OOD `68.75%`, CF `25.0%`).
- **Invented Activation Benchmark:** `mul(gate_blend(x, mul(2.0000, x)), sigmoid(x))` scored `0.652419` MSE vs `Tanh` `0.566107` (`delta = -0.086312`, failed).
- **Matched-Budget Cycles 1 & 2:** `search_budget_matched: true`, `strategy_superiority_claim_allowed: false` (0/4 invented arms qualified).

## 3. Active Combined-Mechanism Research Track (Next Scientific Iteration)

Diagnosed root cause of the `-0.0625` retention drop in `parent_output_distillation` / `first_divergence_credit`: PyTorch `F.kl_div(..., reduction="batchmean")` on 3D `[B, T, V]` tensors diluted KL over prompt + padding tokens while leaving retained answer decision margins unprotected.

Four targeted combined mechanisms are now evaluated head-to-head against matched single-mechanism, unexpanded, and parameter-matched residual controls under the **unchanged** `retention_delta >= -0.02` gate:
1. `answer_focused_distill_credit`
2. `distill_credit_pcgrad`
3. `distill_credit_fisher_anchor`
4. `frozen_parent_distilled_ext`
