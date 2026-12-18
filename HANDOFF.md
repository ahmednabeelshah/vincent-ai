# Vincent Autonomous Scientist Phase 3 — Active Handoff (2026-12-18)

**Branch:** `research/vincent-autonomous-scientist`  
**Policy:** Free CPU only (`allow_gpu=false`, `allow_paid_compute=false`, `allow_external_llm_api=false`, `allow_auto_promotion=false`, `allow_indefinite_scheduling=false`). Canonical `research/vincent-unified` untouched.

## Verified Completed Milestones (DO NOT REPEAT)

| Scope | Run / Commit | Result | Archived Receipt |
|---|---|---|---|
| **Actual 617M Decision / Content / Continuation** | Private `428409781880058`, `697849198775270`, `468794554374217` | ALL `TERMINATED/SUCCESS` (full 617.43M / 520-tensor / 7.409 GB local exact continuation verified) | `docs/autonomous_scientist/receipts/private-468794554374217.json` |
| **Phase 3 8-Arm Retention & Tanh Negative** | `50239783251` (`89396d15`) | 0/8 passed strict retention; `advmath-aceb9c939243` lost to Tanh (`0.6524` vs `0.5661` MSE) | `docs/autonomous_scientist/receipts/50239783251.json` |
| **Phase 3 6-Arm Combined Distill+Credit** | `50242479167` (`2a81d8b0`) | 12/12 PASS; `dual_rate_anchor_distill_credit` preserved `0.75->0.75` exact retention (`delta=0.0`) | `docs/autonomous_scientist/receipts/50242479167.json` |
| **Phase 3 7-Arm Dual-Rate + AntitheticZeroInit** | `50244771731` (`b1470d94`) | 12/12 PASS; `+6.25%` excess (`0.43750` vs `0.37500`), `0.0` step-0 diff + 10/10 617M inner grads; `-0.125` retention | `docs/autonomous_scientist/receipts/50244771731.json` |
| **Phase 3 7-Arm Retention Frontier (FIRST QUALIFIED)** | `50249378699` (`41302774`) | **FIRST STRICT-POLICY QUALIFICATION:** `antithetic_two_phase_consolidate` (`0.54167`, `std=0.0`, `+6.25%` vs strongest control `0.47917`, `+8.33%` vs matched residual `0.45833`, **`0.75->0.75` exact retention `delta=0.0`**, `Holm p=0.000214`, OOD `0.4375`, CF `0.29167`) | `docs/autonomous_scientist/receipts/50249378699.json` |
| **Phase 3 3-Seed Trading Generalization & Cycle Consolidation** | `50251384752` (`56867fc3`) | **12/12 PASS (`135.5s`) + `phase3-validate` PASS (`178.6s`)**. Negative diagnostic preserved: direct-answer `trading` PnL scored `0.000` across all 4 arms without trace supervision (`causal` reached `0.472–0.500`, `ret_delta +0.194 to +0.222`). With `min_consolidation_steps=8`, Cycle 1 adaptive hit `0.75` exact retention (`delta=0.0`), and Cycle 2 `p3_cross_doma_cross_bank` beat **ALL 3 controls** (`0.4583` vs `0.4375` conv/fixed/random, `+0.0208` excess, OOD `0.50`, `std=0.0`) missing only retention by 1/8 (`0.6875`). | `docs/autonomous_scientist/receipts/50251384752.json` |

## Exact Next Executable Scientific Task (Programme A/B)

1. **Trace-Supervised Trading Decomposition Experiment:** Test `include_trace=True` (`gross=... - fees=... - funding=... = net`) paired with `antithetic_two_phase_consolidate` vs direct-answer and matched-residual controls on `trading` + `causal` (3–4 seeds) under unchanged `ImmutableAcceptancePolicy`.
2. **4-Seed High-Power Replication of `antithetic_two_phase_consolidate`:** Replicate the Run `50249378699` breakthrough on `logic`+`causal` across 4 seeds and a larger fresh confirmation panel (36 items × 4 seeds = 144 paired evaluations) to evaluate paired strong-control statistical significance (`holm_p_vs_strong_control`).
3. **Actual-617M Gate Status:** Remains **HOLD** pending remote durable CAS (`>= 7.41 GB`), distinct verifier principal, and approved dataset rights clearance (0 unapproved external shards).
