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
| **Phase 3 7-Arm Retention Frontier (FIRST QUALIFIED)** | `50249378699` (`41302774`) | `antithetic_two_phase_consolidate` (`0.54167`, `std=0.0`, `+6.25%` vs strongest control `0.47917`, `0.75->0.75` retention, `Holm p=0.000214`) | `docs/autonomous_scientist/receipts/50249378699.json` |
| **Phase 3 3-Seed Trading/Causal Audit** | `50251384752` (`56867fc3`) | Both jobs SUCCESS; honest negative on direct-answer `trading` (`0.000`), `causal` `0.472–0.500`; archived at `docs/autonomous_scientist/receipts/50251384752.json` | `docs/autonomous_scientist/receipts/50251384752.json` |

## New Module Added (`311f0a4b`)

- `vincent/scientist/replication_ablation.py`: `ReplicationAndAblationLab` (`run_5seed_replication`, `run_consolidation_ablation`, `train_scheduled_two_phase_arm`) with separate `qualified_strong_control` gate accounting for paired item/seed dependence (`mcnemar_p_vs_strong_control`, `holm_p_vs_strong_control`, `bootstrap_delta_vs_strong_control_ci`).

## Exact Next Executable Task

1. Run 5-seed independent replication + consolidation duration/adaptive ablation on fresh panels (`>= 144` paired evaluations) and archive receipt.
2. Add trace-supervised trading decomposition test (`include_trace=True`) to diagnose the `0.000` trading accuracy.
3. Keep actual-617M persistent learning **HOLD** until remote durable CAS (`>= 7.41 GB`), distinct verifier identity, and dataset rights are explicitly verified.
