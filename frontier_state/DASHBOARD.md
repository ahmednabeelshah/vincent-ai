# Vincent AI Autonomous Frontier Research Dashboard

- **Updated (UTC):** `2026-12-26T13:32:30.248373+00:00`
- **Status:** `COMPLETED_MEANINGFUL` | **Scope:** `PUBLIC_SYNTHETIC_CPU_ONLY` (`actual_model: false`)
- **Workflow Run ID:** `51954637834` | **Commit:** `7b435b674033c42bb153c149abd13e089fad3462`
- **Cost:** INR 0 | **Databricks calls:** `0` | **GPU used:** `false` | **External AI dependency:** `none`

## Summary Metrics

| Metric | Value |
|---|---:|
| Hypotheses generated | 396 |
| Queued / Running / Completed | 2 / 0 / 390 |
| Accepted / Inconclusive / Rejected | 20 / 178 / 192 |
| Cycles completed (consecutive meaningful) | 358 (130) |
| CPU hours consumed | 2.481395 |
| Peak RAM (MiB) | 835.1 |
| Throughput (seeds/CPU-min) | 13.07 |
| Permanent fingerprints (historical imports) | 400 (10) |
| Duplicates prevented (exact / semantic) | 3 / 4669 |
| Interrupted leases reclaimed | 0 |
| Autonomous error corrections (deterministic rules) | 0 |

## Hardware Admission
- CPU: `INTEL(R) XEON(R) PLATINUM 8573C` (4 vCPU), SIMD: `sse4_2,avx2,fma,avx512f,avx512_vnni,avx512_bf16`
- Available RAM: `14765.4 MiB`, PyTorch: `2.11.0+cpu`

## Completed Benchmark Results

| Experiment ID | Track | Tier | Status | Delta (pp) | 95% CI (pp) | Retention Ratio | CPU (s) |
|---|---|---|---|---:|---|---:|---:|
| `AUTO-ADAPTI-CEFD8D` | `adaptive_fusion` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.22 | [-4.16, +4.61] | 0.910 | 42.92 |
| `AUTO-ALGORI-B60F30` | `algorithm_discovery` | `tier2_multistep_ood` | **REJECTED** | -1.29 | [-3.86, +1.27] | 0.974 | 43.67 |
| `AUTO-DYNAMI-CA7019` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | +1.61 | [+1.07, +2.14] | 1.026 | 17.49 |
| `AUTO-EFFICI-1AA492` | `efficiency_cpu` | `tier2_multistep_ood` | **ACCEPTED** | -0.22 | [-2.82, +2.37] | 1.015 | 11.76 |
| `AUTO-HIERAR-697E90` | `hierarchical_memory` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.49 | [-4.76, +5.74] | 0.953 | 21.65 |
| `AUTO-META_S-B8BDB8` | `meta_self_supervised` | `tier2_multistep_ood` | **REJECTED** | -0.31 | [-2.69, +2.06] | 0.964 | 15.14 |
| `AUTO-NONSTA-80F87B` | `nonstandard_training` | `tier2_multistep_ood` | **REJECTED** | -3.26 | [-6.38, -0.14] | 1.055 | 14.90 |
| `AUTO-NOVEL_-AD1B46` | `novel_arch_learning` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.40 | [-3.65, +4.45] | 1.085 | 12.06 |
| `AUTO-SCIENT-C51412` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -1.34 | [-4.79, +2.12] | 1.116 | 29.05 |
| `AUTO-SELF_C-1DA641` | `self_code_correction` | `tier3_code_repair` | **ACCEPTED** | +27.81 | [+16.36, +39.26] | 1.000 | 8.69 |
| `COMBO-EXP-CONTIN-0-X-EXP-ADAPTI-1` | `scientific_discovery` | `tier1_modular` | **REJECTED** | -0.33 | [-4.19, +3.54] | 1.004 | 25.37 |
| `COMBO-EXP-CONTIN-4-X-EXP-ADAPTI-1` | `scientific_discovery` | `tier1_modular` | **INCONCLUSIVE** | +0.43 | [-3.82, +4.69] | 0.991 | 9.09 |
| `COMBO-EXP-DYNAMI-1-X-EXP-ADAPTI-9` | `scientific_discovery` | `tier1_modular` | **INCONCLUSIVE** | +0.98 | [-4.93, +6.89] | 1.000 | 30.48 |
| `COMBO-EXP-EFFICI-5-X-EXP-ADAPTI-1` | `scientific_discovery` | `tier1_modular` | **ACCEPTED** | +2.94 | [+1.91, +3.96] | 0.996 | 16.60 |
| `COMBO-EXP-EFFICI-7-X-EXP-ADAPTI-E` | `scientific_discovery` | `tier1_modular` | **ACCEPTED** | +2.72 | [+1.21, +4.23] | 0.996 | 29.62 |
| `COMBO-EXP-EFFICI-D-X-EXP-ADAPTI-8` | `scientific_discovery` | `tier1_modular` | **INCONCLUSIVE** | +0.22 | [-3.34, +3.77] | 1.000 | 24.28 |
| `COMBO-EXP-SELF_C-4-X-EXP-ADAPTI-E` | `scientific_discovery` | `tier1_modular` | **REJECTED** | -0.11 | [-1.22, +1.00] | 0.996 | 31.74 |
| `COMBO-H-006-INT8-O-X-H-004-MUON-O` | `scientific_discovery` | `tier1_modular` | **INCONCLUSIVE** | +0.54 | [-3.24, +4.33] | 1.000 | 14.04 |
| `COMBO-H-013-CODE-E-X-H-004-MUON-O` | `scientific_discovery` | `tier1_modular` | **INCONCLUSIVE** | +0.54 | [-3.24, +4.33] | 1.000 | 17.76 |
| `EXP-ADAPTI-111CB6` | `adaptive_fusion` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.00 | [-2.49, +2.49] | 0.986 | 24.19 |
| `EXP-ADAPTI-111CB6-CONF` | `adaptive_fusion` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.18 | [-2.38, +2.74] | 1.051 | 31.20 |
| `EXP-ADAPTI-11CA57` | `adaptive_fusion` | `tier2_multistep_ood` | **REJECTED** | -0.31 | [-0.98, +0.35] | 1.007 | 16.37 |
| `EXP-ADAPTI-121C66` | `adaptive_fusion` | `tier2_multistep_ood` | **REJECTED** | -0.04 | [-2.54, +2.45] | 1.008 | 20.77 |
| `EXP-ADAPTI-267996` | `adaptive_fusion` | `tier2_multistep_ood` | **REJECTED** | -0.09 | [-3.01, +2.83] | 0.929 | 13.42 |
| `EXP-ADAPTI-3D08F7` | `adaptive_fusion` | `tier2_multistep_ood` | **REJECTED** | -0.36 | [-1.11, +0.39] | 0.993 | 23.41 |
| `EXP-ADAPTI-3F7EBF` | `adaptive_fusion` | `tier2_multistep_ood` | **REJECTED** | -0.31 | [-1.06, +0.44] | 1.057 | 18.50 |
| `EXP-ADAPTI-479FAF` | `adaptive_fusion` | `tier2_multistep_ood` | **REJECTED** | -0.22 | [-1.64, +1.19] | 1.025 | 17.02 |
| `EXP-ADAPTI-56AC76` | `adaptive_fusion` | `tier2_multistep_ood` | **REJECTED** | -0.31 | [-0.46, -0.16] | 1.007 | 19.26 |
| `EXP-ADAPTI-5A389A` | `adaptive_fusion` | `tier2_multistep_ood` | **REJECTED** | -0.45 | [-2.56, +1.66] | 1.006 | 26.63 |
| `EXP-ADAPTI-5B5CA2` | `adaptive_fusion` | `tier2_multistep_ood` | **REJECTED** | -0.31 | [-1.20, +0.58] | 1.074 | 11.15 |
| `EXP-ADAPTI-73988F` | `adaptive_fusion` | `tier2_multistep_ood` | **INCONCLUSIVE** | +1.21 | [-0.01, +2.42] | 0.993 | 15.21 |
| `EXP-ADAPTI-73988F-CONF` | `adaptive_fusion` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.58 | [-2.90, +4.06] | 1.017 | 21.30 |
| `EXP-ADAPTI-73DB8A` | `adaptive_fusion` | `tier2_multistep_ood` | **REJECTED** | -0.94 | [-3.53, +1.66] | 0.948 | 10.48 |
| `EXP-ADAPTI-855566` | `adaptive_fusion` | `tier2_multistep_ood` | **INCONCLUSIVE** | +1.07 | [-0.56, +2.70] | 1.058 | 16.55 |
| `EXP-ADAPTI-855566-CONF` | `adaptive_fusion` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.80 | [-0.96, +2.56] | 1.036 | 17.23 |
| `EXP-ADAPTI-8C035C` | `adaptive_fusion` | `tier2_multistep_ood` | **REJECTED** | -0.27 | [-1.47, +0.93] | 1.029 | 13.57 |
| `EXP-ADAPTI-91C7CB` | `adaptive_fusion` | `tier1_modular` | **INCONCLUSIVE** | +0.87 | [-2.46, +4.20] | 0.934 | 43.17 |
| `EXP-ADAPTI-91C7CB-CONF` | `adaptive_fusion` | `tier1_modular` | **REJECTED** | -8.04 | [-15.27, -0.82] | 0.903 | 56.30 |
| `EXP-ADAPTI-9FA66A` | `adaptive_fusion` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.62 | [-1.06, +2.31] | 0.993 | 21.77 |
| `EXP-ADAPTI-9FA66A-CONF` | `adaptive_fusion` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.22 | [-0.48, +0.93] | 1.058 | 27.80 |
| `EXP-ADAPTI-B999D0` | `adaptive_computation` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.45 | [-0.99, +1.89] | 1.004 | 35.82 |
| `EXP-ADAPTI-B999D0-CONF` | `adaptive_computation` | `tier2_multistep_ood` | **REJECTED** | -1.79 | [-6.14, +2.57] | 0.838 | 60.70 |
| `EXP-ADAPTI-D34142` | `adaptive_fusion` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.27 | [-0.85, +1.38] | 0.997 | 19.71 |
| `EXP-ADAPTI-D34142-CONF` | `adaptive_fusion` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.22 | [-0.43, +0.87] | 0.992 | 43.93 |
| `EXP-ADAPTI-DBECB5` | `adaptive_fusion` | `tier2_multistep_ood` | **REJECTED** | -0.27 | [-1.01, +0.48] | 1.000 | 18.73 |
| `EXP-ADAPTI-E7488E` | `adaptive_fusion` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.04 | [-1.70, +1.79] | 1.048 | 31.57 |
| `EXP-ADAPTI-E7488E-CONF` | `adaptive_fusion` | `tier2_multistep_ood` | **REJECTED** | -0.71 | [-2.52, +1.10] | 0.875 | 30.46 |
| `EXP-ADAPTI-E792CC` | `adaptive_fusion` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.09 | [-3.02, +3.20] | 1.069 | 14.94 |
| `EXP-ADAPTI-E792CC-CONF` | `adaptive_fusion` | `tier2_multistep_ood` | **INCONCLUSIVE** | +1.83 | [-2.03, +5.69] | 0.990 | 20.74 |
| `EXP-ADAPTI-F5A660` | `adaptive_fusion` | `tier2_multistep_ood` | **REJECTED** | -0.13 | [-4.01, +3.74] | 0.986 | 20.29 |
| `EXP-ADAPTI-FB9398` | `adaptive_fusion` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.40 | [-1.84, +2.64] | 1.038 | 18.89 |
| `EXP-ADAPTI-FB9398-CONF` | `adaptive_fusion` | `tier2_multistep_ood` | **REJECTED** | -0.18 | [-3.33, +2.97] | 1.124 | 26.21 |
| `EXP-ALGORI-0858F6` | `algorithm_discovery` | `tier1_modular` | **INCONCLUSIVE** | +1.52 | [-1.69, +4.74] | 0.991 | 65.06 |
| `EXP-ALGORI-0858F6-CONF` | `algorithm_discovery` | `tier1_modular` | **INCONCLUSIVE** | +0.22 | [-2.71, +3.14] | 0.987 | 37.93 |
| `EXP-CONTIN-09087A` | `continual_retention` | `tier2_multistep_ood` | **ACCEPTED** | +2.50 | [+0.55, +4.45] | 1.101 | 17.76 |
| `EXP-CONTIN-09087A-REP-OOD` | `continual_retention` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.76 | [-1.86, +3.38] | 0.974 | 17.87 |
| `EXP-CONTIN-203A0F` | `continual_retention` | `tier2_multistep_ood` | **INCONCLUSIVE** | +1.38 | [-5.50, +8.27] | 1.079 | 14.76 |
| `EXP-CONTIN-203A0F-CONF` | `continual_retention` | `tier2_multistep_ood` | **REJECTED** | -2.05 | [-7.61, +3.50] | 0.927 | 20.57 |
| `EXP-CONTIN-24C70C` | `continual_retention` | `tier2_multistep_ood` | **REJECTED** | -0.22 | [-3.21, +2.77] | 1.006 | 9.39 |
| `EXP-CONTIN-377934` | `continual_retention` | `tier2_multistep_ood` | **REJECTED** | -0.85 | [-3.68, +1.99] | 0.952 | 9.80 |
| `EXP-CONTIN-3F178F` | `continual_retention` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.71 | [-5.59, +7.01] | 1.065 | 16.37 |
| `EXP-CONTIN-3F178F-CONF` | `continual_retention` | `tier2_multistep_ood` | **INCONCLUSIVE** | +1.47 | [-2.66, +5.61] | 0.963 | 22.74 |
| `EXP-CONTIN-407F5B` | `continual_retention` | `tier2_multistep_ood` | **INCONCLUSIVE** | +1.92 | [-4.54, +8.37] | 0.909 | 11.15 |
| `EXP-CONTIN-407F5B-CONF` | `continual_retention` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.36 | [-1.53, +2.24] | 1.070 | 15.59 |
| `EXP-CONTIN-4875CF` | `continual_retention` | `tier2_multistep_ood` | **ACCEPTED** | +2.59 | [+0.50, +4.68] | 1.200 | 14.94 |
| `EXP-CONTIN-4875CF-REP-OOD` | `continual_retention` | `tier2_multistep_ood` | **REJECTED** | -0.13 | [-5.38, +5.11] | 0.915 | 14.89 |
| `EXP-CONTIN-4BA49B` | `continual_retention` | `tier2_multistep_ood` | **REJECTED** | -0.45 | [-3.40, +2.51] | 0.895 | 11.18 |
| `EXP-CONTIN-505356` | `continual_retention` | `tier2_multistep_ood` | **REJECTED** | -1.03 | [-5.09, +3.04] | 0.979 | 20.65 |
| `EXP-CONTIN-5A87B1` | `continual_retention` | `tier2_multistep_ood` | **INCONCLUSIVE** | +2.59 | [-1.19, +6.37] | 0.947 | 16.86 |
| `EXP-CONTIN-5A87B1-CONF` | `continual_retention` | `tier2_multistep_ood` | **REJECTED** | -2.81 | [-7.10, +1.48] | 0.902 | 19.70 |
| `EXP-CONTIN-5BA104` | `continual_retention` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.49 | [-5.22, +6.21] | 0.974 | 14.62 |
| `EXP-CONTIN-5BA104-CONF` | `continual_retention` | `tier2_multistep_ood` | **REJECTED** | -1.61 | [-8.21, +5.00] | 0.945 | 20.25 |
| `EXP-CONTIN-B519D8` | `continual_retention` | `tier2_multistep_ood` | **INCONCLUSIVE** | +1.07 | [-3.63, +5.77] | 0.958 | 19.95 |
| `EXP-CONTIN-B519D8-CONF` | `continual_retention` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.40 | [-3.25, +4.05] | 0.939 | 27.92 |
| `EXP-CONTIN-D11027` | `continual_retention` | `tier2_multistep_ood` | **INCONCLUSIVE** | +1.65 | [-2.87, +6.17] | 1.016 | 22.31 |
| `EXP-CONTIN-D11027-CONF` | `continual_retention` | `tier2_multistep_ood` | **REJECTED** | -0.27 | [-2.26, +1.73] | 1.027 | 19.35 |
| `EXP-CONTIN-EE8CF4` | `continual_retention` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.49 | [-2.22, +3.20] | 0.971 | 29.57 |
| `EXP-CONTIN-EE8CF4-CONF` | `continual_retention` | `tier2_multistep_ood` | **REJECTED** | -2.28 | [-7.64, +3.08] | 0.993 | 34.56 |
| `EXP-CONTIN-EFBEE7` | `continual_retention` | `tier2_multistep_ood` | **REJECTED** | -0.00 | [-3.23, +3.23] | 1.035 | 14.15 |
| `EXP-CONTIN-F7296B` | `continual_retention` | `tier2_multistep_ood` | **INCONCLUSIVE** | +1.61 | [-0.72, +3.94] | 0.981 | 15.24 |
| `EXP-CONTIN-F7296B-CONF` | `continual_retention` | `tier2_multistep_ood` | **REJECTED** | -1.70 | [-6.79, +3.40] | 0.986 | 19.37 |
| `EXP-CONTIN-FA7302` | `continual_retention` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.62 | [-3.00, +4.25] | 1.004 | 16.49 |
| `EXP-CONTIN-FA7302-CONF` | `continual_retention` | `tier2_multistep_ood` | **REJECTED** | -2.68 | [-8.40, +3.04] | 0.996 | 22.92 |
| `EXP-DYNAMI-141A2F` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | -1.16 | [-3.78, +1.46] | 1.078 | 17.99 |
| `EXP-DYNAMI-1666D5` | `dynamic_growth` | `tier2_multistep_ood` | **ACCEPTED** | +3.39 | [+1.22, +5.57] | 1.158 | 19.48 |
| `EXP-DYNAMI-1666D5-REP-OOD` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | -1.70 | [-4.74, +1.35] | 1.043 | 30.06 |
| `EXP-DYNAMI-25C09B` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | -0.58 | [-3.05, +1.89] | 1.086 | 22.34 |
| `EXP-DYNAMI-331AF3` | `dynamic_growth` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.27 | [-2.81, +3.35] | 1.064 | 13.78 |
| `EXP-DYNAMI-331AF3-CONF` | `dynamic_growth` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.13 | [-4.59, +4.86] | 1.036 | 23.31 |
| `EXP-DYNAMI-39BA80` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | -2.28 | [-3.79, -0.77] | 0.982 | 26.58 |
| `EXP-DYNAMI-544911` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | -0.67 | [-2.56, +1.22] | 0.996 | 17.11 |
| `EXP-DYNAMI-5897A8` | `dynamic_growth` | `tier2_multistep_ood` | **INCONCLUSIVE** | +4.06 | [-0.71, +8.83] | 0.992 | 19.21 |
| `EXP-DYNAMI-5897A8-CONF` | `dynamic_growth` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.31 | [-3.73, +4.35] | 0.951 | 23.74 |
| `EXP-DYNAMI-5F6858` | `dynamic_growth` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.89 | [-3.32, +5.11] | 0.967 | 14.79 |
| `EXP-DYNAMI-5F6858-CONF` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | -0.18 | [-2.88, +2.52] | 1.056 | 20.63 |
| `EXP-DYNAMI-719ECE` | `dynamic_growth` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.49 | [-1.97, +2.95] | 1.031 | 35.59 |
| `EXP-DYNAMI-719ECE-CONF` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | -1.52 | [-4.71, +1.67] | 1.062 | 41.39 |
| `EXP-DYNAMI-721FAB` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | -0.09 | [-3.87, +3.69] | 1.049 | 13.27 |
| `EXP-DYNAMI-80C2E2` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | -0.09 | [-2.02, +1.84] | 1.021 | 16.75 |
| `EXP-DYNAMI-987F4A` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | -0.36 | [-1.96, +1.24] | 0.990 | 15.12 |
| `EXP-DYNAMI-9BDC26` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | -0.22 | [-1.72, +1.27] | 0.993 | 34.36 |
| `EXP-DYNAMI-9E6559` | `dynamic_growth` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.04 | [-2.60, +2.69] | 0.964 | 18.09 |
| `EXP-DYNAMI-9E6559-CONF` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | -0.31 | [-3.33, +2.71] | 0.996 | 23.00 |
| `EXP-DYNAMI-A89428` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | -0.22 | [-4.93, +4.48] | 0.872 | 15.36 |
| `EXP-DYNAMI-AB0AC5` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | -2.10 | [-5.63, +1.43] | 0.942 | 19.22 |
| `EXP-DYNAMI-AC6F9F` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | -0.54 | [-2.40, +1.33] | 1.044 | 19.49 |
| `EXP-DYNAMI-B95C6A` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | +1.96 | [+0.85, +3.08] | 0.944 | 14.58 |
| `EXP-DYNAMI-BB791D` | `dynamic_growth` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.98 | [-0.71, +2.67] | 1.049 | 21.02 |
| `EXP-DYNAMI-BB791D-CONF` | `dynamic_growth` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.22 | [-1.90, +2.34] | 1.029 | 26.77 |
| `EXP-DYNAMI-BFFC51` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | -0.09 | [-2.21, +2.04] | 0.981 | 20.18 |
| `EXP-DYNAMI-C3812E` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | -0.71 | [-3.27, +1.84] | 1.038 | 16.94 |
| `EXP-DYNAMI-CF0B75` | `dynamic_growth` | `tier2_multistep_ood` | **INCONCLUSIVE** | +1.12 | [-0.49, +2.72] | 1.098 | 21.87 |
| `EXP-DYNAMI-CF0B75-CONF` | `dynamic_growth` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.94 | [-1.33, +3.20] | 1.021 | 26.80 |
| `EXP-DYNAMI-D17D08` | `dynamic_growth` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.89 | [-2.00, +3.79] | 0.994 | 16.42 |
| `EXP-DYNAMI-D17D08-CONF` | `dynamic_growth` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.76 | [-1.09, +2.60] | 1.048 | 27.14 |
| `EXP-DYNAMI-E618B8` | `dynamic_growth` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.62 | [-1.46, +2.71] | 0.962 | 31.77 |
| `EXP-DYNAMI-E618B8-CONF` | `dynamic_growth` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.27 | [-5.75, +6.29] | 0.996 | 22.34 |
| `EXP-DYNAMI-E8854F` | `dynamic_growth` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.98 | [-0.59, +2.56] | 1.019 | 18.16 |
| `EXP-DYNAMI-E8854F-CONF` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | -0.94 | [-4.20, +2.33] | 1.045 | 23.04 |
| `EXP-DYNAMI-F89612` | `dynamic_growth` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.18 | [-1.51, +1.87] | 1.064 | 13.54 |
| `EXP-DYNAMI-F89612-CONF` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | -0.67 | [-4.52, +3.18] | 0.902 | 18.76 |
| `EXP-DYNAMI-FA458F` | `dynamic_growth` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.76 | [-0.93, +2.45] | 1.112 | 13.70 |
| `EXP-DYNAMI-FA458F-CONF` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | -0.27 | [-4.38, +3.84] | 0.961 | 19.01 |
| `EXP-DYNAMI-FB2508` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | -0.09 | [-2.65, +2.47] | 0.955 | 13.30 |
| `EXP-EFFICI-0556E8` | `efficiency_cpu` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.18 | [-0.85, +1.20] | 1.012 | 13.40 |
| `EXP-EFFICI-0556E8-CONF` | `efficiency_cpu` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.13 | [-1.29, +1.55] | 0.993 | 18.69 |
| `EXP-EFFICI-07F698` | `efficiency_cpu` | `tier2_multistep_ood` | **REJECTED** | -0.27 | [-0.80, +0.27] | 1.003 | 14.02 |
| `EXP-EFFICI-0E7525` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +1.85 | [-2.62, +6.31] | 1.004 | 16.57 |
| `EXP-EFFICI-0E7525-CONF` | `efficiency_cpu` | `tier1_modular` | **REJECTED** | -0.00 | [-1.58, +1.58] | 1.018 | 24.19 |
| `EXP-EFFICI-0FFAF7` | `efficiency_cpu` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.00 | [-0.73, +0.73] | 0.987 | 16.82 |
| `EXP-EFFICI-0FFAF7-CONF` | `efficiency_cpu` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.13 | [-0.98, +1.25] | 1.011 | 23.52 |
| `EXP-EFFICI-128F08` | `efficiency_cpu` | `tier2_multistep_ood` | **REJECTED** | -0.62 | [-3.20, +1.95] | 1.000 | 15.12 |
| `EXP-EFFICI-145C37` | `efficiency_cpu` | `tier1_modular` | **REJECTED** | -0.33 | [-2.79, +2.13] | 1.000 | 31.80 |
| `EXP-EFFICI-1DA467` | `efficiency_cpu` | `tier1_modular` | **REJECTED** | -0.76 | [-2.46, +0.93] | 1.000 | 15.18 |
| `EXP-EFFICI-2027FE` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +0.65 | [-1.34, +2.64] | 1.000 | 17.10 |
| `EXP-EFFICI-2027FE-CONF` | `efficiency_cpu` | `tier1_modular` | **REJECTED** | -0.00 | [-1.58, +1.58] | 1.018 | 23.81 |
| `EXP-EFFICI-209B01` | `efficiency_cpu` | `tier2_multistep_ood` | **REJECTED** | -0.36 | [-1.61, +0.89] | 0.993 | 26.85 |
| `EXP-EFFICI-23599C` | `efficiency_cpu` | `tier1_modular` | **REJECTED** | -0.00 | [-1.26, +1.26] | 1.000 | 20.14 |
| `EXP-EFFICI-243BCF` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +1.74 | [-0.67, +4.14] | 0.996 | 23.10 |
| `EXP-EFFICI-243BCF-CONF` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +1.85 | [-0.79, +4.49] | 1.000 | 32.21 |
| `EXP-EFFICI-2D0E2A` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +0.11 | [-6.76, +6.98] | 0.996 | 18.20 |
| `EXP-EFFICI-2D0E2A-CONF` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +1.74 | [-3.14, +6.62] | 1.009 | 25.50 |
| `EXP-EFFICI-30DAA6` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +0.11 | [-1.82, +2.04] | 1.000 | 16.00 |
| `EXP-EFFICI-30DAA6-CONF` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +0.76 | [-0.47, +1.99] | 1.013 | 19.26 |
| `EXP-EFFICI-31E73A` | `efficiency_cpu` | `tier2_multistep_ood` | **REJECTED** | -0.27 | [-0.63, +0.09] | 1.000 | 28.78 |
| `EXP-EFFICI-33D44C` | `efficiency_cpu` | `tier2_multistep_ood` | **REJECTED** | -1.07 | [-1.73, -0.41] | 1.008 | 24.38 |
| `EXP-EFFICI-37857C` | `efficiency_cpu` | `tier2_multistep_ood` | **REJECTED** | -0.49 | [-0.95, -0.04] | 0.942 | 16.76 |
| `EXP-EFFICI-3D889F` | `efficiency_cpu` | `tier1_modular` | **REJECTED** | -0.65 | [-5.36, +4.06] | 1.000 | 19.77 |
| `EXP-EFFICI-4C2959` | `efficiency_cpu` | `tier1_modular` | **REJECTED** | +2.50 | [+0.09, +4.91] | 0.996 | 14.90 |
| `EXP-EFFICI-4DF790` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +1.63 | [-1.68, +4.94] | 0.996 | 23.65 |
| `EXP-EFFICI-4DF790-CONF` | `efficiency_cpu` | `tier1_modular` | **REJECTED** | -0.76 | [-2.93, +1.41] | 1.004 | 31.93 |
| `EXP-EFFICI-5068F2` | `efficiency_cpu` | `tier1_modular` | **ACCEPTED** | +3.70 | [+1.20, +6.19] | 1.000 | 16.80 |
| `EXP-EFFICI-5068F2-REP-OOD` | `efficiency_cpu` | `tier2_multistep_ood` | **REJECTED** | +1.16 | [+0.44, +1.88] | 1.051 | 16.77 |
| `EXP-EFFICI-50D076` | `efficiency_cpu` | `tier1_modular` | **REJECTED** | -0.33 | [-5.98, +5.33] | 0.983 | 13.92 |
| `EXP-EFFICI-515955` | `efficiency_cpu` | `tier2_multistep_ood` | **REJECTED** | -0.18 | [-1.17, +0.81] | 0.968 | 15.01 |
| `EXP-EFFICI-53E92A` | `efficiency_cpu` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.04 | [-0.41, +0.50] | 1.058 | 20.34 |
| `EXP-EFFICI-53E92A-CONF` | `efficiency_cpu` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.22 | [-0.94, +1.38] | 1.018 | 23.67 |
| `EXP-EFFICI-5574D8` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +0.33 | [-0.70, +1.35] | 1.000 | 16.54 |
| `EXP-EFFICI-5574D8-CONF` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +0.87 | [-4.19, +5.93] | 1.009 | 23.31 |
| `EXP-EFFICI-573A15` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +1.09 | [-1.97, +4.14] | 0.991 | 15.02 |
| `EXP-EFFICI-573A15-CONF` | `efficiency_cpu` | `tier1_modular` | **REJECTED** | +1.41 | [+1.04, +1.78] | 1.004 | 20.93 |
| `EXP-EFFICI-6028CB` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +1.20 | [-1.01, +3.40] | 1.000 | 18.22 |
| `EXP-EFFICI-6028CB-CONF` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +2.39 | [-1.38, +6.17] | 1.004 | 23.69 |
| `EXP-EFFICI-6BE650` | `efficiency_cpu` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.45 | [-3.36, +4.25] | 1.000 | 30.66 |
| `EXP-EFFICI-6BE650-CONF` | `efficiency_cpu` | `tier2_multistep_ood` | **REJECTED** | -0.62 | [-3.32, +2.07] | 1.135 | 42.60 |
| `EXP-EFFICI-71B371` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +0.11 | [-2.39, +2.61] | 0.983 | 12.90 |
| `EXP-EFFICI-71B371-CONF` | `efficiency_cpu` | `tier1_modular` | **REJECTED** | -0.87 | [-6.30, +4.56] | 1.009 | 17.49 |
| `EXP-EFFICI-737C48` | `efficiency_cpu` | `tier2_multistep_ood` | **REJECTED** | -0.09 | [-2.11, +1.93] | 1.063 | 13.66 |
| `EXP-EFFICI-755ED7` | `efficiency_cpu` | `tier1_modular` | **REJECTED** | -0.22 | [-3.87, +3.44] | 1.000 | 21.95 |
| `EXP-EFFICI-7E4E34` | `efficiency_cpu` | `tier1_modular` | **ACCEPTED** | +2.61 | [+0.40, +4.82] | 1.000 | 14.59 |
| `EXP-EFFICI-7E4E34-REP-OOD` | `efficiency_cpu` | `tier2_multistep_ood` | **INCONCLUSIVE** | +1.65 | [-0.70, +4.01] | 1.011 | 29.95 |
| `EXP-EFFICI-86A4A5` | `efficiency_cpu` | `tier2_multistep_ood` | **REJECTED** | -0.36 | [-3.94, +3.23] | 1.039 | 15.61 |
| `EXP-EFFICI-8939F1` | `efficiency_cpu` | `tier2_multistep_ood` | **INCONCLUSIVE** | +1.47 | [-1.64, +4.59] | 0.977 | 15.06 |
| `EXP-EFFICI-8939F1-CONF` | `efficiency_cpu` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.67 | [-5.02, +6.36] | 1.036 | 19.06 |
| `EXP-EFFICI-89C13D` | `efficiency_cpu` | `tier1_modular` | **REJECTED** | +2.39 | [+0.17, +4.61] | 1.000 | 14.10 |
| `EXP-EFFICI-943936` | `efficiency_cpu` | `tier2_multistep_ood` | **REJECTED** | -0.27 | [-0.93, +0.39] | 0.965 | 36.37 |
| `EXP-EFFICI-A03501` | `efficiency_cpu` | `tier2_multistep_ood` | **REJECTED** | -0.80 | [-1.85, +0.24] | 0.993 | 12.70 |
| `EXP-EFFICI-A49D4F` | `efficiency_cpu` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.27 | [-0.50, +1.04] | 1.004 | 22.12 |
| `EXP-EFFICI-A49D4F-CONF` | `efficiency_cpu` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.04 | [-0.77, +0.86] | 0.993 | 18.87 |
| `EXP-EFFICI-AE0087` | `efficiency_cpu` | `tier1_modular` | **REJECTED** | -0.87 | [-5.05, +3.31] | 1.000 | 29.06 |
| `EXP-EFFICI-B561CA` | `efficiency_cpu` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.13 | [-0.78, +1.04] | 1.008 | 20.14 |
| `EXP-EFFICI-B561CA-CONF` | `efficiency_cpu` | `tier2_multistep_ood` | **REJECTED** | -0.36 | [-2.08, +1.37] | 1.079 | 23.38 |
| `EXP-EFFICI-B7E48D` | `efficiency_cpu` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.09 | [-1.69, +1.87] | 1.028 | 11.39 |
| `EXP-EFFICI-B7E48D-CONF` | `efficiency_cpu` | `tier2_multistep_ood` | **REJECTED** | -0.22 | [-1.79, +1.34] | 1.031 | 15.58 |
| `EXP-EFFICI-BA5EA8` | `efficiency_cpu` | `tier1_modular` | **REJECTED** | -1.41 | [-7.93, +5.11] | 1.004 | 17.26 |
| `EXP-EFFICI-BAA0DF` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +2.39 | [-3.66, +8.44] | 1.000 | 21.67 |
| `EXP-EFFICI-BAA0DF-CONF` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +0.65 | [-4.06, +5.36] | 1.009 | 27.00 |
| `EXP-EFFICI-BFC0C9` | `efficiency_cpu` | `tier2_multistep_ood` | **REJECTED** | -0.04 | [-1.36, +1.28] | 1.030 | 21.55 |
| `EXP-EFFICI-CA6017` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +0.22 | [-2.38, +2.81] | 1.009 | 19.83 |
| `EXP-EFFICI-CA6017-CONF` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +2.17 | [-2.43, +6.78] | 1.000 | 23.11 |
| `EXP-EFFICI-CDCE26` | `efficiency_cpu` | `tier1_modular` | **REJECTED** | -0.65 | [-3.69, +2.38] | 1.000 | 19.19 |
| `EXP-EFFICI-D078CF` | `efficiency_cpu` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.49 | [-1.40, +2.38] | 0.965 | 15.28 |
| `EXP-EFFICI-D078CF-CONF` | `efficiency_cpu` | `tier2_multistep_ood` | **REJECTED** | -0.31 | [-1.77, +1.15] | 1.014 | 21.20 |
| `EXP-EFFICI-D2B665` | `efficiency_cpu` | `tier1_modular` | **ACCEPTED** | +4.35 | [+0.87, +7.82] | 1.013 | 32.90 |
| `EXP-EFFICI-D2B665-REP-OOD` | `efficiency_cpu` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.49 | [-1.32, +2.30] | 0.980 | 24.73 |
| `EXP-EFFICI-D5FC03` | `efficiency_cpu` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.54 | [-2.20, +3.27] | 1.004 | 23.81 |
| `EXP-EFFICI-D5FC03-CONF` | `efficiency_cpu` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.58 | [-2.21, +3.37] | 1.065 | 27.69 |
| `EXP-EFFICI-DF287B` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +2.50 | [-0.99, +5.99] | 1.000 | 19.98 |
| `EXP-EFFICI-DF287B-CONF` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +0.87 | [-4.28, +6.02] | 1.009 | 23.30 |
| `EXP-EFFICI-E7E93F` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +0.54 | [-3.33, +4.42] | 1.018 | 23.02 |
| `EXP-EFFICI-E7E93F-CONF` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +0.43 | [-2.88, +3.75] | 1.009 | 26.86 |
| `EXP-EFFICI-E89586` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +0.87 | [-2.39, +4.13] | 1.004 | 18.05 |
| `EXP-EFFICI-E89586-CONF` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +1.20 | [-3.03, +5.42] | 1.004 | 22.77 |
| `EXP-EFFICI-E986A1` | `efficiency_cpu` | `tier1_modular` | **REJECTED** | -0.65 | [-2.52, +1.22] | 1.000 | 24.16 |
| `EXP-EFFICI-EFC71E` | `efficiency_cpu` | `tier2_multistep_ood` | **REJECTED** | -0.22 | [-0.74, +0.29] | 1.012 | 17.35 |
| `EXP-EFFICI-F3783B` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +0.65 | [-1.61, +2.91] | 1.000 | 17.07 |
| `EXP-EFFICI-F3783B-CONF` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +1.30 | [-0.46, +3.06] | 1.004 | 23.73 |
| `EXP-EFFICI-F7F180` | `efficiency_cpu` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.40 | [-0.73, +1.53] | 0.976 | 15.26 |
| `EXP-EFFICI-F7F180-CONF` | `efficiency_cpu` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.31 | [-0.62, +1.24] | 1.061 | 21.33 |
| `EXP-HIERAR-37D3AE` | `hierarchical_memory` | `tier2_multistep_ood` | **INCONCLUSIVE** | +3.97 | [-0.65, +8.59] | 1.117 | 34.45 |
| `EXP-HIERAR-37D3AE-CONF` | `hierarchical_memory` | `tier2_multistep_ood` | **REJECTED** | -0.04 | [-4.20, +4.12] | 0.981 | 46.12 |
| `EXP-MATH_R-24A785` | `math_reasoning` | `tier2_multistep_ood` | **REJECTED** | -0.54 | [-1.14, +0.07] | 1.011 | 29.59 |
| `EXP-META_S-D64B2A` | `meta_self_supervised` | `tier1_modular` | **INCONCLUSIVE** | +0.22 | [-2.71, +3.14] | 1.004 | 37.31 |
| `EXP-META_S-D64B2A-CONF` | `meta_self_supervised` | `tier1_modular` | **REJECTED** | -0.11 | [-1.72, +1.50] | 1.004 | 52.14 |
| `EXP-NONSTA-E2183C` | `nonstandard_training` | `tier1_modular` | **REJECTED** | -1.85 | [-5.83, +2.13] | 1.004 | 12.77 |
| `EXP-NOVEL_-A61710` | `novel_arch_learning` | `tier1_modular` | **INCONCLUSIVE** | +2.72 | [-0.76, +6.19] | 0.991 | 21.91 |
| `EXP-NOVEL_-A61710-CONF` | `novel_arch_learning` | `tier1_modular` | **INCONCLUSIVE** | +4.02 | [-3.81, +11.86] | 0.996 | 23.19 |
| `EXP-NOVEL_-B2DF47` | `novel_arch_learning` | `tier2_multistep_ood` | **INCONCLUSIVE** | +2.46 | [-1.02, +5.93] | 0.942 | 22.64 |
| `EXP-NOVEL_-B2DF47-CONF` | `novel_arch_learning` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.13 | [-2.43, +2.70] | 1.014 | 22.62 |
| `EXP-SCIENT-0067BE` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.49 | [-2.19, +1.21] | 0.996 | 23.56 |
| `EXP-SCIENT-0BA255` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.18 | [-2.42, +2.06] | 1.041 | 26.29 |
| `EXP-SCIENT-0C0AFB` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +1.12 | [-4.67, +6.91] | 1.122 | 28.32 |
| `EXP-SCIENT-0C0AFB-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -2.68 | [-8.40, +3.04] | 0.996 | 35.98 |
| `EXP-SCIENT-0E8989` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.89 | [-1.19, +2.98] | 0.899 | 29.80 |
| `EXP-SCIENT-0E8989-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.76 | [-5.17, +3.66] | 1.047 | 23.05 |
| `EXP-SCIENT-0EA0F8` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.76 | [-1.13, +2.65] | 1.004 | 13.88 |
| `EXP-SCIENT-0EA0F8-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.22 | [-1.84, +1.39] | 1.038 | 17.31 |
| `EXP-SCIENT-16DE88` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.71 | [-3.27, +1.84] | 0.989 | 39.59 |
| `EXP-SCIENT-1B105E` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.80 | [-2.89, +1.28] | 1.084 | 17.72 |
| `EXP-SCIENT-1BC0EB` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.98 | [-3.58, +1.61] | 1.130 | 45.06 |
| `EXP-SCIENT-1D50FE` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.22 | [-1.45, +1.00] | 0.930 | 23.52 |
| `EXP-SCIENT-1DD042` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.98 | [-3.00, +1.03] | 0.942 | 34.94 |
| `EXP-SCIENT-202416` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.58 | [-1.05, +2.21] | 0.938 | 17.15 |
| `EXP-SCIENT-202416-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -2.01 | [-9.24, +5.23] | 0.934 | 23.69 |
| `EXP-SCIENT-256A9B` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.18 | [-6.40, +6.76] | 0.951 | 13.53 |
| `EXP-SCIENT-256A9B-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.31 | [-3.08, +3.71] | 0.932 | 18.65 |
| `EXP-SCIENT-26F6FA` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.00 | [-2.38, +2.38] | 1.015 | 17.63 |
| `EXP-SCIENT-29E641` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +1.61 | [-1.56, +4.78] | 1.024 | 12.53 |
| `EXP-SCIENT-29E641-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.71 | [-2.72, +4.15] | 0.960 | 17.28 |
| `EXP-SCIENT-2C26A3` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +1.21 | [-1.89, +4.29] | 0.950 | 19.47 |
| `EXP-SCIENT-2C26A3-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -2.86 | [-8.05, +2.33] | 1.004 | 22.59 |
| `EXP-SCIENT-2C88D4` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -2.37 | [-5.24, +0.51] | 0.979 | 42.40 |
| `EXP-SCIENT-2EEA24` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -1.38 | [-2.25, -0.52] | 1.004 | 23.35 |
| `EXP-SCIENT-31EBBF` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +1.03 | [-2.22, +4.27] | 1.068 | 13.25 |
| `EXP-SCIENT-31EBBF-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -1.38 | [-5.06, +2.29] | 0.882 | 18.78 |
| `EXP-SCIENT-3A3AAA` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -1.74 | [-3.49, +0.01] | 1.007 | 21.46 |
| `EXP-SCIENT-3ED7AD` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -1.07 | [-2.76, +0.62] | 1.045 | 38.18 |
| `EXP-SCIENT-3F5AA8` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.22 | [-1.23, +1.68] | 1.011 | 18.09 |
| `EXP-SCIENT-3F5AA8-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -1.56 | [-6.29, +3.17] | 1.004 | 19.28 |
| `EXP-SCIENT-417B2F` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.80 | [-0.37, +1.97] | 0.997 | 11.11 |
| `EXP-SCIENT-417B2F-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.31 | [-2.48, +1.86] | 1.046 | 15.43 |
| `EXP-SCIENT-43C579` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.58 | [-3.13, +1.97] | 0.938 | 26.13 |
| `EXP-SCIENT-49E8EC` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.13 | [-2.80, +2.53] | 0.981 | 14.87 |
| `EXP-SCIENT-4E01A2` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.85 | [-0.57, +2.27] | 1.054 | 33.41 |
| `EXP-SCIENT-4E01A2-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -2.14 | [-6.07, +1.78] | 0.985 | 30.79 |
| `EXP-SCIENT-4EFE1D` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.58 | [-3.90, +2.74] | 0.966 | 26.46 |
| `EXP-SCIENT-51F095` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -3.35 | [-6.89, +0.20] | 0.877 | 29.08 |
| `EXP-SCIENT-54FAAB` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.85 | [-3.49, +1.79] | 1.105 | 29.89 |
| `EXP-SCIENT-5661E2` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -1.16 | [-7.12, +4.79] | 0.855 | 24.10 |
| `EXP-SCIENT-5A323B` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +1.88 | [-2.94, +6.69] | 0.907 | 16.79 |
| `EXP-SCIENT-5A323B-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.04 | [-2.59, +2.50] | 0.981 | 19.36 |
| `EXP-SCIENT-5B04CE` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.67 | [-3.88, +5.21] | 1.041 | 23.02 |
| `EXP-SCIENT-5B04CE-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.09 | [-3.11, +3.29] | 1.044 | 20.72 |
| `EXP-SCIENT-5F81F1` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.00 | [-4.39, +4.39] | 0.947 | 16.34 |
| `EXP-SCIENT-5F81F1-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.22 | [-2.73, +2.28] | 1.000 | 23.82 |
| `EXP-SCIENT-6108AB` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.62 | [-3.16, +4.41] | 0.922 | 18.04 |
| `EXP-SCIENT-6108AB-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.13 | [-2.47, +2.21] | 1.008 | 19.27 |
| `EXP-SCIENT-7C6AED` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.71 | [-2.65, +1.22] | 1.012 | 19.62 |
| `EXP-SCIENT-7C88A8` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.31 | [-4.79, +4.17] | 1.036 | 30.02 |
| `EXP-SCIENT-7F22D2` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.54 | [-4.55, +5.62] | 0.887 | 15.26 |
| `EXP-SCIENT-7F22D2-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -2.46 | [-7.63, +2.72] | 0.931 | 19.33 |
| `EXP-SCIENT-86D7BD` | `scientific_discovery` | `tier1_modular` | **INCONCLUSIVE** | +1.30 | [-3.11, +5.72] | 1.004 | 13.22 |
| `EXP-SCIENT-86D7BD-CONF` | `scientific_discovery` | `tier1_modular` | **INCONCLUSIVE** | +2.50 | [-1.39, +6.39] | 1.009 | 20.50 |
| `EXP-SCIENT-8D2500` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.45 | [-3.84, +4.74] | 1.034 | 12.85 |
| `EXP-SCIENT-8D2500-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -2.14 | [-7.72, +3.43] | 0.917 | 17.72 |
| `EXP-SCIENT-952996` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.40 | [-4.06, +4.86] | 1.253 | 21.47 |
| `EXP-SCIENT-952996-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -1.12 | [-4.89, +2.66] | 0.964 | 35.98 |
| `EXP-SCIENT-976B3F` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -1.12 | [-6.76, +4.53] | 1.050 | 28.82 |
| `EXP-SCIENT-9D494F` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.98 | [-5.39, +3.42] | 0.963 | 8.24 |
| `EXP-SCIENT-9E7120` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.04 | [-2.19, +2.11] | 1.020 | 16.56 |
| `EXP-SCIENT-A47A5B` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +2.46 | [-0.41, +5.32] | 1.081 | 10.13 |
| `EXP-SCIENT-A47A5B-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.18 | [-3.20, +2.84] | 1.050 | 14.28 |
| `EXP-SCIENT-A7224C` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -1.38 | [-3.06, +0.29] | 0.990 | 21.24 |
| `EXP-SCIENT-A9D8E7` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.18 | [-3.60, +3.96] | 0.984 | 29.53 |
| `EXP-SCIENT-A9D8E7-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.40 | [-1.63, +2.43] | 1.043 | 41.43 |
| `EXP-SCIENT-AC4334` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.00 | [-2.63, +2.63] | 1.003 | 17.24 |
| `EXP-SCIENT-AFDA46` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +1.52 | [-0.07, +3.10] | 0.938 | 23.59 |
| `EXP-SCIENT-AFDA46-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.04 | [-0.68, +0.59] | 1.017 | 33.39 |
| `EXP-SCIENT-B09C25` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.09 | [-2.66, +2.48] | 1.039 | 12.48 |
| `EXP-SCIENT-B17318` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.62 | [-1.82, +3.07] | 0.965 | 13.30 |
| `EXP-SCIENT-B17318-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.00 | [-1.28, +1.28] | 1.042 | 35.70 |
| `EXP-SCIENT-B9F368` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.31 | [-1.63, +2.26] | 0.976 | 35.51 |
| `EXP-SCIENT-B9F368-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -1.56 | [-5.07, +1.95] | 0.989 | 41.33 |
| `EXP-SCIENT-BB56DD` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.98 | [-3.93, +1.97] | 1.014 | 14.03 |
| `EXP-SCIENT-BD31D0` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +1.43 | [-1.02, +3.87] | 1.008 | 12.31 |
| `EXP-SCIENT-BD31D0-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.13 | [-3.13, +2.86] | 1.000 | 17.06 |
| `EXP-SCIENT-BE2845` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.49 | [-4.27, +3.29] | 1.000 | 26.37 |
| `EXP-SCIENT-BFF644` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.22 | [-2.34, +1.90] | 1.031 | 35.13 |
| `EXP-SCIENT-C58089` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.58 | [-1.73, +2.89] | 0.967 | 20.20 |
| `EXP-SCIENT-C58089-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.45 | [-3.70, +4.59] | 1.032 | 32.92 |
| `EXP-SCIENT-CD7E8B` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.04 | [-3.81, +3.72] | 0.985 | 15.44 |
| `EXP-SCIENT-D181CC` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.22 | [-2.77, +3.22] | 1.115 | 11.71 |
| `EXP-SCIENT-D181CC-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.31 | [-3.26, +3.89] | 0.940 | 16.09 |
| `EXP-SCIENT-D9CFD7` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.71 | [-4.10, +5.53] | 1.077 | 22.14 |
| `EXP-SCIENT-D9CFD7-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.62 | [-2.36, +3.61] | 1.032 | 27.52 |
| `EXP-SCIENT-DAAAE4` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.94 | [-0.41, +2.29] | 1.018 | 13.44 |
| `EXP-SCIENT-DAAAE4-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.13 | [-2.75, +3.02] | 1.022 | 17.20 |
| `EXP-SCIENT-E007F3` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.40 | [-1.69, +0.89] | 1.040 | 23.42 |
| `EXP-SCIENT-E05092` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -1.07 | [-4.64, +2.50] | 0.963 | 46.50 |
| `EXP-SCIENT-E2D3F4` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +1.07 | [-1.52, +3.67] | 1.047 | 35.40 |
| `EXP-SCIENT-E2D3F4-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.40 | [-1.98, +2.78] | 1.029 | 42.45 |
| `EXP-SCIENT-E954A7` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.40 | [-2.14, +1.33] | 1.032 | 20.14 |
| `EXP-SCIENT-EF128A` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -1.56 | [-4.09, +0.97] | 1.033 | 11.18 |
| `EXP-SCIENT-F807EB` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.09 | [-2.41, +2.59] | 0.922 | 45.73 |
| `EXP-SCIENT-F807EB-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.09 | [-2.88, +3.06] | 1.000 | 53.38 |
| `EXP-SELF_C-4DFD84` | `self_code_correction` | `tier3_code_repair` | **ACCEPTED** | +23.91 | [+19.12, +28.69] | 1.000 | 14.71 |
| `EXP-SELF_C-4DFD84-REP-OOD` | `self_code_correction` | `tier3_code_repair` | **ACCEPTED** | +26.88 | [+16.73, +37.02] | 1.000 | 17.13 |
| `H-001-NULL-BYPASS-SPARSE` | `adaptive_fusion` | `tier1_modular` | **REJECTED** | -2.28 | [-5.50, +0.93] | 0.911 | 43.31 |
| `H-002-KD-NULLSPACE-PLAIN` | `scientific_discovery` | `tier1_modular` | **REJECTED** | -0.54 | [-5.29, +4.20] | 1.000 | 42.20 |
| `H-003-FULL-617M-CPU-OPT` | `efficiency_cpu` | `tier4_617m_cpu` | **INCONCLUSIVE** | +0.00 | - | 1.000 | 8.51 |
| `H-004-MUON-ORTHO-MOMENTUM` | `novel_arch_learning` | `tier1_modular` | **ACCEPTED** | +5.54 | [+2.06, +9.03] | 1.000 | 19.41 |
| `H-004-MUON-ORTHO-MOMENTUM-REP-OOD` | `novel_arch_learning` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.58 | [-1.82, +2.98] | 1.022 | 18.94 |
| `H-005-SYMMETRY-SSL-CONSISTENCY` | `meta_self_supervised` | `tier1_modular` | **INCONCLUSIVE** | +2.39 | [-3.02, +7.80] | 0.996 | 24.20 |
| `H-005-SYMMETRY-SSL-CONSISTENCY-CONF` | `meta_self_supervised` | `tier1_modular` | **REJECTED** | -1.85 | [-3.73, +0.04] | 1.004 | 32.03 |
| `H-006-INT8-OPTIMIZER-PARITY` | `efficiency_cpu` | `tier1_modular` | **ACCEPTED** | -0.22 | [-0.99, +0.55] | 1.000 | 14.05 |
| `H-006-INT8-OPTIMIZER-PARITY-REP-OOD` | `efficiency_cpu` | `tier2_multistep_ood` | **ACCEPTED** | -0.09 | [-0.51, +0.33] | 0.996 | 14.44 |
| `H-006-INT8-OPTIMIZER-PARITY-REP-OOD-REP-OOD` | `efficiency_cpu` | `tier2_multistep_ood` | **ACCEPTED** | -0.00 | [-0.34, +0.34] | 0.996 | 23.56 |
| `H-006-INT8-OPTIMIZER-PARITY-REP-OOD-REP-OOD-REP-OOD` | `efficiency_cpu` | `tier2_multistep_ood` | **ACCEPTED** | -0.00 | [-0.34, +0.34] | 0.996 | 23.40 |
| `H-006-INT8-OPTIMIZER-PARITY-REP-OOD-REP-OOD-REP-OOD-REP-OOD` | `efficiency_cpu` | `tier2_multistep_ood` | **ACCEPTED** | -0.00 | [-0.34, +0.34] | 0.996 | 23.56 |
| `H-007-FOURIER-PHASE-OOD` | `math_reasoning` | `tier2_multistep_ood` | **REJECTED** | -0.54 | [-1.43, +0.35] | 1.007 | 21.43 |
| `H-008-MEZO-ZEROTH-ORDER` | `nonstandard_training` | `tier1_modular` | **REJECTED** | -7.50 | [-13.52, -1.48] | 1.000 | 16.38 |
| `H-009-ALGO-DISCOVERY-LOSS-AST` | `algorithm_discovery` | `tier1_modular` | **INCONCLUSIVE** | +1.20 | [-0.48, +2.88] | 0.978 | 33.60 |
| `H-009-ALGO-DISCOVERY-LOSS-AST-CONF` | `algorithm_discovery` | `tier1_modular` | **REJECTED** | -0.11 | [-2.16, +1.94] | 0.987 | 49.07 |
| `H-010-KV-SLOT-MEMORY` | `hierarchical_memory` | `tier1_modular` | **INCONCLUSIVE** | +1.09 | [-3.59, +5.76] | 1.000 | 20.07 |
| `H-010-KV-SLOT-MEMORY-CONF` | `hierarchical_memory` | `tier1_modular` | **REJECTED** | -0.54 | [-7.07, +5.98] | 1.000 | 23.22 |
| `H-011-ADAPTIVE-HALT-PONDER` | `adaptive_computation` | `tier2_multistep_ood` | **INCONCLUSIVE** | +2.01 | [-1.32, +5.33] | 0.892 | 23.05 |
| `H-011-ADAPTIVE-HALT-PONDER-CONF` | `adaptive_computation` | `tier2_multistep_ood` | **REJECTED** | -3.26 | [-7.09, +0.57] | 0.747 | 30.63 |
| `H-012-DYNAMIC-RANK-GROWTH` | `dynamic_growth` | `tier1_modular` | **INCONCLUSIVE** | +0.76 | [-2.53, +4.05] | 0.991 | 26.23 |
| `H-012-DYNAMIC-RANK-GROWTH-CONF` | `dynamic_growth` | `tier1_modular` | **REJECTED** | -3.70 | [-8.40, +1.01] | 1.009 | 36.44 |
| `H-013-CODE-EXEC-SELF-REPAIR` | `self_code_correction` | `tier3_code_repair` | **ACCEPTED** | +27.66 | [+23.74, +31.57] | 1.000 | 11.59 |
| `H-013-CODE-EXEC-SELF-REPAIR-REP-OOD` | `self_code_correction` | `tier3_code_repair` | **ACCEPTED** | +26.41 | [+21.49, +31.32] | 1.000 | 8.70 |
| `H-014-REPLAY-NULLSPACE-CONTINUAL` | `continual_retention` | `tier2_multistep_ood` | **INCONCLUSIVE** | +2.01 | [-1.29, +5.31] | 0.984 | 16.52 |
| `H-014-REPLAY-NULLSPACE-CONTINUAL-CONF` | `continual_retention` | `tier2_multistep_ood` | **REJECTED** | -0.45 | [-3.96, +3.07] | 0.930 | 31.00 |
| `H-015-LOCAL-FWD-FWD` | `nonstandard_training` | `tier1_modular` | **REJECTED** | -1.96 | [-7.97, +4.05] | 0.961 | 20.39 |
| `REP-ADAPTI-104B2F` | `adaptive_fusion` | `tier2_multistep_ood` | **REJECTED** | -0.00 | [-2.16, +2.16] | 1.000 | 13.53 |
| `REP-ADAPTI-179CE9` | `adaptive_fusion` | `tier2_multistep_ood` | **REJECTED** | -0.40 | [-4.83, +4.03] | 0.992 | 32.92 |
| `REP-ADAPTI-28AC87` | `adaptive_fusion` | `tier1_modular` | **REJECTED** | -1.74 | [-4.77, +1.29] | 0.865 | 46.49 |
| `REP-ADAPTI-569A47` | `adaptive_fusion` | `tier1_modular` | **INCONCLUSIVE** | +0.33 | [-2.13, +2.79] | 0.930 | 29.66 |
| `REP-ADAPTI-95F28A` | `adaptive_fusion` | `tier1_modular` | **REJECTED** | -5.43 | [-8.41, -2.46] | 0.991 | 51.82 |
| `REP-ADAPTI-970801` | `adaptive_computation` | `tier2_multistep_ood` | **REJECTED** | -1.12 | [-7.04, +4.81] | 1.172 | 33.86 |
| `REP-ADAPTI-9A55FE` | `adaptive_fusion` | `tier2_multistep_ood` | **REJECTED** | -0.58 | [-2.02, +0.85] | 1.006 | 12.13 |
| `REP-ADAPTI-9CC1D5` | `adaptive_fusion` | `tier1_modular` | **REJECTED** | -0.54 | [-3.88, +2.80] | 0.917 | 51.57 |
| `REP-ADAPTI-A2A786` | `adaptive_fusion` | `tier1_modular` | **REJECTED** | -3.70 | [-11.11, +3.72] | 0.891 | 38.40 |
| `REP-ADAPTI-F40A4E` | `adaptive_fusion` | `tier1_modular` | **REJECTED** | -1.52 | [-6.25, +3.21] | 0.913 | 38.66 |
| `REP-ADAPTI-F5EF57` | `adaptive_computation` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.49 | [-1.97, +2.95] | 0.960 | 59.55 |
| `REP-CONTIN-077ACC` | `continual_retention` | `tier2_multistep_ood` | **REJECTED** | -0.45 | [-2.72, +1.83] | 1.092 | 19.60 |
| `REP-CONTIN-12288B` | `continual_retention` | `tier2_multistep_ood` | **REJECTED** | -0.36 | [-3.00, +2.29] | 0.994 | 24.02 |
| `REP-CONTIN-34539E` | `continual_retention` | `tier2_multistep_ood` | **INCONCLUSIVE** | +1.21 | [-1.49, +3.90] | 1.004 | 31.03 |
| `REP-CONTIN-6A1D15` | `continual_retention` | `tier2_multistep_ood` | **REJECTED** | -0.31 | [-4.17, +3.55] | 0.976 | 13.19 |
| `REP-CONTIN-93002D` | `continual_retention` | `tier2_multistep_ood` | **REJECTED** | -0.71 | [-2.92, +1.49] | 1.076 | 20.17 |
| `REP-CONTIN-9BFA78` | `continual_retention` | `tier2_multistep_ood` | **REJECTED** | -2.19 | [-7.03, +2.66] | 0.950 | 22.23 |
| `REP-CONTIN-C46CB4` | `continual_retention` | `tier2_multistep_ood` | **REJECTED** | -3.62 | [-6.94, -0.29] | 0.938 | 8.46 |
| `REP-CONTIN-C79800` | `continual_retention` | `tier2_multistep_ood` | **REJECTED** | -0.31 | [-4.95, +4.33] | 0.929 | 19.95 |
| `REP-CONTIN-CD344A` | `continual_retention` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.18 | [-3.90, +4.26] | 0.990 | 20.58 |
| `REP-DYNAMI-1A4D82` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | -2.14 | [-5.16, +0.87] | 1.060 | 20.79 |
| `REP-DYNAMI-271C22` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | -0.94 | [-4.03, +2.16] | 1.128 | 18.96 |
| `REP-DYNAMI-2E32FF` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | -1.70 | [-5.00, +1.60] | 0.949 | 23.53 |
| `REP-DYNAMI-411DA8` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | -0.04 | [-3.69, +3.60] | 0.923 | 16.68 |
| `REP-DYNAMI-7E7416` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | -0.89 | [-4.38, +2.60] | 1.008 | 13.29 |
| `REP-DYNAMI-C70AD5` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | -1.83 | [-3.93, +0.27] | 0.868 | 18.22 |
| `REP-DYNAMI-C86651` | `dynamic_growth` | `tier2_multistep_ood` | **REJECTED** | -0.89 | [-4.20, +2.42] | 1.014 | 21.53 |
| `REP-DYNAMI-EB5337` | `dynamic_growth` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.09 | [-0.82, +1.00] | 0.944 | 42.01 |
| `REP-EFFICI-469D13` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +2.39 | [-0.33, +5.12] | 1.004 | 25.67 |
| `REP-EFFICI-5D3370` | `efficiency_cpu` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.45 | [-2.09, +2.98] | 0.926 | 44.28 |
| `REP-EFFICI-BE1159` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +0.54 | [-2.28, +3.37] | 0.996 | 18.40 |
| `REP-EFFICI-E24509` | `efficiency_cpu` | `tier1_modular` | **INCONCLUSIVE** | +3.04 | [-0.91, +7.00] | 1.000 | 21.32 |
| `REP-EFFICI-E86716` | `efficiency_cpu` | `tier2_multistep_ood` | **INCONCLUSIVE** | +1.03 | [-1.86, +3.92] | 1.058 | 20.11 |
| `REP-SCIENT-03C638` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.36 | [-2.26, +1.55] | 1.038 | 19.24 |
| `REP-SCIENT-06C979` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.04 | [-2.72, +2.81] | 1.019 | 37.48 |
| `REP-SCIENT-12D5CF` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -2.59 | [-6.21, +1.03] | 1.000 | 15.61 |
| `REP-SCIENT-2648BE` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +1.92 | [-3.61, +7.45] | 1.018 | 17.77 |
| `REP-SCIENT-6D9669` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -0.85 | [-3.33, +1.63] | 0.967 | 13.46 |
| `REP-SCIENT-7D965E` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +1.07 | [-2.47, +4.61] | 1.003 | 10.65 |
| `REP-SCIENT-8BB1A5` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -1.96 | [-6.69, +2.76] | 1.000 | 38.92 |
| `REP-SCIENT-A67DAE` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.58 | [-3.66, +4.82] | 1.070 | 12.50 |
| `REP-SCIENT-EFFF64` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -2.77 | [-5.74, +0.21] | 0.891 | 13.68 |
| `REP-SCIENT-FD0C2D` | `scientific_discovery` | `tier2_multistep_ood` | **REJECTED** | -1.52 | [-8.06, +5.02] | 1.042 | 31.52 |
| `EXP-ADAPTI-BDEA80` | `adaptive_fusion` | `tier2_multistep_ood` | **REJECTED** | +0.00 | [+0.00, +0.00] | 1.000 | 22.36 |
| `EXP-SCIENT-2D63CD` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.04 | [-1.97, +2.06] | 1.000 | 20.52 |
| `EXP-SCIENT-2D63CD-CONF` | `scientific_discovery` | `tier2_multistep_ood` | **INCONCLUSIVE** | +0.98 | [-1.06, +3.02] | 1.019 | 28.01 |

## Next Queued Research Directions

- `EXP-EFFICI-6CC44F` (`efficiency_cpu` / `tier2_multistep_ood`, priority 0.70)
- `EXP-EFFICI-BB9DA4` (`efficiency_cpu` / `tier1_modular`, priority 0.69)

## Blockers & Separation

- Private 617M Databricks execution remains strictly separated on Claude's controller (zero Databricks usage here).
- 543.84M persistent coefficients are frozen INT8 buffers; reversible trainable conversion requires separate reviewed experiment.
- Public GitHub Actions runs synthetic/random-weight fixtures only (no private weights/data allowed in public CI).
