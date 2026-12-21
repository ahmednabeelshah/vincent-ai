# Native Learning Bottleneck Investigation — Findings & Validation (2026-12-21)

**Branch:** `research/antigravity-native-learning`  
**Base:** `research/neural-adapter-weight-controller-20261221` (`0566293`)  
**Source commit:** `ef57ee6baf6ae6a408e6d6a0bc190a978a771ae4`  
**Results/receipt commit:** `297d1ef`  
**CI execution:** [GitHub Actions 50872839729](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50872839729), job `157023913191` (`SUCCESS`, `ubuntu-24.04`, 4 vCPU, 15,982 MiB RAM, `VINCENT_CPU_PROFILE=github-public`, `torch==2.11.0+cpu`, CUDA unavailable, 7/7 contracts passed in `0.172s`, 5-seed experiment `356.91s` wall / `356.88s` CPU / `421,436 KiB` peak RSS).  
**Reviewed-research check:** [GitHub Actions 50872839523](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50872839523) (`SUCCESS`).  
**Scope boundary:** `PUBLIC_SYNTHETIC_CPU_ONLY`, `actual_model: false`, `gpu_used: false`, `paid_compute: false`, `private_checkpoint_accessed: false`, `databricks_submissions: 0`. Original parent weights, 27 banks, 56 blocks, 29 quarantined datasets, Claude's v3 branch (`research/native-learning-control-20261221`), both rejected SGCA branches, `main`, and production are untouched.

- Preregistration: `docs/research_intelligence/ANTIGRAVITY_NATIVE_LEARNING_PREREG_20261221.md`
- Raw results (all 5 seeds, per-example bits, curves, matrices): `docs/research_intelligence/ANTIGRAVITY_NATIVE_LEARNING_RESULTS_20261221.json`
- Receipt: `docs/research_intelligence/receipts/antigravity-native-learning-20261221.json`
- Split SHA-256: `7bf736f26057700302d931491151e8f49f8caafe5f74007b8574c686087bd7a0` (group-disjoint unordered pairs `{a, b}`: 84 train / 26 dev / 26 test)
- Seeds: `(17, 37, 53, 73, 97)`

---

## Executive Summary: Why Native-Only Outperformed Prior Cooperation & Absorption

Across five independent seeds on the real `VincentNativeLM` and `PeerBlockBank` classes (with genuinely specialized, held-out-verified domain banks: oracle diagonal **52.9% / 82.1% / 57.1% / 71.3%**, all 5/5 seeds passing >=10 pp margin), four mechanistic root causes explain the prior failures:

1. **Adaptive neural weighting was crippled by a `gains=0` dead start and `±0.25` saturation cap.**  
   Both existing `PeerBlockBank.weight_controller` modes (`static` and `contextual`) have **zero step-0 gradient into the underlying specialist blocks (`0.0000`)** and saturate heavily (`65.0%` static, `25.4%` contextual), causing them to lose to parameter-matched native-only training (`23.54%` / `24.69%` vs `25.73%`).  
   **Validated fix (`c_wc_contextual_unbounded`, exact `192` params):** widening the dynamic range to `1.5 * tanh(W * norm(x))` with a non-zero base prior (`gains = 0.1`) eliminates the saddle point (`step-0 block grad = 0.142`, `0.0%` saturation, `87.5%` specialization purity), slashes task-vs-retention gradient conflict **13x** (`-0.495 -> -0.038`), and jumps to **`41.77%` reasoning (`+16.04 pp`, 5/5 seeds positive, t95 `[+12.20, +19.88] pp`, b95 `[+12.69, +19.33] pp`, exact 2-token `+23.23 pp`, retention `98.75%`) — `ACCEPTED`**. It also exceeds `c_cooperation_ref` (`29.79%`, `2,403` params) by `+11.98 pp` with `12.5x` fewer trainable parameters.

2. **LM-head readout geometry creates a `9.12 pp` ceiling gap and a `~10.7 pp` exact-generation penalty for body-only updates.**  
   `embed`/`lm_head` answer-row cosine is `-0.062`, only **`45.3%`** of task hidden variance lies in `rowspace(lm_head[32:36])`, and a frozen-trunk linear probe reaches `33.82%` dev vs `24.71%` parent (`+9.12 pp` headroom). Body-only rank-11 (`a_body_only_r11`) scores `18.85%` exact 2-token generation vs `29.58%` for nullspace-protected balanced split body+head (`a_split_body_head_nullspace_bal`, `+10.73 pp` exact, `100.0%` retention, `b95 [+0.58, +4.52] pp` reasoning). Naive head-only (`25.62%`) fails (`-1.56 pp`, `REJECTED`), confirming the trunk must learn computational features.

3. **Gradient conflict is architectural — norm-forcing a converged retention gradient destroys plasticity.**  
   Pairwise task/retention conflict is **`56.0%`** at initialization, and single-layer `o_proj` training suffers `-0.428` mean task-vs-retention cosine. Distributing the **exact same `528` params** across layers `0+1` cuts conflict in half (`-0.224`), and contextual specialized routing cuts it to `-0.038`. Conversely, **every gradient-surgery arm underperformed `plain_sum`** (`29.17%`): because the converged parent has a tiny retention gradient (`retention_to_task_norm_ratio = 0.00016` at init), `norm_matched_dual_cone` artificially amplified retention updates and reduced task signal alignment to `0.450` (and `0.354` for `sensitivity_orthogonal_mask`, `0.399` inside `e_combined_corrected`).

4. **Easy-task capture and non-functional teacher targets block computational acquisition.**  
   `and_mod` captures **`33.9%`** of task gradient norm (vs `20.7%` `add_mod`, `20.9%` `xor_mod`, `24.5%` `affine_mod`) and reaches `55–58%` while harder carry (`add_mod`) and parity (`xor_mod`) stall near chance (`15–23%`). Random frozen peer-bridge adaptation collapses to `18.96%` (`-7.40 pp`, `REJECTED`), and uniform two-step scratch token shifting collides with parent retention (`20.21%`, retention `58.75%`, `REJECTED`). **Functional answer-token logit KD** (`d_teacher_logit_kd`, zero Procrustes MSE, zero donors at inference, folded parity `5.72e-6`) reaches **`31.35%` reasoning / `27.92%` exact / `100.0%` retention** (`+4.38 pp` over `d_native_dist_l0_l1`, `4/5` positive, group-bootstrap `95% CI [+1.92, +6.83] pp`, Student-t `[-1.87, +10.62] pp` -> `INCONCLUSIVE`).

---

## Mechanistic Diagnostics (5-Seed Means)

| Focus Area | Metric | Measured Value | Interpretation |
|---|---|---:|---|
| LM-Head | `head_to_body_grad_ratio` | `0.536` | On retention-pretrained parent (vs high ratio at random init in learning-control) |
| LM-Head | `embed`/`lm_head` answer cosine | `-0.062` | Untied, unaligned answer geometry |
| LM-Head | Task hidden variance in `lm_head[32:36]` | `45.28%` | Over half of task variance is invisible to the frozen answer readout |
| LM-Head | Frozen-trunk linear probe headroom | `+9.12 pp` (`33.82%` vs `24.71%`) | Significant readout bottleneck even with zero trunk updates |
| Nullspace | Retention-train projector `removed_rank` | `4.0 / 24` (`99.33%` var) | Low-rank retention subspace leaves 20 orthogonal dimensions free |
| Gradients | Pairwise conflict fraction | `56.0%` | Majority of `(domain_i, domain_j, retention)` pairs oppose each other |
| Gradients | `retention_to_task_norm_ratio` (init) | `0.00016` | Converged parent retention gradient is ~6,000x smaller than task gradient |
| Gradients | Domain grad shares (`add/and/xor/aff`) | `20.7% / 33.9% / 20.9% / 24.5%` | `and_mod` captures disproportionate gradient budget |
| Adaptive | Step-0 block grad (`static_orig` / `contextual_orig`) | `0.000 / 0.000` | Exact dead-start saddle point at `gains=0` |
| Adaptive | Step-0 block grad (`unbounded` / `sparse_top1`) | `0.142 / 0.385` | Live Jacobian into specialist blocks from step 0 |

---

## Full Five-Seed Results Table

| Arm | Params | Donor Inf | Reasoning (SD) | Exact 2-tok | Retention | Domains `add/and/xor/aff` | Lat (ms) | CPU (s) | Grad Cos | Sig Ret | Fold Err |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `native_baseline` | 0 | No | 17.81% (2.40) | 7.92% | 100.00% | 18.3/12.5/20.4/20.0 | 1.501 | 0.00 | - | - | - |
| `a_body_only_r11` | 528 | No | 27.19% (2.06) | 18.85% | 99.17% | 18.8/42.5/22.9/24.6 | 1.497 | 1.33 | -0.428 | 0.764 | 2.38e-6 |
| `a_head_only_r6_naive` | 528 | No | 25.62% (2.25) | 25.00% | 100.00% | 19.2/45.4/21.7/16.2 | 1.493 | 1.02 | -0.495 | 0.756 | 3.81e-6 |
| `a_split_body_head_naive` | 528 | No | 29.37% (3.58) | 28.96% | 100.00% | 19.6/54.6/20.4/22.9 | 1.711 | 1.53 | -0.331 | 0.877 | 7.63e-6 |
| `a_split_body_head_bal_only` | 528 | No | 28.85% (2.59) | 28.54% | 99.17% | 19.2/54.2/20.0/22.1 | 1.495 | 1.51 | -0.330 | 0.877 | 5.72e-6 |
| `a_split_body_head_nullspace_bal` | 528 | No | 29.69% (2.71) | 29.58% | 100.00% | 20.8/53.7/21.2/22.9 | 1.500 | 1.50 | -0.324 | 0.879 | 7.63e-6 |
| `a_dist_body_only_l0_l1` | 528 | No | 29.79% (2.56) | 28.96% | 99.17% | 21.3/57.9/17.5/22.5 | 1.496 | 2.11 | -0.223 | 0.894 | 5.01e-6 |
| `b_no_retention` | 528 | No | 33.02% (3.14) | 32.08% | 43.33% | 26.7/56.2/21.2/27.9 | 1.498 | 0.78 | - | - | 5.25e-6 |
| `b_plain_sum` | 528 | No | 29.17% (1.98) | 28.02% | 99.58% | 21.7/55.4/18.8/20.8 | 1.492 | 2.15 | -0.224 | 0.894 | 4.77e-6 |
| `b_sgca_asym_pcgrad` | 528 | No | 28.23% (1.96) | 27.08% | 99.58% | 17.1/55.0/18.3/22.5 | 1.491 | 2.09 | -0.248 | 0.833 | 4.89e-6 |
| `b_norm_matched_dual_cone` | 528 | No | 26.88% (2.96) | 25.21% | 99.58% | 18.8/47.1/19.2/22.5 | 1.495 | 2.13 | -0.276 | 0.450 | 3.58e-6 |
| `b_sensitivity_orthogonal_mask` | 528 | No | 25.31% (3.49) | 23.96% | 99.58% | 18.8/41.2/18.3/22.9 | 1.497 | 2.06 | -0.289 | 0.354 | 3.93e-6 |
| `b_task_balanced_dual_cone` | 528 | No | 25.10% (3.69) | 23.75% | 99.58% | 18.3/45.0/17.1/20.0 | 1.499 | 3.66 | -0.273 | 0.450 | 3.28e-6 |
| `c_native_only_r4` | 192 | No | 25.73% (2.65) | 17.71% | 99.58% | 20.8/39.6/21.3/21.2 | 1.493 | 1.40 | -0.495 | 0.728 | 1.91e-6 |
| `c_wc_static_orig` | 192 | Yes | 23.54% (4.76) | 15.31% | 98.75% | 19.2/25.8/21.3/27.9 | 2.373 | 2.52 | -0.556 | 0.658 | - |
| `c_wc_contextual_orig` | 192 | Yes | 24.69% (1.97) | 18.54% | 100.00% | 22.1/25.0/21.7/30.0 | 2.468 | 2.57 | -0.145 | 0.982 | - |
| **`c_wc_contextual_unbounded`** | **192** | **Yes** | **41.77% (0.93)** | **40.94%** | **98.75%** | **29.2/64.2/30.4/43.3** | **2.452** | **2.62** | **-0.038** | **0.988** | - |
| `c_wc_contextual_sparse_top1` | 192 | Yes | 37.81% (6.75) | 35.94% | 88.33% | 30.4/54.2/23.3/43.3 | 2.558 | 2.56 | -0.097 | 0.960 | - |
| `c_cooperation_ref` (unmatched) | 2403 | Yes | 29.79% (3.20) | 27.19% | 100.00% | 22.1/50.8/23.3/22.9 | 2.575 | 2.16 | -0.302 | 0.909 | - |
| `d_native_single_l1` | 528 | No | 26.35% (0.95) | 18.85% | 99.17% | 18.3/41.2/23.7/22.1 | 1.500 | 1.43 | -0.426 | 0.760 | 2.62e-6 |
| `d_native_dist_l0_l1` | 528 | No | 26.98% (4.11) | 25.52% | 100.00% | 19.2/54.6/15.0/19.2 | 1.499 | 2.17 | -0.219 | 0.904 | 6.44e-6 |
| `d_native_mlp_bridge` | 528 | No | 18.96% (3.03) | 12.19% | 100.00% | 20.4/14.6/19.6/21.3 | 1.493 | 2.12 | -0.070 | 0.998 | 1.43e-6 |
| `d_native_task_balanced` | 528 | No | 26.04% (2.33) | 24.48% | 100.00% | 18.3/49.6/15.8/20.4 | 1.495 | 3.60 | -0.213 | 0.902 | 3.34e-6 |
| `d_native_two_step_scratch` | 528 | No | 20.21% (2.25) | 9.27% | 58.75% | 14.6/26.3/22.1/17.9 | 2.265 | 1.64 | -0.195 | 0.888 | 2.21e-6 |
| `d_teacher_logit_kd` | 528 | No | 31.35% (3.20) | 27.92% | 100.00% | 25.4/57.1/17.9/25.0 | 1.714 | 2.86 | -0.213 | 0.897 | 5.72e-6 |
| `e_combined_corrected` | 528 | No | 27.40% (4.01) | 24.90% | 100.00% | 21.7/45.8/21.7/20.4 | 1.501 | 3.12 | -0.378 | 0.399 | 3.81e-6 |

### Adaptive Weighting Diagnostics (Study C)

| Mode | Mean `|gain|` | Norm Entropy | Saturation Frac | Specialization Purity | Active Blocks (Eval) |
|---|---:|---:|---:|---:|---:|
| `static_orig` | 0.200 | 0.953 | **65.0%** | 25.0% | 4.0 |
| `contextual_orig` | 0.168 | 0.926 | **25.4%** | 82.5% | 4.0 |
| **`contextual_unbounded`** | **0.415** | **0.790** | **0.0%** | **87.5%** | **4.0** |
| `contextual_sparse_top1` | 0.250 | 0.528 | 0.0% | 87.5% | **1.0** |

---

## Preregistered Qualification Verdicts

| Candidate vs Control | Delta | Student-t 95% CI | Group-Boot 95% CI | Pos Seeds | Ret Ratio | Exact Delta | Verdict |
|---|---:|---|---|---:|---:|---:|---|
| `c_wc_contextual_unbounded` vs `c_native_only_r4` | **+16.04 pp** | **[+12.20, +19.88]** | **[+12.69, +19.33]** | **5/5** | **0.992** | **+23.23 pp** | **ACCEPTED** |
| `e_combined_corrected` vs `native_baseline` | **+9.58 pp** | **[+2.55, +16.62]** | **[+5.67, +14.13]** | **5/5** | **1.000** | **+16.98 pp** | **ACCEPTED** |
| `c_wc_contextual_sparse_top1` vs `c_native_only_r4` | +12.08 pp | [+1.40, +22.76] | [+7.11, +15.77] | 4/5 | 0.887 | +18.23 pp | REJECTED (retention floor) |
| `c_wc_contextual_sparse_top1` vs `c_wc_contextual_orig` | +13.12 pp | [+4.99, +21.26] | [+8.07, +16.54] | 5/5 | 0.883 | +17.40 pp | REJECTED (retention floor) |
| `d_teacher_logit_kd` vs `d_native_dist_l0_l1` | +4.38 pp | [-1.87, +10.62] | [+1.92, +6.83] | 4/5 | 1.000 | +2.40 pp | INCONCLUSIVE |
| `a_split_body_head_nullspace_bal` vs `a_body_only_r11` | +2.50 pp | [-1.14, +6.14] | [+0.58, +4.52] | 3/5 | 1.008 | +10.73 pp | INCONCLUSIVE |
| `a_dist_body_only_l0_l1` vs `a_body_only_r11` | +2.60 pp | [-1.41, +6.62] | [-0.96, +4.90] | 4/5 | 1.000 | +10.10 pp | INCONCLUSIVE |
| `a_split_body_head_naive` vs `a_body_only_r11` | +2.19 pp | [-2.48, +6.86] | [-0.48, +5.10] | 4/5 | 1.008 | +10.10 pp | INCONCLUSIVE |
| `a_head_only_r6_naive` vs `a_body_only_r11` | -1.56 pp | [-5.88, +2.75] | [-4.52, +1.06] | 2/5 | 1.008 | +6.15 pp | REJECTED |
| `b_sgca_asym_pcgrad` vs `b_plain_sum` | -0.94 pp | [-4.12, +2.24] | [-2.40, +0.77] | 2/5 | 1.000 | -0.94 pp | REJECTED |
| `b_norm_matched_dual_cone` vs `b_plain_sum` | -2.29 pp | [-4.42, -0.17] | [-4.52, +0.29] | 0/5 | 1.000 | -2.81 pp | REJECTED |
| `b_sensitivity_orthogonal_mask` vs `b_plain_sum` | -3.85 pp | [-5.93, -1.78] | [-7.21, +0.19] | 0/5 | 1.000 | -4.06 pp | REJECTED |
| `b_task_balanced_dual_cone` vs `b_plain_sum` | -4.06 pp | [-6.32, -1.80] | [-6.35, -1.82] | 0/5 | 1.000 | -4.27 pp | REJECTED |
| `c_wc_static_orig` vs `c_native_only_r4` | -2.19 pp | [-8.87, +4.49] | [-5.29, +2.50] | 2/5 | 0.992 | -2.40 pp | REJECTED |
| `c_wc_contextual_orig` vs `c_native_only_r4` | -1.04 pp | [-4.11, +2.03] | [-3.08, +1.93] | 2/5 | 1.004 | +0.83 pp | REJECTED |
| `d_native_mlp_bridge` vs `d_native_single_l1` | -7.40 pp | [-11.12, -3.67] | [-10.68, -3.75] | 0/5 | 1.008 | -6.67 pp | REJECTED |
| `d_native_task_balanced` vs `d_native_dist_l0_l1` | -0.94 pp | [-5.29, +3.41] | [-2.88, +0.68] | 2/5 | 1.000 | -1.04 pp | REJECTED |
| `d_native_two_step_scratch` vs `d_native_dist_l0_l1` | -6.77 pp | [-12.84, -0.70] | [-10.10, -1.83] | 0/5 | 0.587 | -16.25 pp | REJECTED |
| `e_combined_corrected` vs `b_plain_sum` | -1.77 pp | [-7.49, +3.95] | [-4.81, +3.27] | 3/5 | 1.004 | -3.12 pp | REJECTED |

---

## CPU-First Trade-Offs & Limitations

- **`c_wc_contextual_unbounded` is NOT zero-donor at inference:** it keeps 4 frozen specialist blocks active (`2.452 ms` vs `1.493 ms` for folded `c_native_only_r4`, a **`1.64x` single-prompt latency ratio** on tiny `D=24` tensors). On real CPU serving, latency and RAM cost of active banks must be benchmarked directly at target scale (and note the permanent CPU-first directive).
- **Public synthetic fixture only (`actual_model: false`):** real 617M Vincent has 27 pretrained banks and 56 expansion blocks; specialist specialization margins on real tasks are not yet verified. No claim of actual-model intelligence improvement or native promotion is made.
- **No post-hoc tuning performed:** all negative results (`b_norm_matched_dual_cone`, `b_sensitivity_orthogonal_mask`, `d_native_two_step_scratch`, `c_wc_contextual_sparse_top1`, `e_combined_corrected` vs `b_plain_sum`) are retained intact as preregistered evidence.

## Recommended Next Preregistered Follow-Ups (Free CPU First)

1. **Retention-safe sparse top-1 adaptive routing:** add a learned **null / parent-only bypass gate** (`K+1` routes) to `contextual_sparse_top1` so retention tokens bypass reasoning specialists and keep `>=98%` retention with `1` active specialist block at inference (CPU-first win!).
2. **Donor-free combined native recipe (without `norm_matched_dual_cone`):** test `a_split_body_head_nullspace_bal` + `d_teacher_logit_kd` + **`plain_sum`** (not dual-cone!) over `8–10` seeds to resolve whether functional KD + nullspace readout crosses the `+3.0 pp` Student-t threshold with zero donor overhead (`1.50 ms` folded latency).
3. **Actual 617M evaluation gate:** before any native Databricks execution, require independently admitted datasets, verified free CPU memory/capacity, signed custody, fresh reviewed-research CI for the exact source commit, and explicit owner authorization.
