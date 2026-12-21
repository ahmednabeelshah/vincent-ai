# Native Learning Bottleneck Investigation — Preregistration (2026-12-21)

**Branch:** `research/antigravity-native-learning`  
**Base:** `research/neural-adapter-weight-controller-20261221` (`0566293`)  
**Scope:** Public, synthetic, CPU-only mechanistic investigation on the real `VincentNativeLM` and `PeerBlockBank` classes. Does NOT access private 617M weights, private corpora, quarantined datasets, GPUs, paid compute, Databricks, `main`, or production. Does NOT modify or interfere with Claude's `research/native-learning-control-20261221` v3 work, and does NOT repeat the rejected SGCA donor-absorption experiments.

## Core Research Question

Why does parameter-matched native-only training consistently outperform neural cooperation and specialized knowledge absorption on Vincent's native architecture?

We investigate four preregistered mechanisms with exact parameter-matched controls over **five independent seeds**: `SEEDS = (17, 37, 53, 73, 97)`.

## Fixed Architecture, Data, and Splits

- Model: real `VincentNativeLM` (`d_model=24`, `num_heads=4`, `kv_latent_dim=12`, `num_layers=2`, `vocab_size=64`, `top_k=3`, 3 heterogeneous `matrix_proj` INT8 frozen peers per layer with `(in_dim, out_dim)` in `{(20, 20), (18, 22), (22, 18)}`).
- Group-disjoint splits over unordered operand pairs `{a, b}` with `a, b in 0..15` (`136` unordered pairs total): `train = 84` groups, `dev = 26` groups, `test = 26` groups. No unordered pair crosses splits.
- Reasoning domains (shared answer vocabulary tokens `32..35`, terminator `EOS=55`):
  - Domain 0 (`add_mod`): `(a + b) % 4` (carry propagation from bit 0 to bit 1)
  - Domain 1 (`and_mod`): `(a & b) % 4` (easy first-order bitwise interaction)
  - Domain 2 (`xor_mod`): `(a ^ b) % 4` (exact parity; zero first-order marginal correlation)
  - Domain 3 (`affine_mod`): `(2*a + b) % 4` (asymmetric operand sensitivity)
- Retention domain (domain 4): `(3*a + 1) % 4` — shares answer tokens `32..35` to expose genuine readout/trunk interference with reasoning tasks. Train retention groups are split 50/50 into disjoint CE-anchor (`ai`) and KL-anchor (`ki`) partitions; `retention_test` uses held-out unordered pairs only.
- Parent pretraining: `220` AdamW steps on retention train only, then frozen (`requires_grad_(False)`). All original parent tensors (including INT8 `weight_q`, `weight_scale`, `embed`, `lm_head`) remain immutable.
- Specialist donor banks (used ONLY in Study C and `d_teacher_logit_kd`): 4 independent specialists trained for `320` steps each on their own domain's train split only (never dev/test). Verified by held-out oracle matrix.
- Training budget for candidate arms: `220` AdamW steps (`lr=0.008`, `weight_decay=0.0`, grad clip `1.0`, batch `32`), identical batch RNG per seed. No test-set tuning.

## Preregistered Studies

### Study A — LM-Head Bottleneck (Exact Trainable Budget = `528` params)
1. `a_body_only_r11` (control): frozen `lm_head`, rank-11 update on `layers[1].attn.o_proj` (`528`).
2. `a_head_only_r6_naive`: frozen body, rank-6 update on `lm_head` (`528`).
3. `a_split_body_head_naive`: `l1.o_proj` r=5 (`240`) + `lm_head` r=3 (`264`) + `final_norm` delta (`24`) (`528`).
4. `a_split_body_head_bal_only`: same `528`, with gradient-norm balancing between readout and body.
5. `a_split_body_head_nullspace_bal`: same `528`, with retention-train hidden-subspace nullspace projection on `lm_head` gradient PLUS readout/body gradient-norm balancing.
6. `a_dist_body_only_l0_l1`: `l0.o_proj` r=5 (`240`) + `l1.o_proj` r=6 (`288`) (`528`), isolates multi-layer body capacity vs readout.

### Study B — Gradient Propagation & Interference (Exact Trainable Budget = `528` params on `l0.o_proj` r=5 + `l1.o_proj` r=6)
1. `b_no_retention`: task CE only (plasticity ceiling / retention collapse).
2. `b_plain_sum` (control): unweighted task CE + retention CE/KL.
3. `b_sgca_asym_pcgrad`: diagnostic reproduction of SGCA's asymmetric projection `a - coef*b + b` (no donor).
4. `b_norm_matched_dual_cone`: norm-match `g_task` and `g_ret` before symmetric dual-cone projection (`cos >= 0` with both when feasible).
5. `b_sensitivity_orthogonal_mask`: diagonal retention sensitivity (`F_ret`) soft orthogonal damping on task gradients (strictly train-only).
6. `b_task_balanced_dual_cone`: inverse-loss/gradient per-domain task balancing + norm-matched dual-cone retention projection.

### Study C — Adaptive Neural Weighting (`PeerBlockBank`, Exact Budget = `192` params for matched arms)
1. `c_native_only_r4` (control): `layers[1].attn.o_proj` rank 4 (`192`), zero specialist blocks at inference.
2. `c_wc_static_orig`: real `PeerBlockBank.attach_weight_controller(24, "static")` on layer 0 & layer 1 (`192`).
3. `c_wc_contextual_orig`: real `PeerBlockBank.attach_weight_controller(24, "contextual")` on layer 0 & layer 1 (`192`).
4. `c_wc_contextual_unbounded`: same `192`, wider dynamic range `1.5 * tanh(W * rms_norm(x))` + non-zero base prior (`0.1`) to escape step-0 saddle point.
5. `c_wc_contextual_sparse_top1`: same `192`, temperature-calibrated softmax routing during training with hard top-1 bank execution at inference (4x fewer active block FLOPs, no uniform load-balance penalty).
6. `c_cooperation_ref`: existing `CooperationEngine`-style hidden-message fusion reference (explicitly reports actual param count and donor dependency).

### Study D — Native Reasoning & Computational Knowledge Acquisition (Exact Budget = `528` params)
1. `d_native_single_l1` (control): `l1.o_proj` r=11 (`528`), uniform task CE.
2. `d_native_dist_l0_l1`: `l0.o_proj` r=5 + `l1.o_proj` r=6 (`528`), uniform task CE.
3. `d_native_mlp_bridge`: rank-3 adapters on heterogeneous peer `in_bridge` + `out_bridge` in layers 0 & 1 (`528`).
4. `d_native_task_balanced`: `l0.o_proj` r=5 + `l1.o_proj` r=6 (`528`), dynamic per-domain gradient balancing on train split only.
5. `d_native_two_step_scratch`: `l0.o_proj` r=5 + `l1.o_proj` r=6 (`528`), auxiliary supervision on intermediate binary state token (answer-weighted, evaluated on identical final answer).
6. `d_teacher_logit_kd`: `l0.o_proj` r=5 + `l1.o_proj` r=6 (`528`), functional answer-token logit KL distillation from the 4 domain oracles (zero Procrustes MSE, zero donors at inference).

### Study E — Pre-Declared Combined Native Candidate (`528` params)
- `e_combined_corrected`: `a_split_body_head_nullspace_bal` (`528` params: `l1.o_proj` r=5 + `lm_head` r=3 + `final_norm` δ) + `b_task_balanced_dual_cone` + `d_teacher_logit_kd` (answer-token KL only, alpha=0.5). Evaluated against `native_baseline`, `a_body_only_r11`, `d_native_dist_l0_l1`, and `b_plain_sum`.

## Pre-Declared Decision Rule

Over 5 independent seeds, report paired mean delta, sample SD, Student-t 95% CI (`df=4`, `t=2.776445`), and paired unordered-group bootstrap 95% CI (`1000` resamples, averaged across domains and seeds).

A correction is **ACCEPTED** over its parameter-matched control iff ALL hold:
1. Mean paired reasoning accuracy gain `>= +0.03` (+3.0 pp) and paired 95% Student-t CI lower bound `> 0`.
2. At least `4/5` independent seeds have positive reasoning deltas.
3. Retention accuracy `>= 95%` of the matched retention-aware control.
4. Exact 2-token greedy generation accuracy does not regress by more than `1.0 pp`.
5. All untouched parent tensors remain byte-identical (`torch.equal`), and fold-capable arms pass `max_abs_logit_error <= 2e-5` with zero donor/adapter modules left.

Otherwise verdict is **REJECTED** (or **INCONCLUSIVE** if CI spans zero with positive mean). All negative results are retained as evidence without post-hoc retuning.
