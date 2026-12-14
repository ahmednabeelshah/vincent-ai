# Vincent V10: intelligence bottleneck diagnosis, controlled experiments and corrections

Date 2026-12-14. Branch `dev/neural-fusion`, parent commit `ab2b859`. Status: implemented and CPU-tested.
**No V10 GPU run was executed** (see "GPU execution blocker"). No quality acceptance is claimed.

## 1. Baseline evidence, re-analysed (no reruns)

Source: committed live receipts for V8 (run 326076677643233), V9 (run 1053047541403595) and
V9B (run 751481939634951). Script `scripts/v10_evidence_stats.py`, output `docs/results/v10_evidence_stats.json`.

| Version | Correct / 176 | Wilson 95% | vs V7 wins / losses | exact McNemar p | Non-scanner correct / 156 |
|---|---|---|---|---|---|
| V7  | 12 | 3.9% to 11.5% | n/a | n/a | 4 |
| V8  | 9  | 2.7% to 9.4%  | 7 / 10 | 0.63 | 0 |
| V9  | 10 | 3.1% to 10.1% | 6 / 8  | 0.79 | 0 |
| V9B | 12 | 3.9% to 11.5% | 0 / 0  | 1.00 | 4 |

* No version differs from V7 at any conventional significance level. The V8 and V9 "regressions"
  and "wins" are noise.
* Scanner is a binary task. Its 20 labels are 11 zeros and 9 ones (recomputed locally from
  `paired_checkpoint_eval.build_panels`). A model that always answers 0 scores 11/20, which beats
  the best recorded scanner score of 10/20. The scanner results therefore show no learned comparison.
* Seven families are 0 for every version: add, multiply, funding, margin, microstructure,
  research and sizing. The 24-task transfer diagnostic is 0/24 for every version.

Conclusion: V7 to V9B show no measurable reasoning ability beyond chance-level binary answers and
four isolated non-scanner items.

## 2. Code-level diagnosis

1. **Representation incompatibility.** `HeterogeneousPeerBranch.load_peer_tensors` sets bridges with
   `spectral_bridge_basis`. It maps student coordinate i onto the i-th singular direction of the source
   weight. Student coordinates have no relation to source features, so the frozen expert receives
   inputs from a distribution it was never trained on. A unit test
   (`test_spectral_bridge_is_not_functionally_aligned`) shows the SVD bridge has near-zero cosine with
   the true source image of student anchors.
2. **Weak neural contributions.** Peers are mixed by a dense softmax over about 9 peers per layer
   (`top_k=None`), times `branch_scale` 0.25. Expansion blocks start at gain 0 (V9B: 0.0005). Each
   source's contribution is therefore about 1% of the residual update. Router entropy was never
   measured. V10 adds `v10_joint.router_entropy` telemetry instead of assuming either collapse or
   dilution.
3. **Training regime prevented learning.** V9B used one learning rate of 2e-6 (final 2e-7), plus
   0.5 KL and 3.5 KL to V7 on every row, including new reasoning rows. Loss went from 2.419 to 2.428,
   mean KL was 0.0019, and V9B matched V7 item for item. V9 at 3e-5 moved the loss (1.311 to 1.118)
   but not the quality.
4. **Insufficient coverage.** Each run had 256 steps and 1280 presentations. The 256 reasoning
   traces came from two templates (subtract, and profit = a*b - fee). There was no operation or
   operand supervision, and no multistep traces.
5. **Knowledge-transfer failure.** Ablations reported nonzero logit deltas but never measured task
   accuracy with gains removed. A nonzero delta shows a connection, not useful transfer.

## 3. Controlled CPU experiments (3 seeds each)

Script `experiments/v10_bridge_alignment.py`. It reproduces the fusion pattern at toy scale.

* **Source:** an independent transformer (width 64) that knows modular add, subtract and multiply
  mod 23 under paraphrased templates. It scores 100% on held-out inputs.
* **Student:** a narrower transformer (width 48) trained on 25% of the triples. It reaches 100% on
  seen triples and about 16% on held-out triples (chance is 4.3%).
* **Stage 2:** the source FFN is grafted, frozen, beside the student FFN through bridges and a gain,
  then training continues on the same data. Any held-out gain must come from the source.

Held-out items are 1191 per seed, rendered with unseen templates.

### 3a. Additive graft (`docs/results/v10_bridge_alignment.json`)

| Condition | Held-out acc (mean ± sd) | Anchor cosine | Gain-zero contribution | vs no graft (pooled McNemar p) |
|---|---|---|---|---|
| no_graft | 15.84 ± 0.46% | n/a | n/a | n/a |
| no_graft_aux | 15.67 ± 1.22% | n/a | n/a | 0.65 |
| graft_random | 15.59 ± 0.32% | 0.005 | -0.08 pt | 0.21 |
| graft_svd (V7 to V9B method) | 15.53 ± 0.37% | -0.015 | +0.03 pt | 0.12 |
| graft_svd_v9b (V9B regime) | 15.98 ± 0.57% | -0.015 | 0.00 pt (gain stays at or below 0.0003) | 0.60 |
| graft_anchor_emb | 15.67 ± 0.39% | -0.002 | +0.20 pt | 0.43 |
| graft_anchor_act | 15.84 ± 0.51% | 0.407 | +0.03 pt | 1.00 |
| graft_anchor_act_aux | 16.04 ± 1.14% | 0.407 | +0.17 pt | 0.55 |

No condition transfers. Once the student fits its training data, it gets no gradient incentive to
read the graft. This reproduces the real V7 to V9B signature: tiny effective gains, nonzero but
useless contributions, no quality change. The V9B regime freezes the graft completely (final gain at most 0.0003).

### 3b. Interface alignment and forced use (`docs/results/v10_bridge_alignment_followup.json`, anchors from seen prompts only)

`anchor_io` fits the in-bridge on paired mid-layer residuals. It fits the out-bridge from the
expert output to the student's own FFN output, so both interfaces are aligned. `*_replace` switches
the student FFN off, so the graft must carry the computation.

| Condition | Zero-shot held-out after attach | Held-out after training | Gain-zero contribution | Anchor cosine |
|---|---|---|---|---|
| no_graft | n/a | 15.84% | n/a | n/a |
| graft_anchor_io (additive) | 16.0% | 15.95 ± 0.29% | +0.3 pt | 0.723 |
| graft_anchor_io_replace | **8.7%** | **16.23 ± 0.48%** | +11.3 pt | 0.723 |
| graft_svd_replace | 5.2% | 13.97 ± 1.10% | +8.6 pt | -0.012 |
| graft_random_replace | 5.0% | 13.71 ± 0.75% | +7.9 pt | 0.009 |
| graft_anchor_act_replace | 5.0% | 12.87 ± 1.18% | +7.1 pt | 0.406 |

* Aligning both interfaces from anchors raises source-space cosine from about 0 to 0.72. It makes
  the frozen source block partly usable with no training: 8.7% zero-shot against 5.0 to 5.2% for
  SVD or random bridges, with 4.3% chance.
* Under forced use, anchor bridges beat SVD bridges in all three seeds (16.0, 16.0, 16.8 against
  12.9, 13.9, 15.1). Item-level paired tests between these two conditions were not recorded.
* No condition beats the student baseline. anchor_io_replace scores 16.23% against 15.84%
  (pooled McNemar p = 0.41), while the source scores 100%. A frozen FFN slice keyed on its own
  model's attention features cannot be made to transfer its knowledge by linear bridges alone.

## 4. What this means for the real 27-peer model

* The SVD-energy bridge is not a functional alignment and should be replaced. Anchor alignment is
  measurably better at addressing a frozen source block, but on its own it does not produce transfer.
* The pretrained blocks are FFN, attention-projection and norm slices separated from their own
  embeddings and attention. The evidence predicts that bridge training on data the model already
  fits will keep source contributions near zero, whatever their parameter count.
* Transfer needs a training signal on items the trunk cannot already solve: a broad, verified,
  multistep curriculum with operation and operand supervision. It also needs bridges and gains free
  to learn (their own learning rate) and retention restricted to replay rows. V10 implements these.
  Whether they produce transfer at real scale is untested.
* Stronger options, each needing owner or coordinator approval and evidence before adoption:
  1. Acquire each source's token-embedding rows and tokenizer through the existing reviewed
     range-read path, then fit anchor bridges on shared token strings
     (`v10_fusion.shared_token_anchors` and `align_peer_branch`).
  2. Graft contiguous source sub-paths (embedding to attention to FFN) instead of isolated slices.
  3. Offline distillation from full source models on verified prompts, if their licences allow it.
     This would be a change of strategy, not fusion of the existing slices.

## 5. Implemented corrections (CPU-tested)

| File | Purpose |
|---|---|
| `vincent/neural_fusion/v10_fusion.py` | Anchor ridge and Procrustes bridges, shared-token anchors, `align_peer_branch`, alignment report, operation and operand auxiliary heads, two-rate parameter groups, replay-only KL loss, gain ablation context, cosine schedule |
| `vincent/neural_fusion/v10_curriculum.py` | 11-operation curriculum (add, subtract, multiply, divide, percent, PnL, sizing, funding, margin, two- and three-step) with traces, operation labels and operand spans, screened against evaluation prompts |
| `vincent/neural_fusion/v10_fresh_eval.py` | Fresh 7-family panel (operation identification, operand extraction, multistep math, trading multistep, logic, code tracing, language). Exact-key and 8-gram body screen against all earlier training and evaluation prompts, exact scoring, Wilson intervals |
| `vincent/neural_fusion/v10_joint.py` | Real-model V10 joint loop: bridge lr 3e-4, trunk lr 2e-5, KL 0.5 on replay only, aux heads, router telemetry |
| `notebooks/50_vincent_v10_functional_fusion.py` | A10G runner: verifies V7 and V9B, trains from V9B, scores the 176 panel against V7 with McNemar, scores the fresh panel for V10 and V7 (paired), runs gain-zero and all-peer ablations, saves only to a new directory |
| `experiments/v10_bridge_alignment.py` | The controlled experiment above |
| `scripts/v10_evidence_stats.py` | Receipt statistics above |
| `tests/test_v10_fusion.py`, `tests/test_v10_joint.py` | 18 tests, including real `VincentNativeLM` with 27 synthetic peers and 3 expansion blocks |

Local test result: `pytest tests/test_v10_fusion.py tests/test_v10_joint.py tests/test_v9_retention.py tests/test_v9b_live_receipt.py tests/test_native_expanded_fusion.py` gave 25 passed (CPU, torch 2.15).

## 6. Datasets

The ledger from `build_29_dataset_readiness_ledger` is unchanged: 29 retained, 0 admitted.

* **Phase 1, trading and finance (3):** HOLD_ACCESS, HOLD_NONCOMMERCIAL and HOLD_CUSTOM_OR_MIXED_TERMS.
* **Phase 2, general (26), locked by the trading-first gate:**
  * 16 REVIEW_UPSTREAM_RIGHTS
  * 6 HOLD_CUSTOM_OR_MIXED_TERMS
  * 3 HOLD_LICENSE_MISSING
  * 1 HOLD_UNAVAILABLE

This session cannot reach Hugging Face (blocked by the network policy) and holds no
rights-clearance evidence. No dataset was admitted and no restriction was bypassed. V10 training
uses only the registered replay and programmatically generated, verified curriculum rows.

## 7. GPU execution blocker and exact next action

V10 needs a new workload kind registered in the deployed Cloudflare Worker `vincent-general-mcp`
(`general-native-a10-contract.mjs` and `general-native-a10-runtime.mjs` on
`dev/vincent-executor-completion`). It needs a Worker redeploy and an Auth0 bearer token with the
execute scope. This session has no Cloudflare deploy access, no `vincent-general-mcp` connector, no
Auth0 token and no Databricks credentials, so no V10 run was submitted. Nothing was bypassed.

Next action for an agent with that access:
1. Add a `v10_functional_fusion` profile pinned to the commit that contains notebook 50, listing
   the reviewed bundle files: `v10_fusion.py`, `v10_curriculum.py`, `v10_fresh_eval.py`,
   `v10_joint.py` and the notebook, plus the existing dependencies of notebook 49. Its predicate
   must require `status == "A10G_V10_FUNCTIONAL_FUSION_COMPLETED"`, 27 peers, 56 blocks, 29
   retained, 0 admitted and `promotion_allowed == false`.
2. Pass CI, redeploy, and submit once to Free Edition `GPU_1xA10`.
3. Commit the live receipt.
4. Accept only if all of `acceptance_checks` are true. Otherwise report the measured failure.

Preserve V7, V8, V9 and V9B. The notebook refuses to overwrite an existing V10 directory.

## 8. Acceptance objectives: status

| Objective | Status |
|---|---|
| Beat V9B 12/176 | Not run |
| Preserve previously correct items | Not run |
| Beat scanner 10/20 | Not run. 10/20 is below the always-0 baseline of 11/20, so it is a weak target |
| Beat transfer 0/24 | Not run |
| Ablation-confirmed transfer | Toy scale: not achieved. Interface addressability improved |
| Fresh uncontaminated tasks with uncertainty | Implemented (168 tasks, screened, Wilson and McNemar); not yet run on V10 |
