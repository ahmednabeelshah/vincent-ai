# SGCA preregistration — 2026-12-21

**Branch:** \`research/sgca-specialization-gated-absorption-20261221\`  
**Parent:** \`d01f7e34022640ac8cba2c6bda1173d2ab5f945c\`  
**Scope:** public, synthetic, CPU-only mechanism validation. This protocol does not admit the private 617,426,443-coefficient checkpoint, any private bank weights, the 29 quarantined dataset registrations, or Databricks execution.

## Hypothesis and falsifiable claim

Three independently initialized specialist banks, trained separately on arithmetic, logic and small-program evaluation, may learn complementary functions. A donor's representation should improve a native recipient only when a causal intervention at a particular recipient layer transfers useful information beyond random, shuffled and unrelated-donor controls. A low-rank update distilled from that localized representation should preserve the new task after donors are removed and the update is folded into native weights.

Centered CKA is a descriptive geometric statistic on identical row-aligned calibration probes. Low CKA, by itself, is not evidence of specialization, complementarity, useful information, or causal contribution. Specialization requires held-out within-domain accuracy and a margin over each donor's off-domain accuracy.

## Fixed data and training protocol

Five independent seeds are fixed before execution: **11, 29, 43, 71, 97**.

Each seed generates deterministic independent train, calibration, development and final test panels for each domain. Domain panels contain 512 train, 192 calibration, 192 development and 256 test examples. The retention task has 512 native pretraining examples, a separate 256-example retention-anchor panel and a separate 256-example final retention-test panel. No row is reused across these splits. The final test panel is read once after all selection decisions are fixed.

The native parent is trained only on the retention pretraining panel for 160 AdamW updates. Each specialist starts from its own independent random initialization and receives 160 AdamW updates on only its own domain. All panels are generated in-code; no external corpora, private data or checkpoint files are read.

Calibration probes are shared row-for-row across all three specialists and the native parent. Centered linear CKA and orthogonal Procrustes alignment are computed only on that calibration split. Alignment is applied as a fixed transformation; no held-out labels are used to fit it.

## Stage B: causal localization

For both native hidden transformations, replace the corresponding native activation with the same-example aligned donor activation. Compare native no-patch, specialist oracle output, correct donor patch, shuffled same-domain donor, unrelated-domain donor and RMS/feature-distribution-matched random donor. Report each domain separately and compare the candidate patch against the strongest preregistered intervention control, not merely against no patch.

The layer is selected once from the five-seed aggregate development-panel causal delta. The selected layer is considered causally supported only when its development mean improvement is at least **2 percentage points** over the strongest intervention control and the two-sided 95% seed-level paired t interval has a strictly positive lower bound. If no layer qualifies, the experiment still runs the predeclared absorption arms at the best development layer as a diagnostic, but SGCA cannot qualify.

Specialists are deemed complementary only when, for every donor and every seed, held-out own-domain accuracy is at least **70%** and exceeds the mean of its two off-domain accuracies by at least **10 percentage points**.

## Stage C: absorption arms

All absorption arms use the same 160 AdamW updates, the same joined task-training examples and minibatch size, the same low-rank coefficient budget (256 trainable coefficients), and the same optimizer settings. The full, unanchored, native-only, random-donor and unrelated-donor arms use one rank-4 update at the development-selected layer. The nonlocalized arm splits the same budget into rank-2 updates across both native layers. The previous cooperation comparator reuses the repository's existing \`CooperationEngine\` with frozen donor banks and records its larger trainable count and donor-dependent inference path.

1. **Native baseline:** retention-trained native parent, zero absorption updates.
2. **Previous cooperation:** the preceding learned hidden-message / inference-time donor communication mechanism on the same specialist banks.
3. **Absorption without retention anchoring:** task CE plus aligned donor-activation regression; no retention loss or gradient projection.
4. **Full SGCA:** task CE, aligned donor-activation regression, original-parent KL on independent anchors, independent retention-anchor CE, conflict-projected task gradients and retention-aware adaptive update strength.
5. **Parameter-matched native-only:** same localized low-rank capacity, task exposure, updates, optimizer and retention objective, but no donor targets.
6. **Random-donor absorption:** same as SGCA with distribution-matched independent random activation targets.
7. **Unrelated-donor absorption:** same as SGCA with a nonmatching specialist's activations.
8. **SGCA without causal localization:** same trainable coefficient budget distributed across both layers, with both donor representation targets.

The parent model is frozen in all absorption arms. Both low-rank factors are independent leaf parameters with small nonzero initialization; the optimizer receives only those leaf parameters. Task and retention gradients are measured separately. When their dot product is negative, the task gradient is projected orthogonally to the retention gradient before combination.

The candidate is evaluated with donors absent. A separate fold operation adds the learned low-rank delta into a cloned native weight, removes the adapter module, and checks forward parity. Symmetric per-output INT8 round-trip error is measured on the fixture weights; it is not a test of Vincent's native INT8 tensor format.

## Predeclared analysis and qualification

All accuracy is macro-averaged across arithmetic, logic and coding test panels. The binary exact-output score is a one-token synthetic classification proxy, not language generation accuracy. Paired uncertainty is a two-sided 95% Student-t interval over the five independent seed-level deltas (df=4, critical value 2.776445).

The strongest matched control is defined conservatively per seed as the maximum test accuracy among the five preregistered matched absorption controls: unanchored, parameter-matched native-only, random donor, unrelated donor and nonlocalized SGCA. This rule is fixed before test evaluation; it is not a control selected after observing a favourable SGCA comparison.

All conditions must hold to qualify:

- All three specialists meet the held-out complementarity threshold above.
- Full SGCA improves domain reasoning by at least **5 percentage points** over native baseline and the paired 95% interval excludes zero.
- Full SGCA improves by at least **3 percentage points** over the per-seed strongest matched control and that paired interval excludes zero.
- Causal localization passes its development-only support rule.
- Final retention accuracy is at least **95%** of native-baseline retention accuracy.
- Donor contributions are absent after folding, and the folded model is numerically equivalent to its adapter model (absolute logit error no more than \(10^{-6}\)).
- Folded single-example latency increases by no more than **5%** versus native fixture latency.
- Exact synthetic output accuracy does not regress by more than one percentage point versus native baseline.

No tuning is permitted on the final test panel. A failed/inconclusive criterion rejects qualification. Any positive public fixture result is only a reason to prepare a separately reviewed native experiment, not permission to access private weights, train on quarantined datasets, submit Databricks work, write checkpoints, or promote a candidate.
