# Native autonomy: verified engineering and remaining admission

Use the isolated `research/vincent-unified-autonomous-lab` branch. Read the
[private operational contract](PRIVATE_OPERATIONAL_CONTRACT_1_1.md) before any
private learning. None of the engineering results here grants scientific
admission or changes the immutable 617M parent. No live exchange actions,
frontier capability claims, paid compute, GPU, or external teacher.

## Results

| Work | Exact evidence |
| --- | --- |
| Private storage inventory | [Run 122543813282208](receipts/private-122543813282208-autonomous.json). All 11 parent files visible (839,101,658 bytes); pinned manifest matched; 69.32 GB free temporary scratch. Private backup repository read and push metadata verified. |
| Private durable route | [Run 633620507356785](receipts/private-633620507356785-autonomous.json). Immutable private GitHub release 488580294, 65,536-byte synthetic fixture, exact draft and final readbacks. Original release 484448688 unchanged. |
| Parent-referenced native scoped snapshot | [Public tests 50407175082](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50407175082), 4/4 contracts: exact continuation, corruption, unclocked parent mutation, mixed scopes. |
| Actual native scoped continuation | [Run 1087439373494087](receipts/private-1087439373494087-autonomous.json), provider and application SUCCESS. 617,426,443 native parameters; 1,024 trainable residual coefficients; 520 referenced tensors; 2 stored tensors; 104,158 bytes checkpoint; fresh-process exact weights, Adam moments, clocks, RNG and next update. 3.339 GB peak process RSS; parent unchanged. Synthetic token stress, zero remote actual checkpoint bytes. |
| Native controller initial engineering | [Run 50408576324](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50408576324), source `5f311cd2bea51351adc1184e99e2b0364bb84f27`; 7/7 tests. Public synthetic graph only; development loss worsened for both tested arms (+0.0006342 and +0.0033779), so no improvement is established. |

The smaller format avoids the entire-state 7.409 GB snapshot when *only*
a small active scope changes. If an original tensor is updated, that whole
tensor and optimizer state are included; the untouched parent must be
reconstructed byte-exactly from trusted immutable storage. Actual scientific
training, large-state capacity and protected remote registry remain on HOLD.
A small synthetic release upload is not a guarantee of provider allowance
or zero-cost large transfers. No actual adapter publication was performed.

## Native supervisor

`experiments/vincent_unified/autonomous_native.py` integrates a development-only
research journal with the native Unified engine and `scoped_snapshot.py`.

* Freeze a reviewed parent, tokenizer, source, residual rank/learning-rate
  menu, data digest, fixed generation cap, update and attempt budgets. Reject
  overlapping tokenized prompts, exact sequences, IDs and semantic keys.
  Real semantic/temporal leakage and rights require external review.
* First arm is a trained reference; all alternatives have the same ordered
  training examples and update count. The controller diagnoses development
  and retention metrics to choose the next allowed architecture. The finite
  menu is not open-ended symbolic invention or proof of an architecture advance.
* Instantiate a fresh disposable native model for each ticket. Adapt the
  zero-initialized residual only via the actual native objective. Freeze all
  parent parameters. The journal validates parent reference across arms.
* Save all changed coefficients, optimizer moments, clocks, RNG, and cursor
  atomically. On the next ticket reconstruct the same native graph and restore
  from the pinned snapshot before further updates. Reserve tickets in advance;
  interrupted tickets consume budget; corruption stops the campaign; orphan
  snapshots count toward the declared local storage ceiling.
* Measure development and retention with both masked token loss and greedy
  generation to a fixed cap. Exact generated targets must include EOS. The
  development retention tolerance only guides search. It is not the independent
  acceptance policy or a release decision.
* At all times return promotion_allowed=false and scientific_admission=false.
  Persist candidate scores and outcomes, including negative outcomes.
  Do not feed independent acceptance verdicts back into research selection.

To run **public native fixture tests** after installing the repository locked CPU
runtime (see [VINCENT_LAB.md](../../VINCENT_LAB.md)):

```sh
python - <<'PY'
import unittest
from experiments.v9b_engine.resources import enter
enter(threads=2)
s=unittest.TestSuite([
    unittest.defaultTestLoader.discover("tests",pattern="test_vans_scoped_snapshot.py"),
    unittest.defaultTestLoader.discover("tests",pattern="test_vans_native_*.py"),
])
assert unittest.TextTestRunner(verbosity=2).run(s).wasSuccessful()
PY
```

For a reviewed real run, an owner-controlled driver must pass an independently
verified native parent factory (fresh Unified instance with the requested LR),
approved tokenized train/dev/retention rows, the pinned plan from bind_plan,
and the existing resource policy guard. The guard must check live CPU/free
quota, available memory, local optimizer scratch and wall-clock deadline on
each call; the controller storage ceiling applies to snapshots, not optimizer
scratch. Use an exclusive owner-only persistent POSIX directory, not FUSE,
public Actions, ephemeral Databricks /tmp or shared workspace. Then
`NativeResearch(root, plan, rows, factory, guard).run(tickets)`
executes a finite campaign or resumes it; a trusted private scheduler can call
it with new admitted budgets. No installed private scheduler or standalone
actual model service is claimed. The protected parent grant is not a grant
to train on arbitrary corpus or to publish actual weights.

## What must be provisioned before activating continuous private science

1. Protected persistent POSIX disk and private scheduler/worker identity,
   with measured free CPU and storage/transfer envelope. Existing reviewed
   Databricks CPU can run actual bounded jobs; its temporary local disk is not
   persistent. The tested immutable private release route is suitable to
   evaluate further for bounded checkpoint custody. A protected root registry
   and lease are mandatory before any actual model publication.
2. Separate data and execution review authorities plus verifier identity,
   private keys, and inaccessible acceptance data, following the private
   operational contract. Current connector cannot establish these independent
   principals. No acceptance bypass.
3. A rights-reviewed trading corpus with strict chronological/semantic separation,
   costs, causal next-bar execution, funding/slippage and fixed controls. Use
   the existing signed-arithmetic and paired/foil credit mechanisms as
   preregistered experiments, then extend to other domains using separate
   development and sealed generalization/retention panels. Never treat a
   synthetic engineering stress update or token-level training loss as a
   financial or scientific improvement.

The first real trading wave remains unsubmitted until these conditions hold.
The system is an executable, bounded development research framework, not a
completed frontier general intelligence or a guarantee of improvement.
