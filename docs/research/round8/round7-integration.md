# Vincent A integration for Round 7

The [actual parent diagnostic](actual-a.md) established parity only on three engineering rows at 1e-5. A future study using the balanced objective at 3e-4 requires its own parity and admission checks. Keep ownership of the objective, row selection, foils, optimizer, logging, generation and custody with Round 7. The adapter has no data loader, publication authority or job submission logic.

## Adapter contract

[coordinator.py](../../../experiments/v9b_round8/coordinator.py) checks the source of the unchanged [binding objective](https://github.com/ahmednabeelshah/vincent-ai/blob/aca91a85d40dfe319e4b7cba8080a0c539c4a37e/experiments/v9b_round7_binding/binding.py) and [answer partition](https://github.com/ahmednabeelshah/vincent-ai/blob/aca91a85d40dfe319e4b7cba8080a0c539c4a37e/experiments/v9b_round7_foundation/design.py) copied from the coordinator branch. It gives the objective a private function namespace with a single alternative layer call. The reference module remains untouched. Dense evaluation order and the arithmetic for numeric, format, margin and auxiliary terms are preserved. The streaming operator replaces only frozen linear products while in scope and changes the schedule of gradient computation.

For a new, separately reviewed A development experiment, retain the original preflight, independently verified source, task and foil screening, protected splits and immutable parent inventory. Use two fresh, identical disposable students. Keep the original Round 7 optimizer and LR. The candidate call below is an integration example for the existing training loop. The entire call including backward must remain within the scope.

```python
from experiments.v9b_round8.engine import Engine, Plan
from experiments.v9b_round8.coordinator import balanced_stream

student.train()
with Engine(student, Plan("experimental")).session() as engine:
    with balanced_stream(engine) as objective:
        for row, foil in approved_pairs:
            guard()
            student.zero_grad(set_to_none=True)
            loss, ce, detail = objective(row, tokenizer, foil)
            # Keep the original finite checks, backward, gradient capture,
            # clipping, optimizer update and matched proof here.
            audited_update(loss, ce, detail)
```

The [executable paired harness](../../../experiments/v9b_round8/paired_binding.py) demonstrates the full sequence including the paged Adam call and exact comparison. Do not use its public rows in the learning curriculum. Abort on any discrepancy. Do not retry a partially updated model. Fall back only from a fresh verified copy and keep all negative results. Never load a 3e-4 trajectory with the 1e-5 control adapter, which intentionally rejects that optimizer configuration. No evidence here qualifies the 520-tensor B model.

## Cache and first-pass decision

The current branch includes all named buffers, including nonpersistent rotary tables, in model-copy checks, panel identity and evaluation tuning. Earlier certificates and tune keys miss the new identity and should fall back to native verification. The previous private run never used an output certificate. The updated source pins are for public regression only. Do not resubmit the completed experiment on a different commit.

The synthetic [SIMD trial](50040120794.json) used scale 0.46, seed 1616 and the same three prompts, native greedy decoder and full logits across arms. Native took 14.878 s and a reusable PyTorch workspace 12.943 s. The C++ workspace took 15.668 s including 3.377 s compilation. Its decode segment took 12.286 s. Reject C++ for this cold workload. This does not imply any benefit for warmer or longer workloads. The [review](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50040120888) and 51 contracts passed.

## Paired binding evidence

Source [a17c02ee](https://github.com/ahmednabeelshah/vincent-ai/commit/a17c02ee345eae7fc3d436d08d65dab1472d91ab) passed the [paired synthetic job](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50040786663/job/154262098723) and [review](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50040786666). See the [machine records](50040786663.json). With the coordinator's source unchanged and the original paged optimizer, the balanced objective at 3e-4 matched on three steps for each of two seeds. The checks include per-step loss components, raw and clipped gradients, changed parameter names, weight and moment hashes, clocks, order and RNG. The final native evaluation matched all logits, generated records and grades across three new engineering inputs per seed.

The reference ran first for seed 981 (0.977 vs 0.942 audited seconds) and second for seed 982 (0.969 vs 0.950). This reduced-width comparison supports compatibility testing only. Keep the adapter opt-in, with no private learning or throughput inference from this result.
