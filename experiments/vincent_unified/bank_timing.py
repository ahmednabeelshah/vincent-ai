"""Disentangle cross-relation evidence from synchronization of the panel."""
import json
import math
import time

from experiments.v9b_engine.resources import enter, memory
from experiments.v9b_engine.workload import digest, tensors
from .bank_revision import fit, report, rollout
from .bank_change import hypotheses, revise


def generate(torch, seed, regime):
    n, r, k, width, length = 512, 3, 4, 17, 20
    g = torch.Generator().manual_seed(seed)
    def draw(limit, *shape):
        return torch.randint(limit, shape, generator=g)
    # Paired interventions. Use exactly the same proposals, source changes,
    # noise, program and initial state. Only the switch-time coupling varies.
    ages = draw(4, n, r)+1
    if regime == "common":
        ages = ages[:, :1].expand(-1, r)
    else:
        assert regime == "independent"
    old = draw(k, n, r)
    new = (old+1+draw(k-1, n, r)) % k
    before = torch.arange(length)[None, None, :] < (length-ages[..., None])
    latent = torch.where(before, old[..., None], new[..., None])
    noise = (torch.rand(n, r, length, generator=g) < .24)*(1+draw(k-1, n, r, length))
    observed = (latent+noise) % k
    records = draw(width, n, r, length, k)
    labels = records.gather(-1, observed[..., None])
    return ((records == labels).float(), draw(width, n, r, width, k),
            draw(r, n, 7), draw(width, n), new)


def evaluate(torch, model, seed, regime):
    hist, table, program, start, target = generate(torch, seed, regime)
    draft, state = model(hist[:, :, :-4])
    logits, _ = model(hist[:, :, -4:], state)
    scores = revise(torch, hist, logits)
    ll, _, cond = hypotheses(torch, hist)
    # Strong controls get the true *distribution* of switch times in both
    # panels. Neither gets the actual timing or the coupling label.
    evidence, posterior = ll[..., -4:], cond[:, :, -4:]
    local_z = evidence.logsumexp(-1) - math.log(4)
    common = evidence.sum(1, keepdim=True)
    common_z = common.logsumexp(-1) - math.log(4)
    weight = (common_z-local_z.sum(1, keepdim=True)).sigmoid()
    shared = (common.softmax(-1)[..., None]*posterior).sum(2)
    separate = (evidence.softmax(-1)[..., None]*posterior).sum(2)
    pool = weight[..., None]*shared+(1-weight[..., None])*separate
    scores.update(draft=draft, recurrent=logits, known_shared=shared, known_local=separate,
                  known_mixture=pool)
    def trace(source):
        return rollout(torch, table, program, start, source)
    truth, prior = trace(target), trace(draft.argmax(-1))
    results, good = {}, {}
    for name, value in scores.items():
        pred = trace(value.argmax(-1))
        results[name] = report(torch, truth, prior, pred)
        good[name] = (pred == truth).all(-1)
    pairs = {name: dict(won=int((good["hybrid"] & ~hit).sum()),
                        lost=int((~good["hybrid"] & hit).sum()))
             for name, hit in good.items() if name != "hybrid"}
    return dict(regime=regime, seed=seed, episodes=len(start), length=20, depth=7, width=17,
                hybrid_pairs=pairs, arms=results, mean_shared_weight=float(weight.mean()))


def main():
    admission = enter(threads=2)
    import torch
    for seed in (2731, 2843, 2953):
        start, cpu = time.perf_counter(), time.process_time()
        model, train_s = fit(torch, seed)
        with torch.inference_mode():
            rows = [evaluate(torch, model, 100000000+seed, regime)
                    for regime in ("common", "independent")]
        assert rows[0]["arms"]["draft"] == rows[1]["arms"]["draft"]
        print("TIMING_RUN", json.dumps(dict(seed=seed, admission=admission, train_s=train_s,
              model=tensors(model.named_parameters()), total_s=time.perf_counter()-start,
              cpu_s=time.process_time()-cpu, memory=memory(), panel_digest=digest(rows),
              panels=rows)), flush=True)


if __name__ == "__main__":
    main()
