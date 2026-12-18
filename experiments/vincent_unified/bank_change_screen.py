"""Fresh public evaluation of shared versus independent change inference."""
import itertools
import json
import sys
import time

from experiments.v9b_engine.resources import enter, memory
from experiments.v9b_engine.workload import digest, tensors
from .bank_revision import batch, bayes, fit, report, rollout
from .bank_change import hypotheses, revise


def verify(torch):
    # Independent small enumeration with ambiguous observations and ties.
    hist, *_ = batch(torch, 87129, 3, 4, 5, 2, "iid")
    ll, prior, cond = hypotheses(torch, hist)
    torch.testing.assert_close(cond[:, :, 1].float(), bayes(torch, hist))
    torch.testing.assert_close(prior.exp().sum(-1), torch.full((3, 3), 3., dtype=torch.float64))
    expected = torch.zeros_like(cond)
    for old, new in itertools.product(range(4), repeat=2):
        for index, cut in [(0, 4), (2, 1), (3, 2), (4, 3)]:
            if (old == new) != (index == 0):
                continue
            prob = torch.full((3, 3), 1/(4 if index == 0 else 12), dtype=torch.float64)
            for t in range(4):
                source = old if t < cut else new
                obs = hist[:, :, t].double()
                prob *= sum(obs[..., k]*(.76 if k == source else .08) for k in range(4))
            expected[:, :, index, new] += prob
    actual = cond*ll.exp()[..., None]
    torch.testing.assert_close(expected[:, :, [0, 2, 3, 4]], actual[:, :, [0, 2, 3, 4]])
    assert torch.isfinite(ll).all()


def sample(torch, seed, regime):
    if regime != "async":
        cfg = (12, 11, 3) if regime == "iid" else (26, 23, 8)
        return batch(torch, seed, 384, *cfg, regime)
    # Deliberate misspecification. Each episode mixes steady, three-record
    # change and one-record change, randomly permuted among its relations.
    panels = [batch(torch, seed+j, 384, 26, 23, 8, r)
              for j, r in enumerate(("fixed", "shift", "late"))]
    order = torch.rand(384, 3, generator=torch.Generator().manual_seed(seed+3)).argsort(-1)
    def combine(index):
        values = torch.stack([panel[index] for panel in panels], 1)
        return values[torch.arange(384)[:, None], order, torch.arange(3)[None, :]]
    return combine(0), combine(1), panels[0][2], panels[0][3], combine(4)


def evaluate(torch, model, seed, regime):
    hist, table, program, start, target = sample(torch, seed, regime)
    early, state = model(hist[:, :, :-4])
    late, _ = model(hist[:, :, -4:], state)
    scores = revise(torch, hist, late)
    scores.update(draft=early, recurrent=late, filter=bayes(torch, hist), pooled=hist.sum(2))
    choices = {name: v.argmax(-1) for name, v in scores.items()}
    # Conservative local intervention. Uncertain relations retain their draft.
    score, candidate = scores["hybrid"].max(-1)
    choices["guarded"] = torch.where(score >= .95, candidate, choices["draft"])
    def generate(selected):
        return rollout(torch, table, program, start, selected)
    truth, draft = generate(target), generate(choices["draft"])
    results, hits = {}, {}
    for name, selected in choices.items():
        pred = generate(selected)
        hits[name] = (pred == truth).all(-1)
        results[name] = report(torch, truth, draft, pred)
        results[name]["source_hits"] = int((selected == target).sum())
    pairs = {name: dict(won=int((hits["hybrid"] & ~other).sum()),
                        lost=int((~hits["hybrid"] & other).sum()))
             for name, other in hits.items() if name != "hybrid"}
    return dict(seed=seed, regime=regime, length=hist.shape[2], depth=program.shape[1],
                width=table.shape[2], episodes=len(start), arms=results, hybrid_pairs=pairs)


def main(seed):
    admission = enter(threads=2)
    import torch
    start, cpu = time.perf_counter(), time.process_time()
    verify(torch)
    model, train_s = fit(torch, seed)
    rows = []
    with torch.inference_mode():
        for i, regime in enumerate(("iid", "fixed", "shift", "late", "async")):
            row = evaluate(torch, model, 90000000+100*seed+10*i, regime)
            print("CHANGE_PANEL", json.dumps(row), flush=True)
            rows.append(row)
    print("CHANGE_DONE", json.dumps(dict(seed=seed, parameters=sum(p.numel() for p in model.parameters()),
          admission=admission, train_s=train_s, total_s=time.perf_counter()-start,
          cpu_s=time.process_time()-cpu, memory=memory(), model=tensors(model.named_parameters()),
          panel_digest=digest(rows), updates=192, batch=48, enumeration_exact=True)))


if __name__ == "__main__":
    main(int(sys.argv[1]))
