"""Development-only episodic routing. No private model, weights or data."""
import json
import sys
import time

from experiments.v9b_engine.resources import enter, memory
from experiments.v9b_engine.workload import digest

K, R = 4, 3
NOISE, HAZARD = .24, .12


def batch(torch, seed, n, length, width, depth, regime):
    """Each relation has four competing sources. Demonstrations can be ambiguous.

    A fresh calibration record supplies K proposed symbols and one observed
    outcome. The observed source may be noisy. The future query table is
    independent of all calibration records. Only matches enter the router.
    """
    rng = torch.Generator().manual_seed(seed)
    def draw(limit, *shape):
        return torch.randint(limit, shape, generator=rng)
    def coin(p, *shape):
        return torch.rand(shape, generator=rng) < p

    assert regime in ("iid", "fixed", "shift", "late")
    source = draw(K, n, R)
    history = []
    for t in range(length):
        jump = coin(HAZARD, n, R)
        if regime != "iid":
            shift_at = dict(fixed=-1, shift=length-3, late=length-1)[regime]
            jump = torch.full_like(jump, t == shift_at)
        source = (source + jump.long()*(1+draw(K-1, n, R))) % K
        observed = (source + coin(NOISE, n, R).long()*(1+draw(K-1, n, R))) % K
        candidates = draw(width, n, R, K)
        label = candidates.gather(-1, observed[..., None])
        history.append((candidates == label).float())
    # Query transition tables can collide, so the correct source is not
    # directly inferable from a correct next symbol.
    table = draw(width, n, R, width, K)
    program, start = draw(R, n, depth), draw(width, n)
    return torch.stack(history, dim=2), table, program, start, source


def model_for(torch):
    class Router(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.cell = torch.nn.GRU(2, 12, batch_first=True)
            self.score = torch.nn.Linear(12, 1)

        def forward(self, matches, hidden=None):
            b, r, t, k = matches.shape
            # Shared per-source parameters, equivariant to source order.
            x = torch.stack((matches, matches.mean(-1, keepdim=True).expand_as(matches)), -1)
            x = x.transpose(2, 3).reshape(b*r*k, t, 2)
            _, hidden = self.cell(x, hidden)
            logits = self.score(hidden[-1]).reshape(b, r, k)
            return logits, hidden
    return Router()


def fit(torch, seed):
    torch.manual_seed(seed)
    model = model_for(torch)
    opt = torch.optim.Adam(model.parameters(), lr=.012)
    start = time.perf_counter()
    for i in range(192):
        # Independent train namespace. Supervise predicted symbols only.
        hist, table, _, _, source = batch(torch, seed*1000+i, 48, 12, 11, 3, "iid")
        candidates = table[:, :, 0, :]
        target = candidates.gather(-1, source[..., None])
        valid = candidates == target
        logits, _ = model(hist)
        loss = (logits.logsumexp(-1)-logits.masked_fill(~valid, -torch.inf).logsumexp(-1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    return model.eval(), time.perf_counter()-start


def bayes(torch, hist, hazard=HAZARD):
    """Exact filter under the training distribution, no test regime input."""
    posterior = torch.full_like(hist[:, :, 0], 1/K)
    for match in hist.unbind(2):
        prior = posterior*(1-hazard)+(1-posterior)*(hazard/(K-1))
        evidence = (1-NOISE)*match + (NOISE/(K-1))*(match.sum(-1, keepdim=True)-match)
        joint = prior*evidence
        posterior = joint / joint.sum(-1, keepdim=True)
    return posterior


def rollout(torch, table, program, start, selected):
    state = start
    rows = torch.arange(len(start))
    trace = []
    for relation in program.unbind(1):
        state = table[rows, relation, state, selected[rows, relation]]
        trace.append(state)
    return torch.stack(trace, 1)


def report(torch, truth, draft, pred):
    good = (truth == pred)
    exact = good.all(-1)
    prior = (truth == draft).all(-1)
    return dict(paths=int(exact.sum()), final=int(good[:, -1].sum()),
                fixed=int((exact & ~prior).sum()), lost=int((~exact & prior).sum()),
                changed=int((draft != pred).any(-1).sum()),
                first_error=[int(((~good[:, i]) & good[:, :i].all(-1)).sum())
                             for i in range(truth.shape[1])])


def evaluate(torch, model, seed, length, width, depth, regime):
    hist, table, program, initial, oracle = batch(torch, seed, 384, length, width, depth, regime)
    prefix, suffix = hist[:, :, :-4], hist[:, :, -4:]
    logits, hidden = model(prefix)
    updated, _ = model(suffix, hidden)
    whole, _ = model(hist)
    torch.testing.assert_close(updated, whole, rtol=1e-5, atol=1e-6)
    assert torch.equal(updated.argmax(-1), whole.argmax(-1))
    perm = [2, 0, 3, 1]
    permuted, _ = model(hist[..., perm])
    torch.testing.assert_close(permuted, whole[..., perm], rtol=1e-5, atol=1e-6)
    # Every policy revises the exact same early GRU draft. Misaligned new
    # evidence is a negative control with unchanged shape and frequencies.
    corrupted, _ = model(suffix.roll(1, 0), hidden)
    weights = .6**torch.arange(length-1, -1, -1, dtype=torch.float32)
    scores = dict(draft=logits, recurrent=updated, shuffled=corrupted,
                  pooled=hist.sum(2), recency=(hist*weights[None, None, :, None]).sum(2),
                  filter=bayes(torch, hist))
    def generate(choice):
        return rollout(torch, table, program, initial, choice)
    truth = generate(oracle)
    draft = generate(logits.argmax(-1))
    results = {}
    for name, score in scores.items():
        selected = score.argmax(-1)
        q = report(torch, truth, draft, generate(selected))
        q["source_hits"] = int((selected == oracle).sum())
        assert q["paths"] == results.get("draft", q)["paths"]+q["fixed"]-q["lost"]
        results[name] = q
    return dict(seed=seed, length=length, width=width, depth=depth, regime=regime,
                episodes=len(initial), arms=results)


def main(seed):
    admission = enter(threads=2)
    import torch
    from experiments.v9b_engine.workload import tensors
    start = time.perf_counter()
    cpu = time.process_time()
    model, train_s = fit(torch, seed)
    rows = []
    with torch.inference_mode():
        for i, cfg in enumerate(((12, 11, 3, "iid"), (24, 19, 7, "fixed"),
                                 (24, 19, 7, "shift"), (24, 19, 7, "late"))):
            row = evaluate(torch, model, 80000000+10*seed+i, *cfg)
            print("BANK_PANEL", json.dumps(row), flush=True)
            rows.append(row)
    print("BANK_DONE", json.dumps(dict(seed=seed, parameters=sum(p.numel() for p in model.parameters()),
          admission=admission, train_s=train_s, total_s=time.perf_counter()-start,
          cpu_s=time.process_time()-cpu, memory=memory(), model=tensors(model.named_parameters()),
          panel_digest=digest(rows), updates=192, batch=48)))


if __name__ == "__main__":
    main(int(sys.argv[1]))
