"""Data-only program synthesis with an adaptive neural experiment proposer.

The learner is never passed a domain oracle, holdout labels, or executable text.
Models are sparse readouts over a generated network of arithmetic/logic neurons.
"""
from itertools import combinations, combinations_with_replacement
import math

import torch
from torch.nn import functional as F

from vincent.research_v2.controller import AdaptiveProgramController
from vincent.factory.contracts import require, stable_digest

OPS = ("product", "hinge", "switch", "cubic", "periodic")
DT = torch.float64
EPS = 1e-6


def matrix(rows):
    require(isinstance(rows, list) and 1 <= len(rows) <= 2048, "row count")
    d = len(rows[0])
    require(1 <= d <= 8 and all(len(r) == d for r in rows), "shape")
    require(all(type(v) in (int, float) and abs(v) <= 1e6 and math.isfinite(v)
                for row in rows for v in row), "finite bounded real inputs")
    return torch.tensor(rows, dtype=DT)


def features(x, families):
    """Finite, explicit grammar. Output ordering is part of the format."""
    require(set(families) <= set(OPS) and len(set(families)) == len(families), "grammar")
    cols = list(x.T)
    terms = {"1": torch.ones_like(cols[0])}
    ids = range(len(cols))
    for i in ids:
        terms[f"x{i}"] = cols[i]
    for family in families:
        if family in ("product", "cubic"):
            order = 2 if family == "product" else 3
            for indices in combinations_with_replacement(ids, order):
                name = "*".join(f"x{i}" for i in indices)
                terms[name] = math.prod(cols[i] for i in indices)
        if family == "hinge":
            for i in ids:
                terms[f"abs(x{i})"] = cols[i].abs()
            for i,j in combinations(ids, 2):
                terms[f"abs(x{i}-x{j})"] = (cols[i]-cols[j]).abs()
        if family == "switch":
            for i in ids:
                gate = (cols[i] > 0).to(DT)
                terms[f"pos(x{i})"] = gate
                for j in ids:
                    terms[f"pos(x{i})*x{j}"] = gate * cols[j]
        if family == "periodic":
            for i in ids:
                for period in (4, 7, 12, 24):
                    a = cols[i]*(2*math.pi/period)
                    terms[f"sin{period}(x{i})"] = a.sin()
                    terms[f"cos{period}(x{i})"] = a.cos()
    return list(terms), torch.stack(list(terms.values()), 1)


def predict(model, x):
    require(x.shape[1] == model["width"], "input width")
    names, a = features(x, model["families"])
    require(set(model["weights"]) <= set(names), "unknown neuron")
    w = torch.tensor([model["weights"].get(k, 0.) for k in names], dtype=DT)
    y = a @ w
    require(bool(y.isfinite().all()), "invalid predictions")
    return y


def solve(a, y):
    scale = a.norm(dim=0).clamp_min(1e-12)
    w = torch.linalg.lstsq(a / scale, y, rcond=1e-11, driver="gelsd").solution
    return w/scale if w.ndim == 1 else w/scale[:, None]


def fit(x, y, families):
    names, a = features(x, families)
    keep = torch.arange(a.shape[1])
    for _ in range(5):
        w = solve(a[:,keep], y)
        require(bool(w.isfinite().all()), "unstable readout")
        mask = w.abs() > 1e-8
        if bool(mask.all()) or not bool(mask.any()):
            break
        keep = keep[mask]
    # Rounding is admitted only on the fit rows; never use dev/test for editing weights.
    snapped = w.round()
    if float((a[:,keep]@snapped-y).abs().max()) < 1e-8:
        w = snapped
    weights = {names[i]: float(v) for i,v in zip(keep.tolist(),w) if v != 0}
    return dict(width=x.size(1), families=list(families), weights=weights)


def diagnostics(x, errors, parent):
    """Residual projections after removing the span of the incumbent."""
    a = features(x, parent)[1]
    if errors.ndim == 1:
        errors = errors[:,None]
    r = F.normalize(errors-a@solve(a,errors), dim=0)
    result = []
    for family in OPS:
        full = features(x,[family])[1][:,x.shape[1]+1:]
        delta = full-a@solve(a,full)
        useful = delta.norm(dim=0) > 1e-9 * full.norm(dim=0).clamp_min(1.)
        delta[:,~useful] = 0
        corr = (F.normalize(delta,dim=0).T @ r).abs()
        result.extend([corr.amax(0),corr.mean(0),
                       (corr.square().mean(0)).sqrt(),corr.std(0,unbiased=False)])
    return torch.stack(result,1).float()


def practice(x, seed):
    """Invent training interventions on observed inputs; infer their missing operation."""
    gen = torch.Generator().manual_seed(seed)
    ys, labels = [], []
    for i, family in enumerate(OPS):
        terms = features(x,[family])[1][:,x.size(1)+1:]
        for _ in range(16):
            idx = torch.randint(terms.size(1),(2,),generator=gen)
            ys.append(terms[:,idx[0]] + .35*terms[:,idx[1]])
            labels.append(i)
    return diagnostics(x,torch.stack(ys,1),[]), torch.tensor(labels)


def propose(x, y, incumbent, choices, seed, replay):
    """Train the v2 adaptive controller on counterfactuals plus previous dev gains."""
    torch.manual_seed(seed)
    inputs, labels = practice(x,seed)
    if replay:
        inputs = torch.cat([inputs,torch.tensor([e["features"] for e in replay]*4)])
        labels = torch.cat([labels,torch.tensor([e["op"] for e in replay]*4)])
    net = AdaptiveProgramController(width=len(OPS)*4,experts=3,classes=len(OPS),steps=3)
    opt = torch.optim.AdamW(net.parameters(),lr=.012)
    for _ in range(36):
        out = net(inputs)
        loss = F.nll_loss(out["log_probs"],labels) + .002*out["ponder"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
    d = diagnostics(x,y-predict(incumbent,x),incumbent["families"])
    net.eval()
    out = net(d)
    probs = out["log_probs"].exp()[0].tolist()
    scores = {op:probs[OPS.index(op)] for op in choices}
    op = max(scores,key=scores.get)
    return op,dict(features=d[0].tolist(),probabilities=scores,
                   steps=int(out["steps"].item()),training_steps=36,
                   replay=len(replay),training_loss=float(loss.detach()),
                   policy_digest=stable_digest({k:v.tolist() for k,v in net.state_dict().items()}))


def compare(old, new, x, y):
    """Protect every previously correct dev example. No tie-based replacement."""
    before, after = (abs(predict(m,x)-y) for m in (old,new))
    loss = int(((before <= EPS) & (after > EPS)).sum())
    improve = float(after.square().mean()) < float(before.square().mean())*(1.-1e-7)
    ok = loss == 0 and improve
    return dict(accepted=ok, lost=loss, before_exact=int((before <= EPS).sum()),
                after_exact=int((after <= EPS).sum()), n=len(y),
                before_rmse=float(before.square().mean().sqrt()),
                after_rmse=float(after.square().mean().sqrt()))


def step(train, dev, state, replay, seed):
    """One proposal. Rejections are remembered separately for every parent."""
    x,y = train
    dx,dy = dev
    old = state["model"]
    options = [o for o in OPS if o not in old["families"] and o not in state["failed"]]
    if not options or len(old["families"]) >= 3 or state["trials"] >= 8:
        return None
    if float(abs(predict(old,dx)-dy).max()) <= EPS:
        return None
    op, info = propose(x,y,old,options,seed,replay)
    candidate = fit(x,y,old["families"]+[op])
    result = compare(old,candidate,dx,dy)
    if result["accepted"]:
        state.update(model=candidate,failed=[])
        replay.append(dict(features=info["features"],op=OPS.index(op)))
        del replay[:-32]
    else:
        state["failed"].append(op)
    state["trials"] += 1
    return dict(op=op, policy=info, parent=stable_digest(old), proposal=candidate,
                diagnosis="nonzero residual", **result)


def repair(train, dev, state):
    """Counter a greedy dead end or redundant exact interpolant with a sparse refit.

    Search by number of families, up to two. A fit must preserve every previously
    correct dev case. Equally exact programs compete on coefficient count.
    """
    x,y = train
    dx,dy = dev
    parent = state["model"]
    prior = (predict(parent,dx)-dy).abs()
    order = list(parent["families"]) + [o for o in OPS if o not in parent["families"]]
    def cost(model):
        return (len(model["families"]),len(model["weights"]))
    best = parent
    attempts = []
    for width in range(1,3):
        if float(prior.max())<=EPS and width >= cost(parent)[0]:
            break
        for families in combinations(order,width):
            if set(families)==set(parent["families"]):
                continue
            m = fit(x,y,list(families))
            train_max = float(abs(predict(m,x)-y).max())
            dev_max = float(abs(predict(m,dx)-dy).max())
            attempts.append(dict(families=list(families),train_max=train_max,dev_max=dev_max))
            if max(train_max,dev_max) <= EPS and (
                    (best is parent and float(prior.max())>EPS) or cost(m)<cost(best)):
                best = m
        if best is not parent:
            break
    state["model"] = best
    return dict(kind="repair",attempts=attempts,changed=best is not parent,
                old=parent,model=best,before_exact=int((prior<=EPS).sum()),
                after_exact=int((abs(predict(best,dx)-dy)<=EPS).sum()))
