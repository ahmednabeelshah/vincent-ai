"""First-divergence diagnostics. No oracle tokens in free generation."""
import math
from statistics import mean

import torch
import torch.nn.functional as F
from experiments.v9b_engine.resources import require
from .omission import omissions
from experiments.v9b_round7_foundation.design import partition


def fork(tok, a, b):
    """Condition on the common answer prefix ONLY. Exclude end vs continuation."""
    pa, pb = a.ids[:a.prompt], b.ids[:b.prompt]
    require(pa != pb, "duplicate prompts")
    left, right = a.ids[a.prompt:], b.ids[b.prompt:]
    tags = [partition(tok, r.ids, r.prompt) for r in (a, b)]
    for j, (x, y) in enumerate(zip(left, right)):
        if x != y:
            if any(t[j] not in ("value", "mixed") for t in tags):
                return None
            return (pa+left[:j], pb+right[:j]), (x, y), j
    return None


def gap(logits, labels):
    """Each adjacent pair has distinct labels, either order."""
    require(logits.ndim == 2 and labels.ndim == 1 and len(logits) == len(labels)
            and len(labels) % 2 == 0 and len(labels) > 0, "pairs")
    other = labels.view(-1, 2).flip(1).reshape(-1)
    require(bool((labels != other).all()), "distinct labels")
    idx = torch.arange(len(logits))
    return logits[idx, labels]-logits[idx, other]


def objective(logits, target, arm):
    """Same complete answer supervision. Centering cancels a constant token prior."""
    require(arm in ("ce", "paired", "shuffled"), "arm")
    ce = F.cross_entropy(logits.flatten(0, 1), target.flatten())
    if arm == "ce":
        return ce
    margins = gap(logits[:, 1], target[:, 1]).view(-1, 2).mean(1)
    return ce + .5*F.softplus(-margins).mean()


def diagnose(model, pairs, guard, *, max_ablations=27):
    """Gradient of the signed decision contrast, plus true leave-one-bank-out.

    Aggregate by ordered native bank index. No prompt, hidden state, token,
    per-example result, gradient, teacher text or source weight is exported.
    """
    require(1 <= len(pairs) <= 12 and 0 <= max_ablations <= 27, "bound")
    peers = list(model.peer_ids)
    modules = [p for _, p in model.iter_peers()]
    require(len(modules) == len(peers) == len(set(peers)) == 27, "bank inventory")
    model.eval()
    require(all(p.grad is None for p in model.parameters()), "dirty graph")
    rows = []
    for prefixes, (a, b), j in pairs:
        require(a != b and len(prefixes) == 2 and prefixes[0] != prefixes[1], "pair")
        for prefix, label, foil in zip(prefixes, (a, b), (b, a), strict=True):
            guard()
            layers, banks, handles = [], {}, []
            def record_layer(mod, args, output):
                layers.append(output[0][0, -1].detach().clone())
            def capture(i):
                def hook(mod, args, out):
                    banks[i] = out
                return hook
            try:
                for layer in model.layers:
                    handles.append(layer.register_forward_hook(record_layer))
                for i, module in enumerate(modules):
                    handles.append(module.register_forward_hook(capture(i)))
                ids = torch.tensor([prefix])
                out = model(ids)
                z = out["logits"][0, -1]
                delta = z[label]-z[foil]
                require(torch.isfinite(z).all() and len(banks) == 27, "incomplete path")
                grads = torch.autograd.grad(delta, [banks[i] for i in range(27)])
                norms = [float(g.norm()) for g in grads]
                require(all(map(math.isfinite, norms)), "nonfinite gradient")
                with torch.no_grad():
                    # Intermediate projections are a lens, not independent predictions.
                    probe = model.lm_head(model.final_norm(torch.stack(layers)))
                    projected = (probe[:, label]-probe[:, foil]).tolist()
                    rows.append(dict(margin=float(delta.detach()), rank=int((z > z[label]).sum())+1,
                                     top1=int(z.argmax()) == label, prefix=j,
                                     projected=projected, norms=norms, ids=ids, label=label, foil=foil,
                                     gates=[out["routing_weights"][p] for p in peers]))
                del out, z, delta, grads
            finally:
                for handle in handles:
                    handle.remove()
                banks.clear()
    def center(field):
        return [(l+r)/2 for l, r in zip(field[::2], field[1::2], strict=True)]
    margins = center([x["margin"] for x in rows])
    # Private measurement uses native reference. Faster replay is public R&D.
    omitted = [[] for _ in peers[:max_ablations]]
    with torch.inference_mode():
        for x in rows:
            for dst, logits in zip(omitted, omissions(model, x["ids"], peers[:max_ablations],
                                                     guard, fast=False), strict=True):
                z = logits[0, -1]
                dst.append(float(z[x["label"]]-z[x["foil"]]))
    causal = [mean(margins)-mean(center(v)) for v in omitted]
    require(all(p.grad is None for p in model.parameters()), "gradient residue")
    def average(key):
        return list(map(mean, zip(*(x[key] for x in rows), strict=True)))
    return dict(pairs=len(pairs), positive=sum(m > 0 for m in margins),
                both_correct=sum(min(a["margin"], b["margin"]) > 0
                                 for a,b in zip(rows[::2], rows[1::2], strict=True)),
                centered_margin=mean(margins), top1=sum(x["top1"] for x in rows),
                mean_rank=mean(x["rank"] for x in rows), mean_prefix=mean(x["prefix"] for x in rows),
                layer_lens=average("projected"), bank_output_grad_l2=average("norms"),
                mean_route=average("gates"), omission_effect=causal)
