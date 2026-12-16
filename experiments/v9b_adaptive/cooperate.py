"""Controlled functional alignment and selective interference reduction, local CPU only."""
import copy
import json
import random
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from experiments.v9b_next.common import cpu, catalog, check, digest, sha
from experiments.v9b_learn.native import batch, TOK, fingerprint, fixture, ZERO
from experiments.v9b_learn.anchor import optimizer
from experiments.v9b_learn.binding import checkpoint, restore
from .fusion import run, Route, supervision
from .worlds import panel, fold
from . import skills

ARMS = ('direct', 'adaptive', 'norm', 'project', 'joint', 'staged', 'mismatch', 'protected')
STEPS = 320


def config(arm, i=STEPS):
    check(arm in ARMS, 'arm')
    staged = arm in ('staged', 'mismatch', 'protected')
    focus = min(1., max(0., (i-144)/64)) if staged else float(arm != 'direct')
    return Route(adaptive=focus, normalize=arm == 'norm')


def coefficients(arm, i):
    # Equal cumulative weights for simultaneous and successive stage exposure.
    if arm == 'joint':
        return (.15*272/320, .3*208/320, .1*144/320)
    if arm in ('staged', 'mismatch', 'protected'):
        return (.15*(i >= 48), .3*(i >= 112), .1*(i >= 176))
    return (0., 0., 0.)


def score_target(m, h, labels):
    logits = m.lm_head(m.final_norm(h))
    shape = logits.shape[:-1]
    idx = labels.view(-1, *([1] * (len(shape)-1))).expand(shape)
    return logits.log_softmax(-1).gather(-1, idx.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def utility(m, final, parts, labels):
    """Omit one or two final-layer contributions, with remaining weights fixed."""
    ref = score_target(m, final, labels)
    singles = ref[:,None] - score_target(m, final[:,None]-parts, labels)
    u,v = torch.triu_indices(parts.size(1), parts.size(1), offset=1)
    both = ref[:,None] - score_target(m, final[:,None]-parts[:,u]-parts[:,v], labels)
    # Prefer groups whose members help together, discount individual damage.
    value = both + singles[:,u].clamp_max(0) + singles[:,v].clamp_max(0)
    index = value.argmax(1)
    selected = torch.stack((u[index], v[index]), 1)
    cosine = F.cosine_similarity(parts[:,u], parts[:,v], dim=-1)
    return selected, singles, both, cosine, u, v


def communication(m, out, reference, labels, misalign=False):
    # Position 11 is the last prompt token on two-op training rows. No suffix seen.
    n = len(labels)
    final = out['states'][-1][:n,11]
    parts = torch.stack([v[:n,11] for v in out['parts']], dim=1)
    selected, single, both, _, _, _ = utility(m, final, parts, labels)
    if misalign:
        selected = selected.roll(1, 0)
        reference = reference.roll(1, 0)
    keep = torch.zeros_like(single).scatter(1, selected, 1.)
    message = (parts * keep[...,None]).sum(1)
    base = final - parts.sum(1)
    # A learned answer state on an old training example supplies the compatibility target.
    goal = F.normalize(reference, dim=1) - F.normalize(base.detach(), dim=1)
    align = 1. - F.cosine_similarity(message, goal, dim=1).mean()
    communicate = -score_target(m, base+message, labels).mean()
    gate = out['gates'][-1][:n,11].clamp_min(1e-8)
    route = -(keep * .5 * gate.log()).sum(-1).mean()
    return align, communicate, route, (single > 0).float().mean().item()


def reduce_conflict(new, old, params, enabled):
    """Project only the conflicting part on the shared readout and routing parameters."""
    g = torch.autograd.grad(new, params, retain_graph=True)
    h = torch.autograd.grad(old, params, retain_graph=True)
    flat = lambda seq: torch.cat([t.flatten() for t in seq])
    a, b = flat(g), flat(h)
    dot = a@b
    coeff = dot.clamp_max(0.) / b.square().sum().clamp_min(1e-12)
    (new + old).backward()
    if enabled:
        for p, v in zip(params, h):
            p.grad.sub_(coeff*v)
    return [float(F.cosine_similarity(a,b,dim=0)), float(a.norm()), float(b.norm()),
            float((a-(coeff*b if enabled else 0))@b)]


@torch.no_grad()
def anchors(t, f):
    # Search training lookups only. Each exemplar must yield the correct digit.
    rows = panel('base', f)
    x, y = batch(rows)
    out = t(x)
    ok = out['logits'][:,9].argmax(-1) == y[:,10]
    refs = []
    for digit in range(4):
        v = out['hidden'][ok & (y[:,10] == digit+ZERO),9]
        check(len(v) > 0, 'empty trained reference')
        refs.append(v.mean(0))
    return torch.stack(refs)


def identity(seed, arm):
    return digest([skills.key(seed, 'selective'), arm, sha(Path(__file__).read_bytes())])


def load(root, seed, arm):
    path = root/f'coop-{seed}-{arm}.pt'
    d = json.loads(path.with_suffix('.json').read_text())
    return restore(path, fixture(seed), d['checkpoint'], identity(seed, arm)).eval().requires_grad_(False)


def train(root, seed, arm):
    f = fold(seed)
    t = skills.load(root, seed, 'selective')
    initial = fingerprint(t)
    m = copy.deepcopy(t).requires_grad_(True).train()
    opt = optimizer(m, .0015)
    refs = anchors(t, f)
    rng = random.Random(200+seed)
    stream, diagnostics = [], []
    shared = [m.lm_head.weight, m.layers[-1].attn.o_proj.weight]
    shared += [layer.router.weight for layer in m.layers]
    start = time.perf_counter()
    for i in range(STEPS):
        rows = (rng.sample(panel('double', f), 16) + rng.sample(panel('train', f), 12)
                + rng.sample(panel('base', f), 4))
        stream.append([r.prompt for r in rows])
        x, y = batch(rows)
        opt.zero_grad(set_to_none=True)
        out = run(m, x, TOK.pad_token_id, config(arm, i), y)
        with torch.no_grad():
            teacher = t(x)['logits']
        replay = torch.arange(len(x)) >= 16
        kl, agree, _ = supervision(out['logits'], teacher, y, replay, 'selective')
        ce = F.cross_entropy(out['logits'][:, :-1].transpose(1,2), y[:, 1:],
                             reduction='none').sum(1) / 3
        labels = y[:16,12]
        check(torch.equal(labels, torch.tensor([r.answer+ZERO for r in rows[:16]])), 'shift')
        stop = F.cross_entropy(out['logits'][:16,9], labels)
        a,c,r,useful = communication(m, out, refs[labels-ZERO], labels, arm == 'mismatch')
        wa,wc,wr = coefficients(arm, i)
        new = .5*ce[:16].mean() + .5*stop + .01*out['aux'] + wa*a + wc*c + wr*r
        old = .5*ce[16:].mean() + 4*kl
        stats = reduce_conflict(new, old, shared, arm in ('project', 'protected'))
        diagnostics.append(stats + [useful, float(agree[16:].float().mean())])
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    elapsed = time.perf_counter() - start
    check(initial == fingerprint(t), 'teacher changed')
    path = root/f'coop-{seed}-{arm}.pt'
    key = identity(seed, arm)
    receipt = checkpoint(path, m, key)
    restore(path, fixture(seed), receipt, key)
    g = torch.tensor(diagnostics)
    result = dict(seed=seed, arm=arm, initial=initial, checkpoint=receipt,
                  stream=digest(stream), steps=STEPS, seconds=elapsed,
                  mean_cosine_new_old_dot_utility_agreement=g.mean(0).tolist(),
                  conflict=int((g[:,0]<0).sum()), after=int((g[:,3]<-1e-5).sum()),
                  phases=[v.mean(0).tolist() for v in g.tensor_split([48,112,176,240])])
    with path.with_suffix('.json').open('x') as stream_file:
        json.dump(result, stream_file, allow_nan=False)
    print(seed, arm, round(elapsed,2), result['conflict'], result['after'], flush=True)


if __name__ == '__main__':
    cpu()
    catalog()
    train(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
