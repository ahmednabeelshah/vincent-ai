"""Training-only conditional bank margins and replay-constrained gradients."""
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import math
import threading

import torch
from torch.nn import functional as F

from experiments.v9b_engine.objective import validate
from experiments.v9b_engine.remat import replace, cut_layers
from experiments.v9b_engine.resources import require
from experiments.v9b_engine.workload import tensors


@dataclass(frozen=True)
class Recipe:
    cooperation: float = 0.0
    rank: float = 0.0
    protect: bool = False

    def __post_init__(self):
        require(all(0 <= x <= 1 for x in (self.cooperation, self.rank))
                and type(self.protect) is bool, 'invalid intervention')


ARMS = {'control': Recipe(), 'rank': Recipe(rank=.2),
        'banks': Recipe(cooperation=.1), 'protect': Recipe(protect=True),
        'joint': Recipe(.1, .2, True)}


def rival(scores, target):
    # No gradient through the discrete choice. Never change the reference logits.
    z = scores.detach().clone()
    z.scatter_(1, target[:, None], -torch.inf)
    return z.argmax(1)


def margin(z, target, foil):
    return (z.gather(1, target[:, None]) - z.gather(1, foil[:, None])).flatten()


def conditional(m, state, parts, target):
    """Each half should add answer evidence given the other half.

    Detach context, rival, readout and omission score. A moving auxiliary head
    cannot solve this task. The ordinary CE still trains the entire graph.
    """
    norm = m.final_norm

    def read(h):
        unit = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + norm.eps)
        return F.linear(unit * norm.weight.detach(), m.lm_head.weight.detach())

    losses = []
    for part in parts:
        context = (state - part).detach()
        without = read(context)
        foil = rival(without, target)
        before = margin(without, target, foil)
        after = margin(read(context + part), target, foil)
        # Only ask for incremental evidence where the complement is uncertain.
        need = (.5 - before).clamp(0, .1)
        losses.append(F.relu(need - (after - before)).mean())
    return torch.stack(losses).mean()


@contextmanager
def bank_losses(m, mask, target, phase, coefficient):
    """Capture only supervised positions. Call inside the replay boundary."""
    with ExitStack() as stack:
        if coefficient:
            for i, layer in enumerate(m.layers):
                def call(x, *, omit_peer=None, fn=layer.forward, block=layer, depth=i):
                    require(omit_peer is None, 'training requires all banks')
                    routes, outputs = [], []

                    def observe(dest):
                        def hook(mod, inputs, z):
                            dest.append(z[:, :-1][mask])
                        return hook

                    with ExitStack() as handles:
                        for module, dest in [(block.router, routes), *[(p, outputs) for p in block.peers]]:
                            handles.callback(module.register_forward_hook(observe(dest)).remove)
                        h, aux, weights = fn(x)
                    require(len(outputs) == 9 and len(routes) == 1, 'incomplete bank trace')
                    gates = routes[0].softmax(-1)
                    groups = [[], []]
                    for j, z in enumerate(outputs):
                        side = ((j + phase + 2 * depth) % 9) % 2
                        groups[side].append(gates[:, j:j+1] * z)
                    loss = conditional(m, h[:, :-1][mask], [sum(g) for g in groups], target)
                    return h, .01 * aux + coefficient * loss, weights

                stack.enter_context(replace(layer, 'forward', call))
        yield


def layers(m, x, cuts, reference):
    """Round 4 checkpoint arithmetic/order is the oracle on every new host."""
    h = m.embed(x)
    aux = h.new_zeros(())
    with cut_layers(m, () if reference else cuts):
        for layer in m.layers:
            if reference:
                from torch.utils.checkpoint import checkpoint
                # Capture the possibly wrapped forward, so backward reconstructs
                # the identical bank loss after the outer scope has unwound.
                def call(state, fn=layer.forward):
                    out, loss, _ = fn(state)
                    return out, loss
                h, a = checkpoint(call, h, use_reentrant=True, preserve_rng_state=True)
            else:
                h, a, _ = layer(h)
            aux = aux + a
    return m.final_norm(h), aux


def objective(m, row, recipe, phase, cuts=(), *, reference=False, round4=True):
    """Return row-mean CE + auxiliary + interventions. Labels are unshifted."""
    device = m.embed.weight.device
    x = torch.tensor([row.ids], device=device)
    y = x.clone()
    y[:, :row.prompt] = -100
    if device.type == 'cpu':
        validate(m, x, y)
    require(0 < row.prompt <= row.answer < row.end <= len(row.ids) <= m.max_seq_len,
            'assistant boundary')
    answer = torch.zeros_like(y[:, 1:], dtype=torch.bool)
    answer[:, row.answer - 1:row.end - 1] = True
    target = y[:, 1:][answer]
    with bank_losses(m, answer, target, phase, recipe.cooperation):
        h, extra = layers(m, x, cuts, reference)
    scores = m.lm_head(h)[:, :-1]
    ce = F.cross_entropy(scores.reshape(-1, m.vocab_size), y[:, 1:].reshape(-1))
    if recipe.cooperation:
        loss = ce + extra / len(m.layers)
    elif round4:
        # Both formulas are kept to reproduce the two historical arithmetic
        # orders independently. FP32 gradients need not be interchangeable.
        loss = ce + .01 * extra / len(m.layers)
    else:
        loss = ce + .01 * (extra / len(m.layers))
    if recipe.rank:
        z = scores[answer]
        gaps = margin(z, target, rival(z, target))
        # Emphasize the worst supported answer token, including an early EOS rival.
        loss = loss + recipe.rank * F.softplus(.5 - gaps.min())
    return loss, ce.detach()


def section(name):
    fields = name.split('.')
    if fields[0] != 'layers':
        return fields[0]
    return '.'.join(fields[:3])


@torch.no_grad()
def combine(params, new, protect, fraction):
    """Replay is in .grad. Project each functional group before global clip.

    Use native vector dot kernels and retain just one previous gradient set.
    This is a first-order constraint on the raw gradient, not an AdamW guarantee.
    """
    require(0 < fraction < 1, 'replay fraction')
    groups = {}
    for name, p in params.items():
        groups.setdefault(section(name), []).append(name)
    stats = {}
    for key, names in groups.items():
        def dot(x, y):
            return float(torch.dot(x.flatten(), y.flatten()))
        aa = math.fsum(dot(new[n], new[n]) for n in names)
        bb = math.fsum(dot(params[n].grad, params[n].grad) for n in names)
        ab = math.fsum(dot(new[n], params[n].grad) for n in names)
        if not math.isfinite(aa + bb + abs(ab)):
            raise FloatingPointError('nonfinite group gradient')
        scale = min(0., ab) / bb if protect and bb > 1e-30 else 0.
        for name in names:
            g = params[name].grad
            g.mul_(fraction - (1 - fraction) * scale).add_(new.pop(name), alpha=1 - fraction)
        stats[key] = dict(current=math.sqrt(aa), replay=math.sqrt(bb),
                          cosine=ab / math.sqrt(aa * bb) if aa * bb else None,
                          projected=scale < 0, before=ab, after=ab - scale * bb)
    return stats


def update(tr, current, replay, recipe, lr, *, audit=False):
    """One complete dense optimizer update. Accumulate independent unpadded rows."""
    tr.check()
    require(threading.get_ident() == tr.owner and tr.ready and not tr.bad
            and tr.frozen() == tr.buffer_versions and torch.is_grad_enabled()
            and not torch.is_autocast_enabled('cpu') and current and replay
            and 0 < lr < 1 and tr.policy.schedule == 'full', 'unsafe training context')
    tr.opt.lr = lr
    tr.m.train()
    tr.m.zero_grad(set_to_none=True)
    params = tr.params

    worker = getattr(tr, 'worker', tr.m)
    if worker is not tr.m:
        worker.train()
        with torch.no_grad():
            for name, remote in worker.named_parameters():
                remote.copy_(params[name])

    def backward(rows, method):
        if worker is not tr.m:
            worker.zero_grad(set_to_none=True)
        total = ce_sum = 0.
        for item in rows:
            loss, ce = objective(worker, item, method, tr.completed + item.phase, tr.policy.cuts,
                                 reference=tr.policy.backend == "native" and tr.policy.cuts == (0,1,2))
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite objective')
            total += float(loss.detach())
            ce_sum += float(ce)
            (loss / len(rows)).backward()
            del loss
        if worker is not tr.m:
            for name, remote in worker.named_parameters():
                require(remote.grad is not None, 'missing worker gradient')
                params[name].grad = remote.grad.to('cpu')
                remote.grad = None
        require(all(p.grad is not None for p in params.values()), 'disconnected gradient')
        return total / len(rows), ce_sum / len(rows)

    try:
        loss, ce = backward(current, recipe)
        new = {k: p.grad for k, p in params.items()}
        tr.m.zero_grad(set_to_none=True)
        old, old_ce = backward(replay, ARMS['control'])
        fraction = len(replay) / (len(current) + len(replay))
        stats = combine(params, new, recipe.protect, fraction)
        del new
        norm = torch.nn.utils.clip_grad_norm_(list(params.values()), tr.policy.clip, foreach=False)
        if not torch.isfinite(norm):
            raise FloatingPointError('nonfinite global norm')
        detail = {}
        if audit:
            detail = dict(gradient=tensors((k, p.grad) for k, p in params.items()),
                          connected=sum(int(bool(p.grad.count_nonzero())) for p in params.values()))
        require(tr.frozen() == tr.buffer_versions, 'frozen buffer drift')
        changed = tr.opt.step(list(params), audit=audit)
        tr.completed += 1
        if audit:
            detail.update(changed=len(changed), weights=tensors(params.items()),
                          moments=tensors(tr.opt.items()))
        return dict(step=tr.completed, loss=(1-fraction)*loss + fraction*old, ce=ce,
                    replay_ce=old_ce, lr=lr, norm=float(norm), groups=stats, **detail)
    except BaseException:
        tr.bad = True
        raise
