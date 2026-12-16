"""Research forward over an existing Vincent graph. No added parameters or global hooks."""
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from experiments.v9b_next.common import check


@dataclass(frozen=True)
class Route:
    adaptive: float = 0.
    normalize: bool = False
    intervention: str = 'intact'
    sparse: int = 0
    omit: tuple = ()


def balance(z, valid):
    """Compute both statistics on actual tokens. Padding cannot vote for an expert."""
    check(valid.shape == z.shape[:2] and valid.dtype == torch.bool and valid.any(), 'mask')
    p = z.softmax(-1)
    n = valid.sum()
    mass = (p * valid.unsqueeze(-1)).sum((0, 1)) / n
    counts = torch.bincount(z.detach().argmax(-1)[valid], minlength=z.shape[-1])
    return z.shape[-1] * (mass * (counts / n)).sum()


def routing(layer, h, cfg):
    # Strictly causal. Reuse the existing projection to combine local and prefix signals.
    z = layer.router(h)
    if cfg.adaptive:
        n = torch.arange(1, h.shape[1]+1, dtype=h.dtype)[None, :, None]
        z = z + cfg.adaptive * .6 * z.cumsum(1) / n
    p = z.softmax(-1)
    if cfg.adaptive:
        # Residual mass to every source during training, even if top-3 never selects it.
        vals, idx = p.topk(min(3, p.size(-1)), -1)
        focus = torch.zeros_like(p).scatter(-1, idx, vals / vals.sum(-1, keepdim=True))
        p = torch.lerp(p, .8 * focus + .1 * p + .1 / p.size(-1), cfg.adaptive)
    if cfg.intervention == 'uniform':
        p = torch.full_like(p, 1. / p.shape[-1])
    elif cfg.intervention == 'exchange':
        p = p[torch.arange(p.size(0)) ^ 1]
    elif cfg.intervention == 'rotate':
        p = p.roll(1, -1)
    elif cfg.intervention == 'self':
        p = p[torch.arange(p.size(0))]
    else:
        check(cfg.intervention == 'intact', 'route intervention')
    if cfg.sparse:
        vals, idx = p.topk(cfg.sparse, -1)
        p = torch.zeros_like(p).scatter(-1, idx, vals / vals.sum(-1, keepdim=True))
    return z, p


def transform(bank, h, cfg):
    if not cfg.normalize:
        return bank(h)
    # Limit dominance without making tiny, noisy paths as large as the main branch.
    v = bank(h)
    rms = v.square().mean(-1, keepdim=True).add(1e-6).sqrt()
    return v * (.2 / rms).clamp(.5, 2.)


def mix(layer, h, p, cfg, offset):
    acc = torch.zeros_like(h)
    vectors = []
    work = 0
    for i, bank in enumerate(layer.peers):
        w = p[..., i:i+1]
        if offset+i in cfg.omit:
            v = torch.zeros_like(h)
        elif cfg.sparse:
            # Skip actual bank-token work, not just the output. Native banks take B,T,D.
            live = w.squeeze(-1) > 0
            v = torch.zeros_like(h)
            if live.any():
                v[live] = transform(bank, h[live].unsqueeze(0), cfg).squeeze(0)
            work += int(live.sum())
        else:
            v = transform(bank, h, cfg)
            work += h.shape[0] * h.shape[1]
        vectors.append(w*v)
        acc = acc + vectors[-1]
    return acc, vectors, work


def run(m, x, pad, cfg=Route(), y=None):
    check(x.ndim == 2 and x.device.type == 'cpu' and 0 < x.shape[1] <= m.max_seq_len,
          'CPU shape')
    check(0 <= cfg.adaptive <= 1 and (not cfg.sparse or not torch.is_grad_enabled()),
          'inference-only sparsity')
    valid = x.ne(pad)
    if y is not None:
        check(valid[:, 0].all() and not ((~valid[:, :-1]) & valid[:, 1:]).any(),
              'right padding only')
        use = y.ne(-100)
        check(not use[:, 0].any() and use[:, 1:].any(1).all()
              and not (use & ~valid).any() and torch.equal(y[use], x[use]), 'shift')
    h = m.embed(x)
    aux, states, gates = [], [], []
    offset = work = 0
    for layer in m.layers:
        check(layer.top_k == layer.num_peers > 1, 'dense Vincent reference required')
        h = h + layer.attn(layer.attn_norm(h))
        v = layer.moe_norm(h)
        z, p = routing(layer, v, cfg)
        mixed, parts, cost = mix(layer, v, p, cfg, offset)
        h = h + mixed
        offset += layer.num_peers
        work += cost
        gates.append(p)
        states.append(h)
        if y is not None:
            aux.append(balance(z, valid))
    out = dict(logits=m.lm_head(m.final_norm(h)), gates=gates, states=states,
               parts=parts, work=work)
    if y is not None:
        ce = F.cross_entropy(out['logits'][:, :-1].flatten(0, 1), y[:, 1:].flatten())
        out.update(ce=ce, aux=torch.stack(aux).mean())
    return out


def supervision(student, teacher, y, replay, policy):
    """Teacher competence assessed on training rows only. Compare equal per-row KL."""
    target = y[:, 1:]
    mask = target.ne(-100)
    s, t = student[:, :-1]/2., teacher.detach()[:, :-1]/2.
    kl = F.kl_div(s.log_softmax(-1), t.softmax(-1), reduction='none').sum(-1)*4
    rows = (kl*mask).sum(1) / mask.sum(1).clamp_min(1)
    agreement = ((t.argmax(-1) == target) | ~mask).all(1)
    take = {'all': torch.ones_like(replay), 'replay': replay, 'correct': agreement,
            'none': torch.zeros_like(replay), 'selective': replay & agreement}[policy]
    return (rows*take).sum()/take.sum().clamp_min(1), agreement, rows
