"""Learn a tied, token-recurrent last layer. Test-time interface accepts only raw token IDs."""
from dataclasses import dataclass, replace
from pathlib import Path
import json
import random
import sys
import time
import torch
import torch.nn.functional as F
from experiments.v9b_learn.native import TOK, ZERO, batch, fixture, fingerprint
from experiments.v9b_learn.binding import step, checkpoint, restore
from experiments.v9b_next.common import cpu, catalog, check, digest, sha
from . import fusion, parents
from .worlds import panel, fold
from .fusion import Route, balance, routing, mix

ARMS = ('native', 'off', 'shuffled', 'flat', 'focus')
STEPS = 480


@dataclass(frozen=True)
class Memory(Route):
    connected: bool = True
    flat: bool = False
    swap_state: bool = False


def config(arm):
    check(arm in ARMS, 'arm')
    return Memory(adaptive=float(arm == 'focus'), connected=arm != 'off', flat=arm == 'flat')


def stem(m, x, cfg):
    # Two frozen Vincent layers. The last latent attention can learn to filter context.
    emb = m.embed(x)
    h, gates, count = emb, [], 0
    for layer in m.layers[:-1]:
        h = h + layer.attn(layer.attn_norm(h))
        v = layer.moe_norm(h)
        dense = Route(sparse=cfg.sparse)
        _, p = routing(layer, v, dense)
        delta, _, work = mix(layer, v, p, dense, 0)
        gates.append(p)
        h = h + delta
        count += work
    last = m.layers[-1]
    ctx = h + last.attn(last.attn_norm(h))
    return emb + .4 * last.moe_norm(ctx), gates, count


def gates_for(layer, values, cfg):
    return routing(layer, values, replace(cfg, intervention='uniform') if cfg.flat else cfg)


@torch.inference_mode()
def recurrent(m, x, pad, cfg):
    """Identical update on every token. No position, label, schema or stopping oracle."""
    check(not m.training and x.device.type == 'cpu' and 0 < x.size(1) <= m.max_seq_len,
          'evaluation shape')
    h, gates, cost = stem(m, x, cfg)
    last = m.layers[-1]
    message = torch.zeros_like(h[:,:1])
    scores, history, routes = [], [], []
    for z in h.split(1, dim=1):
        state = z + message * float(cfg.connected)
        v = last.moe_norm(state)
        history.append(v)
        _, p = gates_for(last, torch.cat(history, dim=1) if cfg.adaptive else v, cfg)
        p = p[:, -1:]
        delta, _, work = mix(last, v, p, cfg, 18)
        routes.append(p)
        logits = m.lm_head(m.final_norm(state+delta))
        scores.append(logits)
        message = (logits * 2).softmax(-1) @ m.embed.weight
        if cfg.swap_state:
            message = message[torch.arange(len(x)) ^ 1]
        cost += work
    return dict(logits=torch.cat(scores,1), gates=gates+[torch.cat(routes,1)], work=cost)


def targets(x, y, rows):
    """Training-only trace. Pre-query tokens self-copy. No teaching data at evaluation."""
    check(all(r.split in ('base','train') for r in rows), 'unexpected training task')
    goals = y.clone().fill_(-100)
    goals[:, :7] = x[:, :7]
    for i,r in enumerate(rows):
        start = 7+len(r.ops)
        check(y[i,start+3] == r.answer+ZERO, 'wrong shift')
        goals[i,7:start+1] = torch.tensor(r.trace)+ZERO
        goals[i,start+1:start+3] = r.answer+ZERO
        goals[i,start+3:start+5] = y[i,start+4:start+6]
    return goals


def teaching(m, x, goals, cfg, perm):
    h, _, _ = stem(m,x,cfg)
    last = m.layers[-1]
    prev = m.embed(goals[perm].clamp_min(0))
    shifted = F.pad(prev[:,:-1], (0,0,1,0))
    state = h + shifted * float(cfg.connected)
    v = last.moe_norm(state)
    z, p = gates_for(last, v, cfg)
    delta, _, _ = mix(last, v, p, cfg, 18)
    scores = m.lm_head(m.final_norm(state+delta))
    loss = F.cross_entropy(scores.transpose(1,2), goals, reduction='none')
    return loss[:,7:].sum(1).mean()/5 + .15*loss[:,:7].mean() + .01*balance(z,x.ne(TOK.pad_token_id))


def identity(seed, arm):
    return digest([parents.identity(seed,'cross'), arm, sha(Path(__file__).read_bytes()),
                   sha(Path(fusion.__file__).read_bytes())])


def load(root,seed,arm):
    path = root/f'memory-{seed}-{arm}.pt'
    d = json.loads(path.with_suffix('.json').read_text())
    return restore(path,fixture(seed),d['checkpoint'],identity(seed,arm)).eval().requires_grad_(False)


def train(root, seed, arm):
    f, cfg = fold(seed), config(arm)
    m = parents.load(root,seed)
    initial = fingerprint(m)
    for mod in (m.layers[-1],m.final_norm,m.lm_head):
        mod.requires_grad_(True)
    m.train()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],
                            lr=.004, foreach=True)
    rng = random.Random(seed+910)
    shuffle = random.Random(seed+70)
    stream, trace = [], []
    t = time.perf_counter()
    for _ in range(STEPS):
        rows = rng.sample(panel('train',f),24)+rng.sample(panel('base',f),8)
        stream.append([r.prompt for r in rows])
        x,y = batch(rows)
        perm = list(range(32))
        if arm == 'shuffled':
            # Permute within length. No hints from the mask or sequence length.
            perm = shuffle.sample(range(24),24)+shuffle.sample(range(24,32),8)
        opt.zero_grad(set_to_none=True)
        loss = teaching(m,x,targets(x,y,rows),cfg,perm)
        step(m,opt,loss)
        trace.append(float(loss.detach()))
    elapsed = time.perf_counter()-t
    path = root/f'memory-{seed}-{arm}.pt'
    key = identity(seed,arm)
    receipt = checkpoint(path,m,key)
    restore(path,fixture(seed),receipt,key)
    with path.with_suffix('.json').open('x') as output:
        json.dump(dict(seed=seed, arm=arm, steps=STEPS, initial=initial, stream=digest(stream),
                       trace=digest(trace), final_loss=trace[-1], seconds=elapsed,
                       checkpoint=receipt), output, allow_nan=False)
    print(seed,arm,round(elapsed,2),round(trace[-1],4),flush=True)


if __name__ == '__main__':
    cpu()
    catalog()
    train(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
