"""Optional research only. No change to native weights, exact execution or acceptance."""
from contextlib import ExitStack
from dataclasses import dataclass
import math
import time

import torch
from torch.nn import functional as F

from experiments.v9b_engine.resources import require
from experiments.v9b_r3.cpu_inference_acceleration import decode_plan
from experiments.v9b_round5.diagnostics import probe
from experiments.v9b_round6.interference import inspect_pair
from experiments.v9b_round7_learning.protection import constrain, grads


def diagnostic(engine, current, replay, guard=lambda:None):
    """Single probe with full bank/block interventions and train-only gradient comparisons."""
    engine.check()
    m = engine.model
    require(current.split == replay.split == 'train' and current.key != replay.key,
            'distinct train probes')
    original = [(module,module.training) for module in m.modules()]
    try:
        m.eval()
        with engine.clock.span('diagnostic'):
            gradients = inspect_pair(m,current,replay,guard)
            effects = probe(m,current,check=guard)
            times,starts,entropy = {},{},{}
            def watch(stack,mod,name,router=False):
                def begin(*args):
                    starts[name] = time.perf_counter()
                def finish(layer,args,out):
                    times[name] = time.perf_counter()-starts[name]
                    if router:
                        entropy[name] = float(-(out.softmax(-1)*out.log_softmax(-1)).sum(-1).mean())
                stack.enter_context(mod.register_forward_pre_hook(begin))
                stack.enter_context(mod.register_forward_hook(finish))
            with torch.inference_mode(), ExitStack() as stack:
                for i,layer in enumerate(m.layers):
                    watch(stack,layer.attn,f'attention.{i}')
                    watch(stack,layer.router,f'router.{i}',True)
                    for j,bank in enumerate(layer.peers):
                        watch(stack,bank,f'bank.{i}.{j}')
                        for k,b in enumerate(bank.blocks):
                            watch(stack,b,f'block.{i}.{j}.{k}')
                x = torch.tensor([current.ids])
                pred = m(x)['logits'][0,current.prompt-1:-1].argmax(-1)
                misses = (pred != x[0,current.prompt:]).nonzero().flatten().tolist()
        return dict(gradients=gradients,effects=effects,router_entropy_nats=entropy,
                    teacher_forced_errors=misses,inclusive_seconds=times)
    finally:
        for mod,training in original:
            mod.training = training


@dataclass(frozen=True)
class Budget:
    k: int = 3
    min_mass: float = .8
    min_gain: float = 0.
    exit_confidence: float = 1.

    def __post_init__(self):
        require(type(self.k) is int and 1 <= self.k <= 9 and 0 <= self.min_mass <= 1
                and 0 <= self.min_gain <= 1 and 0 < self.exit_confidence <= 1,'budget')


@torch.inference_mode()
def adaptive(engine, ids, budget):
    """Approximate prefill only. Skip token rows solely for recognized stateless banks."""
    engine.check()
    m = engine.model
    require(engine.plan.mode=='experimental' and not m.training and ids.ndim==2
            and 0 < ids.shape[1] <= m.max_seq_len,'experimental evaluation only')
    def dense():
        return m(ids)['logits'][:,-1],dict(fallback=True,depth=len(m.layers))
    try:
        plan = decode_plan(m)
    except NotImplementedError:
        return dense()
    if any(kind != 'bank_pos' for layer in plan for kind,_ in layer):
        return dense()
    h = m.embed(ids)
    stats = dict(fallback=False,bank_rows=0,block_rows=0,dense_tokens=0)
    for i,layer in enumerate(m.layers):
        x = h+layer.attn(layer.attn_norm(h))
        v = layer.moe_norm(x)
        p = layer.router(v).softmax(-1)
        best,index = p.topk(budget.k,dim=-1)
        mass = best.sum(-1,keepdim=True)
        mask = mass < budget.min_mass
        gate = torch.where(mask,p,torch.zeros_like(p).scatter(-1,index,best/mass))
        stats['dense_tokens'] += int(mask.sum())
        mixed = torch.zeros_like(v)
        for j,bank in enumerate(layer.peers):
            keep = gate[...,j] > 0
            count = int(keep.sum())
            if count:
                z = v[keep]
                y = bank.base(z)
                stats['bank_rows'] += count
                for gain,block in zip(bank.gains,bank.blocks):
                    if abs(float(gain)) > budget.min_gain:
                        y = y+gain*block(z)
                        stats['block_rows'] += count
                mixed[keep] += gate[...,j][keep].unsqueeze(-1)*y
        h = x+mixed
        logits = m.lm_head(m.final_norm(h[:,-1]))
        if not torch.isfinite(logits).all():
            return dense()
        if budget.exit_confidence < 1 and (logits.softmax(-1).amax(-1)>=budget.exit_confidence).all():
            break
    stats['depth'] = i+1
    return logits,stats


def experimental_step(engine,optimizer,primary,replay,*,scale=1.,auxiliaries=()):
    """Separate first-order objectives. Guard gradient direction, not actual AdamW displacement."""
    engine.check()
    require(engine.plan.mode=='experimental' and engine.model.training
            and 0 < scale <= 1 and len(replay)<=4,'experimental updates only')
    params = [p for group in optimizer.param_groups for p in group['params']]
    require(params and len(set(params))==len(params) and set(params)<=set(engine.model.parameters()),
            'parameter selection')
    optimizer.zero_grad(set_to_none=True)
    anchors = [grads(fn(),params) for fn in replay]
    cur = grads(primary()+sum(fn() for fn in auxiliaries),params)
    projected = constrain([-g for g in cur],anchors) if anchors else [-g for g in cur]
    for p,d in zip(params,projected):
        p.grad = -scale*d
    norm = torch.nn.utils.clip_grad_norm_(params,1.,foreach=False,error_if_nonfinite=True)
    engine.failed = True
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    engine.failed = False
    return dict(norm=float(norm),updated=len(params),replay=len(anchors),experimental=True)


def efficiency(seconds,cpu_seconds,updates,tokens,correct,delta):
    require(min(seconds,cpu_seconds)>0 and min(updates,tokens,correct)>=0 and math.isfinite(delta),
            'efficiency denominators')
    return dict(seconds_per_token=seconds/tokens if tokens else None,
                seconds_per_correct=seconds/correct if correct else None,
                delta_per_update=delta/updates if updates else None,
                delta_per_cpu_hour=3600*delta/cpu_seconds)
