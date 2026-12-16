"""Diagnose pad leakage, representation diversity, bridge learning and causal utility."""
import copy, json, sys
from pathlib import Path
import torch
from torch.nn import functional as F
from experiments.v9b_next.common import cpu,check
from .native import fixture,forward,batch,TOK,ZERO,score
from .tasks import SEEDS,panel
from .binding import identity,restore

def padding(m):
    x,y=batch(panel('lookup')[::9])
    routers=[l.router.weight for l in m.layers]
    trace=[]
    for n in (0,9):
        z=forward(m,F.pad(x,(0,n),value=TOK.pad_token_id),F.pad(y,(0,n),value=-100))
        def grad(loss):
            return torch.cat([v.flatten() for v in torch.autograd.grad(loss,routers,retain_graph=True)])
        trace.append((z,grad(z['aux_loss']),grad(z['masked_aux'])))
    (a,g,h),(b,i,j)=trace
    check(torch.allclose(g,h,atol=1e-7),'ordinary batch')
    check(torch.allclose(h,j,atol=1e-6) and torch.allclose(a['ce_loss'],b['ce_loss'],atol=1e-6),'repair')
    return dict(native_aux=[float(z['aux_loss'].detach()) for z in (a,b)],
                corrected_aux=[float(z['masked_aux'].detach()) for z in (a,b)],
                ce_delta=abs(float((a['ce_loss']-b['ce_loss']).detach())),
                native_gradient_l2=float((g-i).norm()),fixed_gradient_l2=float((h-j).norm()))

def gradients(m):
    m.zero_grad(set_to_none=True)
    rows=panel('lookup')[::7]
    x,y=batch(rows)
    z=forward(m,x,y)
    for v in z['states']:
        v.retain_grad()
    target=F.cross_entropy(z['logits'][:,-4],y[:,-3])
    target.backward()
    info=[]
    for v in z['states']:
        h=v[:,-4].detach()
        s=torch.linalg.svdvals(h-h.mean(0))
        info.append(dict(rank=float(s.square().sum().square()/s.pow(4).sum()),
                    mean_rms=float(h.square().mean().sqrt()),grad=float(v.grad.norm()),
                    future_gradient=float(v.grad[:,-3:].abs().max())))
    def norm(p):
        return float(p.grad.norm())
    peers=[]
    for _,b in m.iter_peers():
        for name,module in [('base',b.base)]+list(enumerate(b.blocks)):
            peers.append(dict(repo=b.repo,slot=name,grad_in=norm(module.in_bridge.weight),
                grad_out=norm(module.out_bridge.weight),scale=norm(module.branch_scale),
                gain=None if name=='base' else float(b.gains[name].detach())))
    return dict(loss=float(target.detach()),layers=info,bridges=peers,head=norm(m.lm_head.weight),
                embedding=norm(m.embed.weight),routers=[norm(l.router.weight) for l in m.layers],
                attention=[norm(l.attn.q_proj.weight) for l in m.layers])

def reset(m,base,group):
    with torch.no_grad():
        for (_,bank),(_,old) in zip(m.iter_peers(),base.iter_peers()):
            if group=='expansion':
                bank.blocks.load_state_dict(old.blocks.state_dict())
                bank.gains.copy_(old.gains)
            if group=='base':
                bank.base.load_state_dict(old.base.state_dict())
        if group=='router':
            for layer,prior in zip(m.layers,base.layers):
                layer.router.load_state_dict(prior.router.state_dict())

def investigate(m,initial):
    changes=[]
    for (_,b),(_,old) in zip(m.iter_peers(),initial.iter_peers()):
        for q,p in zip([b.base,*b.blocks],[old.base,*old.blocks]):
            check(all(torch.equal(v,w) for v,w in zip(q.buffers(),p.buffers())),'source changed')
            changes.append(float((q.in_bridge.weight-p.in_bridge.weight).detach().norm()))
    rows=panel('names')
    reference=score(m,rows)
    usage={}
    for name in ('expansion','base','router'):
        clone=copy.deepcopy(m)
        reset(clone,initial,name)
        result=score(clone,rows)
        lost=sum(a=='1' and b=='0' for a,b in zip(reference['mask'],result['mask']))
        usage[name]=dict(correct=result['correct'],lost=lost,gained=result['correct']-reference['correct']+lost)
    return dict(min_bridge_change=min(changes),updated=sum(x>0 for x in changes),
                novel=reference['correct'],resets=usage,diagnostic=gradients(m))

def run(root,seed,arm):
    from .match import parent
    initial=fixture(seed)
    receipt=json.loads((root/f'lookup-{seed}.json').read_text())
    naive=restore(root/f'lookup-{seed}.pt',fixture(seed),receipt['clean']['checkpoint'],identity(seed))
    m=parent(seed,root,arm)
    return dict(seed=seed,arm=arm,padding=padding(initial),initial=gradients(initial),
                naive=investigate(naive,initial),trained=investigate(m,initial))

if __name__=='__main__':
    cpu()
    for seed in SEEDS:
        root=Path(sys.argv[1])
        result=run(root,seed,sys.argv[2])
        with (root/f'audit-{seed}.json').open('x') as f:
            json.dump(result,f,sort_keys=True,allow_nan=False)
