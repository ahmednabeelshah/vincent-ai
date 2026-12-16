"""Causal credit at the query token, for controlled supervision experiments only."""
import json, random, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
from experiments.v9b_next.common import cpu, check, digest
from vincent.neural_fusion.vincent_native.architecture import _apply_rope
from .tasks import SEEDS,panel
from .native import ZERO,batch,fixture,forward,score,fingerprint
from .binding import STEPS,CORE,source,step,identity,checkpoint,restore

ARMS=('aligned','permuted','prefix')
FILES=CORE+('ground.py',)
QUERY=7

def address(m,first):
    layer=m.layers[1]
    a=layer.attn
    x=layer.attn_norm(first[:,:QUERY+1])
    B,L,_=x.shape
    def project(t,norm):
        u=norm(t.view(B,L,a.num_heads,a.head_dim).transpose(1,2)[:,:1])
        return _apply_rope(u,a.rope_cos[:,:,:L],a.rope_sin[:,:,:L])[:,0]
    q=project(a.q_proj(x),a.q_norm)
    k=project(a.k_up(a.kv_norm(a.kv_down(x))),a.k_norm)
    return (q[:,-1,None]*k).sum(-1)/a.head_dim**.5

def bind_loss(m,states,rows,perm,arm):
    check(arm in ARMS,'binding arm')
    slots=torch.tensor([3+2*r.side for r in rows])
    digit=torch.tensor([ZERO+r.value for r in rows])
    before=m.lm_head(m.final_norm(states[1][:,QUERY]))
    att=address(m,states[0])
    loc=F.cross_entropy(att, slots[perm] if arm=='permuted' else slots)
    return .5*F.cross_entropy(before,digit)+(.35 if arm!='prefix' else 0)*loc

def key(seed,arm):
    return digest([identity(seed),arm,source(FILES)])

def trial(seed,arm,root):
    m=fixture(seed)
    start=fingerprint(m)
    a,b=panel('lookup'),panel('names')
    rng=random.Random(seed)
    perm=random.Random(500+seed)
    opt=torch.optim.AdamW(m.parameters(),lr=.004,foreach=True)
    t=time.monotonic()
    for i in range(STEPS):
        rows=rng.sample(a,32)
        m.train()
        opt.zero_grad(set_to_none=True)
        out=forward(m,*batch(rows))
        loss=out['corrected']+bind_loss(m,out['states'],rows,perm.sample(range(32),32),arm)
        step(m,opt,loss)
    fit,novel=score(m,a),score(m,b)
    print(seed,arm,fit['correct'],novel['correct'],novel['pairs'],flush=True)
    return dict(initial=start,arm=arm,fit=fit,novel=novel,seconds=time.monotonic()-t,
                passed=fit['correct']>=.90*len(a) and novel['correct']>=.80*len(b),
                checkpoint=checkpoint(root/f'{arm}-{seed}.pt',m,key(seed,arm)))

def load_ground(seed,arm,root):
    check(arm in ARMS,'arm')
    data=json.loads((root/f'ground-{seed}.json').read_text())[arm]
    check(data['passed'],'unqualified fixture')
    return restore(root/f'{arm}-{seed}.pt',fixture(seed),data['checkpoint'],key(seed,arm))

if __name__=='__main__':
    cpu()
    seed,root=int(sys.argv[1]),Path(sys.argv[2])
    check(seed in SEEDS,'seed')
    neg=json.loads((root/f'lookup-{seed}.json').read_text())
    check(not neg['negative']['passed'] and neg['source']==source(),'control')
    data={arm:trial(seed,arm,root) for arm in ARMS}
    check(all(x['initial']==neg['clean']['initial'] for x in data.values()),'initial mismatch')
    with (root/f'ground-{seed}.json').open('x') as f:
        json.dump(data,f,sort_keys=True)
