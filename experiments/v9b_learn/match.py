"""Train-only cross-row alignment. Candidate names and queries come from the same batch."""
import json, random, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
from experiments.v9b_next.common import cpu, check, digest
from vincent.neural_fusion.vincent_native.architecture import _apply_rope
from .tasks import SEEDS,panel
from .native import batch,fixture,forward,score,fingerprint
from .binding import STEPS,source,step,identity,checkpoint,restore
from .ground import QUERY,bind_loss,FILES

MODES=('cross','shuffle','within')

def cross_loss(m,first,x,perm,mode):
    check(mode in MODES,'unknown match')
    layer=m.layers[1]
    a=layer.attn
    h=layer.attn_norm(first[:,:QUERY+1])
    B,L,_=h.shape
    def rotate(t,norm):
        t=norm(t.reshape(B,L,a.num_heads,a.head_dim).transpose(1,2)[:,:1])
        return _apply_rope(t,a.rope_cos[:,:,:L],a.rope_sin[:,:,:L])[:,0]
    q=rotate(a.q_proj(h),a.q_norm)[:,-1]
    k=rotate(a.k_up(a.kv_norm(a.kv_down(h))),a.k_norm)[:,[3,5]]
    logits=(q@k.flatten(0,1).T)/a.head_dim**.5
    query=x[:,QUERY]
    if mode=='shuffle':
        query=query[perm]
    match=(query[:,None]==x[:,[2,4]].flatten()).float()
    if mode=='within':
        idx=torch.arange(B)
        return F.cross_entropy(logits.view(B,B,2)[idx,idx],match.view(B,B,2)[idx,idx])
    return F.cross_entropy(logits,match/match.sum(1,keepdim=True))

def key(seed,mode):
    return digest([identity(seed),mode,source(FILES+('match.py',))])

def trial(seed,mode,root):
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
        x,y=batch(rows)
        out=forward(m,x,y)
        ids=perm.sample(range(32),32)
        loss=out['corrected']+bind_loss(m,out['states'],rows,ids,'aligned')
        loss=loss+.5*cross_loss(m,out['states'][0],x,ids,mode)
        step(m,opt,loss)
    fit,novel=score(m,a),score(m,b)
    print(seed,mode,fit['correct'],novel['correct'],novel['pairs'],flush=True)
    return dict(initial=start,arm=mode,fit=fit,novel=novel,seconds=time.monotonic()-t,
                passed=fit['correct']>=.90*len(a) and novel['correct']>=.80*len(b),
                checkpoint=checkpoint(root/f'{mode}-{seed}.pt',m,key(seed,mode)))

def qualified(root,mode='cross'):
    for s in SEEDS:
        result=json.loads((root/f'match-{s}.json').read_text())[mode]
        check(result['passed'] and result['checkpoint']['identity']==key(s,mode)
              and result['fit']['correct']>=231 and result['novel']['correct']>=103,
              'binding gate')

def parent(seed,root,mode='cross'):
    qualified(root,mode)
    data=json.loads((root/f'match-{seed}.json').read_text())[mode]
    return restore(root/f'{mode}-{seed}.pt',fixture(seed),data['checkpoint'],key(seed,mode))

if __name__=='__main__':
    cpu()
    seed,root=int(sys.argv[1]),Path(sys.argv[2])
    check(seed in SEEDS,'seed')
    data={mode:trial(seed,mode,root) for mode in MODES}
    check(len({v['initial'] for v in data.values()})==1,'unmatched')
    with (root/f'match-{seed}.json').open('x') as f:
        json.dump(data,f,sort_keys=True)
