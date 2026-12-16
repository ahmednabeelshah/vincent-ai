"""Stage three. Only training rows reach sample selection, supervision and replay."""
import copy, json, random, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
from experiments.v9b_next.common import check,cpu,digest
from vincent.neural_fusion.v9_retention import distill
from .tasks import SEEDS,panel,sample
from .binding import step,checkpoint,restore,source
from .native import forward,batch,score,fixture,fingerprint,ZERO
from .match import parent,key,FILES

MODES=('gold','replay','all4','all1')
FILES3=FILES+('match.py','skills.py')
STEPS=480

def loss_terms(model,teacher,rows):
    check(len(rows)==32 and all(r.split=='primitive' for r in rows[:24])
          and all(r.split=='lookup' for r in rows[24:]),'unauthorized rows')
    x,y=batch(rows)
    out=forward(model,x,y)
    with torch.no_grad():
        target=teacher(x)['logits']
    last=F.cross_entropy(out['logits'][:24,8],y[:24,11])
    all_kl=distill(out['logits'],target,y)
    old=distill(out['logits'][24:],target[24:],y[24:])
    answer=F.cross_entropy(out['logits'][:24,10],y[:24,11])
    new=distill(out['logits'][:24],target[:24],y[:24])
    return out['corrected']+.5*last,all_kl,old,new,answer

def conflict(model,a,b):
    params=[model.lm_head.weight,model.layers[-1].attn.o_proj.weight]
    def grad(z):
        return torch.cat([v.flatten() for v in torch.autograd.grad(z,params,retain_graph=True)])
    x,y=grad(a),grad(b)
    return dict(ce=float(x.norm()),kl=float(y.norm()),cosine=float(F.cosine_similarity(x,y,dim=0)))

def identity(seed,mode):
    return digest([key(seed,'cross'),mode,source(FILES3)])

def study(seed,mode,root,teacher):
    check(mode in MODES,'mode')
    rng=random.Random(seed+30)
    m=copy.deepcopy(teacher).requires_grad_(True).train()
    opt=torch.optim.AdamW(m.parameters(),lr=.0025,foreach=True)
    start=time.monotonic()
    conflicts=[]
    trajectory=[]
    for i in range(STEPS):
        rows=rng.sample(panel('primitive'),24)+rng.sample(panel('lookup'),8)
        opt.zero_grad(set_to_none=True)
        ce,kl,old,new,answer=loss_terms(m,teacher,rows)
        coeff={'all4':4.,'all1':1.,'gold':0.,'replay':0.}[mode]
        loss=ce+coeff*kl+(4. if mode=='replay' else 0.)*old
        if i+1 in (32,160,480):
            conflicts.append(dict(update=i+1,**conflict(m,answer,new)))
        trajectory.append([float(v.detach()) for v in (ce,kl,old,answer)])
        step(m,opt,loss)
    fit=score(m,sample('primitive',groups=4))
    novel=score(m,sample('single',groups=4))
    retained=score(m,panel('names'))
    print(seed,mode,fit['correct'],novel['correct'],novel['pairs'],retained['correct'],flush=True)
    receipt=checkpoint(root/f'skill-{seed}-{mode}.pt',m,identity(seed,mode))
    return dict(mode=mode,fit=fit,novel=novel,retained=retained,conflicts=conflicts,
                train_hash=digest(trajectory),checkpoint=receipt,seconds=time.monotonic()-start,
                average_ce_kl_replay_answer=[torch.tensor(t).mean(0).tolist()
                    for t in (trajectory[:40],trajectory[-40:])])

def eligible(result):
    return (result['fit']['correct']>=.85*256 and result['novel']['correct']>=.8*256
            and result['retained']['correct']==128)

def prior(root,seed,mode):
    check(mode in ('gold','replay'),'stage reference')
    for s in SEEDS:
        data=json.loads((root/f'skills-{s}.json').read_text())
        check(eligible(data[mode]) and data[mode]['checkpoint']['identity']==identity(s,mode),'skills gate')
    receipt=json.loads((root/f'skills-{seed}.json').read_text())[mode]['checkpoint']
    return restore(root/f'skill-{seed}-{mode}.pt',fixture(seed),receipt,identity(seed,mode))

if __name__=='__main__':
    cpu()
    seed,root=int(sys.argv[1]),Path(sys.argv[2])
    check(seed in SEEDS,'seed')
    t=parent(seed,root).eval().requires_grad_(False)
    state=fingerprint(t)
    data={'before':dict(initial=state,retained=score(t,panel('names')),
                        novel=score(t,sample('single',groups=4)),fit=score(t,sample('primitive',groups=4)))}
    for mode in MODES:
        data[mode]=study(seed,mode,root,t)
        check(state==fingerprint(t),'teacher mutation')
    with (root/f'skills-{seed}.json').open('x') as f:
        json.dump(data,f,sort_keys=True,allow_nan=False)
