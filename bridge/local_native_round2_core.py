"""Recovered Round 2 executed core. Stateful research functions, not a standalone driver.
Requires the original verified V9B model, cached native features, and experiment context.
No private tensors or data embedded. No additional execution after owner stop.
"""
import time
import torch
import torch.nn.functional as F
from torch.func import functional_call

def r2logits(f,delta,idx=None):
    h=f['h'] if idx is None else f['h'][idx]
    base=f['base'] if idx is None else f['base'][idx]
    if delta.shape[0]==1:
        return base+F.linear(h[:,2],delta[0])
    return base+sum(F.linear(h[:,i],delta[i]) for i in range(3))

def train_r2(name,kl=0.,answer_weight=1.,layers=1,seed=61216025,steps=160,lr=.001):
    d=torch.nn.Parameter(torch.zeros(layers,model.vocab_size,model.d_model))
    opt=torch.optim.AdamW([d],lr=lr,weight_decay=.01)
    f=r2features['train']
    g=torch.Generator().manual_seed(seed)
    t=time.monotonic(); losses=[]; grad=[]
    for i in range(steps):
        ids=torch.randint(len(f['y']),(192,),generator=g)
        z=r2logits(f,d,ids)
        weight=torch.where(f['answer'][ids],answer_weight,1.)
        l=(F.cross_entropy(z,f['y'][ids],reduction='none')*weight).sum()/weight.sum()
        if kl:
            l=l+kl*F.kl_div(z.log_softmax(-1),f['base'][ids].softmax(-1),reduction='batchmean')
        opt.zero_grad(set_to_none=True);l.backward()
        assert torch.isfinite(d.grad).all()
        grad.append(float(d.grad.norm()));opt.step();losses.append(float(l.detach()))
    assert d.detach().abs().max()>0 and torch.isfinite(d).all()
    result={'name':name,'seed':seed,'steps':steps,'parameters':d.numel(),'kl':kl,'answer_weight':answer_weight,'lr':lr,'seconds':time.monotonic()-t,'first_loss':losses[0],'last_loss':losses[-1],'mean_grad':sum(grad)/len(grad),'update_norm':float(d.detach().norm())}
    with torch.no_grad():
        for n,f in r2features.items():result[n]=r2metrics(f,r2logits(f,d))
    return result,d.detach()

def new_repair(mode):
    params={n:torch.nn.Parameter(dict(layer.named_parameters())[n].detach().clone()) for n in repair_param_names}
    head=torch.nn.Parameter(parent_head.detach().clone())
    optim=torch.optim.AdamW([{'params':list(params.values()),'lr':0.0005},{'params':[head],'lr':0.001}],weight_decay=.01)
    return dict(mode=mode,params=params,head=head,optim=optim,steps=0,seconds=0.,ce=[],aux_cos=[],conflicts=0,update_norms=[],finite=True)

def repair_forward(arm,b):
    h,aux,_=functional_call(layer,arm['params'],(b['x'],),strict=False)
    z=F.linear(model.final_norm(h),arm['head'])[:,:-1]
    return z,aux

def repair_step(arm,idx):
    b=rep_cache[idx];params=list(arm['params'].values())+[arm['head']]
    t=time.monotonic();arm['optim'].zero_grad(set_to_none=True)
    z,aux=repair_forward(arm,b)
    mask=b['labels']!=-100
    ce=F.cross_entropy(z[mask],b['labels'][mask])
    kl=F.kl_div(z[mask].log_softmax(-1),b['base'][mask].softmax(-1),reduction='batchmean')
    primary=ce+0.2*kl
    ga=torch.autograd.grad(aux,params,retain_graph=True,allow_unused=True)
    gp=torch.autograd.grad(primary,params,allow_unused=True)
    cos=[];conf=0
    for p,g,a in zip(params,gp,ga):
        if g is None:
            if a is not None:p.grad=.01*a
            continue
        if a is not None:
            dot=(a*g).sum();nn=(g*g).sum();an=(a*a).sum()
            c=float(dot/(nn.sqrt()*an.sqrt()+1e-12));cos.append(c)
            if dot<0:
                conf+=1
                if arm['mode']=='projected' and nn>0:a=a-dot/nn*a.new_tensor(1.)*g
            g=g+.01*a
        assert torch.isfinite(g).all()
        p.grad=g
    arm['optim'].step()
    assert all(torch.isfinite(p).all() for p in params)
    arm['steps']+=1;arm['seconds']+=time.monotonic()-t;arm['ce'].append(float(ce.detach()))
    arm['aux_cos'].extend(cos);arm['conflicts']+=conf
