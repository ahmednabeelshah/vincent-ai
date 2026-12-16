"""CPU-only architecture-inspired proxy; not native V9B or a native fixture."""
import copy,json,time,unittest
import torch
from torch import nn
from torch.nn import functional as F

def masked_aux(z,mask):
    if mask.dtype!=torch.bool or mask.shape!=z.shape[:-1] or not mask.any(): raise ValueError('invalid mask')
    p=z[mask].softmax(-1); return p.size(-1)*(p.mean(0)*F.one_hot(p.argmax(-1),p.size(-1)).float().mean(0)).sum()

def gates(z,floor=.05):
    if not 0<=floor<1: raise ValueError('invalid floor')
    return (1-floor)*z.softmax(-1)+floor/z.size(-1)

def selective_kl(s,t,y,replay):
    keep=replay & t.argmax(-1).eq(y)
    return F.kl_div(s[keep].log_softmax(-1),t[keep].detach().softmax(-1),reduction='batchmean') if keep.any() else s.sum()*0

def project(g,h):
    dot=sum((a*b).sum() for a,b in zip(g,h)); norm=sum(b.square().sum() for b in h)
    return [a-dot.clamp_max(0)/norm.clamp_min(1e-12)*b for a,b in zip(g,h)],float(dot)

class Layer(nn.Module):
    def __init__(self,i):
        super().__init__(); d=16; self.attn=nn.MultiheadAttention(d,4,batch_first=True); self.route=nn.Linear(d,9,bias=False)
        # 9 base slots and 18 expansions per layer; first layer has 2 extra expansions.
        n=29 if i==0 else 27
        self.a=nn.Parameter(torch.randn(n,d,8)/d**.5); self.b=nn.Parameter(torch.randn(n,8,d)/8**.5)
        self.register_buffer('w',torch.randn(n,8,8)/8**.5); self.gain=nn.Parameter(torch.tensor([.25]*9+[.1]*(n-9)))
        ids=list(range(9))+list(range(9))*2+([0,1] if i==0 else []); self.register_buffer('ids',torch.tensor(ids))
    def forward(self,x,mode,omit=-1):
        h=F.rms_norm(x,(16,)); l=x.size(1); x=x+self.attn(h,h,h,attn_mask=torch.ones(l,l,dtype=torch.bool).triu(1),need_weights=False)[0]
        h=F.rms_norm(x,(16,)); z=self.route(h); g=z.softmax(-1) if mode=='direct' else gates(z)
        if omit>=0: g=g*(torch.arange(9)!=omit)
        v=torch.einsum('bld,ndh->blnh',h,self.a); v=F.silu(torch.einsum('blnh,nhk->blnk',v,self.w)); v=torch.einsum('blnh,nhd->blnd',v,self.b)
        return x+(F.rms_norm(v,(16,))*self.gain[None,None,:,None]*g[...,self.ids,None]).sum(2),z

class Model(nn.Module):
    def __init__(self):
        super().__init__(); self.emb=nn.Embedding(24,16); self.layers=nn.ModuleList(Layer(i) for i in range(3)); self.head=nn.Linear(16,4)
    def forward(self,x,mode='direct',omit=(-1,-1)):
        h=self.emb(x); zs=[]
        for i,l in enumerate(self.layers): h,z=l(h,mode,omit[1] if i==omit[0] else -1); zs.append(z)
        return self.head(F.rms_norm(h[:,-1],(16,))),zs

def panel(keys,ops,fold):
    rows=[]
    for a,b in keys:
        for u in range(4):
            for v in range(4):
                for q in (a,b):
                    for op in ops:
                        if fold>=0 and (u+v)%2!=fold: continue
                        y=u if q==a else v
                        y=(y+1)%4 if op==1 else (y*2)%4 if op==2 else y
                        rows.append(([a,8+u,b,8+v,q,12+op],y))
    return torch.tensor([r[0] for r in rows]),torch.tensor([r[1] for r in rows])

def train(m,data,old,steps,seed,mode,teacher=None,method='gold'):
    rng=torch.Generator().manual_seed(seed); opt=torch.optim.AdamW(m.parameters(),lr=.008); t=time.perf_counter(); conflicts=[]
    for _ in range(steps):
        idx=torch.randint(len(data[0]),(16,),generator=rng); x,y=data[0][idx],data[1][idx]
        if old is not None:
            idx=torch.randint(len(old[0]),(16,),generator=rng); x=torch.cat([x,old[0][idx]]); y=torch.cat([y,old[1][idx]])
        replay=torch.arange(len(y))>=16; opt.zero_grad(); pred,zs=m(x,mode); aux=sum(masked_aux(z,x.ne(0)) for z in zs)/3
        loss=F.cross_entropy(pred,y)+.01*aux
        if method in ('all','select'):
            with torch.no_grad(): tp=teacher(x)[0]
            loss=loss+4*(F.kl_div(pred.log_softmax(-1),tp.softmax(-1),reduction='batchmean') if method=='all' else selective_kl(pred,tp,y,replay))
        if method=='project':
            ps=list(m.parameters()); g=torch.autograd.grad(F.cross_entropy(pred[~replay],y[~replay])+.02*aux,ps,retain_graph=True); h=torch.autograd.grad(F.cross_entropy(pred[replay],y[replay]),ps); gg,dot=project(g,h); conflicts.append(dot<0)
            for p,a,b in zip(ps,gg,h): p.grad=(a+b)/2
        else: loss.backward()
        opt.step()
    return time.perf_counter()-t,sum(conflicts)/max(len(conflicts),1)

@torch.no_grad()
def score(m,data,mode='direct',omit=(-1,-1)):
    x,y=data; return torch.cat([m(a,mode,omit)[0].argmax(-1) for a in x.split(64)]).eq(y)

def run():
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True); results=[]
    keys=[(1,2),(3,4),(1,4),(3,2)]; fit=panel(keys,[0],-1); old=panel([(1,3),(2,4)],[0],-1); new=panel(keys,[1,2],-1); held=panel([(1,3),(2,4)],[1,2],-1); fresh=panel([(3,1),(4,2)],[1,2],-1)
    for seed in (11,23,37):
        torch.manual_seed(seed); parent=Model(); pt,_=train(parent,fit,None,220,seed,'direct'); base=score(parent,old); row=dict(seed=seed,parent_old=int(base.sum()),old_n=len(base),parent_s=pt,arms={})
        for name,mode,method in [('direct','direct','gold'),('floor','floor','gold'),('all_kl','direct','all'),('select','direct','select'),('project','direct','project')]:
            m=copy.deepcopy(parent); t,c=train(m,new,fit,80,seed+1,mode,parent,method); a=score(m,held,mode); b=score(m,fresh,mode); r=score(m,old,mode); start=time.perf_counter(); score(m,held,mode); elapsed=time.perf_counter()-start
            row['arms'][name]=dict(held=int(a.sum()),fresh=int(b.sum()),old=int(r.sum()),lost=int((base&~r).sum()),train_s=round(t,4),infer_s=round(elapsed,4),conflict_fraction=c,omit_loss=int(a.sum()-score(m,held,mode,(2,0)).sum()),held_n=len(a),fresh_n=len(b))
        results.append(row); print(json.dumps(row),flush=True)
    return results

class Tests(unittest.TestCase):
    def test_padding(self):
        torch.manual_seed(1); z=torch.randn(2,3,9,requires_grad=True); p=torch.cat([z,torch.randn(2,4,9)],1); a=masked_aux(z,torch.ones(2,3,dtype=torch.bool)); b=masked_aux(p,torch.arange(7)[None,:].expand(2,-1)<3); self.assertTrue(torch.equal(a,b)); self.assertTrue(torch.equal(torch.autograd.grad(a,z)[0],torch.autograd.grad(b,z)[0]))
    def test_floor(self):
        p=gates(torch.randn(3,9)*100); self.assertTrue((p>=.05/9).all()); self.assertTrue(torch.allclose(p.sum(-1),torch.ones(3)))
    def test_teacher(self):
        s=torch.randn(3,4,requires_grad=True); t=torch.tensor([[0.,5,0,0],[0,5,0,0],[0,5,0,0]]); selective_kl(s,t,torch.tensor([1,1,2]),torch.tensor([False,True,True])).backward(); self.assertEqual(float(s.grad[[0,2]].abs().sum()),0.)
    def test_projection(self):
        g,d=project([torch.tensor([-2.,1.])],[torch.tensor([1.,0.])]); self.assertLess(d,0); self.assertTrue(torch.equal(g[0],torch.tensor([0.,1.])))
    def test_inventory(self):
        m=Model(); self.assertEqual(sum(l.route.out_features for l in m.layers),27); self.assertEqual(sum(len(l.ids)-9 for l in m.layers),56)

if __name__=='__main__':
    import sys
    if '--test' in sys.argv: unittest.main(argv=[sys.argv[0]])
    else: print(json.dumps(run(),indent=2))
