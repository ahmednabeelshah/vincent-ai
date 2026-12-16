"""Fresh-seed screen of context-conditioned contribution modulation."""
import json, time
import torch
from torch import nn
from torch.nn import functional as F
from adaptive import Bank, Adaptive, data, evaluate, fingerprint, train

class Modulated(Adaptive):
    def __init__(self, mode):
        super().__init__('dense')
        self.variant = mode
        self.mod = nn.Parameter(torch.zeros(3,27,12))

    def forward(self,x,c,features,parent,enabled=True,protect=False):
        if not enabled:
            return parent
        p = self.gates(x,c)
        # Matched sham uses unrelated row context for the additional weights only.
        context = c if self.variant=='context' else c[torch.randperm(len(c),generator=torch.Generator().manual_seed(1701))]
        w = self.readout + torch.einsum('bc,cnd->bnd',context,self.mod)
        z = parent+(p*(features*w).sum(-1)).sum(-1)
        return torch.where(c[:,0].bool(),parent,z) if protect else z


def fit(seed,variant,bank,rows):
    torch.manual_seed(seed)
    m = Modulated(variant)
    x,c,y,p = rows
    f = bank(x)
    opt = torch.optim.Adam(m.parameters(),lr=.025)
    gen = torch.Generator().manual_seed(seed+900)
    start = time.perf_counter()
    for _ in range(160):
        idx = torch.randint(len(y),(96,),generator=gen)
        z = m(x[idx],c[idx],f[idx],p[idx])
        old = c[idx,0].bool()
        loss = F.binary_cross_entropy_with_logits(z[~old],y[idx][~old])+.5*(z[old]-p[idx][old]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return m,round(time.perf_counter()-start,4)


def main():
    assert torch.version.cuda is None and torch.version.hip is None
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out=[]
    for seed in (101,103,107):
        bank=Bank(seed)
        before=fingerprint(bank)
        rows,dev,shift=data(seed+100,768),data(seed+200,384),data(seed+300,384,.35)
        rec={'seed':seed,'parent':{'dev':evaluate(None,dev,bank),'shift':evaluate(None,shift,bank)}}
        base,t,_=train(seed,'dense',bank,rows)
        for name,m,elapsed in [('dense',base,t),*((v,*fit(seed,v,bank,rows)) for v in ('context','sham'))]:
            x,c,y,p=shift
            assert torch.equal(m(x,c,bank(x),p,enabled=False),p)
            assert torch.allclose(m.gates(x,c).sum(-1),torch.ones(len(x)),atol=1e-6)
            assert all(torch.isfinite(q).all() for q in m.parameters())
            # Count lost baseline-correct predictions in ALL contexts, not just protected old domain.
            with torch.no_grad():
                z=m(x,c,bank(x),p,protect=True)
                lost=int((((p>0)==y.bool())&((z>0)!=y.bool())).sum())
            rec[name]={'dev':evaluate(m,dev,bank),'shift':evaluate(m,shift,bank),
                       'protected_dev':evaluate(m,dev,bank,True),'protected_shift':evaluate(m,shift,bank,True),
                       'all_parent_correct_lost_shift':lost,'seconds':elapsed,'parameters':sum(q.numel() for q in m.parameters())}
            assert rec[name]['protected_shift']['lost_old']==0
            assert fingerprint(bank)==before
        out.append(rec)
    print(json.dumps({'seeds':out,'updates_per_arm':160,'promotion':False},indent=2))

if __name__=='__main__':
    main()
