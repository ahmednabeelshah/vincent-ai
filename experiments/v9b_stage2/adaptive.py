"""CPU-only routing laboratory; synthetic source buffers, no native checkpoint.
Reproduce: python adaptive.py > results.json (PyTorch 2.10.0+cpu).
"""
import copy, hashlib, json, time
import torch
from torch import nn
from torch.nn import functional as F

N, D, C = 27, 12, 3
SEEDS = (41, 43, 47)
MODES = ('static', 'dense', 'sparse', 'aligned', 'projected')

class Bank(nn.Module):
    """Frozen matrix projection + gated expansion residual, as in native banks.
    Here each branch is a synthetic linear SiLU projection, not imported weights.
    """
    def __init__(self, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer('base', torch.randn(N,D,D,generator=g)/D**.5)
        self.register_buffer('blocks', torch.randn(56,D,D,generator=g)/D**.5)
        owner = torch.arange(N).repeat_interleave(torch.tensor([3,3]+[2]*25))
        self.register_buffer('owner', owner)
        self.register_buffer('incidence', F.one_hot(owner,N).float().T)

    def forward(self,x):
        b = F.silu(torch.einsum('bd,ndh->bnh',x,self.base))
        e = F.silu(torch.einsum('bd,kdh->bkh',x,self.blocks))
        return b + .1*torch.einsum('nk,bkh->bnh',self.incidence,e)

class Adaptive(nn.Module):
    """Context-dependent residual mixture; identity bypass; optional sparse gates."""
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.router = nn.Linear(D+C,N,bias=False)
        self.static = nn.Parameter(torch.zeros(N))
        self.readout = nn.Parameter(torch.randn(N,D)*.05)
        self.register_buffer('alignment',torch.eye(D).repeat(N,1,1))
        nn.init.zeros_(self.router.weight)

    def gates(self,x,c):
        z = self.static.expand(len(x),-1) if self.mode=='static' else self.router(torch.cat((x,c),-1))
        p = z.softmax(-1)
        if self.mode in ('sparse','aligned','projected'):
            v,i = p.topk(6,dim=-1)
            p = torch.zeros_like(p).scatter(-1,i,v/v.sum(-1,keepdim=True))
        return p

    def forward(self,x,c,features,parent,enabled=True,protect=False):
        if not enabled:
            return parent
        p = self.gates(x,c)
        a = torch.einsum('bnd,ndh->bnh',features,self.alignment)
        delta = (p*torch.einsum('bnd,nd->bn',a,self.readout)).sum(-1)
        out = parent + delta
        return torch.where(c[:,0].bool(),parent,out) if protect else out

    @torch.no_grad()
    def align(self,features,x):
        # Train-only ridge alignment to common input coordinates; no labels.
        a = features.transpose(0,1)
        eye = torch.eye(D).expand(N,-1,-1)
        target = x.expand(N,-1,-1)
        self.alignment.copy_(torch.linalg.solve(a.transpose(1,2)@a+.1*eye,a.transpose(1,2)@target))


def data(seed,n,shift=0.):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n,D,generator=g)*(1+shift)
    d = torch.arange(n)%C
    c = F.one_hot(d,C).float()
    # Shared primitive plus task-specific, competing features.
    v = torch.stack((x[:,0]+.5*x[:,1],x[:,2]-.5*x[:,0],x[:,3]+.5*x[:,0]),-1)
    y = (v.gather(1,d[:,None]).squeeze(1)>0).float()
    parent = 3*(x[:,0]+.5*x[:,1])
    return x,c,y,parent


def fingerprint(bank):
    return hashlib.sha256(b''.join(t.numpy().tobytes() for t in bank.buffers())).hexdigest()


def evaluate(model,rows,bank,protect=False):
    x,c,y,p = rows
    with torch.no_grad():
        z = p if model is None else model(x,c,bank(x),p,protect=protect)
        ok = (z>0)==y.bool()
        old = c[:,0].bool()
        retained = ((p>0)==y.bool()) & old
        return {'correct':int(ok.sum()),'n':len(y),'domains':[int(ok[c[:,j].bool()].sum()) for j in range(C)],
                'lost_old':int((retained&~ok).sum()),'old_correct':int(retained.sum()),
                'active':27 if model is None else float((model.gates(x,c)>0).sum(-1).float().mean())}


def train(seed,mode,bank,rows):
    torch.manual_seed(seed)
    m = Adaptive(mode)
    x,c,y,p = rows
    f = bank(x)
    if mode in ('aligned','projected'):
        m.align(f,x)
    opt = torch.optim.Adam(m.parameters(),lr=.025)
    gen = torch.Generator().manual_seed(seed+900)
    conflicts = 0
    start = time.perf_counter()
    for _ in range(160):
        idx = torch.randint(len(y),(96,),generator=gen)
        z = m(x[idx],c[idx],f[idx],p[idx])
        old = c[idx,0].bool()
        loss = F.binary_cross_entropy_with_logits(z[~old],y[idx][~old])
        # Logit replay retains old predictions without teacher forcing new tasks.
        keep = (z[old]-p[idx][old]).square().mean()
        opt.zero_grad(set_to_none=True)
        if mode=='projected':
            params = tuple(m.parameters())
            a = torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
            b = torch.autograd.grad(keep,params,allow_unused=True)
            aa = [torch.zeros_like(t) if q is None else q for t,q in zip(params,a)]
            bb = [torch.zeros_like(t) if q is None else q for t,q in zip(params,b)]
            dot = sum((u*v).sum() for u,v in zip(aa,bb))
            norm = sum(v.square().sum() for v in bb)
            if dot.item()<0 and norm.item()>0:
                conflicts += 1
                aa = [u-dot/norm*v for u,v in zip(aa,bb)]
            for t,u,v in zip(params,aa,bb):
                t.grad = u+.5*v
        else:
            (loss+.5*keep).backward()
        opt.step()
    return m,round(time.perf_counter()-start,4),conflicts


def main():
    assert torch.version.cuda is None and torch.version.hip is None
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    report = []
    for seed in SEEDS:
        bank = Bank(seed)
        before = fingerprint(bank)
        fit,dev,hold = data(seed+100,768),data(seed+200,384),data(seed+300,384,.35)
        assert bank.owner.numel()==56 and len(bank.base)==27
        rec = {'seed':seed,'parent':{'dev':evaluate(None,dev,bank),'shift':evaluate(None,hold,bank)}}
        for mode in MODES:
            model,elapsed,conflicts = train(seed,mode,bank,fit)
            x,c,y,p = dev
            assert torch.equal(model(x,c,bank(x),p,enabled=False),p)
            assert torch.allclose(model.gates(x,c).sum(-1),torch.ones(len(x)),atol=1e-6)
            assert all(torch.isfinite(t).all() for t in model.parameters())
            # Explicit opt-in protected-context fallback, not inferred from labels.
            rec[mode] = {'dev':evaluate(model,dev,bank),'shift':evaluate(model,hold,bank),
                         'protected_dev':evaluate(model,dev,bank,True),'protected_shift':evaluate(model,hold,bank,True),
                         'seconds':elapsed,'conflicts':conflicts}
            assert rec[mode]['protected_shift']['lost_old']==0
            assert fingerprint(bank)==before
        report.append(rec)
    print(json.dumps({'torch':torch.__version__,'seeds':report,'updates_per_arm':160,'source_counts':[27,56],
                      'dataset':'synthetic generated vectors; no native data','tests':'15 arms: identity, normalization, finite parameters, frozen buffers, protected retention','promotion':False},indent=2))

if __name__=='__main__':
    main()
