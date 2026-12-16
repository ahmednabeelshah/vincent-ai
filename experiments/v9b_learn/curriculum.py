"""Train-only weakness tracking, progressive sampler and shared-head gradient guards."""
from collections import defaultdict
import math, random
import torch
from experiments.v9b_next.common import check,digest
from .tasks import panel

class Schedule:
    def __init__(self, seed, fold=0):
        self.rng=random.Random(1030+seed)
        self.fold=fold
        self.pool=panel('double',fold)
        self.allowed=set(self.pool)
        self.replay=set(panel('lookup')+panel('primitive'))
        self.ema={}
        self.hard={}
        self.count=defaultdict(int)
        self.stream=[]

    def feedback(self, rows, losses):
        check(len(rows)==len(losses) and len(rows)%2==0,'lengths')
        for i in range(0,len(rows),2):
            a,b=rows[i:i+2]
            check(a in self.allowed and b in self.allowed and a.group==b.group and
                  a.answer!=b.answer,'train pairs only')
            x=max(losses[i:i+2])
            check(math.isfinite(x) and x>=0,'loss')
            k=a.ops
            self.ema[k]=.9*self.ema.get(k,x)+.1*x
            self.count[k]+=1
            self.hard[(a,b)]=x

    def sample(self,iteration,adaptive):
        # Sample whole counterfactual pairs. Early rehearsal followed by more two-step tasks.
        n=8 if iteration<64 else 12
        indices=self.rng.sample(range(len(self.pool)//2),n)
        pairs=[self.pool[2*i:2*i+2] for i in indices]
        if adaptive and iteration>=64 and self.hard:
            # Four difficult pairs, max one per program. Never evict all uniform coverage.
            difficult=sorted(self.hard,key=lambda p:self.hard[p]+self.ema[p[0].ops],reverse=True)
            chosen=set()
            for pair in difficult:
                if pair[0].ops not in chosen and pair not in pairs:
                    pairs[len(chosen)]=pair
                    chosen.add(pair[0].ops)
                    if len(chosen)==4:
                        break
        new=[r for p in pairs for r in p]
        old=self.rng.sample(panel('primitive'),32-len(new)-4)+self.rng.sample(panel('lookup'),4)
        check(all(r in self.allowed for r in new) and all(r in self.replay for r in old),'unauthorized')
        self.stream.append(digest([r.prompt for r in new+old]))
        return new,old

    def report(self):
        return dict(stream=digest(self.stream),pair_presentations=sum(self.count.values()),
                    by_program=dict(self.count),tracked=len(self.hard),
                    weakest=sorted(self.ema.items(),key=lambda kv:-kv[1])[:6])

def balance(primary,auxiliary,params):
    """Bound auxiliary gradient norm on shared parameters. No higher-order gradient."""
    def norm(x):
        grads=torch.autograd.grad(x,params,retain_graph=True)
        return torch.cat([g.flatten() for g in grads]).norm()
    a,b=norm(primary),norm(auxiliary)
    check(torch.isfinite(a+b),'gradient')
    return float((a/b.clamp_min(1e-9)).clamp(.1,1.))
