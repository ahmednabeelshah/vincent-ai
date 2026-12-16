"""Bounded diagnostic attribution. Instrumented times are not benchmark timings."""
from collections import defaultdict
from pathlib import Path
import json
import sys
import time

from .resources import enter,memory,require


def main(backend,path):
    env=enter(4)
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from .workload import fixture,stress
    from .train import Trainer,Policy

    stages=defaultdict(lambda:defaultdict(lambda:[0,0.0,0]))
    state=['forward']
    class Monitor(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            op=func._schema.name.split('::')[-1]
            if op=='mm':
                a,b=args
                category='large GEMM' if a.shape[1]>=512 and b.shape[1]>=512 else 'other GEMM'
            elif op in ('addmm','bmm','mv','addmv','matmul'):
                category='other GEMM'
            elif op=='_to_copy' and args[0].dtype==torch.int8:
                category='int8 cast'
            elif 'attention' in op or 'softmax' in op:
                category='attention and softmax'
            elif op in ('mul','mul_','silu','silu_backward','tanh','sigmoid','pow','rsqrt','add','add_'):
                category='elementwise'
            else:
                category='remaining ATen'
            t=time.perf_counter()
            ret=func(*args,**(kwargs or {}))
            stats=stages[state[0]][category]
            stats[1]+=time.perf_counter()-t
            stats[0]+=1
            if op=='mm':
                stats[2]+=2*a.numel()*b.shape[1]
            return ret

    m,_=fixture(1)
    x,y=stress(1,128)
    modes={'workspace':Policy('workspace',micro=1),'tape':Policy('tape',micro=1)}
    with Trainer(m,modes[backend]) as tr:
        tr.update(x,y)
        if tr.slab:
            original=tr.slab.expand
            def track(q,s,w):
                t=time.perf_counter()
                original(q,s,w)
                item=stages[state[0]]['vector expansion']
                item[1]+=time.perf_counter()-t
                item[0]+=1
            tr.slab.expand=track
        from contextlib import nullcontext
        from .remat import WeightTape
        with Monitor(),(WeightTape().active(m) if not tr.slab else nullcontext()):
            loss=m(x,labels=y)['loss']
            state[0]='backward'
            loss.backward()
        require(all(v.grad is not None for v in m.parameters()),'incomplete profile')
    out=dict(env=env,case='synthetic 1x128',backend=backend,stages=stages,
             memory=memory(),columns=['calls','seconds','GEMM FLOPs only'])
    with path.open('x') as f:
        json.dump(out,f,indent=1,sort_keys=True)

if __name__=='__main__':
    main(sys.argv[1],Path(sys.argv[2]))
