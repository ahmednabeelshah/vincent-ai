"""Local dense training. Frozen int8 buffers never become optimization parameters."""
import math
import time
from contextlib import ExitStack
from dataclasses import dataclass
import torch
from experiments.v9b_r3.cpu_inference_acceleration import fused_dequant
from .resources import MIB, ensure, room, require
from .remat import WeightTape
from .workspace import Workspace
from .optimizer import Adam
from .objective import validate,fractions,objective
from .workload import tensors


@dataclass(frozen=True)
class Policy:
    backend:str='workspace'
    cuts:tuple=()
    optimizer:str='ram'
    schedule:str='full'
    micro:int=0
    lr:float=.0003
    pad_id:int|None=None
    head:str='all'
    clip:float=1.

    def __post_init__(self):
        require(self.backend in ('native','tape','fused_tape','workspace'), 'backend')
        require(self.optimizer in ('ram','paged','sgd') and 0<self.lr<1,'optimizer')
        require(self.schedule in ('full','rotate','thaw','blocks'),'schedule')
        require(0<=self.micro and isinstance(self.micro,int) and self.head in ('all','supervised')
                and math.isfinite(self.clip) and self.clip>0, 'update policy')
        require(len(set(self.cuts))==len(self.cuts) and all(i in (0,1,2) for i in self.cuts),'cuts')


def graph(m):
    require(type(m).__name__=='VincentNativeLM' and m.config['source_backbone'] is None
            and len(m.layers)==3 and len(set(m.peer_ids))==27,'native inventory')
    banks=[p for _,p in m.iter_peers()]
    require(len(banks)==27 and sum(len(p.blocks) for p in banks)==56 and
            all(l.top_k==l.num_peers==9 for l in m.layers),'dense 27/56 only')
    require(len(list(m.named_parameters(remove_duplicate=False)))==len(list(m.parameters())),
            'shared parameters unsupported')
    require(all(b.device.type=='cpu' and not b.requires_grad for b in m.buffers())
            and all(p.dtype==torch.float32 and p.device.type=='cpu' for p in m.parameters()),'CPU FP32 required')
    require(not any(isinstance(mod,(torch.nn.Dropout,torch.nn.BatchNorm1d))
                    for mod in m.modules()),'stateful layers cannot be replayed')


def partition(m,schedule):
    if schedule=='full':
        return [list(dict(m.named_parameters()))]
    def key(n):
        if n.startswith('embed.'):
            return 0
        if not n.startswith('layers.'):
            return 2
        i=int(n.split('.')[1])
        if schedule=='blocks' and '.peers.' in n:
            return 3+i
        return i
    buckets=[[] for _ in range(6 if schedule=='blocks' else 3)]
    for n,_ in m.named_parameters():
        buckets[key(n)].append(n)
    require(all(buckets),'empty block')
    if schedule=='thaw':
        return [sum(buckets[-i:],[]) for i in range(1,4)]
    return buckets


def activation_bytes(m):
    # Planning estimate, calibrated separately. The kernel-enforced hard cap is authoritative.
    costs=[]
    for layer in m.layers:
        total=12*m.d_model
        for bank in layer.peers:
            for branch in (bank.base,*bank.blocks):
                total+=4*m.d_model+branch.in_dim+2*branch.out_dim
                if branch.kind=='swiglu_expert':
                    total+=6*branch.mid_dim
        costs.append(4*total)
    return costs


class Trainer:
    def __init__(self,m,policy=Policy(),scratch=None):
        ensure()
        graph(m)
        self.m=m
        self.policy=policy
        self.params=dict(m.named_parameters())
        self.original={n:p.requires_grad for n,p in self.params.items()}
        self.training=m.training
        self.groups=partition(m,policy.schedule)
        self.opt=Adam(m,policy.lr,storage=policy.optimizer,scratch=scratch)
        self.slab=None
        self.stack=ExitStack()
        self.completed=0
        self.bad=False
        self.ready=False
        self.setup={}

    def __enter__(self):
        require(not self.ready and not self.bad,'invalid trainer lifecycle')
        try:
            self.m.train()
            if self.policy.backend=='workspace':
                self.slab=Workspace(self.m)
                self.stack.enter_context(self.slab.active())
                self.setup['workspace_bytes']=self.slab.bytes
            if self.policy.backend=='fused_tape':
                info=self.stack.enter_context(fused_dequant(self.m,threads=torch.get_num_threads()))
                require(info['enabled'],'fused kernel unavailable')
                self.setup['fused']=info
            self.ready=True
            return self
        except BaseException:
            self.__exit__(None,None,None)
            raise

    def __exit__(self,*args):
        self.stack.close()
        self.slab=None
        self.opt.close()
        for name,p in self.params.items():
            p.grad=None
            p.requires_grad_(self.original[name])
        self.m.train(self.training)
        self.ready=False
        self.bad=True

    def next_group(self):
        i=self.completed
        if self.policy.schedule=='thaw':
            return self.groups[min(i,len(self.groups)-1)]
        return self.groups[i%len(self.groups)]

    def plan(self,batch,width):
        if self.policy.micro:
            return min(batch,self.policy.micro)
        sizes=activation_bytes(self.m)
        reserve=(self.opt.max_state-self.opt.resident if self.policy.optimizer=='ram' else 0)
        reserve+=sum(self.params[n].nbytes for n in self.next_group())+192*MIB
        if self.policy.backend=='native':
            by_layer=[sum(b.numel()*4 for b in l.buffers() if b.dtype==torch.int8) for l in self.m.layers]
            reserve+=sum(v for j,v in enumerate(by_layer) if j not in self.policy.cuts)
            reserve+=max((by_layer[j] for j in self.policy.cuts),default=0)
        live=sum(v for j,v in enumerate(sizes) if j not in self.policy.cuts)
        live+=max((sizes[j] for j in self.policy.cuts),default=0)
        rows=(room()-reserve)//(width*live)
        require(rows>=1,'insufficient headroom for one row, use cuts or paged moments')
        return min(batch,rows)

    def update(self,x,y,*,audit=False,micro=None):
        require(self.ready and not self.bad,'restore last generation before continuing')
        ensure()
        validate(self.m,x,y)
        n=len(x)
        p=self.policy
        active=self.next_group()
        active_set=set(active)
        pad=p.pad_id
        if pad is not None:
            valid=x!=pad
            require(0<=pad<self.m.vocab_size and not ((~valid[:,:-1]) & valid[:,1:]).any()
                    and not (y[~valid]!=-100).any(), 'invalid right padding')
        size=self.plan(n,x.size(1)) if micro is None else micro
        require(isinstance(size,int) and 1<=size<=n,'microbatch bounds')
        chunks=list(zip(x.split(size),y.split(size)))
        tokens=int((y[:,1:]!=-100).sum())
        positions=x.numel() if pad is None else int((x!=pad).sum())
        before=time.perf_counter()
        self.m.zero_grad(set_to_none=True)
        for k,v in self.params.items():
            v.requires_grad_(k in active_set)
        tape=WeightTape()
        total=0.
        fwd=bwd=0.
        try:
            counts=fractions(self.m,chunks,pad) if len(chunks)>1 or pad is not None else None
            extra=time.perf_counter()-before
            with ExitStack() as stack:
                if p.backend in ('tape','fused_tape'):
                    stack.enter_context(tape.active(self.m))
                for a,b in chunks:
                    t=time.perf_counter()
                    loss=objective(self.m,a,b,tokens,positions,counts,pad_id=pad,head=p.head,cuts=p.cuts)
                    require(torch.isfinite(loss),'nonfinite objective')
                    total+=float(loss.detach())
                    fwd+=time.perf_counter()-t
                    t=time.perf_counter()
                    loss.backward()
                    bwd+=time.perf_counter()-t
                    del loss
            t=time.perf_counter()
            leaves=[self.params[n] for n in active]
            require(all(v.grad is not None for v in leaves),'disconnected component')
            norm=torch.nn.utils.clip_grad_norm_(leaves,p.clip,error_if_nonfinite=True,foreach=False)
            clipping=time.perf_counter()-t
            if audit:
                grad=tensors((n,self.params[n].grad) for n in active)
                nonzero=[n for n in active if self.params[n].grad.count_nonzero().item()]
            t=time.perf_counter()
            changed=self.opt.step(active,audit=audit)
            elapsed=time.perf_counter()-t
            self.completed+=1
            result=dict(step=self.completed,loss=total,norm=float(norm),micro=size,tokens=tokens,
                        parameters=len(active),prep=extra,forward=fwd,backward=bwd,
                        clipping=clipping,optimizer=elapsed,seconds=time.perf_counter()-before,
                        saved_bytes=tape.bytes,replayed=tape.regenerated)
            if audit:
                result.update(gradient=grad,nonzero=nonzero,changed=changed,
                              weights=tensors(self.m.named_parameters()),moments=tensors(self.opt.items()))
            return result
        except BaseException:
            self.bad=True
            raise
