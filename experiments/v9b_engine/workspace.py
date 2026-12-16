"""Bounded int8 expansion into a single reusable, aligned FP32 matrix.

Only the immutable weight operand changes lifetime. Never store workspace
views in the graph, output or optimizer. Within the scope of the custom
linear every product is synchronous and returns newly allocated storage.
"""
from contextlib import contextmanager, ExitStack
import threading
import torch
from torch.nn import functional as F
from vincent.neural_fusion.vincent_native.architecture import HeterogeneousPeerBranch
from vincent.neural_fusion.kimi_situ_expansion import situ
from .remat import replace
from .resources import require, ensure


_COMPILED=None


def kernel():
    # Same single IEEE multiply as Claude's fused_dequant. Supply our own
    # shared destination to avoid per-matrix page faults during training.
    import numba
    global _COMPILED
    require(numba.config.THREADING_LAYER=='workqueue', 'Numba workqueue required')
    try:
        layer=numba.threading_layer()
    except ValueError:
        layer=None
    require(layer in (None,'workqueue') and numba.get_num_threads()<=len(
            __import__('os').sched_getaffinity(0)), 'unsafe Numba threading')
    if _COMPILED is None:
        @numba.njit(parallel=True,fastmath=False,cache=False)
        def expand(q,s,out):
            for i in numba.prange(q.shape[0]):
                for j in range(q.shape[1]):
                    out[i,j]=q[i,j]*s[i]
        _COMPILED=expand
    return _COMPILED


def form(branch):
    cls=type(branch)
    if cls is HeterogeneousPeerBranch:
        return branch.kind
    require(cls.__module__=='vincent.neural_fusion.kimi_situ_expansion','foreign branch')
    kinds={'branch_factory.<locals>.SiTUBranch':'situ',
           'branch_factory.<locals>.LinearSliceBranch':'slice'}
    require(cls.__qualname__ in kinds,'unknown activation')
    return kinds[cls.__qualname__]


class Product(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,q,s,slab):
        ctx.save_for_backward(q,s)
        ctx.slab=slab
        return slab.mm(x,q,s,False)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx,dy):
        q,s=ctx.saved_tensors
        return ctx.slab.mm(dy,q,s,True),None,None,None


class Replay(torch.autograd.Function):
    """Rebuild one cheap subgraph. Pass every participating leaf explicitly."""
    @staticmethod
    def forward(ctx,fn,*values):
        ctx.fn=fn
        ctx.save_for_backward(*values)
        return fn(*values)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx,dy):
        inputs=ctx.saved_tensors
        need=ctx.needs_input_grad[1:]
        with torch.enable_grad():
            local=[t.detach().requires_grad_(flag) for t,flag in zip(inputs,need)]
            y=ctx.fn(*local)
            grads=iter(torch.autograd.grad(y,[t for t in local if t.requires_grad],dy))
        return (None,*(next(grads) if flag else None for flag in need))


def norm_replay(module):
    # Norm-spectral peers are comparatively cheap and save two very wide activations.
    require(module.in_bridge.bias is None and module.out_bridge.bias is None,
            'bias-free spectral projections required')
    def core(x,inside,outside,nw):
        return F.linear(F.silu(F.linear(x,inside)*nw),outside)
    def run(x):
        nw=module._get_weight('norm_weight',x.dtype)
        y=Replay.apply(core,x,module.in_bridge.weight,module.out_bridge.weight,nw)
        return module.branch_scale*module.branch_norm(y)
    return run


class Workspace:
    def __init__(self,model,*,selective=False):
        ensure()
        self.modules=[]
        self.norms=[]
        self.selective=selective
        buffers=[]
        for _,bank in model.iter_peers():
            for b in [bank.base,*bank.blocks]:
                kind=form(b)
                if kind=='norm_spectral':
                    if selective:
                        require('forward' not in vars(b) and type(b) is HeterogeneousPeerBranch,
                                'unwrapped spectral branches required')
                        self.norms.append(b)
                    continue
                require(b.use_int8 and '_get_weight' not in vars(b) and
                        'forward' not in vars(b),'requires unwrapped frozen int8 branches')
                require(kind in ('matrix_proj','slice','swiglu_expert','situ'),'unsupported branch')
                self.modules.append((b,kind))
                for key in (('weight',) if kind in ('slice','matrix_proj') else ('gate','up','down')):
                    q,s=getattr(b,key+'_q'),getattr(b,key+'_scale')
                    require(q.dtype==torch.int8 and q.ndim==2 and q.is_contiguous()
                            and s.shape==(q.shape[0],) and s.dtype==torch.float32 and s.is_contiguous()
                            and q.device.type==s.device.type=='cpu' and not s.requires_grad,
                            'unsupported quantization')
                    buffers.append((q,s))
        require(buffers,'no eligible matrices')
        self.lock=threading.Lock()
        self.expand=kernel()
        self.buf=torch.empty(max(q.numel() for q,s in buffers),dtype=torch.float32)
        self.bytes=self.buf.nbytes
        self.calls=0
        self.traffic=0
        from vincent.neural_fusion.vincent_native.alignment_and_compression import dequantize_int8_per_channel
        q,s=max(buffers,key=lambda b:b[0].numel())
        q,s=q[:32],s[:32]
        self.expand(q.numpy(),s.numpy(),self.buf[:q.numel()].view_as(q).numpy())
        require(torch.equal(self.buf[:q.numel()].view_as(q),dequantize_int8_per_channel(q,s)),
                'kernel mismatch')

    def mm(self,x,q,s,backward):
        require(not torch.is_grad_enabled() and x.dtype==torch.float32 and x.device.type=='cpu',
                'first-order CPU FP32 only')
        with self.lock:
            w=self.buf[:q.numel()].view_as(q)
            self.expand(q.numpy(),s.numpy(),w.numpy())
            self.calls+=1
            self.traffic+=w.nbytes
            if backward:
                return x.reshape(-1,x.shape[-1]).mm(w).view(*x.shape[:-1],q.shape[1])
            return F.linear(x,w)

    def branch(self,b,kind):
        def linear(x,key):
            return Product.apply(x,getattr(b,key+'_q'),getattr(b,key+'_scale'),self)
        def compute(x):
            v=b.in_bridge(x)
            if kind in ('matrix_proj','slice'):
                y=linear(v,'weight')
                if kind=='matrix_proj':
                    y=F.silu(y)
            else:
                g,u=linear(v,'gate'),linear(v,'up')
                def gate(a,c):
                    return situ(a,c) if kind=='situ' else F.silu(a)*c
                h=Replay.apply(gate,g,u) if self.selective else gate(g,u)
                y=linear(h,'down')
            return b.branch_scale*b.branch_norm(b.out_bridge(y))
        return compute

    @contextmanager
    def active(self):
        with ExitStack() as stack:
            for b in self.norms:
                stack.enter_context(replace(b,'forward',norm_replay(b)))
            for b,kind in self.modules:
                stack.enter_context(replace(b,'forward',self.branch(b,kind)))
            yield self
