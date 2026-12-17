"""One reusable aligned matrix. No Numba or compiler startup, no gradients through scales."""
from contextlib import contextmanager
import threading

import torch
from torch.nn import functional as F

from experiments.v9b_engine.workspace import Workspace, form
from experiments.v9b_engine.resources import require, MIB
from .engine import compatible, _available


class Stream(Workspace):
    """Reuse the reviewed first-order product and branch logic without selective replay."""
    def __init__(self,model,cache_bytes=0):
        self.modules,self.norms = [],[]
        self.selective = False
        self.lock = threading.Lock()
        self.calls = self.traffic = 0
        self.owner = threading.get_ident()
        self.stamps = {}
        maximum = 0
        for _,bank in model.iter_peers():
            for branch in (bank.base,*bank.blocks):
                kind = form(branch)
                if kind=='norm_spectral':
                    continue
                require(kind in ('matrix_proj','slice','situ','swiglu_expert') and branch.use_int8
                        and not {'forward','_get_weight'}.intersection(vars(branch)),
                        'unrecognized frozen branch')
                self.modules.append((branch,kind))
                keys = ('weight',) if kind in ('matrix_proj','slice') else ('gate','up','down')
                for key in keys:
                    q,s = getattr(branch,key+'_q'),getattr(branch,key+'_scale')
                    require(q.dtype==torch.int8 and q.ndim==2 and s.dtype==torch.float32
                            and q.device.type==s.device.type=='cpu' and not s.requires_grad
                            and s.shape==(q.size(0),) and q.is_contiguous() and s.is_contiguous()
                            and not q.is_inference() and not s.is_inference(),'weight layout')
                    self.stamps[id(q)] = (q._version,id(s),s._version)
                    maximum = max(maximum,q.numel())
        require(maximum and 12*maximum+512*MIB<_available(compatible()),'workspace headroom')
        self.buf = torch.empty(maximum,dtype=torch.float32,device='cpu')
        self.bytes = self.buf.nbytes
        self.checked = set()
        self.cache = {}
        self.hits = self.cached_bytes = 0
        self.limit = min(cache_bytes,max(0,_available(compatible())-3072*MIB))

    def mm(self,x,q,s,backward):
        require(threading.get_ident()==self.owner and not torch.is_grad_enabled()
                and x.dtype==torch.float32 and x.device.type=='cpu'
                and self.stamps.get(id(q))==(q._version,id(s),s._version),'unsafe workspace')
        with self.lock:
            if id(q) in self.cache:
                w = self.cache[id(q)]
                self.hits += 1
                if backward:
                    return x.reshape(-1,x.shape[-1]).mm(w).view(*x.shape[:-1],q.shape[1])
                return F.linear(x,w)
            w = self.buf[:q.numel()].view_as(q)
            torch.mul(q,s[:,None],out=w)
            if id(q) not in self.checked:
                require(torch.equal(w.view(torch.int32),(q.float()*s[:,None]).view(torch.int32)),
                        'row scaling drift')
                self.checked.add(id(q))
                if w.nbytes >= 4*MIB and self.cached_bytes+w.nbytes <= self.limit:
                    self.cache[id(q)] = w.clone()
                    self.cached_bytes += w.nbytes
            self.calls += 1
            self.traffic += w.nbytes
            if backward:
                return x.reshape(-1,x.shape[-1]).mm(w).view(*x.shape[:-1],q.shape[1])
            return F.linear(x,w)


@contextmanager
def streaming(engine, *, uncut=False, cache_bytes=0):
    """Experimental training scope. Restore the native objective and branch descriptors on exit."""
    engine.check()
    require(engine.plan.mode=='experimental' and engine.plan.kernel=='torch'
            and not engine.plan.cache_bytes and engine.model.training,'isolated study only')
    from experiments.v9b_engine.remat import replace
    require(type(cache_bytes) is int and 0<=cache_bytes<=512*MIB,'stream cache cap')
    stream = Stream(engine.model,cache_bytes)
    with stream.active(),replace(engine,'_uncut',uncut):
        yield stream
