"""Experimental full-prefix decoding only. Same dense layers, no KV or output reuse."""
from contextlib import contextmanager
import threading
import torch
from torch.nn import functional as F
from experiments.v9b_engine.resources import require
from experiments.v9b_engine.workload import tensors,digest
from .engine import Engine
from .kernel import compiled
from .stream import Stream


def seal(m,tok):
    # state_dict alone omits the nonpersistent rotary tables.
    return digest([tensors(m.named_parameters()),tensors(m.named_buffers()),m.config,tok.sha256()])


class _OneMatrix(Stream):
    def mm(self,x,q,s,backward):
        require(threading.get_ident()==self.owner and torch.is_inference_mode_enabled()
                and not backward and x.device.type=='cpu' and x.dtype==torch.float32
                and self.stamps.get(id(q))==(q._version,id(s),s._version),'unsafe SIMD call')
        with self.lock:
            w = self.kernel(q,s)
            if id(q) not in self.checked:
                require(torch.equal(w.view(torch.int32),(q.float()*s[:,None]).view(torch.int32)),
                        'invalid FP32 words')
                self.checked.add(id(q))
            self.calls += 1
            return F.linear(x,w)


@contextmanager
def scope(engine,backend,report):
    engine.check()
    m = engine.model
    require(type(engine) is Engine and engine.plan.mode=='experimental' and
            not engine.plan.cache_bytes and engine.plan.kernel=='torch' and not m.training and
            all(not p.requires_grad for p in m.parameters()) and backend in ('torch','simd'),
            'frozen experimental arm required')
    report.update(backend=backend,compile_s=0.,lanes=None)
    if backend=='torch':
        slab = Stream(m)
        with slab.active(),torch.inference_mode():
            yield
    else:
        slab = _OneMatrix(m)
        size = slab.buf.numel()
        del slab.buf
        with compiled(scratch_elements=size) as (kernel,lanes,elapsed):
            report.update(compile_s=elapsed,lanes=lanes)
            slab.kernel = kernel
            with slab.active(),torch.inference_mode():
                yield
    require(len(slab.checked)==len(slab.stamps),'incomplete matrix proof')
    report.update(verified=len(slab.checked),calls=slab.calls,scratch=slab.bytes)
