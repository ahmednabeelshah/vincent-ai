"""First-order gradient storage policies for the dense native Vincent graph."""
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import weakref
import torch
from .resources import require


@contextmanager
def replace(obj, name, value):
    saved=vars(obj).get(name)
    existed=name in vars(obj)
    setattr(obj,name,value)
    try:
        yield
    finally:
        if existed:
            setattr(obj,name,saved)
        else:
            delattr(obj,name)


@dataclass
class FrozenMatrix:
    module: object
    key: str
    getter: object
    q: torch.Tensor
    scale: torch.Tensor
    versions: tuple
    shape: tuple
    stride: tuple

    def restore(self):
        require(self.q is getattr(self.module,self.key+'_q') and
                self.scale is getattr(self.module,self.key+'_scale') and
                self.versions==(self.q._version,self.scale._version),'source changed during backward')
        w=self.getter(self.key,torch.float32)
        return w.as_strided(self.shape,self.stride)


class WeightTape:
    """Replace only exact aliases of a frozen decoded matrix with its recipe.

    No matching by shape alone. The weak owner must still be alive when a view
    is saved, so allocator reuse cannot misidentify an unrelated activation.
    """
    def __init__(self):
        self.decoded={}
        self.count=self.bytes=self.regenerated=0

    def wrap(self,module,get):
        def load(key,dtype):
            w=get(key,dtype)
            if torch.is_grad_enabled() and w.ndim==2 and w.dtype==torch.float32:
                q=getattr(module,key+'_q')
                s=getattr(module,key+'_scale')
                require(not w.requires_grad and not s.requires_grad and q.dtype==torch.int8
                        and w.is_contiguous() and w.storage_offset()==0 and w.shape==q.shape,
                        'unsupported frozen matrix')
                self.decoded[w.data_ptr()]=(weakref.ref(w),module,key,get,q,s)
            return w
        return load

    def pack(self,t):
        entry=self.decoded.get(t.data_ptr()) if t.ndim==2 else None
        if entry:
            owner,module,key,get,q,s=entry
            w=owner()
            if (w is not None and (t is w or t._base is w)
                    and t.numel()==q.numel() and t.storage_offset()==0):
                self.count+=1
                self.bytes+=t.nbytes
                return FrozenMatrix(module,key,get,q,s,(q._version,s._version),tuple(t.shape),t.stride())
        # Saved tensor hooks bypass PyTorch's version checks. Reinstate them.
        return t.detach(),t._version

    def unpack(self,item):
        if isinstance(item,FrozenMatrix):
            self.regenerated+=1
            return item.restore()
        t,version=item
        require(t._version==version,'saved tensor modified')
        return t

    @contextmanager
    def active(self,model):
        with ExitStack() as stack:
            for mod in model.modules():
                if getattr(mod,'use_int8',False) and hasattr(mod,'_get_weight'):
                    stack.enter_context(replace(mod,'_get_weight',self.wrap(mod,mod._get_weight)))
            with torch.autograd.graph.saved_tensors_hooks(self.pack,self.unpack):
                yield self
        self.decoded.clear()


class LayerCut(torch.autograd.Function):
    """Exact layer boundary. Rebuild one native VJP before applying any updates."""
    @staticmethod
    def forward(ctx,call,x,*params):
        ctx.call=call
        ctx.save_for_backward(x,*params)
        output,aux,routes=call(x)
        return output,aux,routes

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx,dy,da,_):
        x,*params=ctx.saved_tensors
        with torch.enable_grad():
            local=x.detach().requires_grad_(True)
            y,a,_=ctx.call(local)
            terms=[(y,dy),(a,da)] if a.requires_grad else [(y,dy)]
            grads=torch.autograd.grad([t for t,_ in terms],(local,*params),
                                      [g for _,g in terms],allow_unused=False)
        return (None,*grads)


@contextmanager
def cut_layers(model,indices):
    """Dense deterministic V9B layers only. No dropout or mutable normalization."""
    with ExitStack() as stack:
        for index in indices:
            layer=model.layers[index]
            require(layer.top_k==layer.num_peers and layer.num_peers>1,'dense native route required')
            params=tuple(p for p in layer.parameters() if p.requires_grad)
            def cut(x,*,omit_peer=None,fn=layer.forward,weights=params):
                require(omit_peer is None,'no omissions in training')
                if not torch.is_grad_enabled() or (not weights and not x.requires_grad):
                    return fn(x)
                return LayerCut.apply(fn,x,*weights)
            stack.enter_context(replace(layer,'forward',cut))
        yield
