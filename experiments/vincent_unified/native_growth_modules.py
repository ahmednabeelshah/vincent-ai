"""Function-preserving trainable overlays for disposable Vincent native graphs."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .growth_architecture import spec, parameter_count


class FeedForwardWidth(nn.Module):
    def __init__(self, width, channels):
        super().__init__()
        self.down=nn.Linear(width,channels,bias=False)
        self.up=nn.Linear(channels,width,bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self,x):
        return x+self.up(F.silu(self.down(x)))


class TransformerDepth(nn.Module):
    """Causal attention and feed-forward sublayer, initially exact identity."""
    def __init__(self,width,heads):
        super().__init__()
        self.width,self.heads=width,heads
        self.qkv=nn.Linear(width,3*width,bias=False)
        self.out=nn.Linear(width,width,bias=False)
        self.down=nn.Linear(width,2*width,bias=False)
        self.up=nn.Linear(2*width,width,bias=False)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.up.weight)

    def forward(self,x):
        b,t,d=x.shape
        z=F.layer_norm(x,(d,))
        q,k,v=self.qkv(z).chunk(3,dim=-1)
        def split(a):
            return a.reshape(b,t,self.heads,d//self.heads).transpose(1,2)
        a=F.scaled_dot_product_attention(split(q),split(k),split(v),
                                         dropout_p=0.,is_causal=True)
        x=x+self.out(a.transpose(1,2).reshape(b,t,d))
        return x+self.up(F.silu(self.down(F.layer_norm(x,(d,)))))


class RoutedExperts(nn.Module):
    """New native experts with independent softmax router, no existing peer changes."""
    def __init__(self,width,count):
        super().__init__()
        self.router=nn.Linear(width,count,bias=False)
        self.experts=nn.ModuleList(FeedForwardWidth(width,width) for _ in range(count))

    def forward(self,x):
        gates=self.router(x).softmax(dim=-1)
        delta=torch.zeros_like(x)
        for i,e in enumerate(self.experts):
            # Compute branch delta directly (no rounding from (x+delta)-x).
            delta=delta+gates[...,i:i+1]*e.up(F.silu(e.down(x)))
        return x+delta


def build(growth,arch):
    g=spec(growth,arch)
    d,h,n=arch["width"],arch["heads"],g["size"]
    if g["kind"] in ("readout","width"):
        branch=FeedForwardWidth(d,n)
    elif g["kind"]=="depth":
        branch=nn.Sequential(*(TransformerDepth(d,h) for _ in range(n)))
    else:
        branch=RoutedExperts(d,n)
    if sum(p.numel() for p in branch.parameters())!=parameter_count(g,arch):
        raise ValueError("growth parameter inventory mismatch")
    if list(branch.buffers()):
        raise ValueError("growth creates untracked buffers")
    return branch


def attach(model, growth, arch, serial):
    g=spec(growth,arch)
    if (model.d_model,model.num_heads,len(model.layers))!=(arch["width"],arch["heads"],arch["layers"]):
        raise ValueError("growth model shape mismatch")
    # Register at the root, after all existing modules. This preserves parent
    # parameter names/order and lets existing scoped snapshot reference them.
    name=f"unified_growth_{g['kind']}_{g['layer']+1}_{g['size']}_{serial}"
    if hasattr(model,name):
        raise ValueError("duplicate growth module")
    branch=build(g,arch)
    ref=next(model.parameters())
    if ref.device.type!="cpu" or ref.dtype!=torch.float32:
        raise ValueError("growth requires native FP32 CPU")
    branch=branch.to(device=ref.device,dtype=ref.dtype)
    model.add_module(name,branch)
    if g["kind"]=="readout":
        handle=model.lm_head.register_forward_pre_hook(lambda mod,args:(branch(args[0]),))
    else:
        def after(mod,args,output):
            h,aux,routing=output
            return branch(h),aux,routing
        handle=model.layers[g["layer"]].register_forward_hook(after)
    return name,branch,handle
