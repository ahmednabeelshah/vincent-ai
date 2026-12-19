"""Measurement only. Reassociate two adjacent linear maps with trainable bridges.

Same real-number product. Rounding, routing decisions and AdamW updates may
change. Never selected by Policy or accepted as an exact engine.
"""
import torch
from torch.nn import functional as F

from .workspace import Workspace,Product,situ
from .resources import require


class RightProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,q,s,slab):
        ctx.save_for_backward(q,s)
        ctx.slab=slab
        return slab.mm(x,q,s,True)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx,dy):
        q,s=ctx.saved_tensors
        return ctx.slab.mm(dy,q,s,False),None,None,None


class Composed(Workspace):
    def branch(self,b,kind):
        require(b.in_bridge.bias is None and b.out_bridge.bias is None,'linear maps only')
        def incoming(key):
            # [width,out] = [width,in] @ [in,out]. Re-evaluate every update.
            return Product.apply(b.in_bridge.weight.T,getattr(b,key+'_q'),
                                 getattr(b,key+'_scale'),self).T

        def forward(x):
            if kind in ('slice','matrix_proj'):
                y=F.linear(x,incoming('weight'))
                out=b.out_bridge(F.silu(y) if kind=='matrix_proj' else y)
            else:
                g=F.linear(x,incoming('gate'))
                u=F.linear(x,incoming('up'))
                y=situ(g,u) if kind=='situ' else F.silu(g)*u
                down=RightProduct.apply(b.out_bridge.weight,b.down_q,b.down_scale,self)
                out=F.linear(y,down)
            return b.branch_scale*b.branch_norm(out)
        return forward
