"""Scoped GPU offload for Vincent PyTorch graphs; CPU tensors and non-GEMM ops remain CPU.

No global monkey patch, checkpoint mutation, or implicit CPU fallback for selected ops.
Run under a compatible native Python/PyTorch runtime only.
"""
import math
import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode
from vk_backend import torch_matmul

class VincentVulkanMode(TorchFunctionMode):
    def __init__(self, backend):
        super().__init__()
        self.backend=backend
        self.linear_calls=0
        self.attention_calls=0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs=kwargs or {}
        if func is F.linear:
            if kwargs.keys()-{"input","weight","bias"} or len(args)>3:
                raise ValueError("Unsupported linear arguments")
            x=args[0] if args else kwargs["input"]
            w=args[1] if len(args)>1 else kwargs["weight"]
            bias=args[2] if len(args)>2 else kwargs.get("bias")
            if x.ndim<1 or w.ndim!=2 or x.shape[-1]!=w.shape[-1]:
                raise ValueError("Unsupported linear shapes")
            rows=x.reshape(-1,x.shape[-1])
            y=torch_matmul(self.backend,rows,w.t()).reshape(*x.shape[:-1],w.shape[0])
            self.linear_calls+=1
            return y if bias is None else y+bias
        if func is F.scaled_dot_product_attention:
            if len(args)!=3 or kwargs.keys()-{"is_causal","dropout_p","attn_mask","scale","enable_gqa"}:
                raise ValueError("Unsupported attention signature")
            q,k,v=args
            if (q.ndim!=4 or k.ndim!=4 or v.ndim!=4 or q.shape[:2]!=k.shape[:2]
                or k.shape[:2]!=v.shape[:2] or q.shape[-1]!=k.shape[-1]
                or k.shape[-2]!=v.shape[-2] or kwargs.get("dropout_p",0)!=0
                or kwargs.get("attn_mask") is not None or kwargs.get("enable_gqa",False)):
                raise ValueError("Unsupported attention shape/options")
            scale=kwargs.get("scale")
            scale=1/math.sqrt(q.shape[-1]) if scale is None else scale
            mask=None
            if kwargs.get("is_causal",False):
                mask=torch.ones(q.shape[-2],k.shape[-2],dtype=torch.bool,device=q.device).triu(1)
            batches=[]
            for i in range(q.shape[0]):
                heads=[]
                for h in range(q.shape[1]):
                    scores=torch_matmul(self.backend,q[i,h],k[i,h].t())*scale
                    if mask is not None:
                        scores=scores.masked_fill(mask,float("-inf"))
                    heads.append(torch_matmul(self.backend,scores.softmax(-1),v[i,h]))
                batches.append(torch.stack(heads))
            self.attention_calls+=1
            return torch.stack(batches)
        return func(*args,**kwargs)
