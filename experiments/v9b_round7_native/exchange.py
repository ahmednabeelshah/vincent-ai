"""Opt-in native-shaped fixture adapter; preserves exact native aggregation order.
Not part of the private checkpoint engine or reference decoding.
"""
from contextlib import ExitStack
import torch
from torch import nn
from experiments.v9b_round7.cooperation import BankExchange

class NativeExchange(nn.Module):
    def __init__(self, parent, rank=8):
        super().__init__()
        if any(l.top_k!=l.num_peers or l.num_peers!=9 for l in parent.layers):
            raise ValueError("dense nine-bank layers required")
        self.parent=parent
        self.adapters=nn.ModuleList(BankExchange(parent.d_model,rank) for _ in parent.layers)

    def forward(self,x,labels=None,mode="off"):
        if mode not in ("off","self","cross"):
            raise ValueError("mode")
        if mode=="off":
            return self.parent(x,labels=labels)
        with ExitStack() as stack:
            for layer,adapter in zip(self.parent.layers,self.adapters):
                routes=[]
                parts=[[] for _ in layer.peers]
                def capture(dest):
                    def hook(module,args,out):
                        dest.append(out)
                    return hook
                stack.callback(layer.router.register_forward_hook(capture(routes)).remove)
                for p,dest in zip(layer.peers,parts):
                    stack.callback(p.register_forward_hook(capture(dest)).remove)
                def exchange(module,args,out,routes=routes,parts=parts,adapter=adapter):
                    if len(routes)!=1 or any(len(p)!=1 for p in parts):
                        raise ValueError("incomplete native bank trace")
                    h,aux,weights=out
                    g=routes[0].softmax(-1).unsqueeze(-1)
                    z=adapter.down(torch.stack([p[0] for p in parts],dim=-2))
                    total=(g*z).sum(-2,keepdim=True)
                    context=total-g*z if mode=="cross" else (1-g)*z
                    delta=adapter.up((g*torch.tanh(z)*torch.tanh(context)).sum(-2))
                    # Never recalculate the original weighted sum with a different order.
                    return h+delta,aux,weights
                stack.callback(layer.register_forward_hook(exchange).remove)
            return self.parent(x,labels=labels)
