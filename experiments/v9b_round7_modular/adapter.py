"""Frozen-parent, parameter-matched compositional adapters. Public fixture only."""
import torch
from torch import nn
class Modular(nn.Module):
    def __init__(self,parent,mode,rank=8):
        super().__init__()
        if mode not in ("monolithic","parallel","sequential"):raise ValueError("mode")
        self.parent=parent.eval().requires_grad_(False)
        self.mode=mode
        d=parent.d_model
        self.down=nn.ModuleList(nn.Linear(d,rank,bias=False) for _ in range(2))
        self.up=nn.ModuleList(nn.Linear(rank,d,bias=False) for _ in range(2))
        self.router=nn.Linear(d,2,bias=False)
        for p in self.up:nn.init.zeros_(p.weight)
    def transform(self,h):
        gates=self.router(h).softmax(-1)
        def delta(i,v):return self.up[i](torch.tanh(self.down[i](v)))
        if self.mode=="monolithic":
            g=1+(gates[...,0:1]-gates[...,1:2])*.5
            return h+g*(delta(0,h)+delta(1,h))
        if self.mode=="parallel":
            return h+2*gates[...,0:1]*delta(0,h)+2*gates[...,1:2]*delta(1,h)
        a=h+2*gates[...,0:1]*delta(0,h)
        return a+2*gates[...,1:2]*delta(1,a)
    def forward(self,x,labels=None):
        self.parent.eval()
        def hook(_,args):
            if len(args)!=1:raise ValueError("head arguments")
            return (self.transform(args[0]),)
        handle=self.parent.lm_head.register_forward_pre_hook(hook)
        try:return self.parent(x,labels=labels)
        finally:handle.remove()
    def trainable(self):
        return [p for p in self.parameters() if p.requires_grad]
