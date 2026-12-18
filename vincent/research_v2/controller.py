"""Public fixture controller: soft differentiable training, physical inference halting."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F


class AdaptiveProgramController(nn.Module):
    def __init__(self, width=32, experts=4, classes=10, steps=4):
        super().__init__()
        if not (1 <= steps <= 8 and 2 <= experts <= 8 and width > 0 and classes > 1):
            raise ValueError("bounded controller configuration")
        self.steps = steps
        self.router = nn.Linear(width, experts)
        self.experts = nn.ModuleList([nn.Sequential(nn.Linear(width,width),nn.SiLU(),
                                                    nn.Linear(width,width)) for _ in range(experts)])
        self.memory = nn.GRUCell(width,width)
        self.halt = nn.Linear(width,1)
        self.output = nn.Linear(width,classes)

    def advance(self, x, h):
        probs = self.router(h).softmax(-1)
        weights, route = probs.max(-1)
        routed = torch.zeros_like(h)
        for i, expert in enumerate(self.experts):
            ids = (route == i).nonzero(as_tuple=True)[0]
            if ids.numel():
                routed = routed.index_copy(0, ids, expert(h[ids])*weights[ids,None])
        return self.memory(x+routed,h)

    def forward(self,x):
        if not self.training:
            return self.infer(x)
        # Differentiable expected depth; do not hard-exit while training the halt head.
        h = x
        survival = x.new_ones(x.shape[0])
        expected = torch.zeros_like(survival)
        mixture = torch.zeros_like(self.output(x))
        for t in range(self.steps):
            expected = expected + survival
            h = self.advance(x,h)
            prob = self.halt(h).sigmoid().squeeze(-1)
            weight = survival if t == self.steps-1 else survival*prob
            mixture = mixture + self.output(h).softmax(-1)*weight[:,None]
            survival = survival*(1-prob)
        return dict(log_probs=mixture.clamp_min(1e-12).log(),ponder=expected.mean(),
                    steps=torch.full_like(expected,self.steps),expert_calls=x.shape[0]*self.steps)

    @torch.inference_mode()
    def infer(self,x):
        active = torch.arange(x.shape[0],device=x.device)
        h = x
        final = torch.zeros_like(self.output(x))
        steps = x.new_zeros(x.shape[0])
        calls = 0
        for t in range(self.steps):
            if active.numel()==0:
                break
            h = self.advance(x[active],h)
            calls += active.numel()
            steps[active] += 1
            stop = self.halt(h).sigmoid().flatten() >= .5
            if t == self.steps-1:
                stop = torch.ones_like(stop)
            final[active[stop]] = self.output(h[stop]).log_softmax(-1)
            active,h = active[~stop],h[~stop]
        return dict(log_probs=final,ponder=steps.mean(),steps=steps,expert_calls=calls)
