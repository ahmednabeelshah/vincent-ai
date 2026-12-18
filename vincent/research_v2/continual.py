"""Gemini-inspired bounded schedule and answer-only distillation primitives.

Actual native optimizer/storage/admission remain authoritative. No training entrypoint
for an actual model, no duplicate implementation of segmented state custody.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from torch.nn import functional as F
from vincent.factory.contracts import require


@dataclass(frozen=True)
class ConsolidationSchedule:
    steps: int
    minimum_consolidation: int = 8
    plasticity_fraction: float = .68

    def __post_init__(self):
        require(type(self.steps) is int and type(self.minimum_consolidation) is int
                and 1 <= self.minimum_consolidation < self.steps <= 240, "minimum consolidation impossible")
        require(math.isfinite(self.plasticity_fraction) and .2 <= self.plasticity_fraction <= .9,
                "plasticity fraction")

    @property
    def boundary(self):
        return min(self.steps-self.minimum_consolidation,max(1,round(self.steps*self.plasticity_fraction)))

    def weights(self,step):
        require(type(step) is int and 0 <= step < self.steps, "step")
        if step < self.boundary:
            scale = .45+.55*.5*(1+math.cos(math.pi*step/self.boundary))
            return dict(phase="plasticity",backbone_lr=.52*scale,extension_lr=2*scale,
                        target=1.4,replay=.5,kl=.95,margin=.25)
        return dict(phase="consolidation",backbone_lr=.22,extension_lr=.65,
                    target=.35,replay=1.2,kl=2.4,margin=1.5)


def answer_replay_losses(student,teacher,labels,temp=2.):
    """Causal answer positions only; no padding/background KL or empty-label fallback."""
    require(math.isfinite(temp) and temp>0, "temperature")
    require(student.shape==teacher.shape and student.ndim==3 and student.shape[-1]>1
            and labels.shape==student.shape[:2], "shape")
    mask=labels[:,1:].ne(-100)
    require(bool(mask.any()), "no replay answer supervision")
    s=student[:,:-1][mask]
    t=teacher.detach()[:,:-1][mask]
    require(bool(torch.isfinite(s).all() and torch.isfinite(t).all()), "nonfinite replay")
    kl=F.kl_div(F.log_softmax(s/temp,-1),F.softmax(t/temp,-1),reduction="batchmean")*temp**2
    top=t.argmax(-1,keepdim=True)
    winner=F.one_hot(top.squeeze(-1),t.shape[-1]).bool()
    def margin(z):
        return z.gather(-1,top).squeeze(-1)-z.masked_fill(winner,float("-inf")).amax(-1)
    deficit=F.relu(margin(t)-margin(s))
    return kl, deficit.mean()+.5*deficit.square().mean()


def retention_review(before,after,consolidation_steps,minimum=8):
    """No old correct item may be lost; merely a public follow-up recommendation."""
    require(len(before)==len(after)>0 and all(type(x) is bool for x in (*before,*after)), "binary retention flags")
    lost=sum(a and not b for a,b in zip(before,after))
    return dict(lost=lost,observed_delta=(sum(after)-sum(before))/len(before),
                followup_allowed=lost==0 and consolidation_steps>=minimum,
                actual_admitted=False,auto_promoted=False)
