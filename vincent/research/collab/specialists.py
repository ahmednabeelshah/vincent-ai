"""Specialist -> generalist distillation and FedAvg-style trunk sharing between specialists.

Specialist->generalist (multi-teacher KD, reusing `algos.multi_teacher_kd_loss` with label-agreement weights, the
variant that worked in docs/RESULTS.md E5):
    w_i,t = softmax_i(-CE_i,t(gold) / tau),  P_t = sum_i w_i,t softmax(z_i,t / T)
    L_G   = T^2 KL(P_t || softmax(z_G,t / T)) + ce_weight * CE_G,t
  offline: specialists trained to completion, frozen, then the generalist is distilled.
  online:  specialists (CE on their own op) and the generalist (KD from the *current* specialists) train in the same
           steps; same total compute as offline.

Expert knowledge sharing (`TrunkAverager`): K specialists with identical architecture; parameters split into a shared
trunk (everything except `private` prefixes, default final norm + LM head) and private heads. Every `period` local
steps the trunks are replaced by their average (FedAvg, McMahan et al. 2017, equal client weights):
    theta_trunk^k <- (1/K) sum_j theta_trunk^j      for all k
  Optimiser moments stay local (as in FedAvg with stateful clients). period=1 ~ hard parameter sharing of the trunk
  with per-task heads; period=inf = independent specialists.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn

from vincent.training import algos

PRIVATE = ("nf.", "head.")


def kd_generalist_loss(teachers: Sequence[nn.Module], student: nn.Module, ids, mask, T: float = 1.0, tau: float = 0.3,
                       ce_weight: float = 1.0) -> torch.Tensor:
    with torch.no_grad():
        tl = [t(ids)[:, :-1] for t in teachers]
    sl = student(ids)[:, :-1]
    return algos.multi_teacher_kd_loss(sl, tl, mask[:, 1:], ids[:, 1:], T=T, mode="ce", tau=tau, ce_weight=ce_weight)


def trunk_names(model: nn.Module, private: Tuple[str, ...] = PRIVATE) -> List[str]:
    return [n for n, _ in model.named_parameters() if not n.startswith(private)]


class TrunkAverager:
    """Call `maybe(step)` after each optimiser step; averages shared trunks every `period` steps."""

    def __init__(self, models: Sequence[nn.Module], period: int, private: Tuple[str, ...] = PRIVATE):
        self.models, self.period = list(models), period
        self.names = trunk_names(self.models[0], private)
        self.rounds = 0

    @torch.no_grad()
    def average(self) -> None:
        ps = [dict(m.named_parameters()) for m in self.models]
        for n in self.names:
            avg = torch.stack([p[n] for p in ps]).mean(0)
            for p in ps:
                p[n].copy_(avg)
        self.rounds += 1

    def maybe(self, step: int) -> None:
        if self.period > 0 and (step + 1) % self.period == 0:
            self.average()

    def divergence(self) -> float:
        """Mean L2 distance of each trunk to the trunk centroid (0 right after averaging)."""
        ps = [dict(m.named_parameters()) for m in self.models]
        d = 0.0
        for p in ps:
            d += sum(float(((p[n] - torch.stack([q[n] for q in ps]).mean(0)) ** 2).sum()) for n in self.names) ** 0.5
        return d / len(ps)


def routed_batches(batch_fns: Dict[str, Callable], ops: Sequence[str]) -> Callable[[int], Tuple[torch.Tensor, torch.Tensor]]:
    """Mixed batch = concat of one per-op batch (equal parts), padded to a common length."""
    def f(step):
        parts = [batch_fns[o](step) for o in ops]
        L = max(i.shape[1] for i, _ in parts)
        pad = lambda t: torch.nn.functional.pad(t, (0, L - t.shape[1]))  # noqa: E731
        return torch.cat([pad(i) for i, _ in parts]), torch.cat([pad(m) for _, m in parts])
    return f
