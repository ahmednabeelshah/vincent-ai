"""Trainer-compatible adapter for the existing factored second-moment CPU optimizer.

This is an Adafactor-style, no-first-moment candidate. It is intentionally named
FactoredRMSAdapter here so the native receipt does not imply Adam first-moment
semantics that the underlying implementation does not provide.
"""
from __future__ import annotations

from typing import Iterable

import torch


class FactoredRMSAdapter:
    """Adapt FactoredAdamW to Vincent's bounded Trainer optimizer protocol."""

    def __init__(self, model, lr: float = 3e-4, *, storage: str = "ram", scratch=None):
        if storage != "ram":
            raise ValueError("factored_optimizer_requires_ram")
        if not (0.0 < float(lr) < 1.0):
            raise ValueError("invalid_learning_rate")
        from vincent.frontier_autonomy.cpu_engine import FactoredAdamW

        self.params = dict(model.named_parameters())
        self.lr = float(lr)
        self.inner = FactoredAdamW(
            list(self.params.values()),
            lr=self.lr,
            beta2=0.999,
            eps=1e-8,
            weight_decay=0.01,
        )
        self.max_state = sum(self._capacity(p) for p in self.params.values())

    @staticmethod
    def _capacity(parameter: torch.nn.Parameter) -> int:
        if parameter.ndim >= 2:
            rows = int(parameter.shape[0])
            columns = int(parameter.numel() // max(rows, 1))
            return (rows + columns) * 4
        return int(parameter.numel()) * 4

    @property
    def resident(self) -> int:
        return int(self.inner.state_bytes())

    def items(self):
        for name, parameter in self.params.items():
            state = self.inner.state.get(parameter, {})
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    yield f"factored.{name}.{key}", value

    def close(self) -> None:
        self.inner.state.clear()

    @torch.no_grad()
    def step(self, active: Iterable[str], *, audit: bool = False):
        names = list(active)
        before = {}
        for name in names:
            parameter = self.params[name]
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise RuntimeError("factored_optimizer_missing_or_nonfinite_gradient")
            if audit:
                before[name] = parameter.detach().clone()

        # Trainer clears all gradients before each update and enables gradients
        # only for the active partition, so the wrapped optimizer cannot update
        # an inactive parameter here.
        self.inner.step()
        changed = []
        for name in names:
            parameter = self.params[name]
            if audit:
                if not torch.equal(before[name], parameter):
                    changed.append(name)
            else:
                changed.append(name)
            if not torch.isfinite(parameter).all():
                raise RuntimeError("factored_optimizer_nonfinite_parameter")
            parameter.grad = None
        return changed
