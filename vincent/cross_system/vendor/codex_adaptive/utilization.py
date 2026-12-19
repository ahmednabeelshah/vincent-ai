# Vendored actual implementation. Source: vincent/research/codex_adaptive/utilization.py @ research/codex-adaptive-neural-intelligence (e15b41879a89d73a1938bf409f67b4f3b696b835).
# Original SHA-256: bea1e1357dd5dbb69ef0cd09cab8009900fc660d2fbc5da25100c31ec7f2cae6. Import rewrites: none.
"""Read-only parameter/gradient diagnostics. No assumption that nonzero weights imply use."""
from __future__ import annotations
from contextlib import contextmanager
import torch


def parameter_inventory(model: torch.nn.Module) -> dict:
    params = list(model.parameters())  # PyTorch deduplicates shared parameters.
    buffers = list(model.buffers())
    return {
        "parameter_count": sum(p.numel() for p in params),
        "trainable_count": sum(p.numel() for p in params if p.requires_grad),
        "parameter_bytes": sum(p.numel() * p.element_size() for p in params),
        "buffer_bytes": sum(b.numel() * b.element_size() for b in buffers),
        "grad_present_count": sum(p.numel() for p in params if p.grad is not None),
        "grad_nonzero_count": sum(int(torch.count_nonzero(p.grad).item()) for p in params
                                  if p.grad is not None and not p.grad.is_sparse),
        "sparse_grad_parameter_count": sum(p.numel() for p in params
                                           if p.grad is not None and p.grad.is_sparse),
    }


class ExecutionInventory:
    """Track observed module invocations, not FLOPs or mathematical utilization.

    Leaf modules with direct parameters can be observed through forward hooks.
    Functional use of a parameter outside a module call is NOT observable here.
    A bank call counts its registered parameters, including unused subcomponents;
    bank counts are an upper bound on executed parameters, not effective capacity.
    """
    def __init__(self, model: torch.nn.Module, banks: dict[str, torch.nn.Module]):
        self.model = model
        self.banks = dict(banks)
        if len({id(b) for b in self.banks.values()}) != len(self.banks):
            raise ValueError("bank module aliases must be grouped explicitly")
        model_ids = {id(m) for m in model.modules()}
        if any(id(b) not in model_ids for b in self.banks.values()):
            raise ValueError("bank must belong to model")
        self._handles = []
        self._seen = set()
        self._calls = {name: 0 for name in banks}

    def _bank_hook(self, name):
        def hook(module, args, output):
            del module, args, output
            self._calls[name] += 1
        return hook

    def _leaf_hook(self, module, args, output):
        del args, output
        self._seen.update(id(p) for p in module.parameters(recurse=False))

    @contextmanager
    def observe(self):
        if self._handles:
            raise RuntimeError("observer already active")
        self._seen.clear()
        self._calls = dict.fromkeys(self.banks, 0)
        try:
            for m in self.model.modules():
                if any(True for _ in m.parameters(recurse=False)):
                    self._handles.append(m.register_forward_hook(self._leaf_hook))
            for n, b in self.banks.items():
                self._handles.append(b.register_forward_hook(self._bank_hook(n)))
            yield self
        finally:
            for h in self._handles:
                h.remove()
            self._handles.clear()

    def report(self):
        params = {id(p): p.numel() for p in self.model.parameters()}
        called_bank = {id(p) for n, b in self.banks.items() if self._calls[n]
                       for p in b.parameters()}
        return {
            "module_observed_parameter_count": sum(params[i] for i in self._seen),
            "module_unobserved_parameter_count": sum(v for i, v in params.items()
                                                    if i not in self._seen),
            "called_bank_parameter_upper_bound": sum(params[i] for i in called_bank),
            "bank_calls": dict(self._calls),
            "scope": "module_call_observation_not_effective_capacity",
        }
