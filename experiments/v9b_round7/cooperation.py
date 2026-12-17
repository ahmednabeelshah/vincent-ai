"""Token-local residual bank exchange; no cross-token or label access.
A zero output projection preserves the original mixture at initialization.
Modes share parameters; self is the parameter-matched non-cooperative control.
This is an experimental component, not wired into native V9B.
"""
import torch
from torch import nn

class BankExchange(nn.Module):
    def __init__(self, hidden, rank=8):
        super().__init__()
        if not 0 < rank <= hidden:
            raise ValueError("rank")
        self.down = nn.Linear(hidden, rank, bias=False)
        self.up = nn.Linear(rank, hidden, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, parts, gates, mode="cross"):
        # [..., banks, hidden], [..., banks]; arbitrary leading dimensions
        if mode not in ("cross", "self", "off") or parts.shape[:-1] != gates.shape or parts.shape[-2] < 2:
            raise ValueError("invalid bank layout")
        w = gates.unsqueeze(-1)
        base = (w * parts).sum(-2)
        if mode == "off":
            return base
        z = self.down(parts)
        total = (w * z).sum(-2, keepdim=True)
        # No division by near-zero probability, no renormalization of native gates.
        context = total - w * z if mode == "cross" else (1-w)*z
        correction = self.up((w * torch.tanh(z) * torch.tanh(context)).sum(-2))
        return base + correction

class Toy(nn.Module):
    """Fixed-length prompt with task and two operands; predicts one answer token."""
    def __init__(self, width=32):
        super().__init__()
        self.embedding = nn.Embedding(10, width)
        self.prompt = nn.Linear(3*width, width)
        self.banks = nn.ModuleList(nn.Sequential(nn.Linear(width,width),nn.Tanh()) for _ in range(4))
        self.router = nn.Linear(width,4)
        self.exchange = BankExchange(width,8)
        self.head = nn.Linear(width,7)

    def forward(self, x, mode):
        h = torch.tanh(self.prompt(self.embedding(x).flatten(1)))
        g = self.router(h).softmax(-1)
        parts = torch.stack([b(h) for b in self.banks],dim=-2)
        return self.head(h + self.exchange(parts,g,mode))
