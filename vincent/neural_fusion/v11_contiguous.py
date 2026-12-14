"""V11 experimental frozen contiguous source path, not a deployed model.

A source's embedding, position, attention, FFN and normalization remain in
their own coordinate system. Only an adapter and the student's own decoder
are trained. The source answer head is not copied. Source data and token
mapping are explicit; this prototype assumes identical synthetic token IDs.
"""
from __future__ import annotations
import copy
import contextlib
import torch
from torch import nn


class FrozenSourcePath(nn.Module):
    def __init__(self, source):
        super().__init__()
        for name in ("emb", "n1", "attn", "n2", "ffn", "nf"):
            setattr(self, name, copy.deepcopy(getattr(source, name)))
        self.register_buffer("pos", source.pos.detach().clone())
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, x):
        h = self.emb(x) + self.pos
        a = self.n1(h)
        h = h + self.attn(a, a, a, need_weights=False)[0]
        return self.nf(h + self.ffn(self.n2(h)))


class ContiguousFusion(nn.Module):
    """Parallel source path; student head remains the only output decoder."""
    def __init__(self, student, source, *, gain=1.0):
        super().__init__()
        self.student = copy.deepcopy(student)
        self.source_path = FrozenSourcePath(source)
        self.bridge = nn.Linear(source.emb.embedding_dim, student.emb.embedding_dim, bias=False)
        self.gain = nn.Parameter(torch.tensor(float(gain)))
        self.enabled = True

    def forward(self, x, return_hidden=False):
        h = self.student.residual_mid(x)
        h = h + self.student.ffn(self.student.n2(h))
        if self.enabled:
            h = h + self.gain * self.bridge(self.source_path(x))
        logits = self.student.head(self.student.nf(h[:, 0]))
        return (logits, h) if return_hidden else logits

    @contextlib.contextmanager
    def without_source(self):
        old = self.enabled
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = old
