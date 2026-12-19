"""Public synthetic tests only. Never load private native checkpoints here."""
import pytest
import torch
from torch import nn
from vincent.research.codex_adaptive.native_diagnostic import (
    DiagnosticRow,
    diagnose_bank_dispatch,
    run_private_diagnostic,
)


class PointwiseBank(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 3, bias=False)

    def forward(self, x):
        return self.linear(x)


class SequenceBank(PointwiseBank):
    def forward(self, x):
        return super().forward(x.cumsum(dim=1))


class Layer(nn.Module):
    def __init__(self, causal_bank=False):
        super().__init__()
        self.attn = nn.Linear(3, 3, bias=False)
        self.attn_norm = nn.Identity()
        self.moe_norm = nn.Identity()
        self.router = nn.Linear(3, 2, bias=False)
        self.top_k = 2
        self.peer_ids = ('fixture/a', 'fixture/b')
        self.peers = nn.ModuleList([
            SequenceBank() if causal_bank else PointwiseBank(), PointwiseBank()
        ])
        with torch.no_grad():
            self.router.weight.copy_(torch.tensor([[1., 0., 0.], [-1., 0., 0.]]))
            self.attn.weight.zero_()

    def forward(self, x):
        h = x + self.attn(self.attn_norm(x))
        z = self.moe_norm(h)
        p = self.router(z).softmax(-1)
        mixed = torch.zeros_like(z)
        for i, peer in enumerate(self.peers):
            mixed = mixed + p[..., i:i+1] * peer(z)
        return h + mixed


class Model(nn.Module):
    def __init__(self, causal_bank=False):
        super().__init__()
        self.embed = nn.Embedding(5, 3)
        self.layers = nn.ModuleList([Layer(causal_bank)])
        self.final_norm = nn.Identity()
        self.lm_head = nn.Linear(3, 5, bias=False)
        self.max_seq_len = 8
        self.vocab_size = 5
        with torch.no_grad():
            self.embed.weight.copy_(torch.tensor([
                [1., 0., 0.], [-1., 1., 0.], [1., 2., 1.],
                [-1., 0., 1.], [1., 1., 1.],
            ]))

    def forward(self, ids):
        h = self.embed(ids)
        for layer in self.layers:
            h = layer(h)
        return {"logits": self.lm_head(self.final_norm(h))}


def test_pointwise_dispatch_and_matched_substitution_preserve_parent():
    torch.manual_seed(7)
    model = Model().eval()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    rows = [DiagnosticRow(torch.tensor([[0, 1, 2]]), 0)]
    r = diagnose_bank_dispatch(model, rows, k=1, counterfactual_slots=[(0, 0), (0, 1)])
    assert r["native_forward_parity"] and r["token_dispatch_parity"]
    assert r["actual_model"] is False and not r["promotion_allowed"]
    assert r["optimizer_steps"] == 0 and r["parent_tensor_bytes_unchanged"]
    assert r["max_candidate_banks_per_token_per_layer"] == 1
    assert [x["candidate_assignments"] for x in r["banks"]] == [2, 1]
    assert sum(x["substitutions"] for x in r["counterfactuals"]) == 3
    assert r["active_coefficient_tokens_candidate"] < r["active_coefficient_tokens_baseline"]
    assert all(torch.equal(model.state_dict()[k], v) for k, v in before.items())


def test_sequence_dependent_dispatch_cannot_claim_parity():
    torch.manual_seed(7)
    model = Model(causal_bank=True).eval()
    rows = [DiagnosticRow(torch.tensor([[0, 1, 2]]), 0)]
    r = diagnose_bank_dispatch(model, rows, k=1, counterfactual_slots=[(0, 0)])
    assert r["native_forward_parity"]
    assert not r["token_dispatch_parity"]
    assert not r["valid_dispatch_evidence"]
    assert not r["counterfactuals_valid"]


def test_native_path_independently_blocks_public_and_non_native(monkeypatch):
    custody = lambda: "a" * 64
    rows = [DiagnosticRow(torch.tensor([[0, 1, 2]]), 0)]
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    with pytest.raises(RuntimeError, match="public runners"):
        run_private_diagnostic(lambda: None, rows, k=1, verify_parent_custody=custody,
                               expected_parent_identity="a" * 64)
    monkeypatch.delenv("GITHUB_ACTIONS")
    monkeypatch.delenv("VINCENT_CPU_PROFILE", raising=False)
    with pytest.raises(ValueError, match="native inventory"):
        run_private_diagnostic(lambda: Model().eval(), rows, k=1, verify_parent_custody=custody,
                               expected_parent_identity="a" * 64)
