"""Reusable Cognitive Architecture Library — genuinely trainable neural mechanisms.

Strictly distinguishes:
1. Genuinely trainable neural modules (nn.Module subclasses with learnable
   parameters, nonzero gradient flow, and zero-initialized residual projections
   so attaching them preserves parent behavior at step 0).
2. Deterministic software utilities (non-trainable helpers explicitly labeled
   `IS_TRAINABLE_NEURAL = False`).

SCIENTIFIC GUARD: Implementing or attaching any cognitive module NEVER implies
that intelligence has improved. Improvement requires matched-control, held-out,
retention-checked empirical verification.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .contracts import require


class CognitiveModuleBase(nn.Module):
    """Base contract for all genuinely trainable cognitive mechanisms."""

    IS_TRAINABLE_NEURAL: bool = True
    MECHANISM_KIND: str = "base"
    CLAIMS_INTELLIGENCE_IMPROVEMENT: bool = False

    def __init__(self, d_model: int) -> None:
        super().__init__()
        require(isinstance(d_model, int) and d_model >= 4, "d_model must be int >= 4")
        self.d_model = d_model

    def parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def resource_estimate(self, batch_size: int = 2, seq_len: int = 64) -> Dict[str, Any]:
        params = self.parameter_count()
        return {
            "mechanism": self.MECHANISM_KIND,
            "is_trainable_neural": self.IS_TRAINABLE_NEURAL,
            "parameters": params,
            "fp32_param_bytes": params * 4,
            "adamw_state_bytes": params * 12,
            "approx_flops_per_token": 2 * params,
            "approx_step_flops": 6 * params * batch_size * seq_len,
            "claims_intelligence_improvement": False,
        }

    def scientific_control(self) -> nn.Module:
        """Return a matched-parameter non-structured residual control for ablation."""
        rank = max(4, self.parameter_count() // max(2 * self.d_model, 1))
        return MatchedResidualControl(self.d_model, rank=rank)


class MatchedResidualControl(nn.Module):
    """Parameter-matched featureless residual MLP control for scientific comparison."""

    IS_TRAINABLE_NEURAL: bool = True
    MECHANISM_KIND: str = "matched_residual_control"

    def __init__(self, d_model: int, rank: int = 16) -> None:
        super().__init__()
        self.d_model = d_model
        self.rank = max(2, int(rank))
        self.down = nn.Linear(d_model, self.rank, bias=False)
        self.up = nn.Linear(self.rank, d_model, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        return h + self.up(F.silu(self.down(h))), {"control": True}


class WorkingMemoryModule(CognitiveModuleBase):
    """1. Trainable gated recurrent working-memory buffer over token sequences."""

    MECHANISM_KIND = "working_memory"

    def __init__(self, d_model: int, state_dim: int = 32) -> None:
        super().__init__(d_model)
        self.state_dim = min(d_model, max(4, int(state_dim)))
        self.in_proj = nn.Linear(d_model, self.state_dim, bias=False)
        self.cell = nn.GRUCell(self.state_dim, self.state_dim)
        self.out_proj = nn.Linear(self.state_dim, d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        bsz, seqlen, _ = h.shape
        x = self.in_proj(h)
        state = x.new_zeros(bsz, self.state_dim)
        outs: List[torch.Tensor] = []
        for t in range(seqlen):
            state = self.cell(x[:, t, :], state)
            outs.append(state)
        seq_states = torch.stack(outs, dim=1)
        return h + self.out_proj(seq_states), {"final_state_norm": float(state.detach().norm().item())}


class LongTermContextualMemory(CognitiveModuleBase):
    """2. Dual-timescale fast/slow slot memory with learned write gates and occupancy."""

    MECHANISM_KIND = "long_term_contextual_memory"

    def __init__(self, d_model: int, rank: int = 24, slots: int = 6) -> None:
        super().__init__(d_model)
        self.rank = min(d_model, max(4, int(rank)))
        self.slots = max(2, int(slots))
        self.in_proj = nn.Linear(d_model, self.rank, bias=False)
        self.slot_keys = nn.Parameter(torch.randn(self.slots, self.rank) * 0.1)
        self.write_q = nn.Linear(self.rank, self.rank, bias=False)
        self.write_gate = nn.Linear(self.rank, 1)
        self.read_q = nn.Linear(self.rank, self.rank, bias=False)
        self.read_k = nn.Linear(self.rank, self.rank, bias=False)
        self.out_proj = nn.Linear(self.rank, d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        bsz, seqlen, _ = h.shape
        ev = self.in_proj(h)
        fast = ev.new_zeros(bsz, self.slots, self.rank)
        slow = ev.new_zeros(bsz, self.slots, self.rank)
        occ = ev.new_zeros(bsz, self.slots, 1)
        keys_n = F.normalize(self.slot_keys, dim=-1)
        reads: List[torch.Tensor] = []
        for t in range(seqlen):
            e = ev[:, t, :]
            wq = F.normalize(self.write_q(e), dim=-1)
            addr = (8.0 * (wq @ keys_n.T)).softmax(dim=-1).unsqueeze(-1)
            gate = torch.sigmoid(self.write_gate(e)).unsqueeze(1)
            w_fast = addr * gate
            w_slow = w_fast * (1.0 - 0.9 * occ)
            fast = fast + w_fast * (e.unsqueeze(1) - fast)
            slow = slow + w_slow * (e.unsqueeze(1) - slow)
            occ = occ + w_fast * (1.0 - occ)

            bank = torch.cat((fast + self.slot_keys, slow - self.slot_keys), dim=1)
            log_occ = torch.cat((occ, occ), dim=1).squeeze(-1).clamp_min(1e-6).log()
            rq = self.read_q(e)
            scores = torch.einsum("br,bsr->bs", rq, self.read_k(bank)) / math.sqrt(self.rank)
            attn = (scores + log_occ).softmax(dim=-1)
            reads.append(torch.einsum("bs,bsr->br", attn, bank))
        stacked = torch.stack(reads, dim=1)
        return h + self.out_proj(stacked), {"mean_occupancy": float(occ.detach().mean().item())}


class LearnedLatentAddressing(CognitiveModuleBase):
    """3. Continuous prototype-addressed content memory (no symbolic oracle keys)."""

    MECHANISM_KIND = "learned_latent_addressing"

    def __init__(self, d_model: int, rank: int = 24, slots: int = 6) -> None:
        super().__init__(d_model)
        self.rank = min(d_model, max(4, int(rank)))
        self.slots = max(2, int(slots))
        self.enc = nn.Linear(d_model, self.rank, bias=False)
        self.prototypes = nn.Parameter(torch.randn(self.slots, self.rank) * 0.15)
        self.temp = nn.Parameter(torch.tensor(6.0, dtype=torch.float32))
        self.val_proj = nn.Linear(self.rank, self.rank, bias=False)
        self.out_proj = nn.Linear(self.rank, d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        bsz, seqlen, _ = h.shape
        x = self.enc(h)
        vals = self.val_proj(x)
        proto = F.normalize(self.prototypes, dim=-1)
        scale = self.temp.clamp(1.0, 24.0)
        mem = x.new_zeros(bsz, self.slots, self.rank)
        outs: List[torch.Tensor] = []
        entropies: List[float] = []
        for t in range(seqlen):
            q = F.normalize(x[:, t, :], dim=-1)
            w = (scale * (q @ proto.T)).softmax(dim=-1)
            entropies.append(float(-(w * w.clamp_min(1e-8).log()).sum(-1).mean().detach().item()))
            mem = mem + w.unsqueeze(-1) * (vals[:, t, :].unsqueeze(1) - mem)
            outs.append(torch.einsum("bs,bsr->br", w, mem))
        return h + self.out_proj(torch.stack(outs, dim=1)), {
            "mean_address_entropy": sum(entropies) / max(len(entropies), 1),
        }


class HierarchicalReasoningModule(CognitiveModuleBase):
    """4. Multi-scale causal coarse-to-fine residual reasoning hierarchy."""

    MECHANISM_KIND = "hierarchical_reasoning"

    def __init__(self, d_model: int, coarse_dim: int = 24, stride: int = 2) -> None:
        super().__init__(d_model)
        self.coarse_dim = min(d_model, max(4, int(coarse_dim)))
        self.stride = max(2, int(stride))
        self.to_coarse = nn.Linear(d_model, self.coarse_dim, bias=False)
        self.coarse_gru = nn.GRUCell(self.coarse_dim, self.coarse_dim)
        self.refine = nn.Linear(self.coarse_dim + d_model, d_model, bias=False)
        nn.init.zeros_(self.refine.weight)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        bsz, seqlen, _ = h.shape
        c_in = self.to_coarse(h)
        state = h.new_zeros(bsz, self.coarse_dim)
        coarse_seq: List[torch.Tensor] = []
        for t in range(seqlen):
            if t % self.stride == 0:
                state = self.coarse_gru(c_in[:, t, :], state)
            coarse_seq.append(state)
        coarse = torch.stack(coarse_seq, dim=1)
        return h + self.refine(torch.cat([h, coarse], dim=-1)), {"stride": self.stride}


class RelationalReasoningModule(CognitiveModuleBase):
    """5. Causal pairwise relational interaction layer across prefix entities."""

    MECHANISM_KIND = "relational_reasoning"

    def __init__(self, d_model: int, rel_dim: int = 24) -> None:
        super().__init__(d_model)
        self.rel_dim = min(d_model, max(4, int(rel_dim)))
        self.subj = nn.Linear(d_model, self.rel_dim, bias=False)
        self.obj = nn.Linear(d_model, self.rel_dim, bias=False)
        self.rel_val = nn.Linear(d_model, self.rel_dim, bias=False)
        self.out_proj = nn.Linear(self.rel_dim, d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        bsz, seqlen, _ = h.shape
        s = self.subj(h)
        o = self.obj(h)
        v = self.rel_val(h)
        scores = torch.einsum("btd,bsd->bts", s, o) / math.sqrt(self.rel_dim)
        causal_mask = torch.triu(torch.ones(seqlen, seqlen, device=h.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask.unsqueeze(0), -1e9)
        weights = scores.softmax(dim=-1)
        rel = torch.einsum("bts,bsd->btd", weights, v)
        return h + self.out_proj(rel), {"mean_max_relation_weight": float(weights.amax(-1).mean().detach().item())}


class PlanningDecompositionModule(CognitiveModuleBase):
    """6. Trainable latent subgoal generator and gated plan-execution mixer."""

    MECHANISM_KIND = "planning_decomposition"

    def __init__(self, d_model: int, num_subgoals: int = 3, plan_dim: int = 24) -> None:
        super().__init__(d_model)
        self.num_subgoals = max(2, int(num_subgoals))
        self.plan_dim = min(d_model, max(4, int(plan_dim)))
        self.subgoal_gen = nn.Linear(d_model, self.num_subgoals * self.plan_dim, bias=False)
        self.selector = nn.Linear(d_model, self.num_subgoals, bias=False)
        self.executor = nn.Linear(self.plan_dim, d_model, bias=False)
        nn.init.zeros_(self.executor.weight)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        bsz, seqlen, _ = h.shape
        goals = F.silu(self.subgoal_gen(h)).view(bsz, seqlen, self.num_subgoals, self.plan_dim)
        weights = self.selector(h).softmax(dim=-1)
        active_plan = torch.einsum("btk,btkd->btd", weights, goals)
        return h + self.executor(active_plan), {"num_subgoals": self.num_subgoals}


class SelectiveAttentionModule(CognitiveModuleBase):
    """7. Learned token salience gate + causal selective attention."""

    MECHANISM_KIND = "selective_attention"

    def __init__(self, d_model: int, attn_dim: int = 24) -> None:
        super().__init__(d_model)
        self.attn_dim = min(d_model, max(4, int(attn_dim)))
        self.salience = nn.Linear(d_model, 1)
        self.q_proj = nn.Linear(d_model, self.attn_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.attn_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.attn_dim, bias=False)
        self.out_proj = nn.Linear(self.attn_dim, d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        bsz, seqlen, _ = h.shape
        gate = torch.sigmoid(self.salience(h))
        q = self.q_proj(h)
        k = self.k_proj(h)
        v = self.v_proj(h) * gate
        scores = torch.einsum("btd,bsd->bts", q, k) / math.sqrt(self.attn_dim)
        scores = scores + gate.squeeze(-1).clamp_min(1e-6).log().unsqueeze(1)
        mask = torch.triu(torch.ones(seqlen, seqlen, device=h.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask.unsqueeze(0), -1e9)
        attn = scores.softmax(dim=-1)
        ctx = torch.einsum("bts,bsd->btd", attn, v)
        return h + self.out_proj(ctx), {"mean_salience": float(gate.detach().mean().item())}


class DynamicComputationalDepth(CognitiveModuleBase):
    """8. Ponder-gated multi-pass refinement (differentiable depth blending; optional ponder cost)."""

    MECHANISM_KIND = "dynamic_computational_depth"

    def __init__(self, d_model: int, max_passes: int = 3, hidden_dim: int = 32) -> None:
        super().__init__(d_model)
        self.max_passes = max(2, int(max_passes))
        self.hidden_dim = max(8, int(hidden_dim))
        self.step_down = nn.Linear(d_model, self.hidden_dim, bias=False)
        self.step_up = nn.Linear(self.hidden_dim, d_model, bias=False)
        self.halt_gate = nn.Linear(d_model, 1)
        self.out_scale = nn.Parameter(torch.zeros(1, dtype=torch.float32))

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        state = h
        accum = torch.zeros_like(h)
        remaining = h.new_ones(h.shape[0], h.shape[1], 1)
        expected_steps = h.new_zeros(h.shape[0], h.shape[1], 1)
        for idx in range(self.max_passes):
            state = state + self.step_up(F.silu(self.step_down(state)))
            p_halt = torch.sigmoid(self.halt_gate(state))
            weight = remaining if idx == self.max_passes - 1 else remaining * p_halt
            accum = accum + weight * (state - h)
            expected_steps = expected_steps + remaining
            remaining = remaining * (1.0 - p_halt)
        ponder_cost = expected_steps.mean()
        return h + self.out_scale * accum, {
            "mean_effective_passes": float(ponder_cost.detach().item()),
            "aux_loss": 0.01 * ponder_cost,
        }


class IntermediateStateRetention(CognitiveModuleBase):
    """9. Learnable carry-over gate retaining intermediate reasoning states across positions."""

    MECHANISM_KIND = "intermediate_state_retention"

    def __init__(self, d_model: int, rank: int = 24) -> None:
        super().__init__(d_model)
        self.rank = min(d_model, max(4, int(rank)))
        self.down = nn.Linear(d_model, self.rank, bias=False)
        self.retain_gate = nn.Linear(self.rank * 2, self.rank)
        self.up = nn.Linear(self.rank, d_model, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        bsz, seqlen, _ = h.shape
        z = self.down(h)
        carry = z.new_zeros(bsz, self.rank)
        outs: List[torch.Tensor] = []
        for t in range(seqlen):
            g = torch.sigmoid(self.retain_gate(torch.cat([z[:, t, :], carry], dim=-1)))
            carry = g * carry + (1.0 - g) * z[:, t, :]
            outs.append(carry)
        return h + self.up(torch.stack(outs, dim=1)), {"carry_norm": float(carry.detach().norm().item())}


class ErrorDetectionModule(CognitiveModuleBase):
    """10. Trainable hidden-state discrepancy / error-risk estimator."""

    MECHANISM_KIND = "error_detection"

    def __init__(self, d_model: int, hidden_dim: int = 24) -> None:
        super().__init__(d_model)
        self.hidden_dim = max(4, int(hidden_dim))
        self.detector = nn.Sequential(
            nn.Linear(d_model, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, 1),
        )
        self.signal_proj = nn.Linear(1, d_model, bias=False)
        nn.init.zeros_(self.signal_proj.weight)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        risk = torch.sigmoid(self.detector(h))
        return h + self.signal_proj(risk), {"mean_error_risk": float(risk.detach().mean().item()), "error_risk": risk}


class SelfCorrectionModule(CognitiveModuleBase):
    """11. Error-conditioned gated residual refinement pass."""

    MECHANISM_KIND = "self_correction"

    def __init__(self, d_model: int, rank: int = 24) -> None:
        super().__init__(d_model)
        self.rank = min(d_model, max(4, int(rank)))
        self.error_gate = nn.Linear(d_model, 1)
        self.correct_down = nn.Linear(d_model, self.rank, bias=False)
        self.correct_up = nn.Linear(self.rank, d_model, bias=False)
        nn.init.zeros_(self.correct_up.weight)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        gate = torch.sigmoid(self.error_gate(h))
        delta = self.correct_up(F.silu(self.correct_down(h)))
        return h + gate * delta, {"mean_correction_gate": float(gate.detach().mean().item())}


class ConfidenceEstimationHead(CognitiveModuleBase):
    """12. Trainable scalar confidence / calibration estimation head."""

    MECHANISM_KIND = "confidence_estimation"

    def __init__(self, d_model: int, hidden_dim: int = 24) -> None:
        super().__init__(d_model)
        self.hidden_dim = max(4, int(hidden_dim))
        self.net = nn.Sequential(
            nn.Linear(d_model, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, 1),
        )
        self.feedback = nn.Linear(1, d_model, bias=False)
        nn.init.zeros_(self.feedback.weight)

    def predict_confidence(self, h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(h)).squeeze(-1)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        conf = torch.sigmoid(self.net(h))
        return h + self.feedback(conf), {"mean_confidence": float(conf.detach().mean().item()), "confidence": conf.squeeze(-1)}


class KnowledgeIntegrationModule(CognitiveModuleBase):
    """13. Learnable cross-attention bank integrating parametric knowledge slots."""

    MECHANISM_KIND = "knowledge_integration"

    def __init__(self, d_model: int, num_facts: int = 8, fact_dim: int = 24) -> None:
        super().__init__(d_model)
        self.num_facts = max(2, int(num_facts))
        self.fact_dim = min(d_model, max(4, int(fact_dim)))
        self.fact_keys = nn.Parameter(torch.randn(self.num_facts, self.fact_dim) * 0.1)
        self.fact_vals = nn.Parameter(torch.randn(self.num_facts, self.fact_dim) * 0.1)
        self.query = nn.Linear(d_model, self.fact_dim, bias=False)
        self.out_proj = nn.Linear(self.fact_dim, d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        q = self.query(h)
        scores = torch.einsum("btd,kd->btk", q, self.fact_keys) / math.sqrt(self.fact_dim)
        weights = scores.softmax(dim=-1)
        retrieved = torch.einsum("btk,kd->btd", weights, self.fact_vals)
        return h + self.out_proj(retrieved), {"num_facts": self.num_facts}


class CrossBankCommunicationModule(CognitiveModuleBase):
    """14. Low-rank cross-bank message-passing mixer across peer channels."""

    MECHANISM_KIND = "cross_bank_communication"

    def __init__(self, d_model: int, num_channels: int = 4, channel_dim: int = 16) -> None:
        super().__init__(d_model)
        self.num_channels = max(2, int(num_channels))
        self.channel_dim = max(4, int(channel_dim))
        self.split_proj = nn.Linear(d_model, self.num_channels * self.channel_dim, bias=False)
        self.comm_matrix = nn.Parameter(torch.eye(self.num_channels, dtype=torch.float32))
        self.merge_proj = nn.Linear(self.num_channels * self.channel_dim, d_model, bias=False)
        nn.init.zeros_(self.merge_proj.weight)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        bsz, seqlen, _ = h.shape
        ch = F.silu(self.split_proj(h)).view(bsz, seqlen, self.num_channels, self.channel_dim)
        mix = self.comm_matrix.softmax(dim=-1)
        exchanged = torch.einsum("ij,btjd->btid", mix, ch).reshape(bsz, seqlen, -1)
        return h + self.merge_proj(exchanged), {"channels": self.num_channels}


class ContinualLearningAdapter(CognitiveModuleBase):
    """15. Low-rank gated residual adapter with anchor-regularization support."""

    MECHANISM_KIND = "continual_learning"

    def __init__(self, d_model: int, rank: int = 16) -> None:
        super().__init__(d_model)
        self.rank = max(2, int(rank))
        self.down = nn.Linear(d_model, self.rank, bias=False)
        self.up = nn.Linear(self.rank, d_model, bias=False)
        self.gate = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        nn.init.zeros_(self.up.weight)
        self.register_buffer("anchor_down", self.down.weight.detach().clone())
        self.register_buffer("anchor_up", self.up.weight.detach().clone())

    def snapshot_anchor(self) -> None:
        with torch.no_grad():
            self.anchor_down.copy_(self.down.weight.detach())
            self.anchor_up.copy_(self.up.weight.detach())

    def anchor_penalty(self) -> torch.Tensor:
        return (self.down.weight - self.anchor_down).pow(2).mean() + (self.up.weight - self.anchor_up).pow(2).mean()

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        delta = self.up(F.silu(self.down(h)))
        scale = torch.tanh(self.gate)
        return h + (1.0 + scale) * delta, {"aux_loss": 0.01 * self.anchor_penalty()}


class MetaLearningModulator(CognitiveModuleBase):
    """16. Fast context-conditioned FiLM modulation for rapid in-context adaptation."""

    MECHANISM_KIND = "meta_learning"

    def __init__(self, d_model: int, context_dim: int = 24) -> None:
        super().__init__(d_model)
        self.context_dim = min(d_model, max(4, int(context_dim)))
        self.ctx_enc = nn.Linear(d_model, self.context_dim, bias=False)
        self.to_gamma = nn.Linear(self.context_dim, d_model, bias=False)
        self.to_beta = nn.Linear(self.context_dim, d_model, bias=False)
        nn.init.zeros_(self.to_gamma.weight)
        nn.init.zeros_(self.to_beta.weight)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        # Causal running mean of encoded context drives FiLM scale & shift.
        bsz, seqlen, _ = h.shape
        c = F.silu(self.ctx_enc(h))
        steps = torch.arange(1, seqlen + 1, device=h.device, dtype=h.dtype).view(1, seqlen, 1)
        running_ctx = torch.cumsum(c, dim=1) / steps
        gamma = self.to_gamma(running_ctx)
        beta = self.to_beta(running_ctx)
        return h + (gamma * h + beta), {"context_dim": self.context_dim}


COGNITIVE_REGISTRY: Dict[str, Dict[str, Any]] = {
    "working_memory": {"class": WorkingMemoryModule, "builder": WorkingMemoryModule, "is_trainable_neural": True},
    "long_term_contextual_memory": {"class": LongTermContextualMemory, "builder": LongTermContextualMemory, "is_trainable_neural": True},
    "learned_latent_addressing": {"class": LearnedLatentAddressing, "builder": LearnedLatentAddressing, "is_trainable_neural": True},
    "hierarchical_reasoning": {"class": HierarchicalReasoningModule, "builder": HierarchicalReasoningModule, "is_trainable_neural": True},
    "relational_reasoning": {"class": RelationalReasoningModule, "builder": RelationalReasoningModule, "is_trainable_neural": True},
    "planning_decomposition": {"class": PlanningDecompositionModule, "builder": PlanningDecompositionModule, "is_trainable_neural": True},
    "selective_attention": {"class": SelectiveAttentionModule, "builder": SelectiveAttentionModule, "is_trainable_neural": True},
    "dynamic_computational_depth": {"class": DynamicComputationalDepth, "builder": DynamicComputationalDepth, "is_trainable_neural": True},
    "intermediate_state_retention": {"class": IntermediateStateRetention, "builder": IntermediateStateRetention, "is_trainable_neural": True},
    "error_detection": {"class": ErrorDetectionModule, "builder": ErrorDetectionModule, "is_trainable_neural": True},
    "self_correction": {"class": SelfCorrectionModule, "builder": SelfCorrectionModule, "is_trainable_neural": True},
    "confidence_estimation": {"class": ConfidenceEstimationHead, "builder": ConfidenceEstimationHead, "is_trainable_neural": True},
    "knowledge_integration": {"class": KnowledgeIntegrationModule, "builder": KnowledgeIntegrationModule, "is_trainable_neural": True},
    "cross_bank_communication": {"class": CrossBankCommunicationModule, "builder": CrossBankCommunicationModule, "is_trainable_neural": True},
    "continual_learning": {"class": ContinualLearningAdapter, "builder": ContinualLearningAdapter, "is_trainable_neural": True},
    "meta_learning": {"class": MetaLearningModulator, "builder": MetaLearningModulator, "is_trainable_neural": True},
}


# Explicitly distinguished non-trainable deterministic software utilities
DETERMINISTIC_UTILITY_REGISTRY: Dict[str, Dict[str, Any]] = {
    "exact_hash_dedup": {"is_trainable_neural": False, "role": "SHA-256 deduplication utility"},
    "split_firewall": {"is_trainable_neural": False, "role": "train/eval contamination firewall"},
    "wilson_confidence_interval": {"is_trainable_neural": False, "role": "statistical interval estimator"},
    "budget_enforcer": {"is_trainable_neural": False, "role": "CPU/RAM/token resource guard"},
}


def build_cognitive_module(kind: str, d_model: int, **kwargs: Any) -> CognitiveModuleBase:
    """Instantiate a registered trainable cognitive neural module."""
    require(kind in COGNITIVE_REGISTRY, f"Unknown cognitive module: {kind}")
    mod = COGNITIVE_REGISTRY[kind]["builder"](d_model=d_model, **kwargs)
    require(getattr(mod, "IS_TRAINABLE_NEURAL", False) is True, f"Module {kind} is not trainable neural")
    return mod


def list_cognitive_modules() -> List[Dict[str, Any]]:
    """Inventory all 16 trainable cognitive modules with explicit scientific disclaimers."""
    out: List[Dict[str, Any]] = []
    for kind in sorted(COGNITIVE_REGISTRY):
        cls = COGNITIVE_REGISTRY[kind]["class"]
        out.append(
            {
                "kind": kind,
                "class_name": cls.__name__,
                "is_trainable_neural": True,
                "claims_intelligence_improvement": False,
            }
        )
    return out
