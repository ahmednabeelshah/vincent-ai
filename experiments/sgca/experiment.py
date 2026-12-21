"""Specialization-Gated Causal Absorption (SGCA) public CPU research fixture.

This module is a stand-in experiment, not the private 617M checkpoint loader.
It never imports or reads model assets.  It tests the proposed mechanism on a
small native-style MLP, using independent specialist banks and fixed panels.
"""
from __future__ import annotations

import copy
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

DOMAINS = ("arithmetic", "logic", "coding")
SEEDS = (11, 29, 47, 83, 101)
WIDTH = 32
INPUTS = 32


def set_seed(seed: int) -> None:
    torch.manual_seed(int(seed))
    torch.set_num_threads(1)


def make_panel(domain: str, n: int, seed: int) -> Tuple[Tensor, Tensor]:
    """Create an independently seeded, synthetic symbolic task panel."""
    if domain not in (*DOMAINS, "retention") or n < 1:
        raise ValueError("invalid panel")
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    x = torch.zeros((n, INPUTS), dtype=torch.float32)
    tag = DOMAINS.index(domain) if domain in DOMAINS else 3
    x[:, tag] = 1.0
    if domain == "arithmetic":
        v = torch.rand((n, 4), generator=g)
        x[:, 4:8] = v
        y = (v[:, 0] + v[:, 1] > v[:, 2] + v[:, 3]).long()
    elif domain == "logic":
        v = torch.randint(0, 2, (n, 4), generator=g).float()
        x[:, 4:8] = v
        a = (v[:, 0] * v[:, 1]).bool()
        b = (v[:, 2] + v[:, 3] > 0).bool()
        y = torch.logical_xor(a, b).long()
    elif domain == "coding":
        op = torch.randint(0, 4, (n,), generator=g)
        v = torch.rand((n, 4), generator=g)
        x[torch.arange(n), 4 + op] = 1.0
        x[:, 8:12] = v
        a, b, c, d = (v[:, i] for i in range(4))
        results = torch.stack((
            a + b > c + d,
            a * b > c * d,
            a + b + c > 1.5 * d,
            torch.logical_xor(a > c, b > d),
        ), dim=1)
        y = results[torch.arange(n), op].long()
    else:
        v = torch.rand((n, 8), generator=g)
        x[:, 4:12] = v
        y = (v[:, 0] * v[:, 1] + v[:, 2] > v[:, 3] + v[:, 4] * v[:, 5]).long()
    return x.contiguous(), y.contiguous()


def joined(panels: Mapping[str, Tuple[Tensor, Tensor]]) -> Tuple[Tensor, Tensor, Tensor]:
    xs, ys, ds = [], [], []
    for idx, name in enumerate(DOMAINS):
        x, y = panels[name]
        xs.append(x)
        ys.append(y)
        ds.append(torch.full((len(y),), idx, dtype=torch.long))
    return torch.cat(xs), torch.cat(ys), torch.cat(ds)


class NativeMLP(nn.Module):
    """Small frozen-parent reference with two patchable hidden transformations."""
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(INPUTS, WIDTH)
        self.fc2 = nn.Linear(WIDTH, WIDTH)
        self.head = nn.Linear(WIDTH, 2)

    def hidden(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        h1 = torch.tanh(self.fc1(x))
        h2 = torch.tanh(self.fc2(h1))
        return h1, h2

    def from_h1(self, h1: Tensor) -> Tensor:
        return self.head(torch.tanh(self.fc2(h1)))

    def from_h2(self, h2: Tensor) -> Tensor:
        return self.head(h2)

    def forward(self, x: Tensor) -> Tensor:
        return self.from_h2(self.hidden(x)[1])


def train_classifier(model: nn.Module, x: Tensor, y: Tensor, *, steps: int,
                     seed: int, lr: float = 0.012) -> List[float]:
    """Fixed update budget, seeded minibatch order, AdamW, no early stopping."""
    if steps < 1 or len(x) != len(y):
        raise ValueError("invalid training budget")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    losses: List[float] = []
    model.train()
    for _ in range(steps):
        idx = torch.randint(0, len(x), (64,), generator=gen)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x[idx]), y[idx])
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite specialist loss")
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    model.eval()
    return losses


@torch.no_grad()
def correctness(model: nn.Module, x: Tensor, y: Tensor) -> Tensor:
    return model(x).argmax(-1).eq(y)


@torch.no_grad()
def hidden_values(model: NativeMLP, x: Tensor) -> Tuple[Tensor, Tensor]:
    model.eval()
    return tuple(v.detach().float() for v in model.hidden(x))  # type: ignore[return-value]


def centered_cka(x: Tensor, y: Tensor) -> float:
    """Linear centered CKA on the same row-aligned probe examples."""
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0] or x.shape[0] < 2:
        raise ValueError("CKA requires aligned [samples, features] probes")
    a = x.detach().float() - x.detach().float().mean(0, keepdim=True)
    b = y.detach().float() - y.detach().float().mean(0, keepdim=True)
    cross = a.T @ b
    aa, bb = a.T @ a, b.T @ b
    denom = torch.linalg.matrix_norm(aa) * torch.linalg.matrix_norm(bb)
    if not torch.isfinite(denom) or float(denom) <= 1e-12:
        return 0.0
    return float((torch.linalg.matrix_norm(cross) ** 2 / denom).clamp(0, 1))


def orthogonal_alignment(source: Tensor, target: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Train/calibration-only centered orthogonal Procrustes alignment."""
    if (source.ndim != 2 or target.ndim != 2 or source.shape != target.shape
            or source.shape[0] <= source.shape[1]):
        raise ValueError("alignment requires more paired probes than equal feature width")
    s = source.detach().float()
    t = target.detach().float()
    if not torch.isfinite(s).all() or not torch.isfinite(t).all():
        raise ValueError("nonfinite alignment probes")
    sm, tm = s.mean(0), t.mean(0)
    u, singular, vh = torch.linalg.svd((s - sm).T @ (t - tm), full_matrices=False)
    tol = torch.finfo(singular.dtype).eps * max(s.shape) * singular.max().clamp_min(1.0)
    rank = int((singular > tol).sum())
    if rank < 1:
        raise ValueError("rank-deficient donor alignment")
    rotation = u @ vh
    return rotation.contiguous(), sm.contiguous(), tm.contiguous()


def apply_alignment(x: Tensor, alignment: Tuple[Tensor, Tensor, Tensor]) -> Tensor:
    rotation, source_mean, target_mean = alignment
    return (x.detach().float() - source_mean) @ rotation + target_mean


def ci95(values: Sequence[float]) -> Dict[str, float]:
    """Two-sided paired t interval across independent seed-level differences."""
    vals = [float(v) for v in values]
    if len(vals) < 2:
        raise ValueError("at least two independent seeds required")
    mean = statistics.mean(vals)
    sd = statistics.stdev(vals)
    half = 2.7764451051977987 * sd / math.sqrt(len(vals)) if len(vals) == 5 else 2.0 * sd / math.sqrt(len(vals))
    return {"mean": mean, "lower": mean - half, "upper": mean + half,
            "sample_sd": sd, "n_seeds": len(vals)}


def gradient_projection(task_grads: Sequence[Tensor], retain_grads: Sequence[Tensor]
                        ) -> Tuple[List[Tensor], float]:
    """Project task gradient off conflicting retention gradient; inputs are leaf-param grads."""
    if len(task_grads) != len(retain_grads) or not task_grads:
        raise ValueError("gradient lists must be nonempty and aligned")
    dot = sum((a.detach() * b.detach()).sum() for a, b in zip(task_grads, retain_grads))
    norm_sq = sum((b.detach() * b.detach()).sum() for b in retain_grads)
    dot_f, norm_f = float(dot), float(norm_sq)
    coefficient = dot_f / norm_f if dot_f < 0 and norm_f > 1e-20 else 0.0
    out = [a.detach() - coefficient * b.detach() for a, b in zip(task_grads, retain_grads)]
    return out, dot_f


class LowRankAbsorber(nn.Module):
    """Disposable low-rank updates over frozen native Linear weights."""
    def __init__(self, base: NativeMLP, ranks: Mapping[str, int], seed: int) -> None:
        super().__init__()
        self.base = copy.deepcopy(base).eval()
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.ranks = dict(ranks)
        self.A = nn.ParameterDict()
        self.B = nn.ParameterDict()
        gen = torch.Generator(device="cpu").manual_seed(seed)
        for name, rank in self.ranks.items():
            if name not in ("fc1", "fc2") or type(rank) is not int or rank < 1:
                raise ValueError("invalid LoRA target")
            layer = getattr(self.base, name)
            a = torch.randn((rank, layer.in_features), generator=gen) * 0.025
            b = torch.randn((layer.out_features, rank), generator=gen) * 0.025
            self.A[name] = nn.Parameter(a)
            self.B[name] = nn.Parameter(b)
        self.strength = 1.0

    def delta(self, name: str) -> Tensor:
        return self.B[name] @ self.A[name] / math.sqrt(self.ranks[name])

    def _linear(self, name: str, x: Tensor) -> Tensor:
        layer = getattr(self.base, name)
        if name not in self.ranks:
            return F.linear(x, layer.weight, layer.bias)
        return F.linear(x, layer.weight + self.strength * self.delta(name), layer.bias)

    def forward_with_hidden(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        h1 = torch.tanh(self._linear("fc1", x))
        h2 = torch.tanh(self._linear("fc2", h1))
        return self.base.head(h2), h1, h2

    def forward(self, x: Tensor) -> Tensor:
        return self.forward_with_hidden(x)[0]

    def fold(self) -> NativeMLP:
        """Return a donor-free model with updates folded into cloned native weights."""
        result = copy.deepcopy(self.base).eval()
        with torch.no_grad():
            for name in self.ranks:
                getattr(result, name).weight.add_(self.strength * self.delta(name))
        return result


def int8_roundtrip(weight: Tensor) -> Tuple[Tensor, float]:
    """Per-output-row symmetric INT8 round trip for the public fixture only."""
    w = weight.detach().float()
    scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
    q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
    restored = q.float() * scale
    rel = float(torch.linalg.vector_norm(w - restored) /
                torch.linalg.vector_norm(w).clamp_min(1e-12))
    if not torch.isfinite(restored).all() or not math.isfinite(rel):
        raise FloatingPointError("invalid INT8 roundtrip")
    return restored, rel


def _patch_logits(base: NativeMLP, layer_idx: int, hidden: Tensor) -> Tensor:
    return base.from_h1(hidden) if layer_idx == 1 else base.from_h2(hidden)


def _panel_accuracy(logits: Tensor, y: Tensor) -> float:
    return float(logits.argmax(-1).eq(y).float().mean())


def build_seed(seed: int) -> Dict[str, object]:
    """Independently train a parent and 3 domain specialists; reserve all panels."""
    panels: Dict[str, Dict[str, Tuple[Tensor, Tensor]]] = {}
    for i, domain in enumerate(DOMAINS):
        panels[domain] = {
            "train": make_panel(domain, 512, seed * 1009 + 10 + i),
            "calibration": make_panel(domain, 192, seed * 1009 + 30 + i),
            "dev": make_panel(domain, 192, seed * 1009 + 50 + i),
            "test": make_panel(domain, 256, seed * 1009 + 70 + i),
        }
    retention = {
        "train": make_panel("retention", 512, seed * 1009 + 101),
        "anchor": make_panel("retention", 256, seed * 1009 + 102),
        "test": make_panel("retention", 256, seed * 1009 + 103),
    }
    parent = NativeMLP()
    parent_losses = train_classifier(parent, *retention["train"], steps=160,
                                     seed=seed * 13 + 1)
    donors: Dict[str, NativeMLP] = {}
    donor_losses: Dict[str, List[float]] = {}
    for i, domain in enumerate(DOMAINS):
        # Each bank starts from an independent random initialization, not the parent.
        donor = NativeMLP()
        donor_losses[domain] = train_classifier(
            donor, *panels[domain]["train"], steps=160, seed=seed * 13 + 10 + i)
        donors[domain] = donor
    cal_x, _, _ = joined({d: panels[d]["calibration"] for d in DOMAINS})
    alignments: Dict[str, Dict[int, Tuple[Tensor, Tensor, Tensor]]] = {}
    parent_h = hidden_values(parent, cal_x)
    for domain in DOMAINS:
        donor_h = hidden_values(donors[domain], cal_x)
        alignments[domain] = {
            layer: orthogonal_alignment(donor_h[layer - 1], parent_h[layer - 1])
            for layer in (1, 2)
        }
    cka: Dict[str, Dict[str, float]] = {}
    probe_h = {d: hidden_values(donors[d], cal_x)[1] for d in DOMAINS}
    for a in DOMAINS:
        cka[a] = {b: centered_cka(probe_h[a], probe_h[b]) for b in DOMAINS}
    competence = {
        donor: {task: _panel_accuracy(donors[donor](panels[task]["dev"][0]),
                                      panels[task]["dev"][1])
                for task in DOMAINS}
        for donor in DOMAINS
    }
    specialization_margins = {}
    for donor in DOMAINS:
        own = competence[donor][donor]
        cross = statistics.mean(competence[donor][other] for other in DOMAINS if other != donor)
        specialization_margins[donor] = {
            "own_domain_accuracy": own, "mean_other_domain_accuracy": cross,
            "margin": own - cross,
        }
    specialization_verified = all(
        row["own_domain_accuracy"] >= 0.70 and row["margin"] >= 0.10
        for row in specialization_margins.values())
    return {"seed": seed, "panels": panels, "retention": retention, "parent": parent,
            "donors": donors, "alignments": alignments, "cka": cka,
            "competence": competence, "specialization_margins": specialization_margins,
            "specialization_verified": specialization_verified,
            "parent_train_loss": parent_losses,
            "donor_train_losses": donor_losses}


@torch.no_grad()
def patch_scores(bundle: Mapping[str, object], split: str = "dev") -> Dict[str, object]:
    parent: NativeMLP = bundle["parent"]  # type: ignore[assignment]
    donors: Mapping[str, NativeMLP] = bundle["donors"]  # type: ignore[assignment]
    panels = bundle["panels"]  # type: ignore[assignment]
    alignments = bundle["alignments"]  # type: ignore[assignment]
    seed = int(bundle["seed"])
    out: Dict[str, object] = {}
    for layer in (1, 2):
        per_domain: Dict[str, Dict[str, float]] = {}
        for i, domain in enumerate(DOMAINS):
            x, y = panels[domain][split]
            native_h = parent.hidden(x)[layer - 1]
            donor_h = {
                d: apply_alignment(donors[d].hidden(x)[layer - 1], alignments[d][layer])
                for d in DOMAINS
            }
            correct = donor_h[domain]
            wrong = donor_h[DOMAINS[(i + 1) % len(DOMAINS)]]
            gen = torch.Generator().manual_seed(seed * 100 + i * 7 + layer)
            perm = torch.randperm(len(x), generator=gen)
            shuffled = correct[perm]
            ref_cal = apply_alignment(
                donors[domain].hidden(panels[domain]["calibration"][0])[layer - 1],
                alignments[domain][layer])
            random_h = (torch.randn(correct.shape, generator=gen) *
                        ref_cal.std(0, unbiased=False).clamp_min(1e-4) +
                        ref_cal.mean(0))
            base_logits = parent(x)
            per_domain[domain] = {
                "native": _panel_accuracy(base_logits, y),
                "oracle": _panel_accuracy(donors[domain](x), y),
                "correct_donor": _panel_accuracy(_patch_logits(parent, layer, correct), y),
                "shuffled_donor": _panel_accuracy(_patch_logits(parent, layer, shuffled), y),
                "unrelated_donor": _panel_accuracy(_patch_logits(parent, layer, wrong), y),
                "random_donor": _panel_accuracy(_patch_logits(parent, layer, random_h), y),
            }
        deltas = []
        for row in per_domain.values():
            strongest = max(row[k] for k in
                            ("native", "shuffled_donor", "unrelated_donor", "random_donor"))
            deltas.append(row["correct_donor"] - strongest)
        out[str(layer)] = {"domains": per_domain, "causal_delta": statistics.mean(deltas)}
    return out


def _target_tables(bundle: Mapping[str, object], layer_names: Sequence[int],
                   mode: str) -> Dict[int, Tensor]:
    donors: Mapping[str, NativeMLP] = bundle["donors"]  # type: ignore[assignment]
    panels = bundle["panels"]  # type: ignore[assignment]
    alignments = bundle["alignments"]  # type: ignore[assignment]
    target_by_layer: Dict[int, List[Tensor]] = {k: [] for k in layer_names}
    for i, domain in enumerate(DOMAINS):
        x, _ = panels[domain]["train"]
        donor_name = domain if mode != "unrelated" else DOMAINS[(i + 1) % len(DOMAINS)]
        donor = donors[donor_name]
        with torch.no_grad():
            h = donor.hidden(x)
            for layer in layer_names:
                target_by_layer[layer].append(apply_alignment(h[layer - 1], alignments[donor_name][layer]))
    result = {layer: torch.cat(parts) for layer, parts in target_by_layer.items()}
    if mode == "random":
        gen = torch.Generator().manual_seed(int(bundle["seed"]) * 991 + 77)
        for layer, values in result.items():
            mean = values.mean(0, keepdim=True)
            std = values.std(0, unbiased=False, keepdim=True).clamp_min(1e-4)
            result[layer] = torch.randn(values.shape, generator=gen) * std + mean
    return result


def _fold_metrics(candidate: LowRankAbsorber, test_x: Tensor) -> Dict[str, object]:
    adapter_logits = candidate(test_x).detach()
    folded = candidate.fold()
    folded_logits = folded(test_x).detach()
    max_abs = float((adapter_logits - folded_logits).abs().max())
    if not torch.allclose(adapter_logits, folded_logits, atol=1e-6, rtol=1e-6):
        raise AssertionError("folded output parity failure")
    if any("donor" in name.lower() for name, _ in folded.named_modules()):
        raise AssertionError("donor module leaked into folded model")
    max_rel_quant = 0.0
    for name in candidate.ranks:
        w = getattr(folded, name).weight
        restored, rel = int8_roundtrip(w)
        max_rel_quant = max(max_rel_quant, rel)
    return {"folded_parity_max_abs": max_abs, "donor_removed": True,
            "quantized_weight_relative_l2_max": max_rel_quant,
            "folded_model": folded}


def _batch_indices(n: int, g: torch.Generator, size: int = 64) -> Tensor:
    return torch.randint(0, n, (size,), generator=g)


def train_absorber(bundle: Mapping[str, object], *, kind: str, layer: int,
                   steps: int = 160) -> Tuple[LowRankAbsorber, Dict[str, object]]:
    seed = int(bundle["seed"])
    parent: NativeMLP = bundle["parent"]  # type: ignore[assignment]
    panels = bundle["panels"]  # type: ignore[assignment]
    retention = bundle["retention"]  # type: ignore[assignment]
    ranks = {"fc1" if layer == 1 else "fc2": 4}
    target_layers: Sequence[int] = ()
    target_mode = "correct"
    if kind == "no_localization":
        ranks = {"fc1": 2, "fc2": 2}
        target_layers = (1, 2)
    elif kind in ("full", "unanchored", "random", "unrelated"):
        target_layers = (layer,)
        target_mode = "random" if kind == "random" else ("unrelated" if kind == "unrelated" else "correct")
    elif kind not in ("native_only",):
        raise ValueError("unknown absorption arm")
    candidate = LowRankAbsorber(parent, ranks, seed * 101 + len(kind))
    params = list(candidate.A.values()) + list(candidate.B.values())
    if any(not p.is_leaf or p.grad_fn is not None for p in params):
        raise AssertionError("optimizer parameters must be leaf tensors")
    opt = torch.optim.AdamW(params, lr=0.012, weight_decay=1e-5)
    task_x, task_y, task_domain = joined({d: panels[d]["train"] for d in DOMAINS})
    targets = _target_tables(bundle, target_layers, target_mode) if target_layers else {}
    anchor_x, anchor_y = retention["anchor"]
    base_anchor = parent(anchor_x).detach()
    base_anchor_ce = float(F.cross_entropy(base_anchor, anchor_y))
    gen = torch.Generator().manual_seed(seed * 211 + sum(ord(c) for c in kind))
    conflicts: List[float] = []
    strengths: List[float] = []
    task_loss_hist: List[float] = []
    retention_loss_hist: List[float] = []
    candidate.train()
    for _ in range(steps):
        idx = _batch_indices(len(task_x), gen)
        ridx = _batch_indices(len(anchor_x), gen)
        opt.zero_grad(set_to_none=True)
        logits, h1, h2 = candidate.forward_with_hidden(task_x[idx])
        task_ce = F.cross_entropy(logits, task_y[idx])
        if target_layers:
            act_losses = []
            for target_layer in target_layers:
                actual = h1 if target_layer == 1 else h2
                expected = targets[target_layer][idx]
                act_losses.append(F.mse_loss(actual, expected))
            act_loss = torch.stack(act_losses).mean()
        else:
            act_loss = task_ce.new_zeros(())
        task_objective = task_ce + (0.20 * act_loss if target_layers else 0.0)
        if kind == "unanchored":
            task_grads = torch.autograd.grad(task_objective, params)
            for p, grad in zip(params, task_grads):
                p.grad = grad.detach().clone()
            retention_loss = task_ce.new_zeros(())
            conflict = 0.0
        else:
            anchor_logits = candidate(anchor_x[ridx])
            reference_logits = base_anchor[ridx]
            kl = F.kl_div(F.log_softmax(anchor_logits / 2.0, dim=-1),
                          F.softmax(reference_logits / 2.0, dim=-1),
                          reduction="batchmean") * 4.0
            anchor_ce = F.cross_entropy(anchor_logits, anchor_y[ridx])
            retention_objective = kl + 0.5 * anchor_ce
            task_grads = torch.autograd.grad(task_objective, params, retain_graph=True)
            retention_grads = torch.autograd.grad(retention_objective, params)
            projected, conflict = gradient_projection(task_grads, retention_grads)
            for p, gt, gr in zip(params, projected, retention_grads):
                p.grad = gt + gr
            # Adaptive strength backs off when an independent retention panel drifts.
            drift = max(0.0, float((kl + anchor_ce).detach()) - base_anchor_ce)
            candidate.strength = max(0.25, min(1.0, 1.0 / (1.0 + 2.0 * drift)))
            retention_loss = retention_objective.detach()
        opt.step()
        conflicts.append(conflict)
        strengths.append(float(candidate.strength))
        task_loss_hist.append(float(task_ce.detach()))
        retention_loss_hist.append(float(retention_loss))
    candidate.eval()
    return candidate, {"trainable_parameters": sum(p.numel() for p in params),
                       "task_loss_first": task_loss_hist[0],
                       "task_loss_last": task_loss_hist[-1],
                       "retention_objective_first": retention_loss_hist[0],
                       "retention_objective_last": retention_loss_hist[-1],
                       "gradient_conflict_steps": sum(v < 0 for v in conflicts),
                       "gradient_conflict_mean_dot": statistics.mean(conflicts),
                       "adaptive_strength_min": min(strengths),
                       "adaptive_strength_max": max(strengths),
                       "optimizer_parameters_are_leaf": True,
                       "updates": steps}


def train_previous_cooperation(bundle: Mapping[str, object], steps: int = 160
                               ) -> Tuple[nn.Module, Dict[str, object]]:
    """Re-use the earlier inference-time communication engine as the comparison arm."""
    from experiments.deepseek_cooperation.engine import CooperationEngine

    seed = int(bundle["seed"])
    parent: NativeMLP = bundle["parent"]  # type: ignore[assignment]
    donors: Mapping[str, NativeMLP] = bundle["donors"]  # type: ignore[assignment]
    panels = bundle["panels"]  # type: ignore[assignment]
    x, y, _ = joined({d: panels[d]["train"] for d in DOMAINS})
    with torch.no_grad():
        native_h = parent.hidden(x)[0]
        donor_h = [donors[d].hidden(x)[0] for d in DOMAINS]
    engine = CooperationEngine([WIDTH] * 4, workspace=16, rank=8,
                               gate_hidden=16, seed=seed * 31)
    engine.init_from_probes([native_h, *donor_h], native_h[:, :16])
    opt = torch.optim.AdamW(engine.parameters(), lr=0.01, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed * 701 + 9)
    mask_all = torch.ones((64, 1, 4), dtype=torch.bool)
    for _ in range(steps):
        idx = _batch_indices(len(x), gen)
        states = [v[idx].unsqueeze(1) for v in (native_h, *donor_h)]
        opt.zero_grad(set_to_none=True)
        combined = engine(states, mask_all, mode="full")[0].squeeze(1)
        loss = F.cross_entropy(parent.from_h1(combined), y[idx])
        loss.backward()
        opt.step()
    engine.eval()
    return engine, {"trainable_parameters": sum(p.numel() for p in engine.parameters()),
                    "updates": steps, "donors_required_at_inference": True}


@torch.no_grad()
def evaluate_cooperation(bundle: Mapping[str, object], engine: nn.Module,
                         split: str = "test") -> Tuple[float, Dict[str, float]]:
    parent: NativeMLP = bundle["parent"]  # type: ignore[assignment]
    donors: Mapping[str, NativeMLP] = bundle["donors"]  # type: ignore[assignment]
    panels = bundle["panels"]  # type: ignore[assignment]
    by_domain = {}
    correct = []
    for domain in DOMAINS:
        x, y = panels[domain][split]
        states = [parent.hidden(x)[0].unsqueeze(1)] + [
            donors[d].hidden(x)[0].unsqueeze(1) for d in DOMAINS]
        mask = torch.ones((len(x), 1, 4), dtype=torch.bool)
        combined = engine(states, mask, mode="full")[0].squeeze(1)
        ok = parent.from_h1(combined).argmax(-1).eq(y)
        by_domain[domain] = float(ok.float().mean())
        correct.append(ok.float())
    return float(torch.cat(correct).mean()), by_domain


def _latency_ms(model: nn.Module, sample: Tensor, repeats: int = 120) -> float:
    model.eval()
    x = sample[:1]
    with torch.no_grad():
        for _ in range(12):
            model(x)
        values = []
        for _ in range(repeats):
            t0 = time.perf_counter_ns()
            model(x)
            values.append((time.perf_counter_ns() - t0) / 1e6)
    return statistics.median(values)


def run_experiment() -> Dict[str, object]:
    """Execute one preregistered five-seed run; no held-out-driven tuning."""
    started = time.perf_counter()
    set_seed(72021)
    bundles = [build_seed(seed) for seed in SEEDS]
    dev_scores = {str(seed): patch_scores(bundle, "dev") for seed, bundle in zip(SEEDS, bundles)}
    localization: Dict[str, object] = {}
    for layer in (1, 2):
        seed_values = [float(dev_scores[str(seed)][str(layer)]["causal_delta"])
                       for seed in SEEDS]  # type: ignore[index]
        localization[str(layer)] = ci95(seed_values)
    selected_layer = max((1, 2), key=lambda k: localization[str(k)]["mean"])  # type: ignore[index]
    localization_supported = (
        localization[str(selected_layer)]["mean"] >= 0.02  # type: ignore[index]
        and localization[str(selected_layer)]["lower"] > 0  # type: ignore[index]
    )
    raw: Dict[str, object] = {
        "schema": 1, "mechanism": "Specialization-Gated Causal Absorption",
        "experiment_status": "RUNNING", "seeds": list(SEEDS),
        "stage_a": {}, "stage_b_dev": dev_scores,
        "stage_b_localization": localization,
        "selected_layer_from_dev_only": selected_layer,
        "causal_localization_supported": localization_supported,
        "arms": {}, "limitations": ["public synthetic fixture only",
                                     "not the private 617M model",
                                     "no native checkpoint or registered dataset accessed"],
    }
    stage_a: Dict[str, object] = {}
    for bundle in bundles:
        seed = int(bundle["seed"])
        stage_a[str(seed)] = {
            "specialist_heldout_accuracy": bundle["competence"],
            "centered_cka_aligned_probe_panel": bundle["cka"],
            "native_retention_baseline": float(
                correctness(bundle["parent"], *bundle["retention"]["test"]).float().mean()),
            "specialization_margins": bundle["specialization_margins"],
            "specialization_verified": bundle["specialization_verified"],
            "specialist_training_steps_each": 160,
            "native_retention_pretraining_steps": 160,
        }
    raw["stage_a"] = stage_a

    methods = ("previous_cooperation", "unanchored", "full_sgca",
               "parameter_matched_native_only", "random_donor",
               "unrelated_donor", "no_causal_localization")
    arm_rows: Dict[str, List[Dict[str, object]]] = {m: [] for m in (*methods, "native_baseline")}
    patch_test: Dict[str, object] = {}
    fold_latency: List[float] = []
    baseline_latency: List[float] = []
    adapter_latency: List[float] = []
    training_receipts: Dict[str, object] = {}
    for bundle in bundles:
        seed = int(bundle["seed"])
        panels = bundle["panels"]  # type: ignore[assignment]
        test_x, test_y, test_domain = joined({d: panels[d]["test"] for d in DOMAINS})
        retention_x, retention_y = bundle["retention"]["test"]  # type: ignore[index]
        parent: NativeMLP = bundle["parent"]  # type: ignore[assignment]
        base_correct = correctness(parent, test_x, test_y)
        base_ret = correctness(parent, retention_x, retention_y)
        arm_rows["native_baseline"].append({
            "seed": seed, "reasoning_accuracy": float(base_correct.float().mean()),
            "exact_generation_accuracy": float(base_correct.float().mean()),
            "retention_accuracy": float(base_ret.float().mean()),
            "per_domain": {d: _panel_accuracy(parent(panels[d]["test"][0]), panels[d]["test"][1])
                           for d in DOMAINS},
        })
        patch_test[str(seed)] = patch_scores(bundle, "test")
        previous, prev_info = train_previous_cooperation(bundle)
        prev_acc, prev_domains = evaluate_cooperation(bundle, previous)
        arm_rows["previous_cooperation"].append({
            "seed": seed, "reasoning_accuracy": prev_acc,
            "exact_generation_accuracy": prev_acc,
            "retention_accuracy": float(base_ret.float().mean()),
            "per_domain": prev_domains, **prev_info,
        })
        absorption_kinds = {
            "unanchored": "unanchored",
            "full_sgca": "full",
            "parameter_matched_native_only": "native_only",
            "random_donor": "random",
            "unrelated_donor": "unrelated",
            "no_causal_localization": "no_localization",
        }
        for arm, kind in absorption_kinds.items():
            candidate, train_info = train_absorber(bundle, kind=kind,
                                                   layer=selected_layer)
            fold_info = _fold_metrics(candidate, test_x)
            folded: NativeMLP = fold_info.pop("folded_model")  # type: ignore[assignment]
            task_correct = correctness(folded, test_x, test_y)
            ret_correct = correctness(folded, retention_x, retention_y)
            row: Dict[str, object] = {
                "seed": seed,
                "reasoning_accuracy": float(task_correct.float().mean()),
                "exact_generation_accuracy": float(task_correct.float().mean()),
                "retention_accuracy": float(ret_correct.float().mean()),
                "per_domain": {d: _panel_accuracy(folded(panels[d]["test"][0]),
                                                  panels[d]["test"][1]) for d in DOMAINS},
                **train_info, **fold_info,
            }
            arm_rows[arm].append(row)
            if arm == "full_sgca":
                sample = test_x[:1]
                baseline_latency.append(_latency_ms(parent, sample))
                fold_latency.append(_latency_ms(folded, sample))
                adapter_latency.append(_latency_ms(candidate, sample))
        training_receipts[str(seed)] = {
            arm: {k: v for k, v in arm_rows[arm][-1].items()
                  if k not in ("per_domain", "seed")}
            for arm in absorption_kinds
        }
    raw["stage_b_test"] = patch_test
    summaries: Dict[str, object] = {}
    for arm, rows in arm_rows.items():
        summaries[arm] = {
            "reasoning_accuracy": ci95([float(r["reasoning_accuracy"]) for r in rows]),
            "exact_generation_accuracy": ci95([float(r["exact_generation_accuracy"]) for r in rows]),
            "retention_accuracy": ci95([float(r["retention_accuracy"]) for r in rows]),
            "per_seed": rows,
        }
    raw["arms"] = summaries
    raw["training_receipts"] = training_receipts
    latency_inc = (statistics.mean(fold_latency) / statistics.mean(baseline_latency) - 1.0)
    raw["inference"] = {
        "baseline_native_ms_per_example_median": baseline_latency,
        "folded_sgca_ms_per_example_median": fold_latency,
        "adapter_unfolded_ms_per_example_median": adapter_latency,
        "folded_latency_increase_fraction": latency_inc,
        "folded_latency_under_5_percent": latency_inc <= 0.05,
        "method": "single-example CPU median after warmup; fixture-level measurement",
    }
    baseline = summaries["native_baseline"]
    full = summaries["full_sgca"]
    control_names = ("unanchored", "parameter_matched_native_only",
                     "random_donor", "unrelated_donor", "no_causal_localization")
    best_control = "per_seed_maximum_of_preregistered_matched_controls"
    by_seed = {int(r["seed"]): r for r in baseline["per_seed"]}  # type: ignore[index]
    full_by_seed = {int(r["seed"]): r for r in full["per_seed"]}  # type: ignore[index]
    control_rows = {name: {int(r["seed"]): r for r in summaries[name]["per_seed"]}
                    for name in control_names}  # type: ignore[index]
    control_by_seed = {
        s: max(control_names, key=lambda name:
               float(control_rows[name][s]["reasoning_accuracy"]))
        for s in SEEDS
    }
    delta_base = [float(full_by_seed[s]["reasoning_accuracy"]) -
                  float(by_seed[s]["reasoning_accuracy"]) for s in SEEDS]
    delta_control = [float(full_by_seed[s]["reasoning_accuracy"]) -
                     float(control_rows[control_by_seed[s]][s]["reasoning_accuracy"])
                     for s in SEEDS]
    retention_ratio = statistics.mean(
        float(full_by_seed[s]["retention_accuracy"]) /
        max(float(by_seed[s]["retention_accuracy"]), 1e-9) for s in SEEDS)
    qualification = {
        "reasoning_gain_over_native": ci95(delta_base),
        "gain_over_strongest_matched_control": ci95(delta_control),
        "strongest_matched_control": best_control,
        "strongest_control_arm_by_seed": {str(s): control_by_seed[s] for s in SEEDS},
        "retention_ratio_vs_native": retention_ratio,
        "specialization_verified_all_seeds": all(
            bool(bundle["specialization_verified"]) for bundle in bundles),
        "causal_localization_supported": localization_supported,
        "donors_removed_after_fold": all(bool(r["donor_removed"])
                                         for r in summaries["full_sgca"]["per_seed"]),  # type: ignore[index]
        "folded_latency_increase_fraction": latency_inc,
        "criteria": {
            "all_three_specialists_show_heldout_domain_complementarity":
                all(bool(bundle["specialization_verified"]) for bundle in bundles),
            "reasoning_gain_at_least_5pp_and_ci_excludes_zero":
                ci95(delta_base)["mean"] >= 0.05 and ci95(delta_base)["lower"] > 0,
            "retention_at_least_95_percent": retention_ratio >= 0.95,
            "gain_over_strongest_matched_control_at_least_3pp_and_ci_excludes_zero":
                ci95(delta_control)["mean"] >= 0.03 and ci95(delta_control)["lower"] > 0,
            "causal_localization_positive_and_stable": localization_supported,
            "donor_removal_verified": all(bool(r["donor_removed"])
                                          for r in summaries["full_sgca"]["per_seed"]),  # type: ignore[index]
            "folded_latency_increase_at_most_5_percent": latency_inc <= 0.05,
            "exact_generation_not_below_native": ci95(delta_base)["mean"] >= -0.01,
        },
    }
    qualification["verdict"] = (
        "QUALIFIED_ON_PUBLIC_FIXTURE" if all(qualification["criteria"].values())
        else "REJECTED_OR_INCONCLUSIVE_ON_PUBLIC_FIXTURE")
    raw["qualification"] = qualification
    raw["experiment_status"] = "COMPLETE"
    raw["experiment_wall_seconds"] = time.perf_counter() - started
    raw["compute_scope"] = {
        "device": "cpu", "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "threads": torch.get_num_threads(),
        "native_checkpoint_accessed": False,
        "private_data_accessed": False,
        "databricks_submissions": 0,
        "paid_compute": False,
        "gpu_used": False,
    }
    return raw


def main() -> None:
    output = Path(os.environ.get("SGCA_RESULTS_PATH", "sgca_results.json"))
    receipt_path = Path(os.environ.get("SGCA_RECEIPT_PATH", "sgca_execution_receipt.json"))
    receipt: Dict[str, object] = {
        "schema": 1, "workflow_run_id": os.environ.get("GITHUB_RUN_ID"),
        "workflow_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
        "repository": os.environ.get("GITHUB_REPOSITORY"),
        "source_sha": os.environ.get("GITHUB_SHA"),
        "branch": os.environ.get("GITHUB_REF_NAME"),
        "runner_os": os.environ.get("RUNNER_OS"),
        "runner_arch": os.environ.get("RUNNER_ARCH"),
        "paid_compute": False, "gpu_used": False,
        "private_checkpoint_accessed": False, "databricks_submissions": 0,
    }
    try:
        result = run_experiment()
        receipt.update({"conclusion": "success", "qualification":
                        result["qualification"]["verdict"],
                        "experiment_wall_seconds": result["experiment_wall_seconds"],
                        "seeds": list(SEEDS)})
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n",
                                encoding="utf-8")
        print(json.dumps({"qualification": result["qualification"],
                          "experiment_wall_seconds": result["experiment_wall_seconds"]},
                         sort_keys=True))
    except Exception as exc:
        receipt.update({"conclusion": "failure", "error_type": type(exc).__name__,
                        "error": str(exc)[:500]})
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n",
                                encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
