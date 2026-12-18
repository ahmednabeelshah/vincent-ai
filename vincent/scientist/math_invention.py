"""Section 4: Advanced Mathematical Invention Engine (`AdvancedMathInventor`).

Extends `vincent.vri.math_discovery` with:
  - Algebraic simplification & canonicalization (`simplify_expr`)
  - Functional equivalence & trivial-recombination detection (`assess_mathematical_novelty`)
    against known predefined mathematical baselines (silu, tanh, sigmoid, gelu_approx,
    softplus, identity, neg, sin) — never claiming novelty without measured functional distance
  - Six mathematical discovery targets:
      1. Novel activation functions
      2. Novel gradient propagation / trust-region damping laws
      3. Learning and optimization update equations
      4. Neural memory update equations
      5. Adaptive information routing equations
      6. Stability-preserving & complexity-reducing residual transformations
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.nn import functional as F

from vincent.vri.math_discovery import (
    BINARY_OPS,
    UNARY_OPS,
    ExprNode,
    MathDiscoveryEngine,
    SymbolicProgram,
    check_dimensional_and_numerical_consistency,
    evaluate_expr,
)

from .contracts import require, stable_digest


def simplify_expr(node: ExprNode) -> ExprNode:
    """Algebraic simplification & canonicalization of symbolic ExprNode trees."""
    if node.op in ("var", "const"):
        return node

    if node.op in UNARY_OPS and node.left is not None:
        child = simplify_expr(node.left)
        # Double negation elimination
        if node.op == "neg" and child.op == "neg" and child.left is not None:
            return child.left
        # Constant folding for unary ops
        if child.op == "const":
            c = float(child.value)
            t = torch.tensor([c], dtype=torch.float32)
            with torch.no_grad():
                val = float(evaluate_expr(ExprNode(op=node.op, left=child, dimension="scalar"), {"_": t}).item())
            if math.isfinite(val):
                return ExprNode(op="const", value=round(val, 5), dimension="scalar")
        return ExprNode(op=node.op, left=child, dimension=node.dimension)

    if node.op in BINARY_OPS and node.left is not None and node.right is not None:
        left = simplify_expr(node.left)
        right = simplify_expr(node.right)

        # Constant folding for binary ops
        if left.op == "const" and right.op == "const":
            t = torch.tensor([0.0], dtype=torch.float32)
            with torch.no_grad():
                val = float(
                    evaluate_expr(ExprNode(op=node.op, left=left, right=right, dimension="scalar"), {"_": t}).item()
                )
            if math.isfinite(val):
                return ExprNode(op="const", value=round(val, 5), dimension="scalar")

        # Additive & multiplicative identities
        if node.op == "add":
            if left.op == "const" and abs(float(left.value)) < 1e-6:
                return right
            if right.op == "const" and abs(float(right.value)) < 1e-6:
                return left
            if left.digest() == right.digest():
                return ExprNode(
                    op="mul",
                    left=ExprNode(op="const", value=2.0, dimension="scalar"),
                    right=left,
                    dimension=node.dimension,
                )
        elif node.op == "sub":
            if right.op == "const" and abs(float(right.value)) < 1e-6:
                return left
            if left.digest() == right.digest():
                return ExprNode(op="const", value=0.0, dimension="scalar")
        elif node.op == "mul":
            if (left.op == "const" and abs(float(left.value)) < 1e-6) or (
                right.op == "const" and abs(float(right.value)) < 1e-6
            ):
                return ExprNode(op="const", value=0.0, dimension="scalar")
            if left.op == "const" and abs(float(left.value) - 1.0) < 1e-6:
                return right
            if right.op == "const" and abs(float(right.value) - 1.0) < 1e-6:
                return left
        elif node.op == "safe_div":
            if right.op == "const" and abs(float(right.value) - 1.0) < 1e-6:
                return left
            if left.digest() == right.digest():
                return ExprNode(op="const", value=1.0, dimension="scalar")

        return ExprNode(op=node.op, left=left, right=right, dimension=node.dimension)

    return node


def _known_1d_baselines(x: torch.Tensor) -> Dict[str, torch.Tensor]:
    return {
        "identity": x,
        "neg": -x,
        "tanh": torch.tanh(x),
        "sigmoid": torch.sigmoid(x),
        "silu": F.silu(x),
        "gelu": F.gelu(x),
        "softplus": F.softplus(x),
        "relu": F.relu(x),
        "sin": torch.sin(x),
        "exp_neg_sq": torch.exp(-(x.pow(2))),
    }


@dataclass(frozen=True)
class MathematicalNoveltyReport:
    """Honest equivalence & novelty assessment against known baselines and prior archive."""

    program_id: str
    role: str
    raw_formula: str
    simplified_formula: str
    nodes_removed_by_simplification: int
    classification: str  # "predefined_equivalent" | "trivial_recombination" | "genuinely_distinct_candidate"
    nearest_known_baseline: str
    min_l2_distance_to_known: float
    min_l2_distance_to_archive: float
    functional_signature: Tuple[float, ...]
    mathematically_novel_proven: bool = False  # Never claim mathematical breakthrough from synthetic fit alone

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MathematicalDiscoveryRecord:
    """Complete verified mathematical invention including simplified AST and novelty audit."""

    program: SymbolicProgram
    novelty: MathematicalNoveltyReport
    dimensional_and_numerical_ok: bool
    validation_metrics: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "program_id": self.program.program_id,
            "role": self.program.role,
            "formula_str": self.program.formula_str,
            "search_method": self.program.search_method,
            "fit_loss": self.program.fit_loss,
            "program": self.program.to_dict(),
            "novelty": self.novelty.to_dict(),
            "dimensional_and_numerical_ok": self.dimensional_and_numerical_ok,
            "validation_metrics": dict(self.validation_metrics),
        }


class AdvancedMathInventor:
    """Synthesizes, simplifies, verifies, and novelty-audits mathematical neural mechanisms."""

    def __init__(self, seed: int = 261218) -> None:
        self.seed = int(seed)
        self.base_engine = MathDiscoveryEngine(seed=seed)
        self._archive_signatures: List[Tuple[str, torch.Tensor]] = []

    def _probe_env(self, variables: Sequence[str]) -> Dict[str, torch.Tensor]:
        grid = torch.linspace(-3.5, 3.5, 48, dtype=torch.float32).unsqueeze(0)
        env: Dict[str, torch.Tensor] = {}
        for idx, v in enumerate(sorted(variables)):
            if idx == 0:
                env[v] = grid
            elif idx == 1:
                env[v] = torch.cos(grid * 1.1)
            elif idx == 2:
                env[v] = torch.sqrt(grid.pow(2) + 0.15)
            else:
                env[v] = torch.sin(grid * 0.7 + idx)
        return env

    def assess_mathematical_novelty(
        self,
        *,
        raw_program: SymbolicProgram,
        simplified_expr: ExprNode,
    ) -> MathematicalNoveltyReport:
        """Compare candidate functionally against predefined baselines & prior discoveries."""
        env = self._probe_env(raw_program.variables)
        with torch.no_grad():
            y = evaluate_expr(simplified_expr, env).reshape(-1)
            y_norm = (y - y.mean()) / (y.std().clamp_min(1e-5))

            x0 = env[sorted(raw_program.variables)[0]].reshape(-1)
            nearest_name = "none"
            min_known_dist = float("inf")
            for bname, bval in _known_1d_baselines(x0).items():
                bn = (bval - bval.mean()) / (bval.std().clamp_min(1e-5))
                dist = float(torch.sqrt((y_norm - bn).pow(2).mean()).item())
                if dist < min_known_dist:
                    min_known_dist = dist
                    nearest_name = bname

            min_arch_dist = float("inf")
            for _pid, prev_sig in self._archive_signatures:
                dist = float(torch.sqrt((y_norm - prev_sig).pow(2).mean()).item())
                min_arch_dist = min(min_arch_dist, dist)

        # Honest classification separating predefined equivalents & trivial recombinations
        if min_known_dist < 0.08:
            classification = "predefined_equivalent"
        elif min_known_dist < 0.22 or (math.isfinite(min_arch_dist) and min_arch_dist < 0.08) or simplified_expr.size() <= 2:
            classification = "trivial_recombination"
        else:
            classification = "genuinely_distinct_candidate"

        sig_sample = tuple(round(float(y_norm[i].item()), 4) for i in range(0, y_norm.numel(), 6))
        self._archive_signatures.append((raw_program.program_id, y_norm.detach().clone()))

        return MathematicalNoveltyReport(
            program_id=raw_program.program_id,
            role=raw_program.role,
            raw_formula=raw_program.formula_str,
            simplified_formula=simplified_expr.to_string(),
            nodes_removed_by_simplification=max(0, raw_program.expression.size() - simplified_expr.size()),
            classification=classification,
            nearest_known_baseline=nearest_name,
            min_l2_distance_to_known=round(min_known_dist, 5) if math.isfinite(min_known_dist) else -1.0,
            min_l2_distance_to_archive=round(min_arch_dist, 5) if math.isfinite(min_arch_dist) else -1.0,
            functional_signature=sig_sample,
            mathematically_novel_proven=False,
        )

    def _finalize(
        self,
        raw_prog: SymbolicProgram,
        var_dims: Dict[str, str],
    ) -> MathematicalDiscoveryRecord:
        simp = simplify_expr(raw_prog.expression)
        ok, reasons, vmetrics = check_dimensional_and_numerical_consistency(simp, var_dims)
        if not ok:
            simp = raw_prog.expression
            ok, reasons, vmetrics = check_dimensional_and_numerical_consistency(simp, var_dims)
        require(ok, f"Math discovery failed verification: {reasons}")
        pid = f"advmath-{stable_digest([raw_prog.role, simp.digest(), raw_prog.search_method])[:12]}"
        clean_prog = SymbolicProgram(
            program_id=pid,
            role=raw_prog.role,
            variables=raw_prog.variables,
            expression=simp,
            formula_str=simp.to_string(),
            search_method=raw_prog.search_method,
            fit_loss=raw_prog.fit_loss,
            validation_metrics=vmetrics,
            learnable_scale_init=raw_prog.learnable_scale_init,
        )
        novelty = self.assess_mathematical_novelty(raw_program=raw_prog, simplified_expr=simp)
        return MathematicalDiscoveryRecord(
            program=clean_prog,
            novelty=novelty,
            dimensional_and_numerical_ok=ok,
            validation_metrics=vmetrics,
        )

    def invent_activation(self, *, seed: int = 261218, use_differentiable: bool = False) -> MathematicalDiscoveryRecord:
        prog = self.base_engine.synthesize_activation(seed=seed, use_differentiable=use_differentiable)
        return self._finalize(prog, {"x": "tensor"})

    def invent_gradient_propagation_rule(self, *, seed: int = 261218) -> MathematicalDiscoveryRecord:
        """Discover a bounded trust-region gradient damping law f(g, h) preserving direction & stability."""
        gen = torch.Generator().manual_seed(seed + 101)
        g = torch.randn(1, 48, generator=gen) * 3.0
        h = torch.randn(1, 48, generator=gen)
        target = g / torch.sqrt(1.0 + g.pow(2) + 0.25 * h.pow(2))
        prog = self.base_engine.discover_symbolic_equation(
            role="gradient_propagation",
            var_dims={"g": "tensor", "h": "tensor"},
            input_batches={"g": g, "h": h},
            target=target,
            generations=7,
            population_size=14,
            seed=seed + 101,
        )
        return self._finalize(prog, {"g": "tensor", "h": "tensor"})

    def invent_optimizer_equation(self, *, seed: int = 261218) -> MathematicalDiscoveryRecord:
        prog = self.base_engine.synthesize_optimizer_rule(seed=seed)
        return self._finalize(prog, {"g": "tensor", "m": "tensor", "v": "tensor", "w": "tensor"})

    def invent_memory_update_equation(self, *, seed: int = 261218) -> MathematicalDiscoveryRecord:
        prog = self.base_engine.synthesize_memory_rule(seed=seed)
        return self._finalize(prog, {"s": "tensor", "x": "tensor"})

    def invent_adaptive_routing_equation(self, *, seed: int = 261218) -> MathematicalDiscoveryRecord:
        """Discover an adaptive information routing weight law f(q, k)."""
        gen = torch.Generator().manual_seed(seed + 211)
        q = torch.randn(1, 48, generator=gen)
        k = torch.randn(1, 48, generator=gen)
        target = torch.sigmoid(q * k - 0.2 * (q - k).pow(2))
        prog = self.base_engine.discover_symbolic_equation(
            role="adaptive_routing",
            var_dims={"q": "tensor", "k": "tensor"},
            input_batches={"q": q, "k": k},
            target=target,
            generations=7,
            population_size=14,
            seed=seed + 211,
        )
        return self._finalize(prog, {"q": "tensor", "k": "tensor"})

    def invent_stability_transform(self, *, seed: int = 261218) -> MathematicalDiscoveryRecord:
        """Discover a stability-preserving residual transformation f(h, delta) preventing norm explosion."""
        gen = torch.Generator().manual_seed(seed + 307)
        h = torch.randn(1, 48, generator=gen)
        delta = torch.randn(1, 48, generator=gen) * 2.0
        target = h + torch.tanh(delta) / (1.0 + 0.2 * h.abs())
        prog = self.base_engine.discover_symbolic_equation(
            role="stability_transform",
            var_dims={"h": "tensor", "delta": "tensor"},
            input_batches={"h": h, "delta": delta},
            target=target,
            generations=7,
            population_size=14,
            seed=seed + 307,
        )
        return self._finalize(prog, {"h": "tensor", "delta": "tensor"})
