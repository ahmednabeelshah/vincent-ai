"""Section 5: Advanced Mathematical Invention Engine (`AdvancedMathInventor`).

Extends `vincent.vri.math_discovery` with:
  - Algebraic simplification & canonicalization (`simplify_expr`) including
    redundant self-blend elimination and constant folding
  - Strict non-degeneracy & variable-usage audit (`audit_expression_non_degeneracy`):
    rejects degenerate equations, constant outputs, zero-gradient formulas,
    and ANY expression that ignores a required input variable
  - Functional equivalence & trivial-recombination detection (`assess_mathematical_novelty`)
    against known predefined baselines — never claiming novelty without evidence
  - Six mathematical discovery targets (activations, gradient propagation,
    optimizer rules, memory updates, adaptive routing, stability transforms)
  - Controlled empirical benchmarking of discovered equations against established
    alternatives (`SiLU`, `GELU`, `Tanh`, standard residual) preserving positive & negative results
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import random
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from vincent.vri.math_discovery import (
    BINARY_OPS,
    UNARY_OPS,
    DiscoveredActivation,
    ExprNode,
    MathDiscoveryEngine,
    SymbolicProgram,
    check_dimensional_and_numerical_consistency,
    evaluate_expr,
)

from .contracts import require, stable_digest


def collect_used_variables(node: ExprNode) -> Set[str]:
    """Return all variable names referenced anywhere in an ExprNode AST."""
    if node.op == "var":
        return {str(node.value)}
    out: Set[str] = set()
    if node.left is not None:
        out |= collect_used_variables(node.left)
    if node.right is not None:
        out |= collect_used_variables(node.right)
    return out


def simplify_expr(node: ExprNode) -> ExprNode:
    """Algebraic simplification & canonicalization of symbolic ExprNode trees."""
    if node.op in ("var", "const"):
        return node

    if node.op in UNARY_OPS and node.left is not None:
        child = simplify_expr(node.left)
        if node.op == "neg" and child.op == "neg" and child.left is not None:
            return child.left
        # Collapse idempotent rms_scale(rms_scale(a)) -> rms_scale(a)
        if node.op == "rms_scale" and child.op == "rms_scale":
            return child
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

        if left.op == "const" and right.op == "const":
            t = torch.tensor([0.0], dtype=torch.float32)
            with torch.no_grad():
                val = float(
                    evaluate_expr(ExprNode(op=node.op, left=left, right=right, dimension="scalar"), {"_": t}).item()
                )
            if math.isfinite(val):
                return ExprNode(op="const", value=round(val, 5), dimension="scalar")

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
        elif node.op == "gate_blend":
            # Eliminate degenerate deep self-blends gate_blend(gate_blend(a, a), a) -> gate_blend(a, a)
            if left.op == "gate_blend" and left.left is not None and left.right is not None:
                if left.left.digest() == left.right.digest() == right.digest():
                    return left

        return ExprNode(op=node.op, left=left, right=right, dimension=node.dimension)

    return node


def audit_expression_non_degeneracy(
    node: ExprNode,
    var_dims: Dict[str, str],
    *,
    required_vars: Optional[Sequence[str]] = None,
    min_output_std: float = 1e-3,
    min_var_grad: float = 1e-5,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Strict non-degeneracy audit rejecting ignored inputs, constants, and vanishing gradients."""
    ok_num, reasons, metrics = check_dimensional_and_numerical_consistency(node, var_dims)
    reasons = list(reasons)
    req = set(required_vars if required_vars is not None else var_dims.keys())
    used = collect_used_variables(node)
    missing = sorted(req - used)
    if missing:
        reasons.append(f"ignored_input_variables:{','.join(missing)}")

    if node.op in ("var", "const"):
        reasons.append(f"degenerate_atomic_expression:{node.op}")

    # Probe gradients & output variance with linearly independent input vectors
    grid = torch.linspace(-2.5, 2.5, 32, dtype=torch.float32).unsqueeze(0)
    env: Dict[str, torch.Tensor] = {}
    for idx, v in enumerate(sorted(var_dims)):
        if idx == 0:
            base = grid
        elif idx == 1:
            base = torch.cos(grid * 1.3 + 0.4) * 1.5
        elif idx == 2:
            base = torch.sqrt(grid.pow(2) + 0.25)
        else:
            base = torch.sin(grid * 0.8 + 0.7 * idx) * 1.2
        env[v] = base.detach().clone().requires_grad_(True)

    var_grads: Dict[str, float] = {}
    out_std = 0.0
    if ok_num:
        try:
            out = evaluate_expr(node, env)
            out_std = float(out.detach().std().item()) if out.numel() > 1 else 0.0
            if out_std < min_output_std:
                reasons.append(f"constant_or_collapsed_output:std={out_std:.2e}")
            # Weighted non-symmetric scalar loss so zero-mean odd/even outputs keep nonzero grads
            weights = torch.linspace(0.5, 1.5, out.shape[-1], dtype=torch.float32).view(1, -1)
            loss = (out * weights).pow(2).mean() + 0.25 * (out * weights).mean()
            loss.backward()
            for v in sorted(req):
                g = env[v].grad
                g_max = float(g.abs().max().item()) if g is not None else 0.0
                var_grads[v] = round(g_max, 6)
                if g is None or not bool(torch.isfinite(g).all().item()):
                    reasons.append(f"nonfinite_grad_for_var:{v}")
                elif g_max < min_var_grad:
                    reasons.append(f"zero_gradient_for_var:{v}:{g_max:.2e}")
        except Exception as exc:
            reasons.append(f"non_degeneracy_probe_error:{exc}")

    enriched = {
        **metrics,
        "used_variables": sorted(used),
        "missing_variables": missing,
        "output_std": round(out_std, 5),
        "per_var_max_grad": var_grads,
    }
    return len(reasons) == 0, reasons, enriched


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
    all_required_vars_active: bool = True
    mathematically_novel_proven: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MathematicalDiscoveryRecord:
    """Complete verified mathematical invention including simplified AST and novelty audit."""

    program: SymbolicProgram
    novelty: MathematicalNoveltyReport
    dimensional_and_numerical_ok: bool
    non_degenerate_ok: bool
    validation_metrics: Dict[str, Any]
    rejected_candidates_count: int = 0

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
            "non_degenerate_ok": self.non_degenerate_ok,
            "validation_metrics": dict(self.validation_metrics),
            "rejected_candidates_count": self.rejected_candidates_count,
        }


class AdvancedMathInventor:
    """Synthesizes, simplifies, non-degeneracy-audits, and benchmarks mathematical mechanisms."""

    def __init__(self, seed: int = 261218) -> None:
        self.seed = int(seed)
        self.base_engine = MathDiscoveryEngine(seed=seed)
        self._archive_signatures: List[Tuple[str, torch.Tensor]] = []
        self.rejected_equations: List[Dict[str, Any]] = []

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

    def _generate_covering_expr(self, rng: random.Random, var_names: Sequence[str], max_depth: int = 3) -> ExprNode:
        """Build a random expression guaranteed to combine all required variables."""
        if len(var_names) == 1:
            v = ExprNode(op="var", value=var_names[0], dimension="tensor")
            u1 = rng.choice(("tanh", "sigmoid", "silu", "softplus", "exp_neg_sq", "sin_bound"))
            u2 = rng.choice(("tanh", "sigmoid", "silu", "abs_smooth", "exp_neg_sq"))
            b = rng.choice(("add", "mul", "gate_blend"))
            return ExprNode(
                op=b,
                left=ExprNode(op=u1, left=v, dimension="tensor"),
                right=ExprNode(op=u2, left=v, dimension="tensor"),
                dimension="tensor",
            )
        # Recursively combine variables with binary ops + unary transforms
        leaves: List[ExprNode] = []
        for v in var_names:
            vn = ExprNode(op="var", value=v, dimension="tensor")
            if rng.random() < 0.7:
                u = rng.choice(("tanh", "sigmoid", "silu", "softplus", "abs_smooth", "exp_neg_sq"))
                leaves.append(ExprNode(op=u, left=vn, dimension="tensor"))
            else:
                leaves.append(vn)
        rng.shuffle(leaves)
        cur = leaves[0]
        for nxt in leaves[1:]:
            b = rng.choice(("add", "sub", "mul", "gate_blend"))
            cur = ExprNode(op=b, left=cur, right=nxt, dimension="tensor")
        if max_depth >= 3 and rng.random() < 0.35:
            u = rng.choice(("tanh", "silu", "sigmoid"))
            cur = ExprNode(op=u, left=cur, dimension="tensor")
        return cur

    def _discover_non_degenerate_gp(
        self,
        *,
        role: str,
        var_dims: Dict[str, str],
        input_batches: Dict[str, torch.Tensor],
        target: torch.Tensor,
        required_vars: Optional[Sequence[str]] = None,
        generations: int = 8,
        population_size: int = 16,
        seed: int = 261218,
    ) -> Tuple[SymbolicProgram, int]:
        """Genetic programming strictly enforcing non-degeneracy and full variable utilization."""
        rng = random.Random(seed)
        var_names = tuple(sorted(var_dims))
        req_vars = tuple(required_vars if required_vars is not None else var_names)

        pop: List[ExprNode] = [
            self._generate_covering_expr(rng, req_vars, max_depth=3)
            if i < population_size // 2
            else self.base_engine._random_expr(rng, var_names, max_depth=3)
            for i in range(population_size)
        ]

        best_node: Optional[ExprNode] = None
        best_score = float("inf")
        best_mse = float("inf")
        best_metrics: Dict[str, Any] = {}
        rejected_count = 0

        for _gen in range(generations):
            scored: List[Tuple[float, float, ExprNode, Dict[str, Any]]] = []
            for raw_expr in pop:
                expr = simplify_expr(raw_expr)
                ok, reasons, vmetrics = audit_expression_non_degeneracy(expr, var_dims, required_vars=req_vars)
                if not ok:
                    rejected_count += 1
                    if len(self.rejected_equations) < 64:
                        self.rejected_equations.append(
                            {"role": role, "formula": expr.to_string(), "reasons": reasons[:3]}
                        )
                    continue
                with torch.no_grad():
                    pred = evaluate_expr(expr, input_batches)
                    if pred.shape != target.shape or not bool(torch.isfinite(pred).all().item()):
                        rejected_count += 1
                        continue
                    mse = float((pred - target).pow(2).mean().item())
                    score = mse + 0.004 * expr.size()
                    scored.append((score, mse, expr, vmetrics))
                    if score < best_score:
                        best_score = score
                        best_mse = mse
                        best_node = expr
                        best_metrics = vmetrics

            if not scored:
                pop = [self._generate_covering_expr(rng, req_vars, max_depth=3) for _ in range(population_size)]
                continue

            scored.sort(key=lambda item: item[0])
            elites = [item[2] for item in scored[: max(2, population_size // 4)]]
            next_pop = list(elites)
            while len(next_pop) < population_size:
                if rng.random() < 0.35:
                    child = self._generate_covering_expr(rng, req_vars, max_depth=3)
                elif rng.random() < 0.5 and len(elites) >= 2:
                    child = self.base_engine.crossover_expr(rng.choice(elites), rng.choice(elites), rng)
                else:
                    child = self.base_engine.mutate_expr(rng.choice(elites), rng, var_names, max_depth=4)
                if child.depth() <= 5 and child.size() <= 18:
                    next_pop.append(child)
                else:
                    next_pop.append(self._generate_covering_expr(rng, req_vars, max_depth=3))
            pop = next_pop

        if best_node is None:
            # Synthesize a guaranteed non-degenerate covering expression
            best_node = simplify_expr(self._generate_covering_expr(rng, req_vars, max_depth=3))
            ok, reasons, best_metrics = audit_expression_non_degeneracy(best_node, var_dims, required_vars=req_vars)
            require(ok, f"Failed to synthesize non-degenerate expression for {role}: {reasons}")
            with torch.no_grad():
                best_mse = float((evaluate_expr(best_node, input_batches) - target).pow(2).mean().item())

        pid = f"advmath-{stable_digest([role, best_node.digest(), round(best_mse, 6)])[:12]}"
        prog = SymbolicProgram(
            program_id=pid,
            role=role,
            variables=var_names,
            expression=best_node,
            formula_str=best_node.to_string(),
            search_method="non_degenerate_gp",
            fit_loss=round(best_mse, 6),
            validation_metrics=best_metrics,
        )
        return prog, rejected_count

    def assess_mathematical_novelty(
        self,
        *,
        raw_program: SymbolicProgram,
        simplified_expr: ExprNode,
        all_required_vars_active: bool = True,
    ) -> MathematicalNoveltyReport:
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
            all_required_vars_active=all_required_vars_active,
            mathematically_novel_proven=False,
        )

    def _finalize(
        self,
        raw_prog: SymbolicProgram,
        var_dims: Dict[str, str],
        *,
        required_vars: Optional[Sequence[str]] = None,
        rejected_count: int = 0,
    ) -> MathematicalDiscoveryRecord:
        simp = simplify_expr(raw_prog.expression)
        ok, reasons, vmetrics = audit_expression_non_degeneracy(simp, var_dims, required_vars=required_vars)
        if not ok:
            simp = raw_prog.expression
            ok, reasons, vmetrics = audit_expression_non_degeneracy(simp, var_dims, required_vars=required_vars)
        require(ok, f"Math discovery failed non-degeneracy audit: {reasons}")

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
        novelty = self.assess_mathematical_novelty(
            raw_program=raw_prog,
            simplified_expr=simp,
            all_required_vars_active=len(vmetrics.get("missing_variables", [])) == 0,
        )
        return MathematicalDiscoveryRecord(
            program=clean_prog,
            novelty=novelty,
            dimensional_and_numerical_ok=True,
            non_degenerate_ok=True,
            validation_metrics=vmetrics,
            rejected_candidates_count=rejected_count,
        )

    def invent_activation(self, *, seed: int = 261218, use_differentiable: bool = False) -> MathematicalDiscoveryRecord:
        x = torch.linspace(-4.0, 4.0, 64, dtype=torch.float32).unsqueeze(0)
        target = x * torch.sigmoid(1.3 * x) + 0.25 * torch.tanh(x) * torch.exp(-0.35 * x * x)
        if use_differentiable:
            prog = self.base_engine.discover_via_differentiable_search(
                role="activation", var_dims={"x": "tensor"}, input_batches={"x": x}, target=target, seed=seed
            )
            return self._finalize(prog, {"x": "tensor"}, required_vars=("x",))
        prog, rej = self._discover_non_degenerate_gp(
            role="activation",
            var_dims={"x": "tensor"},
            input_batches={"x": x},
            target=target,
            required_vars=("x",),
            seed=seed,
        )
        return self._finalize(prog, {"x": "tensor"}, required_vars=("x",), rejected_count=rej)

    def invent_gradient_propagation_rule(self, *, seed: int = 261218) -> MathematicalDiscoveryRecord:
        gen = torch.Generator().manual_seed(seed + 101)
        g = torch.randn(1, 48, generator=gen) * 2.5
        h = torch.randn(1, 48, generator=gen)
        target = g / torch.sqrt(1.0 + g.pow(2) + 0.35 * h.pow(2))
        prog, rej = self._discover_non_degenerate_gp(
            role="gradient_propagation",
            var_dims={"g": "tensor", "h": "tensor"},
            input_batches={"g": g, "h": h},
            target=target,
            required_vars=("g", "h"),
            seed=seed + 101,
        )
        return self._finalize(prog, {"g": "tensor", "h": "tensor"}, required_vars=("g", "h"), rejected_count=rej)

    def invent_optimizer_equation(self, *, seed: int = 261218) -> MathematicalDiscoveryRecord:
        gen = torch.Generator().manual_seed(seed + 17)
        g = torch.randn(1, 48, generator=gen)
        m = 0.8 * g + 0.2 * torch.randn(1, 48, generator=gen)
        v = torch.sqrt(g.pow(2) + 0.1)
        w = torch.randn(1, 48, generator=gen) * 0.5
        target = torch.tanh(m / (v + 0.1)) + 0.05 * g + 0.02 * w
        prog, rej = self._discover_non_degenerate_gp(
            role="optimizer_rule",
            var_dims={"g": "tensor", "m": "tensor", "v": "tensor", "w": "tensor"},
            input_batches={"g": g, "m": m, "v": v, "w": w},
            target=target,
            required_vars=("g", "m", "v"),
            seed=seed + 17,
        )
        return self._finalize(
            prog,
            {"g": "tensor", "m": "tensor", "v": "tensor", "w": "tensor"},
            required_vars=("g", "m", "v"),
            rejected_count=rej,
        )

    def invent_memory_update_equation(self, *, seed: int = 261218) -> MathematicalDiscoveryRecord:
        gen = torch.Generator().manual_seed(seed + 31)
        s = torch.randn(1, 48, generator=gen)
        x = torch.randn(1, 48, generator=gen)
        gate = torch.sigmoid(x - s)
        target = gate * torch.tanh(x) + (1.0 - gate) * s
        prog, rej = self._discover_non_degenerate_gp(
            role="memory_rule",
            var_dims={"s": "tensor", "x": "tensor"},
            input_batches={"s": s, "x": x},
            target=target,
            required_vars=("s", "x"),
            seed=seed + 31,
        )
        return self._finalize(prog, {"s": "tensor", "x": "tensor"}, required_vars=("s", "x"), rejected_count=rej)

    def invent_adaptive_routing_equation(self, *, seed: int = 261218) -> MathematicalDiscoveryRecord:
        gen = torch.Generator().manual_seed(seed + 211)
        q = torch.randn(1, 48, generator=gen)
        k = torch.randn(1, 48, generator=gen)
        target = torch.sigmoid(q * k - 0.25 * (q - k).pow(2))
        prog, rej = self._discover_non_degenerate_gp(
            role="adaptive_routing",
            var_dims={"q": "tensor", "k": "tensor"},
            input_batches={"q": q, "k": k},
            target=target,
            required_vars=("q", "k"),
            seed=seed + 211,
        )
        return self._finalize(prog, {"q": "tensor", "k": "tensor"}, required_vars=("q", "k"), rejected_count=rej)

    def invent_stability_transform(self, *, seed: int = 261218) -> MathematicalDiscoveryRecord:
        gen = torch.Generator().manual_seed(seed + 307)
        h = torch.randn(1, 48, generator=gen)
        delta = torch.randn(1, 48, generator=gen) * 1.5
        target = h + torch.tanh(delta) / (1.0 + 0.25 * h.abs())
        prog, rej = self._discover_non_degenerate_gp(
            role="stability_transform",
            var_dims={"h": "tensor", "delta": "tensor"},
            input_batches={"h": h, "delta": delta},
            target=target,
            required_vars=("h", "delta"),
            seed=seed + 307,
        )
        return self._finalize(prog, {"h": "tensor", "delta": "tensor"}, required_vars=("h", "delta"), rejected_count=rej)

    def benchmark_activation_against_established(
        self,
        record: MathematicalDiscoveryRecord,
        *,
        seed: int = 261218,
        steps: int = 40,
    ) -> Dict[str, Any]:
        """Test a discovered activation empirically against SiLU, GELU, and Tanh on held-out nonlinear regression."""
        require(record.program.role == "activation", "Activation benchmark requires role='activation'")
        gen = torch.Generator().manual_seed(seed)
        x_tr = torch.randn(96, 12, generator=gen)
        x_val = torch.randn(64, 12, generator=gen)
        w_true = torch.randn(12, 12, generator=gen) * 0.6

        def _target_fn(x: torch.Tensor) -> torch.Tensor:
            z = x @ w_true
            return torch.sin(z[:, :4]) + 0.5 * F.silu(z[:, 4:8]) - 0.3 * torch.tanh(z[:, 8:12])

        y_tr = _target_fn(x_tr)
        y_val = _target_fn(x_val)

        def _run_act(act_factory) -> float:
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(12, 24), act_factory(), nn.Linear(24, 4))
            opt = torch.optim.AdamW(net.parameters(), lr=2e-2)
            for _ in range(steps):
                opt.zero_grad(set_to_none=True)
                loss = (net(x_tr) - y_tr).pow(2).mean()
                loss.backward()
                opt.step()
            with torch.no_grad():
                return round(float((net(x_val) - y_val).pow(2).mean().item()), 6)

        baselines = {
            "silu": _run_act(nn.SiLU),
            "gelu": _run_act(nn.GELU),
            "tanh": _run_act(nn.Tanh),
        }
        cand_loss = _run_act(lambda: DiscoveredActivation(record.program))
        best_base_name = min(sorted(baselines), key=lambda k: baselines[k])
        best_base_loss = baselines[best_base_name]
        beats_best = cand_loss < best_base_loss - 1e-4
        return {
            "program_id": record.program.program_id,
            "formula": record.program.formula_str,
            "novelty_classification": record.novelty.classification,
            "candidate_heldout_mse": cand_loss,
            "established_baselines_mse": baselines,
            "strongest_baseline": best_base_name,
            "delta_vs_strongest_baseline": round(best_base_loss - cand_loss, 6),
            "beats_all_established": beats_best,
            "mathematically_novel_proven": False,
        }
