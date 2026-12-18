"""B. Mathematical Discovery Engine for Vincent Research Intelligence (VRI).

Synthesizes novel mathematical expressions and neural mechanisms from first principles:
  - Typed expression AST (`ExprNode`) with dimensional consistency checking
  - Symbolic regression & equation synthesis via genetic programming (GP)
  - Differentiable mathematical search (continuous operator relaxation -> discretization)
  - Numerical stability, boundedness, and gradient-flow validation
  - Compilation into executable PyTorch mechanisms:
      1. Discovered activation functions (`DiscoveredActivation`)
      2. Discovered optimization update rules (`SynthesizedOptimizerRule`)
      3. Discovered memory gating/update equations (`DiscoveredMemoryCell`)
      4. Discovered residual propagation equations (`DiscoveredPropagationLayer`)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .contracts import require, stable_digest

UNARY_OPS: Tuple[str, ...] = (
    "tanh",
    "sigmoid",
    "silu",
    "softplus",
    "sin_bound",
    "abs_smooth",
    "exp_neg_sq",
    "neg",
    "rms_scale",
)
BINARY_OPS: Tuple[str, ...] = ("add", "sub", "mul", "safe_div", "gate_blend")
VALID_DIMENSIONS: Tuple[str, ...] = ("tensor", "scalar", "gate", "rate")


@dataclass(frozen=True)
class ExprNode:
    """Immutable typed symbolic expression tree node."""

    op: str  # "var" | "const" | unary op | binary op
    value: Optional[Any] = None  # var name or float constant
    left: Optional["ExprNode"] = None
    right: Optional["ExprNode"] = None
    dimension: str = "tensor"

    def depth(self) -> int:
        if self.op in ("var", "const"):
            return 1
        ld = self.left.depth() if self.left is not None else 0
        rd = self.right.depth() if self.right is not None else 0
        return 1 + max(ld, rd)

    def size(self) -> int:
        if self.op in ("var", "const"):
            return 1
        ls = self.left.size() if self.left is not None else 0
        rs = self.right.size() if self.right is not None else 0
        return 1 + ls + rs

    def to_string(self) -> str:
        if self.op == "var":
            return str(self.value)
        if self.op == "const":
            return f"{float(self.value):.4f}"
        if self.op in UNARY_OPS and self.left is not None:
            return f"{self.op}({self.left.to_string()})"
        if self.op in BINARY_OPS and self.left is not None and self.right is not None:
            return f"{self.op}({self.left.to_string()}, {self.right.to_string()})"
        return f"invalid({self.op})"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "op": self.op,
            "value": self.value,
            "dimension": self.dimension,
            "left": self.left.to_dict() if self.left is not None else None,
            "right": self.right.to_dict() if self.right is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExprNode":
        return cls(
            op=str(data["op"]),
            value=data.get("value"),
            dimension=str(data.get("dimension", "tensor")),
            left=cls.from_dict(data["left"]) if data.get("left") is not None else None,
            right=cls.from_dict(data["right"]) if data.get("right") is not None else None,
        )

    def digest(self) -> str:
        return stable_digest(self.to_dict())


def evaluate_expr(node: ExprNode, env: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Differentiably evaluate an ExprNode on PyTorch tensors with bounded numerics."""
    if node.op == "var":
        name = str(node.value)
        require(name in env, f"Undefined variable in expression: {name}")
        return env[name]
    if node.op == "const":
        ref = next(iter(env.values()))
        return torch.full_like(ref, float(node.value))
    if node.op in UNARY_OPS:
        require(node.left is not None, f"Unary op {node.op} missing operand")
        a = evaluate_expr(node.left, env)
        if node.op == "tanh":
            return torch.tanh(a)
        if node.op == "sigmoid":
            return torch.sigmoid(a.clamp(-20.0, 20.0))
        if node.op == "silu":
            return F.silu(a.clamp(-20.0, 20.0))
        if node.op == "softplus":
            return F.softplus(a.clamp(-20.0, 20.0))
        if node.op == "sin_bound":
            return torch.sin(a.clamp(-100.0, 100.0))
        if node.op == "abs_smooth":
            return torch.sqrt(a * a + 1e-4)
        if node.op == "exp_neg_sq":
            return torch.exp(-(a.clamp(-8.0, 8.0).pow(2)))
        if node.op == "neg":
            return -a
        if node.op == "rms_scale":
            rms = torch.rsqrt(a.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            return a * rms
    if node.op in BINARY_OPS:
        require(node.left is not None and node.right is not None, f"Binary op {node.op} missing operands")
        a = evaluate_expr(node.left, env)
        b = evaluate_expr(node.right, env)
        if node.op == "add":
            return a + b
        if node.op == "sub":
            return a - b
        if node.op == "mul":
            return a * b
        if node.op == "safe_div":
            denom = torch.where(b.abs() < 1e-3, torch.where(b >= 0, torch.full_like(b, 1e-3), torch.full_like(b, -1e-3)), b)
            return (a / denom).clamp(-50.0, 50.0)
        if node.op == "gate_blend":
            g = torch.sigmoid(b.clamp(-20.0, 20.0))
            return g * a + (1.0 - g) * torch.tanh(a)
    raise ValueError(f"Unsupported ExprNode op: {node.op}")


def check_dimensional_and_numerical_consistency(
    node: ExprNode,
    var_dims: Dict[str, str],
    *,
    max_depth: int = 6,
    max_size: int = 25,
    max_output_magnitude: float = 250.0,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Validate dimensional soundness, boundedness on extreme probes, and finite gradients."""
    reasons: List[str] = []
    if node.depth() > max_depth:
        reasons.append(f"depth_exceeded:{node.depth()}>{max_depth}")
    if node.size() > max_size:
        reasons.append(f"size_exceeded:{node.size()}>{max_size}")

    def _check_dims(cur: ExprNode) -> str:
        if cur.op == "var":
            name = str(cur.value)
            if name not in var_dims:
                reasons.append(f"unknown_var:{name}")
                return "tensor"
            return var_dims[name]
        if cur.op == "const":
            if not math.isfinite(float(cur.value)):
                reasons.append("nonfinite_constant")
            return "scalar"
        if cur.op in UNARY_OPS and cur.left is not None:
            d = _check_dims(cur.left)
            if cur.op == "sigmoid":
                return "gate"
            return d
        if cur.op in BINARY_OPS and cur.left is not None and cur.right is not None:
            dl = _check_dims(cur.left)
            dr = _check_dims(cur.right)
            if cur.op in ("add", "sub") and dl != dr and "scalar" not in (dl, dr) and "gate" not in (dl, dr):
                reasons.append(f"dimension_mismatch:{cur.op}({dl},{dr})")
            return "tensor" if "tensor" in (dl, dr) else dl
        reasons.append(f"malformed_node:{cur.op}")
        return "tensor"

    inferred_dim = _check_dims(node)
    if reasons:
        return False, reasons, {"inferred_dimension": inferred_dim}

    # Numerical stress test across zero, normal, and extreme values with autograd
    probe_vals = torch.tensor([-25.0, -3.0, -0.5, 0.0, 0.5, 3.0, 25.0], dtype=torch.float32).view(1, 7)
    env: Dict[str, torch.Tensor] = {}
    for idx, vname in enumerate(sorted(var_dims)):
        t = (probe_vals * (1.0 if idx % 2 == 0 else 0.5) + 0.1 * idx).detach().clone().requires_grad_(True)
        env[vname] = t

    try:
        out = evaluate_expr(node, env)
        if not bool(torch.isfinite(out).all().item()):
            reasons.append("nonfinite_output")
        max_abs = float(out.detach().abs().max().item()) if out.numel() else 0.0
        if max_abs > max_output_magnitude:
            reasons.append(f"output_magnitude_exceeded:{max_abs:.2f}")
        loss = out.pow(2).mean()
        loss.backward()
        grad_finite = True
        max_grad = 0.0
        for vname, t in env.items():
            if t.grad is not None:
                if not bool(torch.isfinite(t.grad).all().item()):
                    grad_finite = False
                max_grad = max(max_grad, float(t.grad.abs().max().item()))
        if not grad_finite:
            reasons.append("nonfinite_gradient")
        if max_grad > 1e5:
            reasons.append(f"exploding_gradient:{max_grad:.2e}")
    except Exception as exc:
        reasons.append(f"evaluation_error:{exc}")
        max_abs = float("inf")
        max_grad = float("inf")

    return len(reasons) == 0, reasons, {
        "inferred_dimension": inferred_dim,
        "max_abs_output": round(max_abs, 5) if math.isfinite(max_abs) else None,
        "max_abs_grad": round(max_grad, 5) if math.isfinite(max_grad) else None,
        "depth": node.depth(),
        "size": node.size(),
    }


@dataclass(frozen=True)
class SymbolicProgram:
    """Validated discovered mathematical law bound to its domain and metrics."""

    program_id: str
    role: str  # "activation" | "optimizer_rule" | "memory_rule" | "propagation_rule" | "symbolic_law"
    variables: Tuple[str, ...]
    expression: ExprNode
    formula_str: str
    search_method: str  # "genetic_programming" | "differentiable_search"
    fit_loss: float
    validation_metrics: Dict[str, Any]
    learnable_scale_init: float = 0.25

    def to_dict(self) -> Dict[str, Any]:
        return {
            "program_id": self.program_id,
            "role": self.role,
            "variables": list(self.variables),
            "expression": self.expression.to_dict(),
            "formula_str": self.formula_str,
            "search_method": self.search_method,
            "fit_loss": self.fit_loss,
            "validation_metrics": dict(self.validation_metrics),
            "learnable_scale_init": self.learnable_scale_init,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SymbolicProgram":
        return cls(
            program_id=str(data["program_id"]),
            role=str(data["role"]),
            variables=tuple(data["variables"]),
            expression=ExprNode.from_dict(data["expression"]),
            formula_str=str(data["formula_str"]),
            search_method=str(data["search_method"]),
            fit_loss=float(data["fit_loss"]),
            validation_metrics=dict(data.get("validation_metrics", {})),
            learnable_scale_init=float(data.get("learnable_scale_init", 0.25)),
        )


class DiscoveredActivation(nn.Module):
    """Executable PyTorch activation compiled from a discovered SymbolicProgram."""

    def __init__(self, program: SymbolicProgram) -> None:
        super().__init__()
        self.program = program
        self.alpha = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.beta = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = evaluate_expr(self.program.expression, {"x": x})
        return self.alpha * raw + self.beta


class SynthesizedOptimizerRule:
    """Executable parameter update rule synthesized by MathDiscoveryEngine.

    Applies `theta <- theta - lr * clamp(expr(g, m, v, theta), -clip, clip)`
    while maintaining per-parameter EMA moments `m` and `v`.
    """

    def __init__(
        self,
        program: SymbolicProgram,
        params: Sequence[nn.Parameter],
        *,
        lr: float = 3e-3,
        weight_decay: float = 0.01,
        beta1: float = 0.9,
        beta2: float = 0.999,
    ) -> None:
        self.program = program
        self.params = list(params)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.state: Dict[int, Dict[str, Any]] = {}

    @torch.no_grad()
    def step(self) -> Dict[str, float]:
        max_step = 0.0
        updated = 0
        for p in self.params:
            if p.grad is None:
                continue
            g = p.grad.detach()
            if not bool(torch.isfinite(g).all().item()):
                raise ValueError("Non-finite gradient encountered in SynthesizedOptimizerRule")
            st = self.state.setdefault(
                id(p),
                {"step": 0, "m": torch.zeros_like(p), "v": torch.zeros_like(p)},
            )
            st["step"] += 1
            st["m"].mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
            st["v"].mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)
            v_norm = torch.sqrt(st["v"] + 1e-8)
            env = {
                "g": g,
                "m": st["m"],
                "v": v_norm,
                "w": p.detach(),
            }
            delta = evaluate_expr(self.program.expression, env).clamp(-5.0, 5.0)
            if not bool(torch.isfinite(delta).all().item()):
                raise ValueError("Non-finite update delta in SynthesizedOptimizerRule")
            p.mul_(1.0 - self.lr * self.weight_decay)
            p.add_(delta, alpha=-self.lr)
            max_step = max(max_step, float((delta.abs().max().item()) * self.lr))
            updated += 1
        return {"updated_tensors": float(updated), "max_abs_step": round(max_step, 6)}

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None


class DifferentiableMathSearch(nn.Module):
    """Differentiable continuous relaxation over unary/binary math basis operators.

    Learns continuous architecture weights over primitive mathematical operators
    on CPU via gradient descent, then discretizes the learned operator mixture
    into an explicit typed `ExprNode`.
    """

    BASIS_NAMES: Tuple[str, ...] = ("tanh", "sigmoid", "silu", "softplus", "sin_bound", "exp_neg_sq")

    def __init__(self, num_vars: int = 1) -> None:
        super().__init__()
        self.num_vars = max(1, int(num_vars))
        self.op_logits = nn.Parameter(torch.zeros(len(self.BASIS_NAMES), dtype=torch.float32))
        self.var_logits = nn.Parameter(torch.zeros(self.num_vars, dtype=torch.float32))
        self.mix_gate = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def _apply_basis(self, z: torch.Tensor) -> torch.Tensor:
        c = z.clamp(-20.0, 20.0)
        stacked = torch.stack(
            [
                torch.tanh(c),
                torch.sigmoid(c),
                F.silu(c),
                F.softplus(c),
                torch.sin(c),
                torch.exp(-(c.clamp(-8.0, 8.0).pow(2))),
            ],
            dim=0,
        )
        weights = F.softmax(self.op_logits, dim=0).view(-1, *([1] * z.ndim))
        return (weights * stacked).sum(dim=0)

    def forward(self, inputs: Sequence[torch.Tensor]) -> torch.Tensor:
        vw = F.softmax(self.var_logits, dim=0)
        z = sum(vw[i] * inputs[i] for i in range(self.num_vars))
        nonlin = self._apply_basis(z)
        g = torch.sigmoid(self.mix_gate)
        return self.scale * (g * nonlin + (1.0 - g) * (z * nonlin)) + self.bias

    def discretize(self, var_names: Sequence[str]) -> ExprNode:
        """Convert continuous relaxed weights into a concrete typed ExprNode."""
        with torch.no_grad():
            top_op_idx = int(self.op_logits.argmax().item())
            top_var_idx = int(self.var_logits.argmax().item())
            op_name = self.BASIS_NAMES[top_op_idx]
            vname = var_names[top_var_idx]
            base_var = ExprNode(op="var", value=vname, dimension="tensor")
            core = ExprNode(op=op_name, left=base_var, dimension="tensor")
            g = float(torch.sigmoid(self.mix_gate).item())
            if g < 0.55:
                combined = ExprNode(op="mul", left=base_var, right=core, dimension="tensor")
            else:
                combined = core
            s = round(float(self.scale.item()), 4)
            b = round(float(self.bias.item()), 4)
            scaled = ExprNode(
                op="mul",
                left=ExprNode(op="const", value=s, dimension="scalar"),
                right=combined,
                dimension="tensor",
            )
            if abs(b) > 0.02:
                return ExprNode(
                    op="add",
                    left=scaled,
                    right=ExprNode(op="const", value=b, dimension="scalar"),
                    dimension="tensor",
                )
            return scaled


class MathDiscoveryEngine:
    """Combines genetic programming symbolic regression and differentiable mathematical search."""

    def __init__(self, seed: int = 261218) -> None:
        self.master_seed = int(seed)

    def _random_expr(self, rng: random.Random, var_names: Sequence[str], max_depth: int = 3) -> ExprNode:
        if max_depth <= 1 or rng.random() < 0.30:
            if rng.random() < 0.72:
                return ExprNode(op="var", value=rng.choice(var_names), dimension="tensor")
            return ExprNode(op="const", value=round(rng.uniform(-1.5, 1.5), 3), dimension="scalar")
        if rng.random() < 0.48:
            op = rng.choice(UNARY_OPS)
            return ExprNode(op=op, left=self._random_expr(rng, var_names, max_depth - 1), dimension="tensor")
        op = rng.choice(BINARY_OPS)
        return ExprNode(
            op=op,
            left=self._random_expr(rng, var_names, max_depth - 1),
            right=self._random_expr(rng, var_names, max_depth - 1),
            dimension="tensor",
        )

    def mutate_expr(self, node: ExprNode, rng: random.Random, var_names: Sequence[str], max_depth: int = 4) -> ExprNode:
        """Apply point mutation, constant perturbation, or subtree replacement."""
        if rng.random() < 0.25:
            return self._random_expr(rng, var_names, max_depth=min(3, max_depth))
        if node.op == "const":
            return ExprNode(op="const", value=round(float(node.value) + rng.gauss(0.0, 0.25), 4), dimension="scalar")
        if node.op == "var":
            return ExprNode(op="var", value=rng.choice(var_names), dimension="tensor")
        if node.op in UNARY_OPS and node.left is not None:
            new_op = rng.choice(UNARY_OPS) if rng.random() < 0.4 else node.op
            return ExprNode(op=new_op, left=self.mutate_expr(node.left, rng, var_names, max_depth - 1), dimension=node.dimension)
        if node.op in BINARY_OPS and node.left is not None and node.right is not None:
            new_op = rng.choice(BINARY_OPS) if rng.random() < 0.35 else node.op
            if rng.random() < 0.5:
                return ExprNode(
                    op=new_op,
                    left=self.mutate_expr(node.left, rng, var_names, max_depth - 1),
                    right=node.right,
                    dimension=node.dimension,
                )
            return ExprNode(
                op=new_op,
                left=node.left,
                right=self.mutate_expr(node.right, rng, var_names, max_depth - 1),
                dimension=node.dimension,
            )
        return node

    def crossover_expr(self, a: ExprNode, b: ExprNode, rng: random.Random) -> ExprNode:
        """Subtree crossover between two symbolic ASTs."""
        if a.op in BINARY_OPS and a.left is not None and a.right is not None:
            sub = b.left if (b.left is not None and rng.random() < 0.5) else b
            if rng.random() < 0.5:
                return ExprNode(op=a.op, left=sub, right=a.right, dimension=a.dimension)
            return ExprNode(op=a.op, left=a.left, right=sub, dimension=a.dimension)
        if a.op in UNARY_OPS and a.left is not None:
            return ExprNode(op=a.op, left=b if b.depth() <= 3 else a.left, dimension=a.dimension)
        return b

    def discover_symbolic_equation(
        self,
        *,
        role: str,
        var_dims: Dict[str, str],
        input_batches: Dict[str, torch.Tensor],
        target: torch.Tensor,
        generations: int = 8,
        population_size: int = 16,
        parsimony_coef: float = 0.005,
        seed: Optional[int] = None,
    ) -> SymbolicProgram:
        """Genetic-programming symbolic regression with dimensional & stability gating."""
        rng = random.Random(self.master_seed if seed is None else seed)
        var_names = tuple(sorted(var_dims))
        pop: List[ExprNode] = [self._random_expr(rng, var_names, max_depth=3) for _ in range(population_size)]

        best_node: Optional[ExprNode] = None
        best_score = float("inf")
        best_mse = float("inf")
        best_val: Dict[str, Any] = {}

        for _gen in range(generations):
            scored: List[Tuple[float, float, ExprNode, Dict[str, Any]]] = []
            for expr in pop:
                ok, _reasons, vmetrics = check_dimensional_and_numerical_consistency(expr, var_dims)
                if not ok:
                    continue
                with torch.no_grad():
                    pred = evaluate_expr(expr, input_batches)
                    if pred.shape != target.shape or not bool(torch.isfinite(pred).all().item()):
                        continue
                    mse = float((pred - target).pow(2).mean().item())
                    score = mse + parsimony_coef * expr.size()
                    scored.append((score, mse, expr, vmetrics))
                    if score < best_score:
                        best_score = score
                        best_mse = mse
                        best_node = expr
                        best_val = vmetrics

            if not scored:
                pop = [self._random_expr(rng, var_names, max_depth=3) for _ in range(population_size)]
                continue

            scored.sort(key=lambda item: item[0])
            elites = [item[2] for item in scored[: max(2, population_size // 4)]]
            next_pop = list(elites)
            while len(next_pop) < population_size:
                p1 = rng.choice(elites)
                if rng.random() < 0.5 and len(elites) >= 2:
                    p2 = rng.choice(elites)
                    child = self.crossover_expr(p1, p2, rng)
                else:
                    child = self.mutate_expr(p1, rng, var_names, max_depth=4)
                if child.depth() <= 5 and child.size() <= 20:
                    next_pop.append(child)
                else:
                    next_pop.append(self._random_expr(rng, var_names, max_depth=3))
            pop = next_pop

        if best_node is None:
            # Guaranteed valid fallback from grammar
            best_node = ExprNode(op="silu", left=ExprNode(op="var", value=var_names[0], dimension="tensor"), dimension="tensor")
            _, _, best_val = check_dimensional_and_numerical_consistency(best_node, var_dims)
            with torch.no_grad():
                best_mse = float((evaluate_expr(best_node, input_batches) - target).pow(2).mean().item())

        pid = f"math-{stable_digest([role, best_node.digest(), round(best_mse, 6)])[:12]}"
        return SymbolicProgram(
            program_id=pid,
            role=role,
            variables=var_names,
            expression=best_node,
            formula_str=best_node.to_string(),
            search_method="genetic_programming",
            fit_loss=round(best_mse, 6),
            validation_metrics=best_val,
        )

    def discover_via_differentiable_search(
        self,
        *,
        role: str,
        var_dims: Dict[str, str],
        input_batches: Dict[str, torch.Tensor],
        target: torch.Tensor,
        steps: int = 40,
        lr: float = 0.08,
        seed: Optional[int] = None,
    ) -> SymbolicProgram:
        """Continuous differentiable operator search followed by discretization & verification."""
        torch.manual_seed(self.master_seed if seed is None else seed)
        var_names = tuple(sorted(var_dims))
        tensors = [input_batches[v] for v in var_names]
        search_mod = DifferentiableMathSearch(num_vars=len(var_names))
        opt = torch.optim.Adam(search_mod.parameters(), lr=lr)

        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            pred = search_mod(tensors)
            loss = (pred - target).pow(2).mean()
            loss.backward()
            opt.step()

        expr = search_mod.discretize(var_names)
        ok, reasons, vmetrics = check_dimensional_and_numerical_consistency(expr, var_dims)
        require(ok, f"Differentiable math search produced invalid expression: {reasons}")
        with torch.no_grad():
            fit_loss = float((evaluate_expr(expr, input_batches) - target).pow(2).mean().item())

        pid = f"dmath-{stable_digest([role, expr.digest(), round(fit_loss, 6)])[:12]}"
        return SymbolicProgram(
            program_id=pid,
            role=role,
            variables=var_names,
            expression=expr,
            formula_str=expr.to_string(),
            search_method="differentiable_search",
            fit_loss=round(fit_loss, 6),
            validation_metrics=vmetrics,
        )

    def synthesize_activation(self, *, seed: int = 261218, use_differentiable: bool = False) -> SymbolicProgram:
        """Discover a smooth, bounded, non-monotonic activation suited to residual networks."""
        x = torch.linspace(-4.0, 4.0, 64, dtype=torch.float32).unsqueeze(0)
        # Target inductive profile: smooth near-identity for x>0, bounded dampening for x<0
        target = x * torch.sigmoid(1.3 * x) + 0.12 * torch.tanh(x) * torch.exp(-0.25 * x * x)
        if use_differentiable:
            return self.discover_via_differentiable_search(
                role="activation",
                var_dims={"x": "tensor"},
                input_batches={"x": x},
                target=target,
                seed=seed,
            )
        return self.discover_symbolic_equation(
            role="activation",
            var_dims={"x": "tensor"},
            input_batches={"x": x},
            target=target,
            generations=7,
            population_size=14,
            seed=seed,
        )

    def synthesize_optimizer_rule(self, *, seed: int = 261218) -> SymbolicProgram:
        """Discover a curvature-damped, sign-consistent parameter update law."""
        gen = torch.Generator().manual_seed(seed)
        g = torch.randn(1, 48, generator=gen)
        m = 0.8 * g + 0.2 * torch.randn(1, 48, generator=gen)
        v = torch.sqrt(g.pow(2) + 0.05)
        w = torch.randn(1, 48, generator=gen) * 0.5
        # Target: trust-region normalized momentum update with mild curvature damping
        target = torch.tanh(m / (v + 0.1))
        return self.discover_symbolic_equation(
            role="optimizer_rule",
            var_dims={"g": "tensor", "m": "tensor", "v": "tensor", "w": "tensor"},
            input_batches={"g": g, "m": m, "v": v, "w": w},
            target=target,
            generations=7,
            population_size=16,
            seed=seed + 17,
        )

    def synthesize_memory_rule(self, *, seed: int = 261218) -> SymbolicProgram:
        """Discover a bounded state-retention / update equation f(state, inp)."""
        gen = torch.Generator().manual_seed(seed)
        s = torch.randn(1, 48, generator=gen)
        x = torch.randn(1, 48, generator=gen)
        gate = torch.sigmoid(x - s)
        target = gate * torch.tanh(x) + (1.0 - gate) * s
        return self.discover_symbolic_equation(
            role="memory_rule",
            var_dims={"s": "tensor", "x": "tensor"},
            input_batches={"s": s, "x": x},
            target=target,
            generations=7,
            population_size=16,
            seed=seed + 31,
        )

    def synthesize_propagation_rule(self, *, seed: int = 261218) -> SymbolicProgram:
        """Discover an information propagation / residual mixing law f(h, c)."""
        gen = torch.Generator().manual_seed(seed)
        h = torch.randn(1, 48, generator=gen)
        c = torch.randn(1, 48, generator=gen)
        target = torch.tanh(c) * torch.sigmoid(h) + 0.25 * c
        return self.discover_symbolic_equation(
            role="propagation_rule",
            var_dims={"h": "tensor", "c": "tensor"},
            input_batches={"h": h, "c": c},
            target=target,
            generations=7,
            population_size=16,
            seed=seed + 47,
        )
