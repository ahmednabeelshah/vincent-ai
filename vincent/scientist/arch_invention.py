"""Section 5: Autonomous Neural Architecture Invention (`ExpandableArchitectureInventor`).

Extends `vincent.vri.arch_invention` so the autonomous scientist is NOT permanently
restricted to a fixed primitive library:
  - `DynamicPrimitiveRegistry` supports both base primitives AND newly discovered,
    dynamically registered composite computational primitives (`DiscoveredPrimitiveSpec`)
  - Includes first-class trainable primitives for:
      * Cross-bank communication (`cross_bank_mixer`)
      * Error correction & self-verification (`error_verification_gate`)
      * Learned latent routing (`latent_key_router`)
      * Stability-preserving gated residuals (`stability_residual_gate`)
      * Dynamically discovered math-backed composite blocks (`discovered_composite_*`)
  - Composable DAG evolution + function-preserving zero-init compilation
  - Verified compatibility with Vincent's 617,426,443-param, 27-bank, 56-block `VincentNativeLM`
    and progressive expansion estimates beyond 617M with zero permanent parameter ceiling.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from vincent.factory.cognitive import CognitiveModuleBase
from vincent.factory.compiler import ArchitectureCompiler, ComponentSpec
from vincent.vri.arch_invention import ARCH_PRIMITIVE_OPS, _GraphOpCell, ArchNodeSpec as BaseNodeSpec
from vincent.vri.math_discovery import SymbolicProgram, evaluate_expr

from .contracts import (
    CANONICAL_NATIVE_BANKS,
    CANONICAL_NATIVE_BLOCKS,
    CANONICAL_NATIVE_PARAM_COUNT,
    require,
    stable_digest,
)
from .math_invention import MathematicalDiscoveryRecord

PHASE3_EXTRA_PRIMITIVES: Tuple[str, ...] = (
    "cross_bank_mixer",
    "error_verification_gate",
    "latent_key_router",
    "stability_residual_gate",
)


@dataclass(frozen=True)
class DiscoveredPrimitiveSpec:
    """Newly invented computational primitive registered dynamically at runtime."""

    primitive_name: str
    base_combinator: str  # "gated_parallel" | "residual_cascade" | "routed_mix"
    sub_ops: Tuple[str, str]
    math_program: Optional[Dict[str, Any]] = None
    origin_hypothesis_id: Optional[str] = None

    def __post_init__(self) -> None:
        require(bool(self.primitive_name) and self.primitive_name.isidentifier(), "Valid identifier required")
        require(
            self.base_combinator in ("gated_parallel", "residual_cascade", "routed_mix"),
            f"Unknown combinator: {self.base_combinator}",
        )
        require(len(self.sub_ops) == 2, "Composite primitive requires exactly 2 sub_ops")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class _CrossBankMixerCell(nn.Module):
    """Cross-bank low-rank message passing across latent specialist channels."""

    def __init__(self, in_dim: int, width: int, banks: int = 4) -> None:
        super().__init__()
        self.banks = max(2, min(8, int(banks)))
        self.bank_dim = max(4, width // self.banks)
        self.proj_dim = self.banks * self.bank_dim
        self.in_proj = nn.Linear(in_dim, self.proj_dim, bias=False)
        self.bank_mix = nn.Parameter(torch.eye(self.banks, dtype=torch.float32))
        self.out_proj = nn.Linear(self.proj_dim, width, bias=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        b, t, _ = x.shape
        h = F.silu(self.in_proj(x)).view(b, t, self.banks, self.bank_dim)
        w = self.bank_mix.softmax(dim=-1)
        mixed = torch.einsum("ij,btjd->btid", w, h).reshape(b, t, self.proj_dim)
        return self.out_proj(mixed), {"banks": self.banks}


class _ErrorVerificationGateCell(nn.Module):
    """Self-verification discrepancy detector driving gated iterative error correction."""

    def __init__(self, in_dim: int, width: int) -> None:
        super().__init__()
        self.enc = nn.Linear(in_dim, width, bias=False)
        self.verify = nn.Sequential(nn.Linear(width, max(4, width // 2)), nn.SiLU(), nn.Linear(max(4, width // 2), 1))
        self.correct = nn.Linear(width, width, bias=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        h = F.silu(self.enc(x))
        err_prob = torch.sigmoid(self.verify(h))
        corrected = h + err_prob * torch.tanh(self.correct(h))
        return corrected, {"mean_error_prob": float(err_prob.detach().mean().item())}


class _LatentKeyRouterCell(nn.Module):
    """Learned latent key-value prototype router with entropy-regularized addressing."""

    def __init__(self, in_dim: int, width: int, num_keys: int = 6) -> None:
        super().__init__()
        self.num_keys = max(2, int(num_keys))
        self.q_proj = nn.Linear(in_dim, width, bias=False)
        self.keys = nn.Parameter(torch.randn(self.num_keys, width) * 0.15)
        self.vals = nn.Parameter(torch.randn(self.num_keys, width) * 0.15)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        q = F.normalize(self.q_proj(x), dim=-1)
        k = F.normalize(self.keys, dim=-1)
        w = (6.0 * (q @ k.T)).softmax(dim=-1)
        out = torch.einsum("btk,kd->btd", w, self.vals)
        return out, {"num_keys": self.num_keys}


class _StabilityResidualGateCell(nn.Module):
    """Stability-preserving bounded residual transform preventing activation/gradient drift."""

    def __init__(self, in_dim: int, width: int, math_stab: Optional[SymbolicProgram] = None) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, width, bias=False)
        self.delta_proj = nn.Linear(width, width, bias=False)
        self.damp = nn.Parameter(torch.tensor(0.2, dtype=torch.float32))
        self.math_stab = math_stab

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        h = self.in_proj(x)
        delta = self.delta_proj(F.silu(h))
        if self.math_stab is not None:
            out = evaluate_expr(self.math_stab.expression, {"h": h, "delta": delta}).clamp(-15.0, 15.0)
        else:
            d_pos = F.softplus(self.damp)
            out = h + torch.tanh(delta) / (1.0 + d_pos * h.abs())
        return out, {"stability_bounded": True}


class _DynamicCompositeCell(nn.Module):
    """Executable neural cell compiled from a dynamically discovered composite primitive."""

    def __init__(
        self,
        spec: DiscoveredPrimitiveSpec,
        cell_a: nn.Module,
        cell_b: nn.Module,
        width: int,
        math_prog: Optional[SymbolicProgram] = None,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.cell_a = cell_a
        self.cell_b = cell_b
        self.math_prog = math_prog
        self.gate = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        oa, ia = self.cell_a(x)
        if self.spec.base_combinator == "residual_cascade":
            ob, ib = self.cell_b(oa)
            out = oa + torch.sigmoid(self.gate(oa)) * ob
        elif self.spec.base_combinator == "routed_mix":
            ob, ib = self.cell_b(x)
            g = torch.sigmoid(self.gate(oa))
            out = g * oa + (1.0 - g) * ob
        else:  # gated_parallel
            ob, ib = self.cell_b(x)
            if self.math_prog is not None and len(self.math_prog.variables) >= 2:
                v0, v1 = self.math_prog.variables[0], self.math_prog.variables[1]
                out = evaluate_expr(self.math_prog.expression, {v0: oa, v1: ob}).clamp(-15.0, 15.0)
            else:
                out = oa + torch.tanh(ob) * torch.sigmoid(self.gate(oa))
        return out, {"composite_primitive": self.spec.primitive_name}


class DynamicPrimitiveRegistry:
    """Expandable registry allowing VRI to discover and compose new primitives over time."""

    def __init__(self) -> None:
        self._discovered: Dict[str, DiscoveredPrimitiveSpec] = {}

    def all_primitive_names(self) -> Tuple[str, ...]:
        return ARCH_PRIMITIVE_OPS + PHASE3_EXTRA_PRIMITIVES + tuple(sorted(self._discovered))

    def discovered_specs(self) -> List[DiscoveredPrimitiveSpec]:
        return [self._discovered[k] for k in sorted(self._discovered)]

    def register_discovered_primitive(self, spec: DiscoveredPrimitiveSpec) -> None:
        known = set(self.all_primitive_names())
        for sub in spec.sub_ops:
            require(sub in known, f"Composite primitive references unknown sub_op: {sub}")
        self._discovered[spec.primitive_name] = spec

    def invent_composite_primitive(
        self,
        *,
        sub_ops: Tuple[str, str],
        combinator: str = "gated_parallel",
        math_record: Optional[MathematicalDiscoveryRecord] = None,
        hypothesis_id: Optional[str] = None,
    ) -> DiscoveredPrimitiveSpec:
        """Synthesize and register a brand-new composite computational primitive."""
        pid = stable_digest([sub_ops, combinator, math_record.program.program_id if math_record else None])[:8]
        name = f"discovered_prim_{pid}"
        spec = DiscoveredPrimitiveSpec(
            primitive_name=name,
            base_combinator=combinator,
            sub_ops=sub_ops,
            math_program=math_record.program.to_dict() if math_record else None,
            origin_hypothesis_id=hypothesis_id,
        )
        self.register_discovered_primitive(spec)
        return spec

    def build_cell(
        self,
        *,
        op: str,
        in_dim: int,
        width: int,
        params: Dict[str, Any],
        math_act: Optional[SymbolicProgram] = None,
        math_mem: Optional[SymbolicProgram] = None,
        math_prop: Optional[SymbolicProgram] = None,
        math_stab: Optional[SymbolicProgram] = None,
    ) -> nn.Module:
        if op in ARCH_PRIMITIVE_OPS:
            base_node = BaseNodeSpec(node_id="tmp", op=op, width=width, inputs=("INPUT",), params=params)
            # VRI propagation cells bind h (hidden) and c (projected context).
            # Phase 3 routing programs instead name those inputs q and k.
            # Translate the typed AST at this interface, preserving the original discovery.
            if op == "discovered_propagation" and math_prop is not None:
                raw = math_prop.to_dict()
                aliases = {"q": "h", "k": "c"}
                def bind_expr(node):
                    if node is None:
                        return
                    if node["op"] == "var":
                        node["value"] = aliases.get(node["value"], node["value"])
                        require(node["value"] in ("h", "c"), "Unsupported propagation input")
                    bind_expr(node.get("left"))
                    bind_expr(node.get("right"))
                bind_expr(raw["expression"])
                raw["variables"] = [aliases.get(v, v) for v in raw["variables"]]
                math_prop = SymbolicProgram.from_dict(raw)
            return _GraphOpCell(base_node, in_dim, math_act=math_act, math_mem=math_mem, math_prop=math_prop)
        if op == "cross_bank_mixer":
            return _CrossBankMixerCell(in_dim, width, banks=int(params.get("banks", 4)))
        if op == "error_verification_gate":
            return _ErrorVerificationGateCell(in_dim, width)
        if op == "latent_key_router":
            return _LatentKeyRouterCell(in_dim, width, num_keys=int(params.get("num_keys", 6)))
        if op == "stability_residual_gate":
            return _StabilityResidualGateCell(in_dim, width, math_stab=math_stab)
        if op in self._discovered:
            dspec = self._discovered[op]
            ca = self.build_cell(
                op=dspec.sub_ops[0],
                in_dim=in_dim,
                width=width,
                params={},
                math_act=math_act,
                math_mem=math_mem,
                math_prop=math_prop,
                math_stab=math_stab,
            )
            b_in = width if dspec.base_combinator == "residual_cascade" else in_dim
            cb = self.build_cell(
                op=dspec.sub_ops[1],
                in_dim=b_in,
                width=width,
                params={},
                math_act=math_act,
                math_mem=math_mem,
                math_prop=math_prop,
                math_stab=math_stab,
            )
            mp = SymbolicProgram.from_dict(dspec.math_program) if dspec.math_program else None
            return _DynamicCompositeCell(dspec, ca, cb, width=width, math_prog=mp)
        raise ValueError(f"Unknown primitive op: {op}")


@dataclass(frozen=True)
class ExpandableNodeSpec:
    node_id: str
    op: str
    width: int
    inputs: Tuple[str, ...]
    params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExpandableNodeSpec":
        return cls(
            node_id=str(data["node_id"]),
            op=str(data["op"]),
            width=int(data["width"]),
            inputs=tuple(data["inputs"]),
            params=dict(data.get("params", {})),
        )


@dataclass(frozen=True)
class ExpandableArchSpec:
    """DAG specification supporting dynamically discovered primitives & math laws."""

    graph_id: str
    name: str
    d_model: int
    nodes: Tuple[ExpandableNodeSpec, ...]
    output_node: str
    discovered_primitives: Tuple[Dict[str, Any], ...] = ()
    math_activation: Optional[Dict[str, Any]] = None
    math_memory_rule: Optional[Dict[str, Any]] = None
    math_propagation_rule: Optional[Dict[str, Any]] = None
    math_stability_rule: Optional[Dict[str, Any]] = None
    parent_graph_id: Optional[str] = None
    mutation_history: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "name": self.name,
            "d_model": self.d_model,
            "nodes": [n.to_dict() for n in self.nodes],
            "output_node": self.output_node,
            "discovered_primitives": list(self.discovered_primitives),
            "math_activation": self.math_activation,
            "math_memory_rule": self.math_memory_rule,
            "math_propagation_rule": self.math_propagation_rule,
            "math_stability_rule": self.math_stability_rule,
            "parent_graph_id": self.parent_graph_id,
            "mutation_history": list(self.mutation_history),
        }

    def digest(self) -> str:
        d = self.to_dict()
        d.pop("graph_id", None)
        d.pop("name", None)
        return stable_digest(d)

    def descriptor(self) -> Tuple[float, ...]:
        ops = [n.op for n in self.nodes]
        n = float(len(ops))
        has_mem = float(sum(1 for o in ops if "memory" in o or "recurrence" in o))
        has_bank = float(sum(1 for o in ops if "bank" in o or "router" in o or "attn" in o))
        has_err = float(sum(1 for o in ops if "error" in o or "ponder" in o or "stability" in o))
        has_disc = float(sum(1 for o in ops if o.startswith("discovered_prim_")))
        mean_w = sum(x.width for x in self.nodes) / max(len(self.nodes), 1)
        return (round(n, 3), round(has_mem, 3), round(has_bank, 3), round(has_err, 3), round(has_disc, 3), round(mean_w / max(self.d_model, 1), 3))


class ExpandableInventedModule(CognitiveModuleBase):
    """Zero-init, function-preserving neural module compiled from an ExpandableArchSpec."""

    IS_TRAINABLE_NEURAL: bool = True
    MECHANISM_KIND: str = "phase3_invented_architecture"
    CLAIMS_INTELLIGENCE_IMPROVEMENT: bool = False

    def __init__(
        self,
        d_model: int,
        arch_spec: ExpandableArchSpec,
        primitive_registry: Optional[DynamicPrimitiveRegistry] = None,
    ) -> None:
        super().__init__(d_model)
        self.arch_spec = arch_spec
        reg = primitive_registry or DynamicPrimitiveRegistry()
        for dp_raw in arch_spec.discovered_primitives:
            dp = DiscoveredPrimitiveSpec(
                primitive_name=str(dp_raw["primitive_name"]),
                base_combinator=str(dp_raw["base_combinator"]),
                sub_ops=tuple(dp_raw["sub_ops"]),
                math_program=dp_raw.get("math_program"),
                origin_hypothesis_id=dp_raw.get("origin_hypothesis_id"),
            )
            if dp.primitive_name not in reg.all_primitive_names():
                reg.register_discovered_primitive(dp)

        math_act = SymbolicProgram.from_dict(arch_spec.math_activation) if arch_spec.math_activation else None
        math_mem = SymbolicProgram.from_dict(arch_spec.math_memory_rule) if arch_spec.math_memory_rule else None
        math_prop = SymbolicProgram.from_dict(arch_spec.math_propagation_rule) if arch_spec.math_propagation_rule else None
        math_stab = SymbolicProgram.from_dict(arch_spec.math_stability_rule) if arch_spec.math_stability_rule else None

        dims: Dict[str, int] = {"INPUT": d_model}
        self.cells = nn.ModuleDict()
        for node in arch_spec.nodes:
            in_dim = sum(dims[src] for src in node.inputs)
            self.cells[node.node_id] = reg.build_cell(
                op=node.op,
                in_dim=in_dim,
                width=node.width,
                params=node.params,
                math_act=math_act,
                math_mem=math_mem,
                math_prop=math_prop,
                math_stab=math_stab,
            )
            dims[node.node_id] = node.width

        self.out_proj = nn.Linear(dims[arch_spec.output_node], d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        acts: Dict[str, torch.Tensor] = {"INPUT": h}
        telemetry: Dict[str, Any] = {"graph_id": self.arch_spec.graph_id}
        aux_total = h.new_zeros(())
        for node in self.arch_spec.nodes:
            inp = acts[node.inputs[0]] if len(node.inputs) == 1 else torch.cat([acts[s] for s in node.inputs], dim=-1)
            out, info = self.cells[node.node_id](inp)
            acts[node.node_id] = out
            if isinstance(info.get("aux_loss"), torch.Tensor):
                aux_total = aux_total + info["aux_loss"]
            telemetry[node.node_id] = {k: v for k, v in info.items() if k != "aux_loss"}
        delta = self.out_proj(acts[self.arch_spec.output_node])
        if aux_total.requires_grad:
            telemetry["aux_loss"] = aux_total
        return h + delta, telemetry


class ExpandableArchitectureInventor:
    """Invents architectures using dynamically discovered primitives & verifies 617M+ scaling."""

    def __init__(self, *, seed: int = 261218, registry: Optional[DynamicPrimitiveRegistry] = None) -> None:
        self.seed = int(seed)
        self.registry = registry or DynamicPrimitiveRegistry()

    def invent_architecture(
        self,
        *,
        d_model: int,
        name: str,
        preferred_ops: Sequence[str],
        math_activation: Optional[MathematicalDiscoveryRecord] = None,
        math_memory: Optional[MathematicalDiscoveryRecord] = None,
        math_propagation: Optional[MathematicalDiscoveryRecord] = None,
        math_stability: Optional[MathematicalDiscoveryRecord] = None,
        discover_new_primitive: bool = True,
        hypothesis_id: Optional[str] = None,
        num_nodes: int = 3,
        seed: Optional[int] = None,
    ) -> ExpandableArchSpec:
        rng = random.Random(self.seed if seed is None else seed)
        all_ops = list(self.registry.all_primitive_names())
        valid_pref = [op for op in preferred_ops if op in all_ops] or ["gated_recurrence", "stability_residual_gate"]

        discovered_used: List[Dict[str, Any]] = []
        if discover_new_primitive and len(valid_pref) >= 2:
            combinator = rng.choice(["gated_parallel", "residual_cascade", "routed_mix"])
            new_prim = self.registry.invent_composite_primitive(
                sub_ops=(valid_pref[0], valid_pref[1]),
                combinator=combinator,
                math_record=math_stability or math_propagation,
                hypothesis_id=hypothesis_id,
            )
            discovered_used.append(new_prim.to_dict())
            valid_pref = [new_prim.primitive_name] + valid_pref

        widths = sorted({max(8, d_model // 3), max(12, d_model // 2), max(16, (2 * d_model) // 3)})
        nodes: List[ExpandableNodeSpec] = []
        avail = ["INPUT"]
        for i in range(max(2, min(5, num_nodes))):
            nid = f"n{i}"
            op = valid_pref[i] if i < len(valid_pref) else rng.choice(valid_pref)
            width = rng.choice(widths)
            if i == 0:
                inputs = ("INPUT",)
            else:
                prev = avail[-1]
                inputs = ("INPUT", prev) if rng.random() < 0.60 else (prev,)
            nodes.append(ExpandableNodeSpec(node_id=nid, op=op, width=width, inputs=inputs))
            avail.append(nid)

        draft = ExpandableArchSpec(
            graph_id="draft",
            name=name,
            d_model=d_model,
            nodes=tuple(nodes),
            output_node=nodes[-1].node_id,
            discovered_primitives=tuple(discovered_used),
            math_activation=math_activation.program.to_dict() if math_activation else None,
            math_memory_rule=math_memory.program.to_dict() if math_memory else None,
            math_propagation_rule=math_propagation.program.to_dict() if math_propagation else None,
            math_stability_rule=math_stability.program.to_dict() if math_stability else None,
        )
        gid = f"exp-arch-{draft.digest()[:12]}"
        return ExpandableArchSpec(
            graph_id=gid,
            name=name,
            d_model=d_model,
            nodes=draft.nodes,
            output_node=draft.output_node,
            discovered_primitives=draft.discovered_primitives,
            math_activation=draft.math_activation,
            math_memory_rule=draft.math_memory_rule,
            math_propagation_rule=draft.math_propagation_rule,
            math_stability_rule=draft.math_stability_rule,
        )

    def compile(self, spec: ExpandableArchSpec) -> ExpandableInventedModule:
        return ExpandableInventedModule(d_model=spec.d_model, arch_spec=spec, primitive_registry=self.registry)

    def project_beyond_617m_scaling(
        self,
        *,
        spec: ExpandableArchSpec,
        target_d_model: int = 1024,
        extra_blocks: int = 56,
    ) -> Dict[str, Any]:
        """Analytical scaling projection for Vincent beyond 617,426,443 params (no arbitrary cap)."""
        # Each added expansion block has 3 SwiGLU projections at 4*d_model FFN width
        ffn_dim = target_d_model * 4
        block_params = extra_blocks * (3 * target_d_model * ffn_dim)
        # Scale invented module analytically by (target_d_model / spec.d_model)^2
        mod = self.compile(spec)
        scale_sq = (target_d_model / max(spec.d_model, 1)) ** 2
        invented_scaled = int(round(mod.parameter_count() * scale_sq))
        projected_total = CANONICAL_NATIVE_PARAM_COUNT + block_params + invented_scaled
        return {
            "base_canonical_parameters": CANONICAL_NATIVE_PARAM_COUNT,
            "base_banks": CANONICAL_NATIVE_BANKS,
            "base_blocks": CANONICAL_NATIVE_BLOCKS,
            "added_blocks": extra_blocks,
            "projected_invented_module_parameters": invented_scaled,
            "projected_total_parameters": projected_total,
            "exceeds_617m": projected_total > CANONICAL_NATIVE_PARAM_COUNT,
            "arbitrary_parameter_ceiling": None,
            "fp32_storage_gib": round((projected_total * 4) / (1 << 30), 4),
            "int8_frozen_plus_fp32_active_gib": round(
                (CANONICAL_NATIVE_PARAM_COUNT + (block_params + invented_scaled) * 4) / (1 << 30), 4
            ),
        }

    def verify_native_617m_topology_compatibility(
        self,
        spec: ExpandableArchSpec,
        *,
        native_scale: float = 0.03,
        seed: int = 261218,
    ) -> Dict[str, Any]:
        """Verify exact step-0 logit preservation & clean detach on 27-bank / 56-block VincentNativeLM."""
        compiler = ArchitectureCompiler()
        native_template = compiler.registry.get_template("vincent-native-617m-canonical")
        native_model, _ = compiler.compile(native_template, seed=seed, native_scale=native_scale)
        native_d = int(native_model.d_model)

        adapted = ExpandableArchSpec(
            graph_id=f"{spec.graph_id}_nat",
            name=f"{spec.name}_nat",
            d_model=native_d,
            nodes=tuple(
                ExpandableNodeSpec(
                    node_id=n.node_id,
                    op=n.op,
                    width=min(n.width, native_d),
                    inputs=n.inputs,
                    params=dict(n.params),
                )
                for n in spec.nodes
            ),
            output_node=spec.output_node,
            discovered_primitives=spec.discovered_primitives,
            math_activation=spec.math_activation,
            math_memory_rule=spec.math_memory_rule,
            math_propagation_rule=spec.math_propagation_rule,
            math_stability_rule=spec.math_stability_rule,
            parent_graph_id=spec.graph_id,
        )
        comp_kind = f"p3_arch_{adapted.digest()[:8]}"
        compiler.registry.register_component(
            comp_kind,
            lambda d_model, _s=adapted, _r=self.registry: ExpandableInventedModule(d_model, _s, _r),
        )
        comp_name = f"p3_ext_{adapted.digest()[:8]}"
        rep = compiler.attach_to_native(
            native_model,
            ComponentSpec(name=comp_name, kind=comp_kind, kwargs={}, zero_init_output=True),
            verify_preservation=True,
        )
        compiler.detach_from_native(native_model, comp_name)
        return {
            "native_peers": len(native_model.peer_ids),
            "native_blocks": CANONICAL_NATIVE_BLOCKS,
            "canonical_parameter_inventory": CANONICAL_NATIVE_PARAM_COUNT,
            "function_preserved": rep["function_preserved"],
            "max_abs_logit_diff": rep["max_abs_logit_diff"],
            "added_parameters": rep["added_parameters"],
            "discovered_primitives_used": len(spec.discovered_primitives),
            "detached_cleanly": not hasattr(native_model, comp_name),
            "arbitrary_parameter_ceiling": None,
        }
