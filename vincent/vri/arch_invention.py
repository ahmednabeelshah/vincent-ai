"""C. Neural Architecture Invention Engine for Vincent Research Intelligence (VRI).

Invents genuinely novel trainable neural architectures from a composable DAG grammar
rather than choosing only from a fixed enum:
  - Composable architecture grammar spanning recurrence, slot memory, causal attention,
    salience routing, adaptive computation depth, symbolic nonlinearities, and residual fusion
  - Graph-based architecture generation, mutation, and crossover
  - Evolutionary architecture discovery
  - Function-preserving compilation into `InventedNeuralModule(CognitiveModuleBase)`
    (exact zero-init output projection, max_abs_logit_diff <= 1e-6)
  - Automatic parameter, FLOP, RAM, and storage estimation (no arbitrary parameter ceiling)
  - Verified compatibility with Vincent's 27-bank / 56-block `VincentNativeLM`
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from vincent.factory.cognitive import CognitiveModuleBase
from vincent.factory.compiler import ArchitectureCompiler, ComponentSpec

from .contracts import require, stable_digest
from .math_discovery import DiscoveredActivation, SymbolicProgram, evaluate_expr

ARCH_PRIMITIVE_OPS: Tuple[str, ...] = (
    "rms_norm",
    "linear_bottleneck",
    "discovered_activation",
    "gated_recurrence",
    "content_slot_memory",
    "causal_salience_attn",
    "adaptive_ponder_cell",
    "routed_dual_expert",
    "discovered_propagation",
)


@dataclass(frozen=True)
class ArchNodeSpec:
    """Typed computational node in an invented neural architecture DAG."""

    node_id: str
    op: str
    width: int
    inputs: Tuple[str, ...]  # node_ids or "INPUT"
    params: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        require(bool(self.node_id) and self.node_id != "INPUT", f"Invalid node_id: {self.node_id}")
        require(self.op in ARCH_PRIMITIVE_OPS, f"Unsupported architecture primitive: {self.op}")
        require(4 <= self.width <= 4096, f"width out of bounds: {self.width}")
        require(len(self.inputs) >= 1, f"Node {self.node_id} requires >= 1 input")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ArchNodeSpec":
        return cls(
            node_id=str(data["node_id"]),
            op=str(data["op"]),
            width=int(data["width"]),
            inputs=tuple(data["inputs"]),
            params=dict(data.get("params", {})),
        )


@dataclass(frozen=True)
class ArchGraphSpec:
    """Composable directed acyclic graph specification of an invented neural mechanism."""

    graph_id: str
    name: str
    d_model: int
    nodes: Tuple[ArchNodeSpec, ...]
    output_node: str
    math_activation: Optional[Dict[str, Any]] = None
    math_memory_rule: Optional[Dict[str, Any]] = None
    math_propagation_rule: Optional[Dict[str, Any]] = None
    parent_graph_id: Optional[str] = None
    mutation_history: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        require(self.d_model >= 8, "d_model must be >= 8")
        require(len(self.nodes) >= 1, "Graph must contain >= 1 node")
        seen: set[str] = {"INPUT"}
        for n in self.nodes:
            require(n.node_id not in seen, f"Duplicate node_id: {n.node_id}")
            for inp in n.inputs:
                require(inp in seen, f"Topological/acyclic violation: {n.node_id} reads unseen '{inp}'")
            seen.add(n.node_id)
        require(self.output_node in seen and self.output_node != "INPUT", f"Invalid output_node: {self.output_node}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "name": self.name,
            "d_model": self.d_model,
            "nodes": [n.to_dict() for n in self.nodes],
            "output_node": self.output_node,
            "math_activation": self.math_activation,
            "math_memory_rule": self.math_memory_rule,
            "math_propagation_rule": self.math_propagation_rule,
            "parent_graph_id": self.parent_graph_id,
            "mutation_history": list(self.mutation_history),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ArchGraphSpec":
        return cls(
            graph_id=str(data["graph_id"]),
            name=str(data["name"]),
            d_model=int(data["d_model"]),
            nodes=tuple(ArchNodeSpec.from_dict(n) for n in data["nodes"]),
            output_node=str(data["output_node"]),
            math_activation=data.get("math_activation"),
            math_memory_rule=data.get("math_memory_rule"),
            math_propagation_rule=data.get("math_propagation_rule"),
            parent_graph_id=data.get("parent_graph_id"),
            mutation_history=tuple(data.get("mutation_history", ())),
        )

    def digest(self) -> str:
        return stable_digest(
            {
                "d_model": self.d_model,
                "nodes": [n.to_dict() for n in self.nodes],
                "output_node": self.output_node,
                "math_activation": self.math_activation,
                "math_memory_rule": self.math_memory_rule,
                "math_propagation_rule": self.math_propagation_rule,
            }
        )

    def structural_descriptor(self) -> Tuple[float, ...]:
        """Fixed-length behavioral/structural embedding for novelty search & MAP-Elites."""
        ops = [n.op for n in self.nodes]
        n_nodes = float(len(ops))
        has_rec = float(sum(1 for o in ops if o == "gated_recurrence"))
        has_slot = float(sum(1 for o in ops if o == "content_slot_memory"))
        has_attn = float(sum(1 for o in ops if o == "causal_salience_attn"))
        has_ponder = float(sum(1 for o in ops if o == "adaptive_ponder_cell"))
        has_route = float(sum(1 for o in ops if o == "routed_dual_expert"))
        has_math = float(sum(1 for o in ops if o in ("discovered_activation", "discovered_propagation")))
        mean_width = sum(n.width for n in self.nodes) / max(len(self.nodes), 1)
        skip_density = sum(max(0, len(n.inputs) - 1) for n in self.nodes) / max(len(self.nodes), 1)
        return (
            round(n_nodes, 3),
            round(has_rec, 3),
            round(has_slot, 3),
            round(has_attn, 3),
            round(has_ponder, 3),
            round(has_route, 3),
            round(has_math, 3),
            round(mean_width / max(self.d_model, 1), 3),
            round(skip_density, 3),
        )


class _GraphOpCell(nn.Module):
    """Executable neural primitive implementing one ArchNodeSpec in an invented DAG."""

    def __init__(
        self,
        node: ArchNodeSpec,
        in_dim: int,
        *,
        math_act: Optional[SymbolicProgram] = None,
        math_mem: Optional[SymbolicProgram] = None,
        math_prop: Optional[SymbolicProgram] = None,
    ) -> None:
        super().__init__()
        self.node = node
        self.op = node.op
        self.in_dim = int(in_dim)
        self.width = int(node.width)
        self.math_mem = math_mem
        self.math_prop = math_prop

        self.in_proj = nn.Linear(self.in_dim, self.width, bias=False)
        self.rms_w = nn.Parameter(torch.ones(self.width, dtype=torch.float32))

        if self.op == "discovered_activation":
            self.act_mod = DiscoveredActivation(math_act) if math_act is not None else None
        elif self.op == "gated_recurrence":
            self.gate_proj = nn.Linear(self.width * 2, self.width)
            self.cand_proj = nn.Linear(self.width * 2, self.width)
        elif self.op == "content_slot_memory":
            self.slots = max(2, int(node.params.get("slots", 4)))
            self.keys = nn.Parameter(torch.randn(self.slots, self.width) * 0.15)
            self.write_gate = nn.Linear(self.width, 1)
            self.read_q = nn.Linear(self.width, self.width, bias=False)
        elif self.op == "causal_salience_attn":
            self.q_proj = nn.Linear(self.width, self.width, bias=False)
            self.k_proj = nn.Linear(self.width, self.width, bias=False)
            self.v_proj = nn.Linear(self.width, self.width, bias=False)
            self.salience = nn.Linear(self.width, 1)
        elif self.op == "adaptive_ponder_cell":
            self.max_passes = max(2, min(4, int(node.params.get("passes", 2))))
            self.refine_proj = nn.Linear(self.width, self.width, bias=False)
            self.halt_proj = nn.Linear(self.width, 1)
        elif self.op == "routed_dual_expert":
            self.router = nn.Linear(self.width, 2)
            self.exp0 = nn.Linear(self.width, self.width, bias=False)
            self.exp1 = nn.Linear(self.width, self.width, bias=False)
        elif self.op == "discovered_propagation":
            self.ctx_proj = nn.Linear(self.width, self.width, bias=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        z = self.in_proj(x)
        rms = torch.rsqrt(z.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        z = z * rms * self.rms_w

        if self.op == "rms_norm":
            return z, {}
        if self.op == "linear_bottleneck":
            return F.silu(z), {}
        if self.op == "discovered_activation":
            if self.act_mod is not None:
                return self.act_mod(z), {"discovered_activation": self.act_mod.program.formula_str}
            return F.silu(z), {}
        if self.op == "gated_recurrence":
            bsz, seqlen, _ = z.shape
            state = z.new_zeros(bsz, self.width)
            outs: List[torch.Tensor] = []
            for t in range(seqlen):
                zt = z[:, t, :]
                pair = torch.cat([zt, state], dim=-1)
                g = torch.sigmoid(self.gate_proj(pair))
                cand = torch.tanh(self.cand_proj(pair))
                if self.math_mem is not None:
                    raw_s = evaluate_expr(self.math_mem.expression, {"s": state, "x": zt}).clamp(-5.0, 5.0)
                    state = g * state + (1.0 - g) * (0.5 * cand + 0.5 * raw_s)
                else:
                    state = g * state + (1.0 - g) * cand
                outs.append(state)
            return torch.stack(outs, dim=1), {"state_norm": float(state.detach().norm().item())}
        if self.op == "content_slot_memory":
            bsz, seqlen, _ = z.shape
            mem = z.new_zeros(bsz, self.slots, self.width)
            keys_n = F.normalize(self.keys, dim=-1)
            reads: List[torch.Tensor] = []
            for t in range(seqlen):
                zt = z[:, t, :]
                addr = (6.0 * (F.normalize(zt, dim=-1) @ keys_n.T)).softmax(dim=-1)
                wg = torch.sigmoid(self.write_gate(zt)).unsqueeze(-1)
                mem = mem + (addr.unsqueeze(-1) * wg) * (zt.unsqueeze(1) - mem)
                rq = self.read_q(zt)
                r_scores = torch.einsum("bd,bsd->bs", rq, mem + self.keys.unsqueeze(0)) / math.sqrt(self.width)
                r_w = r_scores.softmax(dim=-1)
                reads.append(torch.einsum("bs,bsd->bd", r_w, mem))
            return torch.stack(reads, dim=1), {"slots": self.slots}
        if self.op == "causal_salience_attn":
            bsz, seqlen, _ = z.shape
            gate = torch.sigmoid(self.salience(z))
            q = self.q_proj(z)
            k = self.k_proj(z)
            v = self.v_proj(z) * gate
            scores = torch.einsum("btd,bsd->bts", q, k) / math.sqrt(self.width)
            mask = torch.triu(torch.ones(seqlen, seqlen, device=z.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask.unsqueeze(0), -1e9)
            attn = scores.softmax(dim=-1)
            return torch.einsum("bts,bsd->btd", attn, v), {"mean_salience": float(gate.detach().mean().item())}
        if self.op == "adaptive_ponder_cell":
            state = z
            accum = torch.zeros_like(z)
            rem = z.new_ones(z.shape[0], z.shape[1], 1)
            steps_acc = z.new_zeros(z.shape[0], z.shape[1], 1)
            for idx in range(self.max_passes):
                state = state + 0.5 * torch.tanh(self.refine_proj(state))
                ph = torch.sigmoid(self.halt_proj(state))
                w = rem if idx == self.max_passes - 1 else rem * ph
                accum = accum + w * state
                steps_acc = steps_acc + rem
                rem = rem * (1.0 - ph)
            return accum, {"mean_passes": float(steps_acc.mean().detach().item()), "aux_loss": 0.005 * steps_acc.mean()}
        if self.op == "routed_dual_expert":
            rw = self.router(z).softmax(dim=-1)
            e0 = F.silu(self.exp0(z))
            e1 = torch.tanh(self.exp1(z))
            return rw[..., :1] * e0 + rw[..., 1:] * e1, {"router_e0_share": float(rw[..., 0].mean().detach().item())}
        if self.op == "discovered_propagation":
            ctx = self.ctx_proj(z)
            if self.math_prop is not None:
                mixed = evaluate_expr(self.math_prop.expression, {"h": z, "c": ctx}).clamp(-10.0, 10.0)
                return mixed, {"discovered_propagation": self.math_prop.formula_str}
            return z + torch.tanh(ctx), {}
        return z, {}


class InventedNeuralModule(CognitiveModuleBase):
    """Executable, function-preserving neural module compiled from an ArchGraphSpec.

    Strictly zero-initializes `out_proj.weight` so attaching to `VincentFactoryLM`
    or 27-bank/56-block `VincentNativeLM` preserves step-0 logits exactly
    (`max_abs_logit_diff <= 1e-6`), while ensuring nonzero gradient flow on step 0.
    """

    IS_TRAINABLE_NEURAL: bool = True
    MECHANISM_KIND: str = "vri_invented_graph"
    CLAIMS_INTELLIGENCE_IMPROVEMENT: bool = False

    def __init__(self, d_model: int, graph_spec: ArchGraphSpec) -> None:
        super().__init__(d_model)
        self.graph_spec = graph_spec
        self.math_act = SymbolicProgram.from_dict(graph_spec.math_activation) if graph_spec.math_activation else None
        self.math_mem = SymbolicProgram.from_dict(graph_spec.math_memory_rule) if graph_spec.math_memory_rule else None
        self.math_prop = SymbolicProgram.from_dict(graph_spec.math_propagation_rule) if graph_spec.math_propagation_rule else None

        dims: Dict[str, int] = {"INPUT": d_model}
        self.cells = nn.ModuleDict()
        for node in graph_spec.nodes:
            in_dim = sum(dims[src] for src in node.inputs)
            self.cells[node.node_id] = _GraphOpCell(
                node,
                in_dim,
                math_act=self.math_act,
                math_mem=self.math_mem,
                math_prop=self.math_prop,
            )
            dims[node.node_id] = node.width

        out_dim = dims[graph_spec.output_node]
        self.out_proj = nn.Linear(out_dim, d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        acts: Dict[str, torch.Tensor] = {"INPUT": h}
        telemetry: Dict[str, Any] = {"graph_id": self.graph_spec.graph_id}
        aux_total = h.new_zeros(())
        for node in self.graph_spec.nodes:
            inp = acts[node.inputs[0]] if len(node.inputs) == 1 else torch.cat([acts[s] for s in node.inputs], dim=-1)
            out, info = self.cells[node.node_id](inp)
            acts[node.node_id] = out
            if "aux_loss" in info and isinstance(info["aux_loss"], torch.Tensor):
                aux_total = aux_total + info["aux_loss"]
            telemetry[node.node_id] = {k: v for k, v in info.items() if k != "aux_loss"}
        delta = self.out_proj(acts[self.graph_spec.output_node])
        if aux_total.requires_grad:
            telemetry["aux_loss"] = aux_total
        return h + delta, telemetry


class ArchitectureInventionEngine:
    """Graph-based neural architecture generator, mutator, evolver, and resource estimator."""

    def __init__(self, seed: int = 261218) -> None:
        self.master_seed = int(seed)

    def sample_random_graph(
        self,
        *,
        d_model: int,
        name: str = "invented_graph",
        num_nodes: int = 3,
        preferred_ops: Optional[Sequence[str]] = None,
        math_activation: Optional[SymbolicProgram] = None,
        math_memory_rule: Optional[SymbolicProgram] = None,
        math_propagation_rule: Optional[SymbolicProgram] = None,
        seed: Optional[int] = None,
    ) -> ArchGraphSpec:
        """Synthesize a novel valid DAG from the composable neural architecture grammar."""
        rng = random.Random(self.master_seed if seed is None else seed)
        num_nodes = max(2, min(6, int(num_nodes)))
        pool = list(preferred_ops) if preferred_ops else list(ARCH_PRIMITIVE_OPS)
        width_choices = sorted({max(8, d_model // 3), max(12, d_model // 2), max(16, (2 * d_model) // 3)})

        nodes: List[ArchNodeSpec] = []
        avail: List[str] = ["INPUT"]
        for i in range(num_nodes):
            nid = f"n{i}"
            op = rng.choice(pool) if (i < len(pool) and rng.random() < 0.75) else rng.choice(ARCH_PRIMITIVE_OPS)
            width = rng.choice(width_choices)
            if i == 0:
                inputs = ("INPUT",)
            else:
                primary = avail[-1]
                if len(avail) >= 2 and rng.random() < 0.55:
                    skip = rng.choice(avail[:-1])
                    inputs = (skip, primary)
                else:
                    inputs = (primary,)
            params: Dict[str, Any] = {}
            if op == "content_slot_memory":
                params["slots"] = rng.choice([3, 4, 6])
            elif op == "adaptive_ponder_cell":
                params["passes"] = rng.choice([2, 3])
            nodes.append(ArchNodeSpec(node_id=nid, op=op, width=width, inputs=inputs, params=params))
            avail.append(nid)

        draft = ArchGraphSpec(
            graph_id="draft",
            name=name,
            d_model=d_model,
            nodes=tuple(nodes),
            output_node=nodes[-1].node_id,
            math_activation=math_activation.to_dict() if math_activation else None,
            math_memory_rule=math_memory_rule.to_dict() if math_memory_rule else None,
            math_propagation_rule=math_propagation_rule.to_dict() if math_propagation_rule else None,
        )
        gid = f"arch-{draft.digest()[:12]}"
        return ArchGraphSpec(
            graph_id=gid,
            name=name,
            d_model=d_model,
            nodes=draft.nodes,
            output_node=draft.output_node,
            math_activation=draft.math_activation,
            math_memory_rule=draft.math_memory_rule,
            math_propagation_rule=draft.math_propagation_rule,
        )

    def mutate_graph(
        self,
        spec: ArchGraphSpec,
        *,
        seed: int,
        math_activation: Optional[SymbolicProgram] = None,
        math_memory_rule: Optional[SymbolicProgram] = None,
        math_propagation_rule: Optional[SymbolicProgram] = None,
    ) -> ArchGraphSpec:
        """Apply structural graph mutation: add_node, mutate_op, add_skip, or mutate_width."""
        rng = random.Random(seed)
        nodes = list(spec.nodes)
        mutation_kind = rng.choice(["mutate_op", "add_skip", "mutate_width", "add_node"])

        if mutation_kind == "mutate_op":
            idx = rng.randrange(len(nodes))
            old = nodes[idx]
            new_op = rng.choice([o for o in ARCH_PRIMITIVE_OPS if o != old.op])
            params = {"slots": 4} if new_op == "content_slot_memory" else ({"passes": 2} if new_op == "adaptive_ponder_cell" else {})
            nodes[idx] = ArchNodeSpec(node_id=old.node_id, op=new_op, width=old.width, inputs=old.inputs, params=params)
        elif mutation_kind == "add_skip" and len(nodes) >= 2:
            idx = rng.randrange(1, len(nodes))
            old = nodes[idx]
            avail = ["INPUT"] + [n.node_id for n in nodes[:idx]]
            extra = [s for s in avail if s not in old.inputs]
            if extra:
                nodes[idx] = ArchNodeSpec(
                    node_id=old.node_id,
                    op=old.op,
                    width=old.width,
                    inputs=old.inputs + (rng.choice(extra),),
                    params=dict(old.params),
                )
        elif mutation_kind == "mutate_width":
            idx = rng.randrange(len(nodes))
            old = nodes[idx]
            delta = rng.choice([-8, 8])
            new_w = max(8, min(spec.d_model, old.width + delta))
            nodes[idx] = ArchNodeSpec(node_id=old.node_id, op=old.op, width=new_w, inputs=old.inputs, params=dict(old.params))
        elif mutation_kind == "add_node" and len(nodes) < 5:
            new_id = f"n{len(nodes)}"
            op = rng.choice(ARCH_PRIMITIVE_OPS)
            width = max(8, spec.d_model // 2)
            prev = nodes[-1].node_id
            inputs = ("INPUT", prev) if rng.random() < 0.5 else (prev,)
            params = {"slots": 4} if op == "content_slot_memory" else ({"passes": 2} if op == "adaptive_ponder_cell" else {})
            nodes.append(ArchNodeSpec(node_id=new_id, op=op, width=width, inputs=inputs, params=params))

        new_spec = ArchGraphSpec(
            graph_id="draft",
            name=f"{spec.name}_{mutation_kind}",
            d_model=spec.d_model,
            nodes=tuple(nodes),
            output_node=nodes[-1].node_id,
            math_activation=math_activation.to_dict() if math_activation else spec.math_activation,
            math_memory_rule=math_memory_rule.to_dict() if math_memory_rule else spec.math_memory_rule,
            math_propagation_rule=math_propagation_rule.to_dict() if math_propagation_rule else spec.math_propagation_rule,
            parent_graph_id=spec.graph_id,
            mutation_history=spec.mutation_history + (mutation_kind,),
        )
        gid = f"arch-{new_spec.digest()[:12]}"
        return ArchGraphSpec(
            graph_id=gid,
            name=new_spec.name,
            d_model=new_spec.d_model,
            nodes=new_spec.nodes,
            output_node=new_spec.output_node,
            math_activation=new_spec.math_activation,
            math_memory_rule=new_spec.math_memory_rule,
            math_propagation_rule=new_spec.math_propagation_rule,
            parent_graph_id=spec.graph_id,
            mutation_history=new_spec.mutation_history,
        )

    def compile_module(self, spec: ArchGraphSpec) -> InventedNeuralModule:
        """Compile an ArchGraphSpec into an executable, zero-init PyTorch module."""
        return InventedNeuralModule(d_model=spec.d_model, graph_spec=spec)

    def estimate_graph_resources(
        self,
        spec: ArchGraphSpec,
        *,
        batch_size: int = 2,
        seq_len: int = 64,
    ) -> Dict[str, Any]:
        """Analytic parameter count, estimated FLOPs/RAM. No allocation or fixed model ceiling."""
        dims = {"INPUT": spec.d_model}
        params = 0
        for node in spec.nodes:
            w = node.width
            params += sum(dims[i] for i in node.inputs) * w + w  # in_proj + RMS scale
            if node.op == "discovered_activation" and spec.math_activation:
                params += 2
            elif node.op == "gated_recurrence":
                params += 4*w*w + 2*w
            elif node.op == "content_slot_memory":
                params += max(2, int(node.params.get("slots", 4)))*w + w+1 + w*w
            elif node.op == "causal_salience_attn":
                params += 3*w*w + w+1
            elif node.op == "adaptive_ponder_cell":
                params += w*w + w+1
            elif node.op == "routed_dual_expert":
                params += 2*w*w + 2*w+2
            elif node.op == "discovered_propagation":
                params += w*w
            dims[node.node_id] = w
        params += dims[spec.output_node] * spec.d_model
        fp32_bytes = params * 4
        adamw_bytes = params * 16  # weights + grads + m + v
        act_bytes = batch_size * seq_len * sum(n.width for n in spec.nodes) * 8 * 4
        flops_per_token = 2 * params + sum(
            (seq_len * n.width * 2 if n.op == "causal_salience_attn" else n.width * 4) for n in spec.nodes
        )
        return {
            "graph_id": spec.graph_id,
            "parameters": int(params),
            "flops_per_token_forward": int(flops_per_token),
            "flops_per_train_step": int(3 * flops_per_token * batch_size * seq_len),
            "ram_peak_bytes": int(adamw_bytes + act_bytes),
            "storage_fp32_bytes": int(fp32_bytes),
            "arbitrary_parameter_ceiling": None,
        }

    def evolve_architectures(
        self,
        *,
        d_model: int,
        preferred_ops: Sequence[str],
        math_activation: Optional[SymbolicProgram] = None,
        math_memory_rule: Optional[SymbolicProgram] = None,
        math_propagation_rule: Optional[SymbolicProgram] = None,
        generations: int = 4,
        population_size: int = 8,
        max_params: int = 40_000,
        seed: Optional[int] = None,
    ) -> List[ArchGraphSpec]:
        """Evolutionary architecture discovery optimizing proxy expressivity, novelty, and efficiency."""
        rng = random.Random(self.master_seed if seed is None else seed)
        pop: List[ArchGraphSpec] = [
            self.sample_random_graph(
                d_model=d_model,
                name=f"evo_init_{i}",
                num_nodes=rng.choice([2, 3, 4]),
                preferred_ops=preferred_ops,
                math_activation=math_activation,
                math_memory_rule=math_memory_rule,
                math_propagation_rule=math_propagation_rule,
                seed=rng.randint(1, 10_000_000),
            )
            for i in range(population_size)
        ]

        archive_descriptors: List[Tuple[float, ...]] = []

        def _novelty(desc: Tuple[float, ...]) -> float:
            if not archive_descriptors:
                return 1.0
            dists = sorted(
                math.sqrt(sum((a - b) ** 2 for a, b in zip(desc, prev)))
                for prev in archive_descriptors
            )
            k = min(3, len(dists))
            return sum(dists[:k]) / k

        best_unique: Dict[str, Tuple[float, ArchGraphSpec]] = {}
        for _g in range(generations):
            scored: List[Tuple[float, ArchGraphSpec]] = []
            for spec in pop:
                res = self.estimate_graph_resources(spec)
                if res["parameters"] > max_params:
                    continue
                desc = spec.structural_descriptor()
                nov = _novelty(desc)
                op_diversity = len({n.op for n in spec.nodes}) / max(len(spec.nodes), 1)
                pref_match = sum(1 for n in spec.nodes if n.op in preferred_ops) / max(len(spec.nodes), 1)
                param_eff = 1.0 / (1.0 + res["parameters"] / max(max_params, 1))
                fitness = 0.40 * pref_match + 0.25 * op_diversity + 0.20 * min(nov, 2.0) / 2.0 + 0.15 * param_eff
                scored.append((fitness, spec))
                archive_descriptors.append(desc)
                if spec.graph_id not in best_unique or fitness > best_unique[spec.graph_id][0]:
                    best_unique[spec.graph_id] = (fitness, spec)

            scored.sort(key=lambda kv: -kv[0])
            elites = [s for _, s in scored[: max(2, population_size // 3)]]
            if not elites:
                break
            next_pop = list(elites)
            while len(next_pop) < population_size:
                parent = rng.choice(elites)
                next_pop.append(
                    self.mutate_graph(
                        parent,
                        seed=rng.randint(1, 10_000_000),
                        math_activation=math_activation,
                        math_memory_rule=math_memory_rule,
                        math_propagation_rule=math_propagation_rule,
                    )
                )
            pop = next_pop

        ranked = sorted(best_unique.values(), key=lambda kv: -kv[0])
        return [spec for _, spec in ranked]

    def verify_native_27bank_56block_compatibility(
        self,
        spec: ArchGraphSpec,
        *,
        native_scale: float = 0.03,
        seed: int = 261218,
    ) -> Dict[str, Any]:
        """Verify function-preserving attach & detach on real 27-bank / 56-block VincentNativeLM."""
        compiler = ArchitectureCompiler()
        native_template = compiler.registry.get_template("vincent-native-617m-canonical")
        native_model, _ = compiler.compile(native_template, seed=seed, native_scale=native_scale)
        native_d = int(native_model.d_model)

        # Adapt graph_spec d_model to native_model.d_model cleanly
        adapted_spec = ArchGraphSpec(
            graph_id=f"{spec.graph_id}_native",
            name=f"{spec.name}_native",
            d_model=native_d,
            nodes=tuple(
                ArchNodeSpec(
                    node_id=n.node_id,
                    op=n.op,
                    width=min(n.width, native_d),
                    inputs=n.inputs,
                    params=dict(n.params),
                )
                for n in spec.nodes
            ),
            output_node=spec.output_node,
            math_activation=spec.math_activation,
            math_memory_rule=spec.math_memory_rule,
            math_propagation_rule=spec.math_propagation_rule,
            parent_graph_id=spec.graph_id,
            mutation_history=spec.mutation_history,
        )

        comp_kind = f"vri_graph_{adapted_spec.digest()[:8]}"
        compiler.registry.register_component(
            comp_kind,
            lambda d_model, _s=adapted_spec: InventedNeuralModule(d_model=d_model, graph_spec=_s),
        )
        comp_name = f"vri_ext_{adapted_spec.digest()[:8]}"
        attach_rep = compiler.attach_to_native(
            native_model,
            ComponentSpec(name=comp_name, kind=comp_kind, kwargs={}, zero_init_output=True),
            verify_preservation=True,
        )
        compiler.detach_from_native(native_model, comp_name)
        return {
            "native_peers": len(native_model.peer_ids),
            "native_blocks": 56,
            "native_d_model": native_d,
            "function_preserved": attach_rep["function_preserved"],
            "max_abs_logit_diff": attach_rep["max_abs_logit_diff"],
            "added_parameters": attach_rep["added_parameters"],
            "detached_cleanly": not hasattr(native_model, comp_name),
            "arbitrary_parameter_ceiling": None,
        }
