"""D. Algorithm and Program Synthesis Engine for Vincent Research Intelligence (VRI).

Translates constrained mathematical (`SymbolicProgram`) and neural architectural
(`ArchGraphSpec`) representations into:
  - Typed Intermediate Representation (`TypedAlgorithmIR`) using only validated operators
  - Auditable Python source code verified by static AST safety inspection
  - Executable PyTorch candidate modules + matched scientific controls
  - Auto-generated verification tests run in a restricted, resource-bounded sandbox

Rejects invalid, unsafe, resource-excessive, or numerically unstable implementations.
"""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

from vincent.factory.cognitive import MatchedResidualControl

from .antithetic_guard import AntitheticVRIModule, audit_non_degenerate_expression
from .arch_invention import ARCH_PRIMITIVE_OPS, ArchGraphSpec, ArchitectureInventionEngine, InventedNeuralModule
from .contracts import VRIBudget, process_memory_stats, require, stable_digest
from .math_discovery import BINARY_OPS, UNARY_OPS, SymbolicProgram, check_dimensional_and_numerical_consistency

ALLOWED_IR_OPS = frozenset(set(ARCH_PRIMITIVE_OPS) | set(UNARY_OPS) | set(BINARY_OPS) | {"concat", "residual_add"})

FORBIDDEN_IMPORTS = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "urllib",
        "http",
        "requests",
        "shutil",
        "pathlib",
        "ctypes",
        "importlib",
        "pickle",
        "marshal",
        "multiprocessing",
        "threading",
        "signal",
    }
)
FORBIDDEN_CALLS = frozenset(
    {"eval", "exec", "compile", "__import__", "open", "input", "globals", "locals", "vars", "getattr", "setattr", "delattr"}
)


@dataclass(frozen=True)
class TypedIRInstruction:
    """Single validated typed operation in a synthesized algorithm IR."""

    out_var: str
    op: str
    inputs: Tuple[str, ...]
    out_type: str  # "Tensor[B,T,D]"
    width: int
    attrs: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        require(bool(self.out_var) and self.out_var.isidentifier(), f"Invalid IR out_var: {self.out_var}")
        require(self.op in ALLOWED_IR_OPS, f"Unapproved IR operator: {self.op}")
        require(len(self.inputs) >= 1, f"IR instruction {self.out_var} requires >= 1 input")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TypedAlgorithmIR:
    """Typed, operator-validated intermediate representation for a candidate algorithm."""

    ir_id: str
    name: str
    d_model: int
    instructions: Tuple[TypedIRInstruction, ...]
    output_var: str
    math_formulas: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ir_id": self.ir_id,
            "name": self.name,
            "d_model": self.d_model,
            "instructions": [ins.to_dict() for ins in self.instructions],
            "output_var": self.output_var,
            "math_formulas": dict(self.math_formulas),
        }

    def digest(self) -> str:
        return stable_digest(self.to_dict())


@dataclass
class SynthesisValidationReceipt:
    """Structured receipt from static safety audit + sandboxed behavioral testing."""

    ir_id: str
    passed: bool
    rejection_reasons: List[str]
    static_audit_passed: bool
    sandbox_tests_passed: Dict[str, bool]
    max_abs_step0_diff: float
    nonzero_grad_tensors: int
    forward_latency_ms: float
    peak_rss_bytes: int
    parameter_count: int
    control_parameter_count: int
    source_sha256: str
    antithetic_wrapped: bool = False
    non_degenerate_math_audit_passed: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SynthesizedCandidateBundle:
    """Complete synthesized candidate with IR, audited source, module, control, and receipt."""

    ir: TypedAlgorithmIR
    graph_spec: ArchGraphSpec
    generated_source: str
    module: Optional[nn.Module]
    matched_control: Optional[MatchedResidualControl]
    validation: SynthesisValidationReceipt


class AlgorithmSynthesisEngine:
    """Compiles math/architecture inventions into typed IR, audited code, tests, and controls."""

    def __init__(self, arch_engine: Optional[ArchitectureInventionEngine] = None) -> None:
        self.arch_engine = arch_engine or ArchitectureInventionEngine()

    def lower_to_ir(self, graph_spec: ArchGraphSpec) -> TypedAlgorithmIR:
        """Lower a validated ArchGraphSpec + embedded symbolic math into TypedAlgorithmIR."""
        instructions: List[TypedIRInstruction] = []
        defined = {"INPUT"}
        for node in graph_spec.nodes:
            for src in node.inputs:
                require(src in defined, f"IR lowering error: undefined input {src}")
            ins = TypedIRInstruction(
                out_var=node.node_id,
                op=node.op,
                inputs=node.inputs,
                out_type=f"Tensor[B,T,{node.width}]",
                width=node.width,
                attrs=dict(node.params),
            )
            instructions.append(ins)
            defined.add(node.node_id)

        formulas: Dict[str, str] = {}
        for key in ("math_activation", "math_memory_rule", "math_propagation_rule"):
            raw = getattr(graph_spec, key)
            if isinstance(raw, dict) and "formula_str" in raw:
                formulas[key] = str(raw["formula_str"])

        ir_id = f"ir-{stable_digest([graph_spec.digest(), formulas])[:12]}"
        return TypedAlgorithmIR(
            ir_id=ir_id,
            name=graph_spec.name,
            d_model=graph_spec.d_model,
            instructions=tuple(instructions),
            output_var=graph_spec.output_node,
            math_formulas=formulas,
        )

    def emit_python_source(self, ir: TypedAlgorithmIR) -> str:
        """Emit clean, auditable, side-effect-free Python pseudocode/reference for an IR."""
        lines = [
            f"# Auto-synthesized VRI Candidate IR: {ir.ir_id} ({ir.name})",
            f"# d_model={ir.d_model}, output={ir.output_var}",
            "def synthesized_forward_spec(state_map):",
            "    env = {'INPUT': state_map['INPUT']}",
        ]
        for ins in ir.instructions:
            in_refs = ", ".join(f"env[{s!r}]" for s in ins.inputs)
            lines.append(
                f"    env[{ins.out_var!r}] = apply_validated_op({ins.op!r}, [{in_refs}], width={ins.width})"
            )
        lines.append(f"    return env[{ir.output_var!r}]")
        return "\n".join(lines) + "\n"

    def static_safety_audit(self, source_code: str) -> Tuple[bool, List[str]]:
        """Inspect generated Python AST and reject any unsafe imports, calls, or dunder access."""
        reasons: List[str] = []
        try:
            tree = ast.parse(source_code)
        except SyntaxError as exc:
            return False, [f"syntax_error:{exc}"]

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in FORBIDDEN_IMPORTS or root not in ("math",):
                        reasons.append(f"forbidden_import:{alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").split(".")[0]
                if mod in FORBIDDEN_IMPORTS or mod not in ("math",):
                    reasons.append(f"forbidden_from_import:{node.module}")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                    reasons.append(f"forbidden_call:{node.func.id}")
                elif isinstance(node.func, ast.Attribute) and node.func.attr.startswith("__"):
                    reasons.append(f"forbidden_dunder_call:{node.func.attr}")
            elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
                reasons.append(f"forbidden_dunder_attr:{node.attr}")

        return len(reasons) == 0, reasons

    def build_matched_control(self, module: nn.Module) -> MatchedResidualControl:
        """Construct a parameter-matched featureless residual MLP scientific control."""
        params = sum(p.numel() for p in module.parameters() if p.requires_grad)
        rank = max(4, int(round(params / max(2 * module.d_model, 1))))
        return MatchedResidualControl(d_model=module.d_model, rank=rank)

    def synthesize_and_validate(
        self,
        graph_spec: ArchGraphSpec,
        *,
        budget: Optional[VRIBudget] = None,
        max_candidate_params: int = 80_000,
        max_forward_ms: float = 500.0,
        custom_source_override: Optional[str] = None,
        inject_instability: bool = False,
        use_antithetic_wrapper: bool = False,
        enforce_non_degenerate_math: bool = False,
    ) -> SynthesizedCandidateBundle:
        """Synthesize IR, audit safety, run restricted sandbox tests, and build scientific control."""
        budget = budget or VRIBudget()
        ir = self.lower_to_ir(graph_spec)
        canonical_source = self.emit_python_source(ir)
        source = custom_source_override if custom_source_override is not None else canonical_source
        src_sha = stable_digest(source)

        static_ok, static_reasons = self.static_safety_audit(source)
        rejection_reasons: List[str] = list(static_reasons)
        if source != canonical_source:
            static_ok = False
            rejection_reasons.append("source_not_compiler_output")

        non_deg_ok = True
        # Validate any embedded symbolic math formulas
        for key, var_dims in (
            ("math_activation", {"x": "tensor"}),
            ("math_memory_rule", {"s": "tensor", "x": "tensor"}),
            ("math_propagation_rule", {"h": "tensor", "c": "tensor"}),
        ):
            raw = getattr(graph_spec, key)
            if isinstance(raw, dict):
                prog = SymbolicProgram.from_dict(raw)
                ok_m, m_reasons, _ = check_dimensional_and_numerical_consistency(prog.expression, var_dims)
                if not ok_m:
                    rejection_reasons.extend(f"{key}:{r}" for r in m_reasons)
                if enforce_non_degenerate_math:
                    ok_nd, nd_reasons, _ = audit_non_degenerate_expression(prog.expression, var_dims)
                    if not ok_nd:
                        non_deg_ok = False
                        rejection_reasons.extend(f"{key}_non_deg:{r}" for r in nd_reasons)

        sandbox_results: Dict[str, bool] = {
            "static_safety_audit": static_ok,
            "resource_bounds": False,
            "shape_contract": False,
            "step0_function_preservation": False,
            "finite_outputs_normal_and_extreme": False,
            "finite_nonzero_gradients": False,
            "cpu_only_execution": False,
            "latency_within_bound": False,
        }

        est = self.arch_engine.estimate_graph_resources(graph_spec)
        # Frozen snapshots consume memory even though they do not consume trainable parameters.
        multiplier = 2 if use_antithetic_wrapper else 1
        preflight_ok = multiplier * est["ram_peak_bytes"] <= budget.max_ram_mib * (1 << 20) and multiplier * est["parameters"] <= max_candidate_params
        if not preflight_ok:
            rejection_reasons.append("preallocation_resource_budget_exceeded")
        if not static_ok or not preflight_ok or not non_deg_ok:
            receipt = SynthesisValidationReceipt(
                ir_id=ir.ir_id,
                passed=False,
                rejection_reasons=rejection_reasons,
                static_audit_passed=static_ok,
                sandbox_tests_passed=sandbox_results,
                max_abs_step0_diff=-1.0,
                nonzero_grad_tensors=0,
                forward_latency_ms=0.0,
                peak_rss_bytes=process_memory_stats()["peak_rss_bytes"],
                parameter_count=0,
                control_parameter_count=0,
                source_sha256=src_sha,
                antithetic_wrapped=use_antithetic_wrapper,
                non_degenerate_math_audit_passed=non_deg_ok,
            )
            return SynthesizedCandidateBundle(
                ir=ir,
                graph_spec=graph_spec,
                generated_source=source,
                module=None,
                matched_control=None,
                validation=receipt,
            )

        # Compile candidate inside restricted CPU-only environment
        mod = self.arch_engine.compile_module(graph_spec)
        if inject_instability:
            with torch.no_grad():
                mod.out_proj.weight.fill_(float("nan"))

        require(mod.parameter_count() == est["parameters"], "analytic parameter count disagrees with allocation")
        if use_antithetic_wrapper:
            mod = AntitheticVRIModule(mod, d_model=graph_spec.d_model, seed=261218)
        params = sum(p.numel() for p in mod.parameters())
        require(params == multiplier * est["parameters"], "wrapped parameter count differs from preflight")
        ram_ok = multiplier * est["ram_peak_bytes"] <= budget.max_ram_mib * (1 << 20)
        param_ok = params <= max_candidate_params
        sandbox_results["resource_bounds"] = bool(ram_ok and param_ok)
        if not param_ok:
            rejection_reasons.append(f"parameter_budget_exceeded:{params}>{max_candidate_params}")
        if not ram_ok:
            rejection_reasons.append("ram_budget_exceeded")

        cpu_ok = all(p.device.type == "cpu" for p in mod.parameters())
        sandbox_results["cpu_only_execution"] = cpu_ok
        if not cpu_ok:
            rejection_reasons.append("non_cpu_tensor_detected")

        # Execute auto-generated behavioral & numerical stability tests
        torch.manual_seed(261218)
        x = torch.randn(2, 8, graph_spec.d_model, dtype=torch.float32, requires_grad=True)
        x_ext = (torch.randn(1, 6, graph_spec.d_model, dtype=torch.float32) * 15.0).clamp(-30.0, 30.0)

        t0 = time.perf_counter()
        max_diff = float("inf")
        nonzero_grads = 0
        try:
            out, info = mod(x)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            sandbox_results["latency_within_bound"] = lat_ms <= max_forward_ms
            if not sandbox_results["latency_within_bound"]:
                rejection_reasons.append(f"latency_exceeded:{lat_ms:.2f}ms")

            shape_ok = tuple(out.shape) == tuple(x.shape) and isinstance(info, dict)
            sandbox_results["shape_contract"] = shape_ok
            if not shape_ok:
                rejection_reasons.append(f"shape_mismatch:{tuple(out.shape)}")

            out_finite = bool(torch.isfinite(out).all().item())
            with torch.no_grad():
                ext_out, _ = mod(x_ext)
            ext_finite = bool(torch.isfinite(ext_out).all().item())
            sandbox_results["finite_outputs_normal_and_extreme"] = bool(out_finite and ext_finite)
            if not sandbox_results["finite_outputs_normal_and_extreme"]:
                rejection_reasons.append("nonfinite_forward_output")

            if out_finite and shape_ok:
                max_diff = float((out.detach() - x.detach()).abs().max().item())
                pres_ok = max_diff <= 1e-5
                sandbox_results["step0_function_preservation"] = pres_ok
                if not pres_ok:
                    rejection_reasons.append(f"step0_preservation_violated:{max_diff:.2e}")

                mod.zero_grad(set_to_none=True)
                loss = out.pow(2).mean()
                if isinstance(info.get("aux_loss"), torch.Tensor):
                    loss = loss + info["aux_loss"]
                loss.backward()
                grads_finite = True
                for p in mod.parameters():
                    if p.grad is not None:
                        if not bool(torch.isfinite(p.grad).all().item()):
                            grads_finite = False
                        elif float(p.grad.abs().sum().item()) > 0.0:
                            nonzero_grads += 1
                grad_ok = grads_finite and nonzero_grads > 0
                sandbox_results["finite_nonzero_gradients"] = grad_ok
                if not grad_ok:
                    rejection_reasons.append(f"invalid_gradients:finite={grads_finite},nonzero={nonzero_grads}")
        except Exception as exc:
            lat_ms = (time.perf_counter() - t0) * 1000.0
            rejection_reasons.append(f"sandbox_runtime_error:{exc}")

        passed = len(rejection_reasons) == 0 and all(sandbox_results.values())
        control = self.build_matched_control(mod) if passed else None
        ctrl_params = int(sum(p.numel() for p in control.parameters())) if control is not None else 0

        receipt = SynthesisValidationReceipt(
            ir_id=ir.ir_id,
            passed=passed,
            rejection_reasons=rejection_reasons,
            static_audit_passed=static_ok,
            sandbox_tests_passed=sandbox_results,
            max_abs_step0_diff=round(max_diff, 8) if math.isfinite(max_diff) else -1.0,
            nonzero_grad_tensors=nonzero_grads,
            forward_latency_ms=round(lat_ms, 3),
            peak_rss_bytes=process_memory_stats()["peak_rss_bytes"],
            parameter_count=params,
            control_parameter_count=ctrl_params,
            source_sha256=src_sha,
            antithetic_wrapped=use_antithetic_wrapper,
            non_degenerate_math_audit_passed=non_deg_ok,
        )
        return SynthesizedCandidateBundle(
            ir=ir,
            graph_spec=graph_spec,
            generated_source=source,
            module=mod if passed else None,
            matched_control=control,
            validation=receipt,
        )
