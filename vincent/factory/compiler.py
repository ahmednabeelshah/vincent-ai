"""Modular Neural Architecture Compiler and Lineage Registry.

Constructs, inspects, transforms, and validates both:
1. Real VincentNativeLM architectures (27 banks / 56 blocks / 617.43M scale and
   progressive expansions beyond 617M parameters with no arbitrary parameter cap).
2. Lightweight synthetic VincentFactoryLM architectures for bounded public CPU
   verification and end-to-end Factory demonstrations.

Guarantees function-preserving component attachment via zero-initialized output
projections, exact tensor-interface validation, resource/FLOP estimation, and
cryptographic architecture lineage tracking.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .antithetic import AntitheticResidualBranch
from .contracts import FACTORY_SCHEMA_VERSION, model_state_digest, require, stable_digest


class _NativeExtensionHook:
    """Own the extension reference in a deepcopy-aware callable, not a closure.

    When a parent is copied, Python's deepcopy memo maps this reference to
    the copied module registered on the child. A closure would keep calling
    the original parent's extension, even while the child is training.
    """

    def __init__(self, extension: nn.Module) -> None:
        self.extension = extension

    def __call__(self, _mod: nn.Module, args: Tuple[torch.Tensor, ...]) -> Tuple[torch.Tensor, ...]:
        out = self.extension(args[0])
        return (out[0],) if isinstance(out, tuple) else (out,)


class FactoryRMSNorm(nn.Module):
    """RMSNorm matching VincentNativeLM's normalization semantics."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class ZeroInitResidualBlock(nn.Module):
    """Function-preserving SwiGLU/SiLU residual branch (zero-initialized up proj)."""

    IS_TRAINABLE_NEURAL = True

    def __init__(self, d_model: int, rank: int) -> None:
        super().__init__()
        require(isinstance(d_model, int) and d_model > 0, "d_model must be positive")
        require(isinstance(rank, int) and rank > 0, "rank must be positive")
        self.d_model = d_model
        self.rank = rank
        self.down = nn.Linear(d_model, rank, bias=False)
        self.up = nn.Linear(rank, d_model, bias=False)
        nn.init.normal_(self.down.weight, mean=0.0, std=1.0 / math.sqrt(d_model))
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.up(F.silu(self.down(x)))


class FactoryTransformerBlock(nn.Module):
    """Compact causal self-attention + SwiGLU block for synthetic CPU experiments."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_dim: int,
        max_seq_len: int = 256,
        zero_init_residual: bool = False,
    ) -> None:
        super().__init__()
        require(d_model % num_heads == 0, "d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.ffn_dim = ffn_dim
        self.max_seq_len = max_seq_len

        self.attn_norm = FactoryRMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.ffn_norm = FactoryRMSNorm(d_model)
        self.gate_proj = nn.Linear(d_model, ffn_dim, bias=False)
        self.up_proj = nn.Linear(d_model, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, d_model, bias=False)

        if zero_init_residual:
            nn.init.zeros_(self.o_proj.weight)
            nn.init.zeros_(self.down_proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        h = self.attn_norm(x)
        qkv = self.qkv(h).view(bsz, seqlen, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seqlen, dim)
        x = x + self.o_proj(attn)

        fh = self.ffn_norm(x)
        ffn_out = self.down_proj(F.silu(self.gate_proj(fh)) * self.up_proj(fh))
        return x + ffn_out


class VincentFactoryLM(nn.Module):
    """Modular, expandable causal LM implementing Vincent's tensor interface contract.

    Exposes the same core contract as VincentNativeLM (`d_model`, `vocab_size`,
    `max_seq_len`, `config`, `embed`, `layers`, `final_norm`, `lm_head`,
    `forward(input_ids, labels=...) -> dict(logits, hidden, loss, ce_loss, aux_loss)`),
    plus ordered optional pre-head neural components (`extensions`) and optional
    confidence estimation.
    """

    def __init__(self, spec: "ArchitectureSpec", seed: int = 261218) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.spec = spec
        self.vocab_size = int(spec.vocab_size)
        self.d_model = int(spec.d_model)
        self.num_heads = int(spec.num_heads)
        self.num_layers = int(spec.num_layers)
        self.ffn_dim = int(spec.ffn_dim)
        self.max_seq_len = int(spec.max_seq_len)
        self.peer_ids: Tuple[str, ...] = tuple(spec.peer_ids)
        self.config: Dict[str, Any] = spec.to_dict()

        self.embed = nn.Embedding(self.vocab_size, self.d_model)
        self.pos_embed = nn.Embedding(self.max_seq_len, self.d_model)
        self.layers = nn.ModuleList(
            [
                FactoryTransformerBlock(
                    d_model=self.d_model,
                    num_heads=self.num_heads,
                    ffn_dim=self.ffn_dim,
                    max_seq_len=self.max_seq_len,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.extensions = nn.ModuleDict()
        self.extension_order: List[str] = []
        self.final_norm = FactoryRMSNorm(self.d_model)
        self.lm_head = nn.Linear(self.d_model, self.vocab_size, bias=False)
        self.confidence_head: Optional[nn.Module] = None

        self._init_weights(seed)

    def _init_weights(self, seed: int) -> None:
        gen = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            std = 1.0 / math.sqrt(self.d_model)
            self.embed.weight.copy_(torch.randn(self.embed.weight.shape, generator=gen) * std)
            self.pos_embed.weight.copy_(torch.randn(self.pos_embed.weight.shape, generator=gen) * (std * 0.5))
            self.lm_head.weight.copy_(torch.randn(self.lm_head.weight.shape, generator=gen) * std)
            for layer in self.layers:
                for name, p in layer.named_parameters():
                    if name.endswith("weight") and p.ndim == 2:
                        p.copy_(torch.randn(p.shape, generator=gen) * (1.0 / math.sqrt(p.shape[1])))

    def attach_extension(self, name: str, module: nn.Module) -> None:
        require(bool(name) and name.isidentifier(), f"Invalid extension name: {name!r}")
        require(name not in self.extensions, f"Extension already attached: {name}")
        self.extensions[name] = module
        self.extension_order.append(name)

    def remove_extension(self, name: str) -> nn.Module:
        require(name in self.extensions, f"Extension not found: {name}")
        mod = self.extensions.pop(name)
        self.extension_order.remove(name)
        return mod

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        labels: Optional[torch.Tensor] = None,
        return_confidence: bool = False,
        disable_extensions: bool = False,
    ) -> Dict[str, Any]:
        require(input_ids.ndim == 2, "input_ids must have shape [B, T]")
        bsz, seqlen = input_ids.shape
        require(1 <= seqlen <= self.max_seq_len, f"seqlen {seqlen} out of [1, {self.max_seq_len}]")

        pos = torch.arange(seqlen, device=input_ids.device).unsqueeze(0).expand(bsz, seqlen)
        h = self.embed(input_ids) + self.pos_embed(pos)
        for layer in self.layers:
            h = layer(h)
        h = self.final_norm(h)

        ext_aux = h.new_zeros(())
        ext_telemetry: Dict[str, Any] = {}
        if not disable_extensions:
            for name in self.extension_order:
                ext = self.extensions[name]
                out = ext(h)
                if isinstance(out, tuple):
                    h, info = out[0], out[1]
                    if isinstance(info, dict):
                        ext_telemetry[name] = info
                        if "aux_loss" in info and isinstance(info["aux_loss"], torch.Tensor):
                            ext_aux = ext_aux + info["aux_loss"]
                else:
                    h = out

        logits = self.lm_head(h)
        result: Dict[str, Any] = {
            "logits": logits,
            "hidden": h,
            "aux_loss": ext_aux,
            "extension_telemetry": ext_telemetry,
        }
        if return_confidence:
            if self.confidence_head is not None:
                result["confidence"] = self.confidence_head(h)
            else:
                result["confidence"] = F.softmax(logits, dim=-1).amax(dim=-1)

        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            ce = F.cross_entropy(
                shift_logits.view(-1, self.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            result["ce_loss"] = ce
            result["loss"] = ce + 0.01 * ext_aux
        return result

    @torch.no_grad()
    def generate_greedy(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 16,
        stop_token_id: Optional[int] = None,
    ) -> Tuple[torch.Tensor, List[float]]:
        """Deterministic greedy autoregressive generation returning token ids and confidences."""
        self.eval()
        cur = input_ids.clone()
        confidences: List[float] = []
        for _ in range(max_new_tokens):
            if cur.shape[1] >= self.max_seq_len:
                break
            out = self.forward(cur, return_confidence=True)
            next_logits = out["logits"][:, -1, :]
            probs = F.softmax(next_logits, dim=-1)
            top_prob, next_tok = probs.max(dim=-1, keepdim=True)
            confidences.append(float(top_prob[0, 0].item()))
            cur = torch.cat([cur, next_tok], dim=1)
            if stop_token_id is not None and int(next_tok[0, 0].item()) == stop_token_id:
                break
        return cur[:, input_ids.shape[1] :], confidences


@dataclass(frozen=True)
class ComponentSpec:
    """Specification of an optional attachable neural component."""

    name: str
    kind: str
    kwargs: Dict[str, Any] = field(default_factory=dict)
    zero_init_output: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ArchitectureSpec:
    """Extensible architecture specification with no arbitrary parameter cap."""

    name: str
    family: str = "vincent_factory_lm"  # "vincent_factory_lm" | "vincent_native_lm"
    vocab_size: int = 256
    d_model: int = 64
    num_heads: int = 4
    num_layers: int = 2
    ffn_dim: int = 128
    kv_latent_dim: int = 32
    max_seq_len: int = 128
    peer_count: int = 0
    block_count: int = 0
    peer_ids: Tuple[str, ...] = ()
    components: Tuple[ComponentSpec, ...] = ()
    parent_spec_digest: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        require(bool(self.name), "Architecture name required")
        require(self.family in ("vincent_factory_lm", "vincent_native_lm"), f"Unknown family: {self.family}")
        require(self.vocab_size >= 8, "vocab_size must be >= 8")
        require(self.d_model >= 8 and self.num_heads >= 1, "Invalid d_model/num_heads")
        require(self.d_model % self.num_heads == 0, "d_model must be divisible by num_heads")
        require(self.num_layers >= 1, "num_layers must be >= 1")
        require(self.ffn_dim >= self.d_model, "ffn_dim must be >= d_model")
        require(self.max_seq_len >= 8, "max_seq_len must be >= 8")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": FACTORY_SCHEMA_VERSION,
            "name": self.name,
            "family": self.family,
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
            "ffn_dim": self.ffn_dim,
            "kv_latent_dim": self.kv_latent_dim,
            "max_seq_len": self.max_seq_len,
            "peer_count": self.peer_count,
            "block_count": self.block_count,
            "peer_ids": list(self.peer_ids),
            "components": [c.to_dict() for c in self.components],
            "parent_spec_digest": self.parent_spec_digest,
            "metadata": dict(self.metadata),
        }

    def digest(self) -> str:
        return stable_digest(self.to_dict())

    def with_components(self, *new_components: ComponentSpec, name: Optional[str] = None) -> "ArchitectureSpec":
        existing = {c.name for c in self.components}
        for c in new_components:
            require(c.name not in existing, f"Duplicate component name: {c.name}")
            existing.add(c.name)
        return ArchitectureSpec(
            name=name or f"{self.name}+ext",
            family=self.family,
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            num_heads=self.num_heads,
            num_layers=self.num_layers,
            ffn_dim=self.ffn_dim,
            kv_latent_dim=self.kv_latent_dim,
            max_seq_len=self.max_seq_len,
            peer_count=self.peer_count,
            block_count=self.block_count,
            peer_ids=self.peer_ids,
            components=self.components + tuple(new_components),
            parent_spec_digest=self.digest(),
            metadata=dict(self.metadata),
        )


@dataclass
class LineageRecord:
    """Immutable node in the architecture lineage graph."""

    spec_digest: str
    parent_digest: Optional[str]
    transformation: str
    total_parameters: int
    trainable_parameters: int
    state_digest: Optional[str]
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ArchitectureRegistry:
    """Extensible registry of architecture templates, component builders, and lineage."""

    def __init__(self) -> None:
        self._templates: Dict[str, ArchitectureSpec] = {}
        self._builders: Dict[str, Callable[..., nn.Module]] = {}
        self._lineage: Dict[str, LineageRecord] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        self.register_component("residual_branch", lambda d_model, rank=16: ZeroInitResidualBlock(d_model, rank))
        self.register_component("antithetic_residual", AntitheticResidualBranch)
        # Canonical Vincent 617.43M inventory spec (metadata blueprint; no arbitrary ceiling)
        self.register_template(
            ArchitectureSpec(
                name="vincent-native-617m-canonical",
                family="vincent_native_lm",
                vocab_size=777,
                d_model=128,
                num_heads=4,
                num_layers=3,
                ffn_dim=512,
                kv_latent_dim=64,
                max_seq_len=512,
                peer_count=27,
                block_count=56,
                metadata={
                    "verified_actual_weights": 617_426_443,
                    "verified_fp32_weights": 73_586_059,
                    "verified_int8_weights": 543_840_384,
                    "arbitrary_parameter_ceiling": None,
                },
            )
        )
        # Progressive expansion blueprint beyond 617M (e.g., 1.2B+ target)
        self.register_template(
            ArchitectureSpec(
                name="vincent-native-expanded-1p2b",
                family="vincent_native_lm",
                vocab_size=2048,
                d_model=512,
                num_heads=8,
                num_layers=8,
                ffn_dim=2048,
                kv_latent_dim=128,
                max_seq_len=2048,
                peer_count=27,
                block_count=112,
                metadata={"arbitrary_parameter_ceiling": None, "target_scale": "beyond_617M"},
            )
        )
        # Small public synthetic demo template
        self.register_template(
            ArchitectureSpec(
                name="vincent-factory-synthetic-tiny",
                family="vincent_factory_lm",
                vocab_size=128,
                d_model=48,
                num_heads=4,
                num_layers=2,
                ffn_dim=96,
                kv_latent_dim=24,
                max_seq_len=96,
                metadata={"public_synthetic": True},
            )
        )

    def register_template(self, spec: ArchitectureSpec) -> None:
        self._templates[spec.name] = spec

    def get_template(self, name: str) -> ArchitectureSpec:
        require(name in self._templates, f"Unknown architecture template: {name}")
        return self._templates[name]

    def list_templates(self) -> List[str]:
        return sorted(self._templates)

    def register_component(self, kind: str, builder: Callable[..., nn.Module]) -> None:
        require(bool(kind) and callable(builder), f"Invalid component builder: {kind}")
        self._builders[kind] = builder

    def build_component(self, comp: ComponentSpec, d_model: int) -> nn.Module:
        require(comp.kind in self._builders, f"Unregistered component kind: {comp.kind}")
        return self._builders[comp.kind](d_model=d_model, **comp.kwargs)

    def list_components(self) -> List[str]:
        return sorted(self._builders)

    def record_lineage(self, record: LineageRecord) -> None:
        self._lineage[record.spec_digest] = record

    def get_lineage(self, spec_digest: str) -> List[LineageRecord]:
        chain: List[LineageRecord] = []
        seen = set()
        cur: Optional[str] = spec_digest
        while cur is not None and cur in self._lineage and cur not in seen:
            seen.add(cur)
            rec = self._lineage[cur]
            chain.append(rec)
            cur = rec.parent_digest
        return list(reversed(chain))


class ArchitectureCompiler:
    """Compiles specs into validated models, handles expansion, and estimates cost."""

    def __init__(self, registry: Optional[ArchitectureRegistry] = None) -> None:
        self.registry = registry or ArchitectureRegistry()
        self._register_cognitive_builders()

    def _register_cognitive_builders(self) -> None:
        from .cognitive import COGNITIVE_REGISTRY

        for kind, entry in COGNITIVE_REGISTRY.items():
            if kind not in self.registry.list_components():
                self.registry.register_component(kind, entry["builder"])

    def compile(
        self,
        spec: ArchitectureSpec,
        *,
        seed: int = 261218,
        native_scale: float = 0.03,
    ) -> Tuple[nn.Module, Dict[str, Any]]:
        """Instantiate an architecture spec, attach components, validate, and log lineage."""
        if spec.family == "vincent_factory_lm":
            model: nn.Module = VincentFactoryLM(spec, seed=seed)
            for comp in spec.components:
                mod = self.registry.build_component(comp, d_model=spec.d_model)
                model.attach_extension(comp.name, mod)
        else:
            from experiments.v9b_engine.workload import fixture

            model, native_info = fixture(native_scale, seed=seed)
            for comp in spec.components:
                self.attach_to_native(model, comp)

        validation = self.validate_interfaces(model)
        resources = self.estimate_resources(model, seq_len=min(spec.max_seq_len, 64))
        state_sha = model_state_digest(model)

        self.registry.record_lineage(
            LineageRecord(
                spec_digest=spec.digest(),
                parent_digest=spec.parent_spec_digest,
                transformation="compile",
                total_parameters=resources["total_elements"],
                trainable_parameters=resources["trainable_parameters"],
                state_digest=state_sha,
                details={"family": spec.family, "components": [c.name for c in spec.components]},
            )
        )
        return model, {
            "spec_digest": spec.digest(),
            "state_digest": state_sha,
            "validation": validation,
            "resources": resources,
        }

    def attach_to_native(
        self,
        model: nn.Module,
        comp: ComponentSpec,
        *,
        verify_preservation: bool = True,
    ) -> Dict[str, Any]:
        """Attach a zero-init component to VincentNativeLM before lm_head (function-preserving)."""
        require(hasattr(model, "d_model") and hasattr(model, "lm_head"), "Model must expose d_model & lm_head")
        require(not hasattr(model, comp.name), f"Component {comp.name} already attached on native model")

        before_logits = None
        probe = None
        if verify_preservation:
            probe = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
            was_training = model.training
            model.eval()
            with torch.no_grad():
                before_logits = model(probe)["logits"].detach().clone()
            model.train(was_training)

        module = self.registry.build_component(comp, d_model=int(model.d_model))
        model.add_module(comp.name, module)

        handle = model.lm_head.register_forward_pre_hook(_NativeExtensionHook(module))
        if not hasattr(model, "_factory_extension_handles"):
            model._factory_extension_handles = {}
        model._factory_extension_handles[comp.name] = handle

        max_diff = 0.0
        preserved = True
        if verify_preservation and probe is not None and before_logits is not None:
            was_training = model.training
            model.eval()
            with torch.no_grad():
                after_logits = model(probe)["logits"].detach()
            model.train(was_training)
            max_diff = float((after_logits - before_logits).abs().max().item())
            preserved = max_diff <= 1e-6
            if comp.zero_init_output:
                require(preserved, f"Function preservation violated by {comp.name}: max_diff={max_diff}")

        return {
            "attached": comp.name,
            "kind": comp.kind,
            "added_parameters": int(sum(p.numel() for p in module.parameters())),
            "function_preserved": preserved,
            "max_abs_logit_diff": max_diff,
        }

    def detach_from_native(self, model: nn.Module, name: str) -> None:
        """Remove a previously attached component and its pre-head hook cleanly."""
        handles = getattr(model, "_factory_extension_handles", {})
        require(name in handles and hasattr(model, name), f"Component not attached: {name}")
        handles.pop(name).remove()
        delattr(model, name)

    def validate_interfaces(self, model: nn.Module) -> Dict[str, Any]:
        """Validate tensor shapes, finiteness, dtype, and forward/backward interface."""
        require(hasattr(model, "d_model") and hasattr(model, "vocab_size") and hasattr(model, "max_seq_len"),
                "Model missing required Vincent attributes (d_model, vocab_size, max_seq_len)")
        d_model = int(model.d_model)
        vocab_size = int(model.vocab_size)
        require(d_model > 0 and vocab_size > 1, "Invalid model dimensions")

        for name, p in model.named_parameters():
            require(p.device.type == "cpu", f"Non-CPU parameter: {name}")
            require(torch.isfinite(p).all().item(), f"Non-finite parameter: {name}")

        was_training = model.training
        model.eval()
        probe_x = torch.tensor([[1, 2, 3, 4]], dtype=torch.long) % vocab_size
        probe_y = probe_x.clone()
        probe_y[:, 0] = -100
        with torch.no_grad():
            out = model(probe_x, labels=probe_y)
        model.train(was_training)

        require("logits" in out and "hidden" in out and "loss" in out, "Missing required forward output keys")
        require(tuple(out["logits"].shape) == (1, 4, vocab_size), f"Bad logits shape: {tuple(out['logits'].shape)}")
        require(tuple(out["hidden"].shape) == (1, 4, d_model), f"Bad hidden shape: {tuple(out['hidden'].shape)}")
        require(torch.isfinite(out["logits"]).all().item() and torch.isfinite(out["loss"]).item(),
                "Non-finite forward output")
        return {
            "valid": True,
            "d_model": d_model,
            "vocab_size": vocab_size,
            "max_seq_len": int(model.max_seq_len),
            "logits_shape": list(out["logits"].shape),
            "hidden_shape": list(out["hidden"].shape),
        }

    def estimate_resources(
        self,
        model: nn.Module,
        *,
        batch_size: int = 2,
        seq_len: int = 64,
    ) -> Dict[str, Any]:
        """Calculate exact parameter counts, memory footprints, and approximate FLOPs."""
        fp32_params = sum(p.numel() for p in model.parameters() if p.dtype == torch.float32)
        other_params = sum(p.numel() for p in model.parameters() if p.dtype != torch.float32)
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        int8_buffers = sum(b.numel() for b in model.buffers() if b.dtype == torch.int8)
        fp32_buffers = sum(b.numel() for b in model.buffers() if b.dtype == torch.float32)
        total_elements = fp32_params + other_params + int8_buffers

        param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
        grad_bytes = trainable_params * 4
        adamw_moment_bytes = trainable_params * 8  # m + v in FP32
        d_model = int(getattr(model, "d_model", 64))
        n_layers = len(getattr(model, "layers", [])) or 1
        activation_bytes = batch_size * seq_len * d_model * n_layers * 12 * 4
        # Standard transformer forward+backward ~ 6 * N * tokens FLOPs
        flops_per_token_forward = 2 * total_elements
        flops_per_step_train = 6 * total_elements * batch_size * seq_len

        return {
            "total_elements": int(total_elements),
            "trainable_parameters": int(trainable_params),
            "fp32_parameters": int(fp32_params),
            "int8_frozen_elements": int(int8_buffers),
            "fp32_buffers": int(fp32_buffers),
            "resident_weight_bytes": int(param_bytes + buffer_bytes),
            "gradient_bytes": int(grad_bytes),
            "adamw_moment_bytes": int(adamw_moment_bytes),
            "estimated_activation_bytes": int(activation_bytes),
            "estimated_peak_train_bytes": int(param_bytes + buffer_bytes + grad_bytes + adamw_moment_bytes + activation_bytes),
            "flops_per_token_forward": int(flops_per_token_forward),
            "flops_per_step_train": int(flops_per_step_train),
        }

    @staticmethod
    def estimate_spec_parameters(spec: ArchitectureSpec) -> Dict[str, Any]:
        """Analytical parameter estimate for specs of ANY scale (including >617M / >1B+)."""
        d = spec.d_model
        v = spec.vocab_size
        l = spec.num_layers
        f = spec.ffn_dim
        embed = v * d + spec.max_seq_len * d
        lm_head = v * d
        if spec.family == "vincent_factory_lm":
            per_layer = 4 * d * d + 3 * d * f + 2 * d
            total = embed + lm_head + l * per_layer + d
        else:
            # VincentNativeLM: MLA attention + peer bridges + optional expanded bank weights
            mla = d * d + d * spec.kv_latent_dim + 2 * spec.kv_latent_dim * d + d * d
            peer_bridges = max(spec.peer_count, 1) * (2 * d * f)
            bank_weights = spec.block_count * (3 * f * d)
            total = embed + lm_head + l * mla + peer_bridges + bank_weights
        return {
            "spec_name": spec.name,
            "estimated_parameters": int(total),
            "exceeds_617m": total > 617_426_443,
            "arbitrary_ceiling": None,
            "fp32_weight_bytes": int(total * 4),
            "adamw_total_bytes": int(total * 16),
        }
