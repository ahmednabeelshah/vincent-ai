"""Persistent bank registry for verified open-weight replacement and expansion banks.

Provides fail-closed SHA-256-verified loading, architecture registration,
input-conditioned adaptive routing, non-destructive forward-hook attachment,
and cross-session restoration for isolated candidate checkpoints without
mutating Vincent's original 27-bank parent checkpoint.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

from .native_ingestion import swiglu_expert_forward


@dataclass(frozen=True)
class IntegratedBankSpec:
    bank_id: str
    role: str  # "replace_existing_bank" | "append_bank_28"
    source_model: str
    layer: int
    peer_idx: int
    replaces_repo: Optional[str] = None
    overlay_sha256: Optional[str] = None
    overlay_path: Optional[str] = None


DEEPSEEK_1214_REPLACEMENT_SPEC = IntegratedBankSpec(
    bank_id="deepseek_v41_flash_1214",
    role="replace_existing_bank",
    source_model="deepseek-ai/DeepSeek-V4.1-Flash-1214",
    layer=0,
    peer_idx=6,
    replaces_repo="deepseek-ai/DeepSeek-V4.1-Flash-1017",
    overlay_sha256="7e7510bd368633dc6320b9980ab87b017562d6a573f5bd6bfc309fcdb2ef4b8a",
)

QWEN4_BANK28_SPEC = IntegratedBankSpec(
    bank_id="qwen4_35b_a3b_bank28",
    role="append_bank_28",
    source_model="Qwen/Qwen4-35B-A3B",
    layer=0,
    peer_idx=8,
    replaces_repo=None,
    overlay_sha256="7328e709e1a5ed3fe11b740882be2768f3d8173a0753f535259eaa4e27890f6e",
)

DEFAULT_BANK_SPECS = (DEEPSEEK_1214_REPLACEMENT_SPEC, QWEN4_BANK28_SPEC)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class AdaptiveBankAdapter(nn.Module):
    """Heterogeneous SwiGLU expert bridge with input-conditioned adaptive routing."""

    def __init__(
        self,
        *,
        spec: IntegratedBankSpec,
        proj_in: torch.Tensor,
        x_mean: torch.Tensor,
        y_mean: torch.Tensor,
        y_std: torch.Tensor,
        bridge_out: torch.Tensor,
        gate_alpha: float = 0.05,
        router_bias: float = -2.5,
        expert_weights: Optional[Mapping[str, torch.Tensor]] = None,
    ):
        super().__init__()
        self.spec = spec
        d_vin = int(bridge_out.shape[0])
        self.register_buffer("proj_in", proj_in.float().contiguous())
        self.register_buffer("x_mean", x_mean.float().contiguous())
        self.register_buffer("y_mean", y_mean.float().contiguous())
        self.register_buffer("y_std", y_std.float().clamp(min=1e-5).contiguous())
        self.register_buffer("bridge_out", bridge_out.float().contiguous())

        self.alpha = nn.Parameter(torch.tensor(float(gate_alpha), dtype=torch.float32))
        self.router_weight = nn.Parameter(torch.zeros(d_vin, 1, dtype=torch.float32))
        self.router_bias = nn.Parameter(torch.tensor([float(router_bias)], dtype=torch.float32))

        self._expert_weights: Optional[dict[str, torch.Tensor]] = None
        if expert_weights is not None:
            self._expert_weights = {k: v.float().contiguous() for k, v in expert_weights.items()}

    def compute_routing_gate(self, h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(h.float() @ self.router_weight + self.router_bias)

    def compute_expert_delta(self, h: torch.Tensor) -> torch.Tensor:
        if self._expert_weights is None:
            raise RuntimeError(f"Expert weights not attached for bank {self.spec.bank_id}")
        xc = h.float() - self.x_mean
        ye = swiglu_expert_forward(
            xc @ self.proj_in.T,
            self._expert_weights["gate_proj.weight"],
            self._expert_weights["up_proj.weight"],
            self._expert_weights["down_proj.weight"],
        )
        yn = (ye - self.y_mean) / self.y_std
        return yn @ self.bridge_out.T

    def forward(self, h: torch.Tensor, *, precomputed_delta: Optional[torch.Tensor] = None) -> torch.Tensor:
        delta = precomputed_delta if precomputed_delta is not None else self.compute_expert_delta(h)
        gate = self.compute_routing_gate(h)
        scale = torch.tanh(self.alpha) * gate
        return (h.float() + scale * delta).to(h.dtype)

    def save_overlay(self, path: Path | str, *, extra_metadata: Optional[Mapping[str, str]] = None) -> str:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tensors = {
            "adapter.proj_in": self.proj_in.detach().cpu().contiguous(),
            "adapter.x_mean": self.x_mean.detach().cpu().contiguous(),
            "adapter.y_mean": self.y_mean.detach().cpu().contiguous(),
            "adapter.y_std": self.y_std.detach().cpu().contiguous(),
            "adapter.bridge_out": self.bridge_out.detach().cpu().contiguous(),
            "adapter.gate": self.alpha.detach().cpu().reshape(1).contiguous(),
            "adapter.router_weight": self.router_weight.detach().cpu().contiguous(),
            "adapter.router_bias": self.router_bias.detach().cpu().contiguous(),
        }
        meta = {
            "bank_id": self.spec.bank_id,
            "role": self.spec.role,
            "source_model": self.spec.source_model,
            "layer": str(self.spec.layer),
            "peer_idx": str(self.spec.peer_idx),
        }
        if self.spec.replaces_repo:
            meta["replaces_repo"] = self.spec.replaces_repo
        if extra_metadata:
            meta.update({str(k): str(v) for k, v in extra_metadata.items()})
        save_file(tensors, str(target), metadata=meta)
        return _sha256_file(target)

    @classmethod
    def load_overlay(
        cls,
        path: Path | str,
        *,
        spec: IntegratedBankSpec,
        expected_sha256: Optional[str] = None,
        expert_weights: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> "AdaptiveBankAdapter":
        src = Path(path)
        if not src.is_file():
            raise FileNotFoundError(f"Overlay file not found: {src}")
        digest = _sha256_file(src)
        pinned = expected_sha256 if expected_sha256 is not None else spec.overlay_sha256
        if pinned is not None and digest != pinned:
            raise ValueError(f"Overlay SHA-256 mismatch for {spec.bank_id}: expected {pinned}, got {digest}")
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(src), framework="pt", device="cpu") as sf:
            meta = sf.metadata() or {}
            for k in sf.keys():
                t = sf.get_tensor(k)
                if not torch.isfinite(t).all():
                    raise ValueError(f"Non-finite tensor {k} in overlay {spec.bank_id}")
                tensors[k] = t
        if meta.get("source_model") and meta["source_model"] != spec.source_model:
            raise ValueError(f"Overlay source_model mismatch: {meta['source_model']} != {spec.source_model}")
        if meta.get("role") and meta["role"] != spec.role:
            raise ValueError(f"Overlay role mismatch: {meta['role']} != {spec.role}")
        gate_val = float(tensors["adapter.gate"].reshape(-1)[0].item()) if "adapter.gate" in tensors else 0.05
        adapter = cls(
            spec=spec,
            proj_in=tensors["adapter.proj_in"],
            x_mean=tensors["adapter.x_mean"],
            y_mean=tensors["adapter.y_mean"],
            y_std=tensors["adapter.y_std"],
            bridge_out=tensors["adapter.bridge_out"],
            gate_alpha=gate_val,
            expert_weights=expert_weights,
        )
        if "adapter.router_weight" in tensors:
            with torch.no_grad():
                adapter.router_weight.copy_(tensors["adapter.router_weight"].float())
        if "adapter.router_bias" in tensors:
            with torch.no_grad():
                adapter.router_bias.copy_(tensors["adapter.router_bias"].float())
        return adapter


class PermanentBankRegistry:
    """Manages non-destructive registration, attachment, and persistence of integrated banks."""

    def __init__(self, adapters: Optional[Mapping[str, AdaptiveBankAdapter]] = None):
        self.adapters: dict[str, AdaptiveBankAdapter] = dict(adapters or {})
        self._hooks: list[Any] = []

    def register(self, adapter: AdaptiveBankAdapter) -> None:
        self.adapters[adapter.spec.bank_id] = adapter

    def attach(self, model: nn.Module) -> list[Any]:
        self.detach()
        for adapter in self.adapters.values():
            layer = model.layers[adapter.spec.layer]
            target_mod = layer.moe_norm
            def _make_hook(ad: AdaptiveBankAdapter):
                def _hook(_mod, _inp, out):
                    return ad(out)
                return _hook
            self._hooks.append(target_mod.register_forward_hook(_make_hook(adapter)))
        return list(self._hooks)

    def detach(self) -> None:
        for h in self._hooks:
            try:
                h.remove()
            except Exception:
                pass
        self._hooks.clear()

    def save_manifest(self, directory: Path | str, *, parent_manifest_sha256: str, promoted: bool = False) -> Path:
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        entries = {}
        for bank_id, adapter in sorted(self.adapters.items()):
            fname = f"{bank_id}.safetensors"
            sha = adapter.save_overlay(root / fname)
            spec_dict = asdict(adapter.spec)
            spec_dict["overlay_sha256"] = sha
            spec_dict["overlay_path"] = fname
            entries[bank_id] = spec_dict
        manifest = {
            "schema": "vincent-integrated-banks-v1",
            "parent_manifest_sha256": parent_manifest_sha256,
            "promoted": bool(promoted),
            "bank_count_base": 27,
            "bank_count_integrated": 27 + sum(1 for a in self.adapters.values() if a.spec.role == "append_bank_28"),
            "banks": entries,
        }
        out = root / "integrated_banks_manifest.json"
        out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out

    @classmethod
    def restore_from_manifest(
        cls,
        manifest_path: Path | str,
        *,
        expert_weights_by_bank: Optional[Mapping[str, Mapping[str, torch.Tensor]]] = None,
    ) -> "PermanentBankRegistry":
        mp = Path(manifest_path)
        data = json.loads(mp.read_text(encoding="utf-8"))
        if data.get("schema") != "vincent-integrated-banks-v1":
            raise ValueError(f"Unsupported integrated bank manifest schema: {data.get('schema')}")
        reg = cls()
        root = mp.parent
        ew_map = expert_weights_by_bank or {}
        for bank_id, entry in data.get("banks", {}).items():
            spec = IntegratedBankSpec(
                bank_id=entry["bank_id"],
                role=entry["role"],
                source_model=entry["source_model"],
                layer=int(entry["layer"]),
                peer_idx=int(entry["peer_idx"]),
                replaces_repo=entry.get("replaces_repo"),
                overlay_sha256=entry["overlay_sha256"],
                overlay_path=entry["overlay_path"],
            )
            adapter = AdaptiveBankAdapter.load_overlay(
                root / spec.overlay_path,
                spec=spec,
                expected_sha256=spec.overlay_sha256,
                expert_weights=ew_map.get(bank_id),
            )
            reg.register(adapter)
        return reg
