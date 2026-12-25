"""True nn.Module neural bank replacement and 28th-bank registration.

Replaces DeepSeek-V4.1-Flash-1017 (layer=0, peer_idx=6) with
DeepSeek-V4.1-Flash-1214 and appends Qwen4-35B-A3B as Vincent's actual 28th
neural bank (layer=0, peer_idx=9), expanding layer.router from [9, d] to
[10, d]. Uses zero forward hooks: all expert weights, adapter projections,
and routing parameters live directly inside the model's nn.Module graph and
state_dict, with self-contained SHA-256-verified checkpoint persistence,
automatic cross-session restoration, and exact rollback to 27 banks.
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
    expert_dtype: str = "float16"


DEEPSEEK_1214_REPLACEMENT_SPEC = IntegratedBankSpec(
    bank_id="deepseek_v41_flash_1214",
    role="replace_existing_bank",
    source_model="deepseek-ai/DeepSeek-V4.1-Flash-1214",
    layer=0,
    peer_idx=6,
    replaces_repo="deepseek-ai/DeepSeek-V4.1-Flash-1017",
)

# V9B layer 0 has 9 peers (indices 0..8, where peer[8] is MiniMaxAI/MiniMax-M2.5).
# The 28th neural bank therefore appends cleanly at layer=0, peer_idx=9.
QWEN4_BANK28_SPEC = IntegratedBankSpec(
    bank_id="qwen4_35b_a3b_bank28",
    role="append_bank_28",
    source_model="Qwen/Qwen4-35B-A3B",
    layer=0,
    peer_idx=9,
    replaces_repo=None,
)

DEFAULT_BANK_SPECS = (DEEPSEEK_1214_REPLACEMENT_SPEC, QWEN4_BANK28_SPEC)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class IntegratedPeerBank(nn.Module):
    """Self-contained SwiGLU peer bank with adaptive routing and embedded expert weights.

    Implements the same core interface as PeerBlockBank (.repo, .revision,
    .forward(x)) so it slots directly into VincentNativeLM.layers[i].peers
    without any forward hooks.
    """

    def __init__(
        self,
        *,
        spec: IntegratedBankSpec,
        proj_in: torch.Tensor,
        x_mean: torch.Tensor,
        y_mean: torch.Tensor,
        y_std: torch.Tensor,
        bridge_out: torch.Tensor,
        gate_proj: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        gate_alpha: float = 0.05,
        router_bias: float = -2.5,
        base_revision: str = "main",
        store_dtype: torch.dtype = torch.float16,
    ):
        super().__init__()
        self.spec = spec
        self.repo = spec.source_model
        self.revision = base_revision
        self.bank_id = spec.bank_id

        d_vin = int(bridge_out.shape[0])
        self.register_buffer("proj_in", proj_in.float().contiguous())
        self.register_buffer("x_mean", x_mean.float().contiguous())
        self.register_buffer("y_mean", y_mean.float().contiguous())
        self.register_buffer("y_std", y_std.float().clamp(min=1e-5).contiguous())
        self.register_buffer("bridge_out", bridge_out.float().contiguous())

        # Embedded expert tensors persisted directly inside the bank checkpoint.
        self.register_buffer("gate_proj", gate_proj.to(store_dtype).contiguous())
        self.register_buffer("up_proj", up_proj.to(store_dtype).contiguous())
        self.register_buffer("down_proj", down_proj.to(store_dtype).contiguous())

        # Trainable adaptive routing parameters.
        self.alpha = nn.Parameter(torch.tensor(float(gate_alpha), dtype=torch.float32))
        self.router_weight = nn.Parameter(torch.zeros(d_vin, 1, dtype=torch.float32))
        self.router_bias = nn.Parameter(torch.tensor([float(router_bias)], dtype=torch.float32))

    def compute_routing_gate(self, h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(h.float() @ self.router_weight + self.router_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.float()
        xc = h - self.x_mean
        ye = swiglu_expert_forward(
            xc @ self.proj_in.T,
            self.gate_proj.float(),
            self.up_proj.float(),
            self.down_proj.float(),
        )
        yn = (ye - self.y_mean) / self.y_std
        delta = yn @ self.bridge_out.T
        gate = torch.sigmoid(h @ self.router_weight + self.router_bias)
        scale = torch.tanh(self.alpha) * gate
        return (h + scale * delta).to(x.dtype)

    def save_bundle_file(self, path: Path | str) -> str:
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
            "expert.gate_proj": self.gate_proj.detach().cpu().contiguous(),
            "expert.up_proj": self.up_proj.detach().cpu().contiguous(),
            "expert.down_proj": self.down_proj.detach().cpu().contiguous(),
        }
        meta = {
            "bank_id": self.spec.bank_id,
            "role": self.spec.role,
            "source_model": self.spec.source_model,
            "layer": str(self.spec.layer),
            "peer_idx": str(self.spec.peer_idx),
            "revision": self.revision,
        }
        if self.spec.replaces_repo:
            meta["replaces_repo"] = self.spec.replaces_repo
        save_file(tensors, str(target), metadata=meta)
        return _sha256_file(target)

    @classmethod
    def load_bundle_file(
        cls,
        path: Path | str,
        *,
        spec: IntegratedBankSpec,
        expected_sha256: Optional[str] = None,
    ) -> "IntegratedPeerBank":
        src = Path(path)
        if not src.is_file():
            raise FileNotFoundError(f"Bank bundle not found: {src}")
        digest = _sha256_file(src)
        pinned = expected_sha256 if expected_sha256 is not None else spec.overlay_sha256
        if pinned is not None and digest != pinned:
            raise ValueError(f"Bank bundle SHA-256 mismatch for {spec.bank_id}: expected {pinned}, got {digest}")
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(src), framework="pt", device="cpu") as sf:
            meta = sf.metadata() or {}
            for k in sf.keys():
                t = sf.get_tensor(k)
                if not torch.isfinite(t).all():
                    raise ValueError(f"Non-finite tensor {k} in bank bundle {spec.bank_id}")
                tensors[k] = t
        for req in ("expert.gate_proj", "expert.up_proj", "expert.down_proj"):
            if req not in tensors:
                raise ValueError(f"Self-contained bank bundle {spec.bank_id} missing {req}")
        if meta.get("source_model") and meta["source_model"] != spec.source_model:
            raise ValueError(f"source_model mismatch: {meta['source_model']} != {spec.source_model}")
        if meta.get("role") and meta["role"] != spec.role:
            raise ValueError(f"role mismatch: {meta['role']} != {spec.role}")
        gate_val = float(tensors["adapter.gate"].reshape(-1)[0].item()) if "adapter.gate" in tensors else 0.05
        bank = cls(
            spec=spec,
            proj_in=tensors["adapter.proj_in"],
            x_mean=tensors["adapter.x_mean"],
            y_mean=tensors["adapter.y_mean"],
            y_std=tensors["adapter.y_std"],
            bridge_out=tensors["adapter.bridge_out"],
            gate_proj=tensors["expert.gate_proj"],
            up_proj=tensors["expert.up_proj"],
            down_proj=tensors["expert.down_proj"],
            gate_alpha=gate_val,
            base_revision=meta.get("revision", "main"),
            store_dtype=tensors["expert.gate_proj"].dtype,
        )
        if "adapter.router_weight" in tensors:
            with torch.no_grad():
                bank.router_weight.copy_(tensors["adapter.router_weight"].float())
        if "adapter.router_bias" in tensors:
            with torch.no_grad():
                bank.router_bias.copy_(tensors["adapter.router_bias"].float())
        return bank


class PermanentBankRegistry:
    """Replaces and appends actual nn.Module neural banks with atomic rollback."""

    def __init__(self, banks: Optional[Mapping[str, IntegratedPeerBank]] = None):
        self.banks: dict[str, IntegratedPeerBank] = dict(banks or {})
        self._rollback_state: Optional[dict[str, Any]] = None

    def register(self, bank: IntegratedPeerBank) -> None:
        self.banks[bank.spec.bank_id] = bank

    def apply_to_model(
        self,
        model: nn.Module,
        *,
        router_append_init_scale: float = 1e-3,
        router_append_bias_logit: float = -4.0,
    ) -> dict[str, Any]:
        """Actually mutate the isolated candidate model's peer list and router.

        Zero forward hooks are registered. Original objects are retained only
        in self._rollback_state so rollback_model(model) restores exact 27-bank
        parity without modifying any on-disk parent checkpoint.
        """
        if self._rollback_state is not None:
            raise RuntimeError("Banks already applied; call rollback_model() first")

        orig_peer_ids = getattr(model, "peer_ids", None)
        peer_ids_is_tuple = isinstance(orig_peer_ids, tuple)
        mutable_peer_ids = list(orig_peer_ids) if orig_peer_ids is not None else None
        orig_layer_counts = {li: len(layer.peers) for li, layer in enumerate(model.layers)}
        saved_replaced: list[tuple[int, int, nn.Module]] = []
        saved_appended: list[tuple[int, int]] = []
        saved_routers: dict[int, nn.Module] = {}

        # 1. Replacements first (keep exact slot indices stable).
        for bank in sorted(self.banks.values(), key=lambda b: (b.spec.layer, b.spec.peer_idx)):
            if bank.spec.role != "replace_existing_bank":
                continue
            layer = model.layers[bank.spec.layer]
            orig = layer.peers[bank.spec.peer_idx]
            if bank.spec.replaces_repo and getattr(orig, "repo", None) != bank.spec.replaces_repo:
                raise ValueError(
                    f"Expected {bank.spec.replaces_repo} at layer={bank.spec.layer} "
                    f"peer_idx={bank.spec.peer_idx}, found {getattr(orig, 'repo', None)}"
                )
            saved_replaced.append((bank.spec.layer, bank.spec.peer_idx, orig))
            layer.peers[bank.spec.peer_idx] = bank
            if mutable_peer_ids is not None:
                for i, pid in enumerate(mutable_peer_ids):
                    if pid == bank.spec.replaces_repo:
                        mutable_peer_ids[i] = bank.spec.source_model
                        break

        # 2. Appends (e.g. Qwen4 as actual 28th bank at layer=0, peer_idx=9).
        for bank in sorted(self.banks.values(), key=lambda b: (b.spec.layer, b.spec.peer_idx)):
            if bank.spec.role != "append_bank_28":
                continue
            layer = model.layers[bank.spec.layer]
            expected_idx = len(layer.peers)
            if bank.spec.peer_idx != expected_idx:
                raise ValueError(
                    f"Cannot append {bank.spec.bank_id} at peer_idx={bank.spec.peer_idx}; "
                    f"layer={bank.spec.layer} has {expected_idx} peers"
                )
            if bank.spec.layer not in saved_routers:
                saved_routers[bank.spec.layer] = layer.router
            old_router = layer.router
            new_out = old_router.out_features + 1
            new_router = nn.Linear(
                old_router.in_features,
                new_out,
                bias=(old_router.bias is not None),
                device=old_router.weight.device,
                dtype=old_router.weight.dtype,
            )
            with torch.no_grad():
                new_router.weight[: old_router.out_features].copy_(old_router.weight)
                # Conservative tiny row initialization so existing routing stays intact.
                new_router.weight[-1].zero_()
                if router_append_init_scale > 0:
                    new_router.weight[-1, 0] = float(router_append_init_scale)
                if old_router.bias is not None and new_router.bias is not None:
                    new_router.bias[: old_router.out_features].copy_(old_router.bias)
                    new_router.bias[-1] = float(router_append_bias_logit)
            layer.router = new_router
            layer.peers.append(bank)
            if hasattr(layer, "num_peers"):
                layer.num_peers = len(layer.peers)
            saved_appended.append((bank.spec.layer, expected_idx))
            if mutable_peer_ids is not None:
                mutable_peer_ids.append(bank.spec.source_model)

        if mutable_peer_ids is not None:
            model.peer_ids = tuple(mutable_peer_ids) if peer_ids_is_tuple else mutable_peer_ids

        self._rollback_state = {
            "orig_peer_ids": orig_peer_ids,
            "orig_layer_counts": orig_layer_counts,
            "saved_replaced": saved_replaced,
            "saved_appended": saved_appended,
            "saved_routers": saved_routers,
        }
        return {
            "total_peers_before": sum(orig_layer_counts.values()),
            "total_peers_after": sum(len(l.peers) for l in model.layers),
            "replaced_count": len(saved_replaced),
            "appended_count": len(saved_appended),
            "forward_hooks_registered": 0,
        }

    def rollback_model(self, model: nn.Module) -> dict[str, Any]:
        if self._rollback_state is None:
            return {"rolled_back": False}
        st = self._rollback_state
        for li, idx in sorted(st["saved_appended"], reverse=True):
            layer = model.layers[li]
            if len(layer.peers) > idx:
                del layer.peers[idx]
            if hasattr(layer, "num_peers"):
                layer.num_peers = len(layer.peers)
        for li, old_router in st["saved_routers"].items():
            model.layers[li].router = old_router
        for li, idx, orig_peer in st["saved_replaced"]:
            model.layers[li].peers[idx] = orig_peer
        if st["orig_peer_ids"] is not None:
            model.peer_ids = st["orig_peer_ids"]
        self._rollback_state = None
        return {
            "rolled_back": True,
            "total_peers_after": sum(len(l.peers) for l in model.layers),
        }

    def save_checkpoint_bundle(
        self,
        directory: Path | str,
        *,
        parent_manifest_sha256: str,
        promoted: bool = False,
        extra_metadata: Optional[Mapping[str, Any]] = None,
    ) -> Path:
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        entries = {}
        for bank_id, bank in sorted(self.banks.items()):
            fname = f"{bank_id}_full.safetensors"
            sha = bank.save_bundle_file(root / fname)
            spec_dict = asdict(bank.spec)
            spec_dict["overlay_sha256"] = sha
            spec_dict["overlay_path"] = fname
            entries[bank_id] = spec_dict
        manifest = {
            "schema": "vincent-integrated-banks-v2-self-contained",
            "parent_manifest_sha256": parent_manifest_sha256,
            "promoted": bool(promoted),
            "bank_count_base": 27,
            "bank_count_integrated": 27 + sum(1 for b in self.banks.values() if b.spec.role == "append_bank_28"),
            "self_contained_experts": True,
            "uses_forward_hooks": False,
            "banks": entries,
        }
        if extra_metadata:
            manifest["extra_metadata"] = dict(extra_metadata)
        out = root / "integrated_banks_manifest.json"
        out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out

    @classmethod
    def restore_checkpoint_bundle(cls, manifest_path: Path | str) -> "PermanentBankRegistry":
        """Automatically restore all banks and embedded expert weights with zero manual tensors."""
        mp = Path(manifest_path)
        data = json.loads(mp.read_text(encoding="utf-8"))
        if data.get("schema") != "vincent-integrated-banks-v2-self-contained":
            raise ValueError(f"Unsupported manifest schema: {data.get('schema')}")
        reg = cls()
        root = mp.parent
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
            bank = IntegratedPeerBank.load_bundle_file(
                root / spec.overlay_path,
                spec=spec,
                expected_sha256=spec.overlay_sha256,
            )
            reg.register(bank)
        return reg
