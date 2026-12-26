"""True nn.Module neural bank replacement and 28th-bank registration.

Hardened against independent verification findings:
- Immutable parent checkpoint manifest SHA-256 validation (pinned + on-disk check).
- Transactional apply_to_model() with automatic rollback on any failure.
- Atomic fsync + os.replace() persistence for safetensors bundles and manifests.
- Pinned source revisions, canonical bank mappings, mandatory 64-hex hashes,
  and strict safe-path / no-symlink validation on manifest restoration.
- Zero forward hooks: all expert weights, adapter projections, and routing
  parameters reside directly inside the model's nn.Module graph and state_dict.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Optional

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

from .native_ingestion import swiglu_expert_forward

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
PINNED_PARENT_MANIFEST_SHA256 = "bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661"
MANIFEST_SCHEMA_V2 = "vincent-integrated-banks-v2-self-contained"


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
    pinned_revision: str = "main"


DEEPSEEK_1214_REPLACEMENT_SPEC = IntegratedBankSpec(
    bank_id="deepseek_v41_flash_1214",
    role="replace_existing_bank",
    source_model="deepseek-ai/DeepSeek-V4.1-Flash-1214",
    layer=0,
    peer_idx=6,
    replaces_repo="deepseek-ai/DeepSeek-V4.1-Flash-1017",
    pinned_revision="8108c1f477ea07125394e8be834696f6f9b13cfe",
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
    pinned_revision="c93e56b88723044caa5fb44d752795e41f7a0cc8",
)

CANONICAL_BANK_SPECS: dict[str, IntegratedBankSpec] = {
    DEEPSEEK_1214_REPLACEMENT_SPEC.bank_id: DEEPSEEK_1214_REPLACEMENT_SPEC,
    QWEN4_BANK28_SPEC.bank_id: QWEN4_BANK28_SPEC,
}
DEFAULT_BANK_SPECS = (DEEPSEEK_1214_REPLACEMENT_SPEC, QWEN4_BANK28_SPEC)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_sha256(digest: Any, label: str) -> str:
    if not isinstance(digest, str) or not HEX64_RE.fullmatch(digest):
        raise ValueError(f"Invalid or missing SHA-256 digest for {label}")
    return digest


def _validate_safe_rel_filename(name: Any, root: Path) -> Path:
    if not isinstance(name, str) or not name or "\\" in name or "/" in name:
        raise ValueError(f"Unsafe manifest filename: {name!r}")
    p = PurePosixPath(name)
    if p.is_absolute() or len(p.parts) != 1 or p.parts[0] in ("", ".", ".."):
        raise ValueError(f"Unsafe manifest filename: {name!r}")
    if not name.endswith(".safetensors"):
        raise ValueError(f"Unexpected bundle extension for {name!r}")
    resolved_root = root.resolve()
    candidate = root / name
    if candidate.is_symlink():
        raise ValueError(f"Symlink bundle rejected: {name!r}")
    resolved_candidate = candidate.resolve()
    if resolved_candidate.parent != resolved_root:
        raise ValueError(f"Bundle path escapes manifest directory: {name!r}")
    return candidate


def _validate_canonical_spec(spec: IntegratedBankSpec) -> None:
    canon = CANONICAL_BANK_SPECS.get(spec.bank_id)
    if canon is None:
        return
    if (
        spec.role != canon.role
        or spec.source_model != canon.source_model
        or spec.layer != canon.layer
        or spec.peer_idx != canon.peer_idx
        or spec.replaces_repo != canon.replaces_repo
    ):
        raise ValueError(f"Non-canonical bank mapping rejected for {spec.bank_id}")
    if spec.pinned_revision != canon.pinned_revision:
        raise ValueError(
            f"Unpinned source revision for {spec.bank_id}: {spec.pinned_revision!r} != {canon.pinned_revision!r}"
        )


def verify_parent_manifest(
    parent_manifest_sha256: str,
    *,
    parent_manifest_path: Optional[Path | str] = None,
    require_pinned: bool = True,
) -> str:
    """Validate immutable parent checkpoint manifest SHA-256."""
    digest = _validate_sha256(parent_manifest_sha256, "parent_manifest_sha256")
    if require_pinned and digest != PINNED_PARENT_MANIFEST_SHA256:
        raise ValueError(
            f"Parent manifest SHA-256 {digest} does not match pinned {PINNED_PARENT_MANIFEST_SHA256}"
        )
    if parent_manifest_path is not None:
        mp = Path(parent_manifest_path)
        if mp.is_symlink() or not mp.is_file():
            raise ValueError(f"Parent manifest path invalid or missing: {mp}")
        actual = _sha256_file(mp)
        if actual != digest:
            raise ValueError(
                f"Parent manifest file hash mismatch: expected {digest}, got {actual}"
            )
    return digest


def _atomic_write_bytes(target: Path, data: bytes, *, mode: int = 0o600) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, target)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


class IntegratedPeerBank(nn.Module):
    """Self-contained SwiGLU peer bank with adaptive routing and embedded expert weights."""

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
        base_revision: Optional[str] = None,
        store_dtype: torch.dtype = torch.float16,
    ):
        super().__init__()
        _validate_canonical_spec(spec)
        self.spec = spec
        self.repo = spec.source_model
        self.revision = base_revision if base_revision is not None else spec.pinned_revision
        if self.revision != spec.pinned_revision:
            raise ValueError(f"Unpinned revision {self.revision!r} for {spec.bank_id}")
        self.bank_id = spec.bank_id

        d_vin = int(bridge_out.shape[0])
        self.register_buffer("proj_in", proj_in.float().contiguous())
        self.register_buffer("x_mean", x_mean.float().contiguous())
        self.register_buffer("y_mean", y_mean.float().contiguous())
        self.register_buffer("y_std", y_std.float().clamp(min=1e-5).contiguous())
        self.register_buffer("bridge_out", bridge_out.float().contiguous())

        self.register_buffer("gate_proj", gate_proj.to(store_dtype).contiguous())
        self.register_buffer("up_proj", up_proj.to(store_dtype).contiguous())
        self.register_buffer("down_proj", down_proj.to(store_dtype).contiguous())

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

        tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
        try:
            save_file(tensors, str(tmp), metadata=meta)
            with tmp.open("rb") as f:
                os.fsync(f.fileno())
            os.chmod(tmp, 0o600)
            os.replace(tmp, target)
        except Exception:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            raise
        return _sha256_file(target)

    @classmethod
    def load_bundle_file(
        cls,
        path: Path | str,
        *,
        spec: IntegratedBankSpec,
        expected_sha256: str,
    ) -> "IntegratedPeerBank":
        _validate_canonical_spec(spec)
        pinned = _validate_sha256(expected_sha256, f"{spec.bank_id}.overlay_sha256")
        src = Path(path)
        if src.is_symlink() or not src.is_file():
            raise ValueError(f"Bank bundle invalid, symlink, or missing: {src}")
        digest = _sha256_file(src)
        if digest != pinned:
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
        if meta.get("source_model") != spec.source_model:
            raise ValueError(f"source_model mismatch: {meta.get('source_model')!r} != {spec.source_model!r}")
        if meta.get("role") != spec.role:
            raise ValueError(f"role mismatch: {meta.get('role')!r} != {spec.role!r}")
        if meta.get("revision") != spec.pinned_revision:
            raise ValueError(f"revision mismatch: {meta.get('revision')!r} != {spec.pinned_revision!r}")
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
            base_revision=meta["revision"],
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
    """Transactional nn.Module neural bank replacement/expansion with atomic rollback."""

    def __init__(
        self,
        banks: Optional[Mapping[str, IntegratedPeerBank]] = None,
        *,
        parent_manifest_sha256: Optional[str] = None,
    ):
        self.banks: dict[str, IntegratedPeerBank] = dict(banks or {})
        self.parent_manifest_sha256 = parent_manifest_sha256
        self._rollback_state: Optional[dict[str, Any]] = None

    def register(self, bank: IntegratedPeerBank) -> None:
        _validate_canonical_spec(bank.spec)
        self.banks[bank.spec.bank_id] = bank

    def apply_to_model(
        self,
        model: nn.Module,
        *,
        parent_manifest_path: Optional[Path | str] = None,
        expected_parent_manifest_sha256: Optional[str] = None,
        require_pinned_parent: bool = True,
        router_append_init_scale: float = 1e-3,
        router_append_bias_logit: float = -4.0,
        training_exploration_eps: float = 0.05,
    ) -> dict[str, Any]:
        """Transactionally replace/append neural banks with automatic rollback on failure."""
        if not 0.0 <= training_exploration_eps < 1.0:
            raise ValueError("training_exploration_eps must be in [0, 1)")
        if self._rollback_state is not None:
            raise RuntimeError("Banks already applied; call rollback_model() first")

        if expected_parent_manifest_sha256 is not None:
            verify_parent_manifest(
                expected_parent_manifest_sha256,
                parent_manifest_path=parent_manifest_path,
                require_pinned=require_pinned_parent,
            )
        elif require_pinned_parent:
            if self.parent_manifest_sha256 is None:
                raise ValueError("Missing immutable parent_manifest_sha256")
            verify_parent_manifest(
                self.parent_manifest_sha256,
                parent_manifest_path=parent_manifest_path,
                require_pinned=True,
            )

        orig_peer_ids = getattr(model, "peer_ids", None)
        peer_ids_is_tuple = isinstance(orig_peer_ids, tuple)
        mutable_peer_ids = list(orig_peer_ids) if orig_peer_ids is not None else None
        orig_layer_counts = {li: len(layer.peers) for li, layer in enumerate(model.layers)}
        orig_num_peers = {li: getattr(layer, "num_peers", None) for li, layer in enumerate(model.layers)}
        orig_layer_peer_ids = {
            li: (hasattr(layer, "peer_ids"), getattr(layer, "peer_ids", None))
            for li, layer in enumerate(model.layers)
        }
        saved_replaced: list[tuple[int, int, nn.Module]] = []
        saved_appended: list[tuple[int, int]] = []
        saved_routers: dict[int, nn.Module] = {}
        orig_training_exploration = {
            li: (
                hasattr(layer, "training_exploration_peer_idx"),
                getattr(layer, "training_exploration_peer_idx", None),
                hasattr(layer, "training_exploration_eps"),
                getattr(layer, "training_exploration_eps", None),
            )
            for li, layer in enumerate(model.layers)
        }

        # Stage rollback handle immediately so any mid-apply exception restores completely.
        self._rollback_state = {
            "orig_peer_ids": orig_peer_ids,
            "orig_layer_counts": orig_layer_counts,
            "orig_num_peers": orig_num_peers,
            "orig_layer_peer_ids": orig_layer_peer_ids,
            "saved_replaced": saved_replaced,
            "saved_appended": saved_appended,
            "saved_routers": saved_routers,
            "orig_training_exploration": orig_training_exploration,
        }
        try:
            for bank in sorted(self.banks.values(), key=lambda b: (b.spec.layer, b.spec.peer_idx)):
                _validate_canonical_spec(bank.spec)
                if bank.spec.role != "replace_existing_bank":
                    continue
                layer = model.layers[bank.spec.layer]
                orig = layer.peers[bank.spec.peer_idx]
                if bank.spec.replaces_repo and getattr(orig, "repo", None) != bank.spec.replaces_repo:
                    raise ValueError(
                        f"Expected {bank.spec.replaces_repo} at layer={bank.spec.layer} "
                        f"peer_idx={bank.spec.peer_idx}, found {getattr(orig, 'repo', None)}"
                    )
                layer_peer_ids = getattr(layer, "peer_ids", None)
                if layer_peer_ids is not None:
                    ids = list(layer_peer_ids)
                    if bank.spec.peer_idx >= len(ids):
                        raise ValueError(
                            f"Layer peer ID list is too short for replacement at layer={bank.spec.layer}"
                        )
                    if bank.spec.replaces_repo and ids[bank.spec.peer_idx] != bank.spec.replaces_repo:
                        raise ValueError(
                            f"Expected peer ID {bank.spec.replaces_repo} at layer={bank.spec.layer} "
                            f"peer_idx={bank.spec.peer_idx}, found {ids[bank.spec.peer_idx]}"
                        )
                    ids[bank.spec.peer_idx] = bank.spec.source_model
                    layer.peer_ids = tuple(ids) if isinstance(layer_peer_ids, tuple) else ids
                saved_replaced.append((bank.spec.layer, bank.spec.peer_idx, orig))
                layer.peers[bank.spec.peer_idx] = bank
                if mutable_peer_ids is not None:
                    for i, pid in enumerate(mutable_peer_ids):
                        if pid == bank.spec.replaces_repo:
                            mutable_peer_ids[i] = bank.spec.source_model
                            break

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
                layer_peer_ids = getattr(layer, "peer_ids", None)
                if layer_peer_ids is not None:
                    ids = list(layer_peer_ids)
                    if len(ids) != expected_idx:
                        raise ValueError(
                            f"Layer peer ID count {len(ids)} does not match peer module count {expected_idx}"
                        )
                    ids.append(bank.spec.source_model)
                    layer.peer_ids = tuple(ids) if isinstance(layer_peer_ids, tuple) else ids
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
                # The appended peer must see training gradients even while its
                # low initial router logit keeps it outside the sparse top-k.
                if hasattr(layer, "set_training_exploration"):
                    layer.set_training_exploration(expected_idx, training_exploration_eps)
                else:
                    layer.training_exploration_peer_idx = expected_idx
                    layer.training_exploration_eps = float(training_exploration_eps)
                saved_appended.append((bank.spec.layer, expected_idx))
                if mutable_peer_ids is not None:
                    mutable_peer_ids.append(bank.spec.source_model)

            if mutable_peer_ids is not None:
                model.peer_ids = tuple(mutable_peer_ids) if peer_ids_is_tuple else mutable_peer_ids
        except Exception:
            self.rollback_model(model)
            raise

        return {
            "total_peers_before": sum(orig_layer_counts.values()),
            "total_peers_after": sum(len(l.peers) for l in model.layers),
            "replaced_count": len(saved_replaced),
            "appended_count": len(saved_appended),
            "training_exploration": {
                str(li): {
                    "peer_idx": int(getattr(model.layers[li], "training_exploration_peer_idx", -1)),
                    "epsilon": float(getattr(model.layers[li], "training_exploration_eps", 0.0)),
                    "training_only": True,
                }
                for li, _ in saved_appended
            },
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
        for li, old_num in st["orig_num_peers"].items():
            if old_num is not None:
                model.layers[li].num_peers = old_num
        for li, (had_peer_ids, old_peer_ids) in st["orig_layer_peer_ids"].items():
            layer = model.layers[li]
            if had_peer_ids:
                layer.peer_ids = old_peer_ids
            elif hasattr(layer, "peer_ids"):
                delattr(layer, "peer_ids")
        for li, (had_idx, old_idx, had_eps, old_eps) in st["orig_training_exploration"].items():
            layer = model.layers[li]
            if had_idx:
                layer.training_exploration_peer_idx = old_idx
            elif hasattr(layer, "training_exploration_peer_idx"):
                delattr(layer, "training_exploration_peer_idx")
            if had_eps:
                layer.training_exploration_eps = old_eps
            elif hasattr(layer, "training_exploration_eps"):
                delattr(layer, "training_exploration_eps")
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
        parent_manifest_path: Optional[Path | str] = None,
        require_pinned_parent: bool = True,
        promoted: bool = False,
        extra_metadata: Optional[Mapping[str, Any]] = None,
    ) -> Path:
        verified_parent = verify_parent_manifest(
            parent_manifest_sha256,
            parent_manifest_path=parent_manifest_path,
            require_pinned=require_pinned_parent,
        )
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        entries = {}
        for bank_id, bank in sorted(self.banks.items()):
            _validate_canonical_spec(bank.spec)
            fname = f"{bank_id}_full.safetensors"
            sha = bank.save_bundle_file(root / fname)
            spec_dict = asdict(bank.spec)
            spec_dict["overlay_sha256"] = sha
            spec_dict["overlay_path"] = fname
            entries[bank_id] = spec_dict
        manifest = {
            "schema": MANIFEST_SCHEMA_V2,
            "parent_manifest_sha256": verified_parent,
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
        _atomic_write_bytes(out, (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        self.parent_manifest_sha256 = verified_parent
        return out

    @classmethod
    def restore_checkpoint_bundle(
        cls,
        manifest_path: Path | str,
        *,
        require_pinned_parent: bool = True,
        parent_manifest_path: Optional[Path | str] = None,
    ) -> "PermanentBankRegistry":
        """Automatically restore all banks and embedded expert weights with fail-closed validation."""
        mp = Path(manifest_path)
        if mp.is_symlink() or not mp.is_file():
            raise ValueError(f"Manifest path invalid, symlink, or missing: {mp}")
        data = json.loads(mp.read_text(encoding="utf-8"))
        if data.get("schema") != MANIFEST_SCHEMA_V2:
            raise ValueError(f"Unsupported manifest schema: {data.get('schema')}")
        parent_sha = verify_parent_manifest(
            data.get("parent_manifest_sha256", ""),
            parent_manifest_path=parent_manifest_path,
            require_pinned=require_pinned_parent,
        )
        reg = cls(parent_manifest_sha256=parent_sha)
        root = mp.parent
        banks_data = data.get("banks")
        if not isinstance(banks_data, Mapping) or not banks_data:
            raise ValueError("Manifest contains no banks")
        for bank_id, entry in banks_data.items():
            if not isinstance(entry, Mapping):
                raise ValueError(f"Malformed bank entry for {bank_id}")
            if entry.get("bank_id") != bank_id:
                raise ValueError(f"Bank ID key mismatch: {bank_id} != {entry.get('bank_id')}")
            sha = _validate_sha256(entry.get("overlay_sha256"), f"{bank_id}.overlay_sha256")
            bundle_path = _validate_safe_rel_filename(entry.get("overlay_path"), root)
            spec = IntegratedBankSpec(
                bank_id=entry["bank_id"],
                role=entry["role"],
                source_model=entry["source_model"],
                layer=int(entry["layer"]),
                peer_idx=int(entry["peer_idx"]),
                replaces_repo=entry.get("replaces_repo"),
                overlay_sha256=sha,
                overlay_path=entry["overlay_path"],
                pinned_revision=entry.get("pinned_revision", "main"),
            )
            _validate_canonical_spec(spec)
            bank = IntegratedPeerBank.load_bundle_file(
                bundle_path,
                spec=spec,
                expected_sha256=sha,
            )
            reg.register(bank)
        return reg
