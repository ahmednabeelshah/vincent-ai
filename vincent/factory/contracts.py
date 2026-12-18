"""Core contracts, cryptographic lineage helpers, and resource budgets.

Every artifact produced by Vincent Intelligence Factory is bound by SHA-256
digests, explicit provenance, and fail-closed safety invariants.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import hashlib
import json
import os
import resource
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch

FACTORY_SCHEMA_VERSION = "vincent-intelligence-factory-v1"
MIB = 1 << 20
GIB = 1 << 30


class CandidateStatus(str, Enum):
    DISCOVERY = "discovery"
    TRAINING = "training"
    EVALUATING = "evaluating"
    REJECTED = "rejected"
    EXPLORATORY = "exploratory"
    REVIEW_READY = "review_ready"
    SCIENTIFICALLY_QUALIFIED = "scientifically_qualified"


def require(condition: bool, message: str) -> None:
    """Fail-closed invariant check."""
    if not condition:
        raise ValueError(message)


def stable_digest(payload: Any) -> str:
    """Deterministic SHA-256 digest of JSON-serializable structured data."""
    raw = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def tensor_state_digest(items: Iterable[Tuple[str, torch.Tensor]]) -> str:
    """Bit-exact SHA-256 digest over named CPU tensors (names, dtypes, shapes, bytes)."""
    h = hashlib.sha256()
    for name, tensor in sorted(items, key=lambda kv: kv[0]):
        require(tensor is not None and tensor.device.type == "cpu", f"CPU tensor required: {name}")
        meta = stable_digest([name, str(tensor.dtype), list(tensor.shape)]).encode("utf-8")
        h.update(meta)
        t = tensor.detach().contiguous()
        if t.dtype == torch.bfloat16:
            h.update(memoryview(t.view(torch.uint16).numpy()).cast("B"))
        else:
            h.update(memoryview(t.numpy()).cast("B"))
    return h.hexdigest()


def model_state_digest(model: torch.nn.Module) -> str:
    """Bit-exact SHA-256 digest of a module's full state_dict."""
    return tensor_state_digest(model.state_dict().items())


def process_memory_stats() -> Dict[str, int]:
    """Read Linux process RSS/virtual high-water marks (bytes)."""
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    stats: Dict[str, int] = {"peak_rss_bytes": int(peak_rss), "rss_bytes": 0, "virtual_bytes": 0, "peak_virtual_bytes": 0}
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    stats["rss_bytes"] = int(line.split()[1]) * 1024
                elif line.startswith("VmSize:"):
                    stats["virtual_bytes"] = int(line.split()[1]) * 1024
                elif line.startswith("VmPeak:"):
                    stats["peak_virtual_bytes"] = int(line.split()[1]) * 1024
                elif line.startswith("VmHWM:"):
                    stats["peak_rss_bytes"] = max(stats["peak_rss_bytes"], int(line.split()[1]) * 1024)
    except OSError:
        pass
    return stats


@dataclass(frozen=True)
class ResourceBudget:
    """Authorized free-CPU execution budget. No paid compute or GPU permitted."""

    max_cpu_threads: int = 2
    max_ram_mib: int = 2048
    max_wall_seconds: float = 180.0
    max_training_tokens: int = 200_000
    max_disk_mib: int = 256
    max_candidates: int = 8
    max_steps_per_candidate: int = 200
    allow_gpu: bool = False
    allow_paid_compute: bool = False
    allow_external_llm_api: bool = False
    allow_auto_promotion: bool = False

    def __post_init__(self) -> None:
        require(1 <= self.max_cpu_threads <= 4, "CPU threads must be in [1, 4]")
        require(128 <= self.max_ram_mib <= 13312, "RAM cap must be in [128, 13312] MiB")
        require(self.max_wall_seconds > 0, "max_wall_seconds must be positive")
        require(self.max_training_tokens > 0, "max_training_tokens must be positive")
        require(self.max_disk_mib > 0, "max_disk_mib must be positive")
        require(self.max_candidates >= 1, "max_candidates must be >= 1")
        require(self.max_steps_per_candidate >= 1, "max_steps_per_candidate must be >= 1")
        require(self.allow_gpu is False, "GPU compute is prohibited under free-CPU policy")
        require(self.allow_paid_compute is False, "Paid compute is prohibited")
        require(self.allow_external_llm_api is False, "External LLM API dependency is prohibited")
        require(self.allow_auto_promotion is False, "Automatic canonical promotion is prohibited")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def digest(self) -> str:
        return stable_digest(self.to_dict())

    @classmethod
    def from_json(cls, path: str) -> "ResourceBudget":
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls(**data)


@dataclass(frozen=True)
class ResearchHypothesis:
    """Structured, falsifiable research hypothesis produced by diagnostics."""

    hypothesis_id: str
    target_domain: str
    failure_mode: str
    intervention_kind: str
    intervention_spec: Dict[str, Any]
    control_spec: Dict[str, Any]
    expected_metric: str
    minimum_gain: float
    max_retention_drop: float = 0.0
    evidence_basis: str = "diagnostic_intervention"
    rationale: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def assert_public_cpu_isolation() -> Dict[str, Any]:
    """Verify no CUDA/GPU or unauthorized deployment flags are active."""
    cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    require(not torch.cuda.is_available(), "CUDA device active under CPU-only restriction")
    return {
        "cpu_only": True,
        "cuda_visible_devices": cuda_vis,
        "torch_version": str(torch.__version__),
        "torch_threads": int(torch.get_num_threads()),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
    }
