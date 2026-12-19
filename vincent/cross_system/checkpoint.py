"""Actual checkpoint and optimizer-state integrity verification.

Phase 1 checked manifest metadata only.  This module verifies the bytes:
every tensor is hashed over its canonical serialization (name, shape,
dtype, IEEE-754 values), the root digest chains tensor digests in sorted
order, optimizer moments/clocks/RNG state are hashed the same way, and a
restored optimizer must reproduce the next update bitwise.  Tampering,
missing/extra tensors, shape or dtype changes, and parameter-count drift
against the native invariants are all hard failures.

The format here is the cross-system interchange format.  Binding to the
native sharded safetensors checkpoint (``vincent-native-heterogeneous-lm-v1``)
happens in the source-pinned diagnostic, which hashes the actual shard
files read-only; this module provides the verification primitives it uses.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import os
import tempfile
import hmac
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

from .config import NativeInvariants

STATE_SCHEMA = "vincent-cross-system-state-v1"
_DTYPES = {"float64": "d", "float32": "f"}


def _tensor_bytes(name: str, shape: Sequence[int], dtype: str, values: Sequence[float]) -> bytes:
    if dtype not in _DTYPES:
        raise ValueError(f"unsupported dtype {dtype!r}")
    expected = 1
    for dim in shape:
        if type(dim) is not int or dim < 0:
            raise ValueError("invalid tensor dimension")
        expected *= dim
    if expected != len(values):
        raise ValueError(
            f"tensor {name}: shape {tuple(shape)} implies {expected} values, "
            f"got {len(values)}"
        )
    for value in values:
        if not math.isfinite(value):
            raise ValueError(f"tensor {name}: non-finite value rejected")
    header = json.dumps(
        {"name": name, "shape": list(shape), "dtype": dtype},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    body = struct.pack(f"<{len(values)}{_DTYPES[dtype]}", *values)
    return header + b"\0" + body


def tensor_digest(name: str, shape: Sequence[int], dtype: str, values: Sequence[float]) -> str:
    return hashlib.sha256(_tensor_bytes(name, shape, dtype, values)).hexdigest()


@dataclass
class TensorRecord:
    name: str
    shape: List[int]
    dtype: str
    values: List[float]

    @property
    def parameter_count(self) -> int:
        count = 1
        for dim in self.shape:
            count *= dim
        return count

    def digest(self) -> str:
        return tensor_digest(self.name, self.shape, self.dtype, self.values)


@dataclass
class OptimizerState:
    """Adam-style optimizer continuity state, hashed as a whole."""

    step: int
    learning_rate: float
    exp_avg: Dict[str, List[float]] = field(default_factory=dict)
    exp_avg_sq: Dict[str, List[float]] = field(default_factory=dict)
    rng_state: bytes = b""
    groups: List[str] = field(default_factory=list)

    def validate(self) -> None:
        if type(self.step) is not int or self.step < 0:
            raise ValueError("invalid optimizer step")
        if type(self.learning_rate) not in (int, float) or not (
            math.isfinite(self.learning_rate) and self.learning_rate >= 0
        ):
            raise ValueError("invalid optimizer learning rate")
        if set(self.exp_avg) != set(self.exp_avg_sq):
            raise ValueError("optimizer moment pair coverage differs")
        if any(not math.isfinite(v) or v < 0
               for values in self.exp_avg_sq.values() for v in values):
            raise ValueError("invalid optimizer second moment")
        if not isinstance(self.rng_state, bytes):
            raise ValueError("invalid optimizer RNG encoding")

    def digest(self) -> str:
        self.validate()
        payload = {
            "step": self.step,
            "learning_rate": self.learning_rate,
            "groups": self.groups,
            "exp_avg": {
                k: tensor_digest(k, [len(v)], "float64", v)
                for k, v in sorted(self.exp_avg.items())
            },
            "exp_avg_sq": {
                k: tensor_digest(k, [len(v)], "float64", v)
                for k, v in sorted(self.exp_avg_sq.items())
            },
            "rng_sha256": hashlib.sha256(self.rng_state).hexdigest(),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict:
        return {
            "step": self.step,
            "learning_rate": self.learning_rate,
            "exp_avg": self.exp_avg,
            "exp_avg_sq": self.exp_avg_sq,
            "rng_state_hex": self.rng_state.hex(),
            "groups": self.groups,
            "digest": self.digest(),
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> "OptimizerState":
        state = cls(
            step=data["step"],
            learning_rate=data["learning_rate"],
            exp_avg={k: list(v) for k, v in data.get("exp_avg", {}).items()},
            exp_avg_sq={k: list(v) for k, v in data.get("exp_avg_sq", {}).items()},
            rng_state=bytes.fromhex(data.get("rng_state_hex", "")),
            groups=list(data.get("groups", [])),
        )
        recorded = data.get("digest")
        if not isinstance(recorded, str) or not hmac.compare_digest(recorded, state.digest()):
            raise ValueError(
                "optimizer state integrity failure: recorded digest does not "
                "match recomputed digest (moments, clocks or RNG tampered)"
            )
        return state


@dataclass
class CheckpointState:
    tensors: Dict[str, TensorRecord]
    optimizer: OptimizerState
    native: Dict[str, int] = field(default_factory=dict)
    schema: str = STATE_SCHEMA

    @property
    def parameter_count(self) -> int:
        return sum(t.parameter_count for t in self.tensors.values())

    def root_digest(self) -> str:
        chain = hashlib.sha256()
        for name in sorted(self.tensors):
            chain.update(name.encode("utf-8"))
            chain.update(bytes.fromhex(self.tensors[name].digest()))
        chain.update(bytes.fromhex(self.optimizer.digest()))
        return chain.hexdigest()

    def manifest(self) -> dict:
        return {
            "schema": self.schema,
            "native": dict(self.native),
            "parameter_count": self.parameter_count,
            "tensors": {
                name: {
                    "shape": record.shape,
                    "dtype": record.dtype,
                    "sha256": record.digest(),
                }
                for name, record in sorted(self.tensors.items())
            },
            "optimizer_digest": self.optimizer.digest(),
            "optimizer_step": self.optimizer.step,
            "root_digest": self.root_digest(),
        }

    def verify_against_manifest(
        self,
        manifest: Mapping,
        *,
        invariants: Optional[NativeInvariants] = None,
        require_native_parameter_count: bool = False,
    ) -> List[str]:
        """Recompute every digest from the actual values; return problems."""
        problems: List[str] = []
        if self.schema != STATE_SCHEMA or manifest.get("schema") != STATE_SCHEMA:
            problems.append(f"unsupported state schema {manifest.get('schema')!r}")
        if manifest.get("native") != self.native:
            problems.append("native metadata differs from manifest")
        if any(name != record.name for name, record in self.tensors.items()):
            problems.append("tensor identity differs from mapping key")
        recorded = manifest.get("tensors", {})
        if set(recorded) != set(self.tensors):
            problems.append(
                f"tensor set mismatch: manifest {sorted(recorded)} vs "
                f"state {sorted(self.tensors)}"
            )
        for name, record in self.tensors.items():
            entry = recorded.get(name)
            if entry is None:
                continue
            if entry.get("shape") != record.shape:
                problems.append(f"tensor {name}: shape changed")
            if entry.get("dtype") != record.dtype:
                problems.append(f"tensor {name}: dtype changed")
            if entry.get("sha256") != record.digest():
                problems.append(f"tensor {name}: content digest mismatch (tampered)")
        if manifest.get("optimizer_digest") != self.optimizer.digest():
            problems.append("optimizer digest mismatch (moments/clocks/RNG changed)")
        if manifest.get("optimizer_step") != self.optimizer.step:
            problems.append("optimizer step mismatch")
        if manifest.get("root_digest") != self.root_digest():
            problems.append("root digest mismatch")
        if manifest.get("parameter_count") != self.parameter_count:
            problems.append("parameter count mismatch vs manifest")
        if invariants is not None:
            problems.extend(invariants.validate(manifest.get("native", {})))
            if (
                require_native_parameter_count
                and self.parameter_count != invariants.parameters
            ):
                problems.append(
                    f"native parameter count {self.parameter_count} != "
                    f"{invariants.parameters}"
                )
        # Optimizer moments must align with the tensors they update.
        for group_name, moments in (
            ("exp_avg", self.optimizer.exp_avg),
            ("exp_avg_sq", self.optimizer.exp_avg_sq),
        ):
            for name, values in moments.items():
                record = self.tensors.get(name)
                if record is None:
                    problems.append(f"optimizer {group_name} for unknown tensor {name}")
                elif len(values) != record.parameter_count:
                    problems.append(
                        f"optimizer {group_name}[{name}] length {len(values)} "
                        f"!= tensor size {record.parameter_count}"
                    )
        return problems

    def require_valid(self, manifest: Mapping, **kwargs) -> None:
        problems = self.verify_against_manifest(manifest, **kwargs)
        if problems:
            raise ValueError("checkpoint integrity failure: " + "; ".join(problems))


def adam_next_update(
    parameters: Sequence[float],
    gradient: Sequence[float],
    exp_avg: Sequence[float],
    exp_avg_sq: Sequence[float],
    *,
    step: int,
    learning_rate: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> dict:
    """One deterministic Adam update; used to prove restored-state continuity
    (same restored moments/clocks must reproduce the next update bitwise)."""
    if not (len(parameters) == len(gradient) == len(exp_avg) == len(exp_avg_sq)):
        raise ValueError("adam state dimension mismatch")
    t = step + 1
    new_avg, new_sq, new_params = [], [], []
    for p, g, m, v in zip(parameters, gradient, exp_avg, exp_avg_sq):
        m2 = beta1 * m + (1 - beta1) * g
        v2 = beta2 * v + (1 - beta2) * g * g
        m_hat = m2 / (1 - beta1**t)
        v_hat = v2 / (1 - beta2**t)
        new_avg.append(m2)
        new_sq.append(v2)
        new_params.append(p - learning_rate * m_hat / (math.sqrt(v_hat) + eps))
    return {
        "parameters": new_params,
        "exp_avg": new_avg,
        "exp_avg_sq": new_sq,
        "step": t,
    }


def save_state(state: CheckpointState, directory: str | Path) -> dict:
    """Write manifest + values; returns the manifest.  Parent checkpoints
    are never a target here: callers pass a candidate directory."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    if root.is_symlink():
        raise ValueError("candidate directory must not be a symlink")
    manifest = state.manifest()
    state.require_valid(manifest)
    payload = {
        "manifest": manifest,
        "tensors": {
            name: {
                "shape": record.shape,
                "dtype": record.dtype,
                "values": record.values,
            }
            for name, record in state.tensors.items()
        },
        "optimizer": state.optimizer.to_dict(),
        "native": state.native,
    }
    # Stage in the candidate directory and publish exclusively. Hardlink
    # creation does not overwrite a pre-existing file or symbolic link.
    fd, temporary = tempfile.mkstemp(prefix=".cross-system-", dir=root)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, root / "cross_system_state.json")
        dir_fd = os.open(root, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        os.unlink(temporary)
    return manifest


def manifest_digest(manifest: Mapping) -> str:
    """External trust binding for the interchange manifest, including metadata."""
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_state(directory: str | Path, *, expected_manifest_sha256=None) -> CheckpointState:
    """Verify fixture interchange; not a native checkpoint or custody receipt.

    Pass an independently trusted manifest digest to detect coordinated
    replacement of both state and its embedded manifest.
    """
    root = Path(directory)
    path = root / "cross_system_state.json"
    if root.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError("interchange path must be a regular file")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if expected_manifest_sha256 is not None:
        if not isinstance(expected_manifest_sha256, str) or not hmac.compare_digest(
            manifest_digest(payload["manifest"]), expected_manifest_sha256
        ):
            raise ValueError("external manifest digest mismatch")
    tensors = {
        name: TensorRecord(
            name=name,
            shape=list(entry["shape"]),
            dtype=entry["dtype"],
            values=[float(v) for v in entry["values"]],
        )
        for name, entry in payload["tensors"].items()
    }
    state = CheckpointState(
        tensors=tensors,
        optimizer=OptimizerState.from_dict(payload["optimizer"]),
        native=dict(payload.get("native", {})),
    )
    state.require_valid(payload["manifest"])
    return state


def hash_files(paths: Sequence[str | Path]) -> Dict[str, str]:
    """SHA-256 of actual files (native shard verification primitive)."""
    out: Dict[str, str] = {}
    for path in paths:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        out[str(path)] = digest.hexdigest()
    return out
