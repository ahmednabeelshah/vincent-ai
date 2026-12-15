"""Vincent AI V11 — CPU-First Training Optimizer, Resumable Checkpointing & Memory Guards.

Provides:
1. Hardware detection & conservative memory preflight for CPU (16 GiB) and
   optional NVIDIA A10G (24 GiB, 21.6 GiB safety cap).
2. ``AdaptiveCosinePlateauLR``: linear warmup + cosine annealing + validation-plateau
   adaptive learning-rate decay.
3. ``EarlyStoppingController``: patience-based validation monitoring with best-state
   restoration and minimum-delta hysteresis.
4. ``BudgetGuard``: safe wall-clock and step limits (compatible with ``v10_resume.Budget``).
5. ``RunCacheRegistry``: content-addressed experiment caching to eliminate redundant
   training across identical ``(parent_sha, dataset_sha, teacher_sha, config, seed)``.
6. ``CompactNeuralStudent`` & ``ResumableCPUScreeningTrainer``: real, zero-dependency
   pure-Python neural network (embeddings + hidden MLP + output projection, exact
   analytical backpropagation, AdamW, sparse KD KL, sequence-level CE, replay-only
   parent KL retention, non-finite gradient rollback, and atomic SHA-256 resumable
   checkpoints) enabling genuine CPU-first compute-matched screening experiments.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .teacher_cache import FusedDistillationRecord

__all__ = [
    "ComputeHardwareProfile",
    "MemoryBudgetEstimate",
    "TrainingOptimizationConfig",
    "detect_compute_profile",
    "estimate_training_memory_budget",
    "AdaptiveCosinePlateauLR",
    "EarlyStoppingController",
    "BudgetGuard",
    "RunCacheRegistry",
    "CompactNeuralStudent",
    "ResumableCPUScreeningTrainer",
]


@dataclass(frozen=True)
class ComputeHardwareProfile:
    cpu_count: int
    ram_gb_estimated: Optional[float]
    torch_available: bool
    cuda_available: bool
    gpu_name: Optional[str]
    gpu_vram_gb: Optional[float]
    is_a10g: bool
    bf16_supported: bool
    is_databricks: bool
    databricks_runtime: Optional[str]


@dataclass(frozen=True)
class MemoryBudgetEstimate:
    target_device: str
    trainable_params: int
    frozen_params: int
    precision: str
    activation_checkpointing: bool
    estimated_total_gb: float
    safety_cap_gb: float
    fits_budget: bool
    breakdown_gb: Dict[str, float]


@dataclass(frozen=True)
class TrainingOptimizationConfig:
    """Bounded, CPU-first training optimization configuration."""

    max_steps: int = 36
    batch_size: int = 4
    grad_accum_steps: int = 1
    eval_every: int = 4
    checkpoint_every: int = 6
    base_lr: float = 0.03
    min_lr: float = 0.002
    warmup_steps: int = 4
    plateau_patience: int = 2
    plateau_factor: float = 0.5
    early_stop_patience: int = 4
    early_stop_min_delta: float = 1e-4
    weight_decay: float = 1e-3
    max_grad_norm: float = 2.0
    temperature: float = 2.0
    kd_weight: float = 0.6
    sequence_kd_weight: float = 1.0
    replay_ce_weight: float = 0.4
    replay_kl_weight: float = 0.5
    max_wall_seconds: float = 300.0
    reserve_seconds: float = 15.0
    device_policy: str = "cpu"  # "cpu" | "a10g" | "auto"
    seed: int = 20261215
    dry_run: bool = False
    fixed_budget: bool = False
    temper_teacher: bool = False


def _read_linux_mem_gb() -> Optional[float]:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return round(kb / float(1024 * 1024), 2)
    except Exception:
        return None
    return None


def detect_compute_profile() -> ComputeHardwareProfile:
    """Detect CPU, RAM, PyTorch/CUDA, A10G GPU, and Databricks runtime without side effects."""
    torch_ok = False
    cuda_ok = False
    gpu_name: Optional[str] = None
    gpu_vram: Optional[float] = None
    bf16_ok = False

    try:
        import torch  # type: ignore

        torch_ok = True
        cuda_ok = bool(torch.cuda.is_available())
        if cuda_ok:
            gpu_name = str(torch.cuda.get_device_name(0))
            props = torch.cuda.get_device_properties(0)
            gpu_vram = round(float(props.total_memory) / float(1024**3), 2)
            bf16_ok = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    except ImportError:
        if shutil.which("nvidia-smi"):
            try:
                proc = subprocess.run(
                    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                    capture_output=True,
                    text=True,
                    timeout=2.0,
                    check=False,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
                    if len(parts) >= 2:
                        gpu_name = parts[0]
                        gpu_vram = round(float(parts[1]) / 1024.0, 2)
                        cuda_ok = True
            except Exception:
                pass

    dbr = os.environ.get("DATABRICKS_RUNTIME_VERSION")
    is_a10g = bool(gpu_name and "a10g" in gpu_name.lower())
    return ComputeHardwareProfile(
        cpu_count=int(os.cpu_count() or 1),
        ram_gb_estimated=_read_linux_mem_gb(),
        torch_available=torch_ok,
        cuda_available=cuda_ok,
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram,
        is_a10g=is_a10g,
        bf16_supported=bf16_ok,
        is_databricks=bool(dbr or os.environ.get("DB_IS_DRIVER")),
        databricks_runtime=dbr,
    )


def estimate_training_memory_budget(
    *,
    trainable_params: int,
    frozen_params: int,
    d_model: int,
    num_layers: int,
    batch_size: int,
    seq_len: int,
    precision: str = "bf16",
    activation_checkpointing: bool = True,
    include_frozen_parent_copy: bool = True,
    target_device: str = "a10g",
    safety_cap_gb: Optional[float] = None,
) -> MemoryBudgetEstimate:
    """Conservative memory budget estimator for CPU (12 GiB cap) and NVIDIA A10G (21.6 GiB cap)."""
    if precision not in ("fp32", "bf16", "int8_frozen"):
        raise ValueError(f"Unsupported precision: {precision!r}")
    if target_device not in ("cpu", "a10g"):
        raise ValueError(f"Unsupported target_device: {target_device!r}")

    cap = safety_cap_gb if safety_cap_gb is not None else (21.6 if target_device == "a10g" else 12.0)
    b_per_param = 4 if precision == "fp32" else 2
    b_frozen = 1 if precision == "int8_frozen" else b_per_param

    weights_gb = (trainable_params * b_per_param + frozen_params * b_frozen) / float(1024**3)
    # AdamW keeps FP32 master weights + grad + m + v = 16 bytes per trainable param (conservative)
    opt_grad_gb = (trainable_params * 16) / float(1024**3)
    parent_gb = weights_gb if include_frozen_parent_copy else 0.0
    act_factor = 6.0 if activation_checkpointing else 22.0
    act_gb = (batch_size * seq_len * d_model * num_layers * act_factor * b_per_param) / float(1024**3)
    overhead_gb = 1.25 if target_device == "a10g" else 0.35

    total_gb = weights_gb + opt_grad_gb + parent_gb + act_gb + overhead_gb
    return MemoryBudgetEstimate(
        target_device=target_device,
        trainable_params=int(trainable_params),
        frozen_params=int(frozen_params),
        precision=precision,
        activation_checkpointing=activation_checkpointing,
        estimated_total_gb=round(total_gb, 4),
        safety_cap_gb=round(cap, 4),
        fits_budget=total_gb <= cap,
        breakdown_gb={
            "student_weights_gb": round(weights_gb, 4),
            "optimizer_and_grads_gb": round(opt_grad_gb, 4),
            "frozen_parent_replay_gb": round(parent_gb, 4),
            "activations_gb": round(act_gb, 4),
            "runtime_overhead_gb": round(overhead_gb, 4),
        },
    )


class AdaptiveCosinePlateauLR:
    """Warmup + cosine annealing combined with validation-plateau adaptive decay."""

    def __init__(
        self,
        *,
        base_lr: float,
        min_lr: float,
        total_steps: int,
        warmup_steps: int,
        plateau_patience: int = 2,
        plateau_factor: float = 0.5,
        min_delta: float = 1e-4,
    ) -> None:
        if base_lr <= 0 or min_lr <= 0 or total_steps < 1:
            raise ValueError("Invalid AdaptiveCosinePlateauLR parameters")
        self.base_lr = float(base_lr)
        self.min_lr = float(min_lr)
        self.total_steps = int(total_steps)
        self.warmup_steps = max(0, int(warmup_steps))
        self.plateau_patience = max(1, int(plateau_patience))
        self.plateau_factor = float(plateau_factor)
        self.min_delta = float(min_delta)
        self.plateau_scale: float = 1.0
        self.best_val_loss: Optional[float] = None
        self.bad_evals: int = 0
        self.decay_events: int = 0

    def lr_for_step(self, step: int) -> float:
        if self.warmup_steps > 0 and step < self.warmup_steps:
            warm = float(step + 1) / float(self.warmup_steps)
            return max(self.min_lr, self.base_lr * warm * self.plateau_scale)
        progress = min(
            1.0,
            max(0.0, float(step - self.warmup_steps) / float(max(1, self.total_steps - self.warmup_steps))),
        )
        cos_mult = 0.5 * (1.0 + math.cos(math.pi * progress))
        floor_ratio = self.min_lr / self.base_lr
        sched = self.base_lr * (floor_ratio + (1.0 - floor_ratio) * cos_mult) * self.plateau_scale
        return max(self.min_lr, sched)

    def observe_validation(self, val_loss: float) -> Dict[str, Any]:
        improved = self.best_val_loss is None or (val_loss < self.best_val_loss - self.min_delta)
        decayed = False
        if improved:
            self.best_val_loss = float(val_loss)
            self.bad_evals = 0
        else:
            self.bad_evals += 1
            if self.bad_evals >= self.plateau_patience:
                self.plateau_scale = max(self.min_lr / self.base_lr, self.plateau_scale * self.plateau_factor)
                self.bad_evals = 0
                self.decay_events += 1
                decayed = True
        return {
            "improved": improved,
            "decayed": decayed,
            "plateau_scale": round(self.plateau_scale, 4),
            "decay_events": self.decay_events,
        }

    def state_dict(self) -> Dict[str, Any]:
        return {
            "plateau_scale": self.plateau_scale,
            "best_val_loss": self.best_val_loss,
            "bad_evals": self.bad_evals,
            "decay_events": self.decay_events,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.plateau_scale = float(state["plateau_scale"])
        self.best_val_loss = float(state["best_val_loss"]) if state["best_val_loss"] is not None else None
        self.bad_evals = int(state["bad_evals"])
        self.decay_events = int(state["decay_events"])


class EarlyStoppingController:
    """Validation early stopper preserving the exact best model state."""

    def __init__(self, *, patience: int = 4, min_delta: float = 1e-4) -> None:
        self.patience = max(1, int(patience))
        self.min_delta = float(min_delta)
        self.best_loss: Optional[float] = None
        self.best_step: int = 0
        self.bad_evals: int = 0
        self.stopped: bool = False
        self.best_state: Optional[Dict[str, Any]] = None

    def observe(self, step: int, val_loss: float, state_snapshot: Dict[str, Any]) -> bool:
        if self.best_loss is None or val_loss < self.best_loss - self.min_delta:
            self.best_loss = float(val_loss)
            self.best_step = int(step)
            self.bad_evals = 0
            self.best_state = copy.deepcopy(state_snapshot)
            return False
        self.bad_evals += 1
        if self.bad_evals >= self.patience:
            self.stopped = True
            return True
        return False

    def state_dict(self) -> Dict[str, Any]:
        return {
            "best_loss": self.best_loss,
            "best_step": self.best_step,
            "bad_evals": self.bad_evals,
            "stopped": self.stopped,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.best_loss = float(state["best_loss"]) if state["best_loss"] is not None else None
        self.best_step = int(state["best_step"])
        self.bad_evals = int(state["bad_evals"])
        self.stopped = bool(state["stopped"])


class BudgetGuard:
    """Safe wall-clock budget guard mirroring ``v10_resume.Budget``."""

    def __init__(self, seconds: float = 1500.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.seconds = float(seconds)
        self._clock = clock
        self._start = float(clock())

    def elapsed(self) -> float:
        return max(0.0, float(self._clock()) - self._start)

    def remaining(self) -> float:
        return max(0.0, self.seconds - self.elapsed())

    def check(self, stage: str, *, reserve: float = 0.0) -> bool:
        return self.remaining() > float(reserve)


class RunCacheRegistry:
    """Content-addressed cache eliminating redundant training runs."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_key(
        *,
        parent_sha256: str,
        dataset_sha256: str,
        teacher_sha256: str,
        config: Mapping[str, Any],
        arm_name: str,
    ) -> str:
        payload = json.dumps(
            {
                "parent": parent_sha256,
                "dataset": dataset_sha256,
                "teacher": teacher_sha256,
                "arm": arm_name,
                "config": dict(config),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        if not re.fullmatch("[0-9a-f]{64}", key):
            raise ValueError("Invalid run cache key")
        path = self.cache_dir / f"{key}.json"
        if path.is_symlink():
            raise ValueError("Linked run cache entry")
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        payload = data["payload"]
        encoded = json.dumps(payload, sort_keys=True, allow_nan=False).encode()
        if data["cache_key"] != key or hashlib.sha256(encoded).hexdigest() != data["payload_sha256"]:
            raise ValueError("Run cache integrity mismatch")
        return payload

    def put(self, key: str, payload: Mapping[str, Any]) -> Path:
        if not re.fullmatch("[0-9a-f]{64}", key):
            raise ValueError("Invalid run cache key")
        path = self.cache_dir / f"{key}.json"
        encoded = json.dumps(payload, sort_keys=True, allow_nan=False).encode()
        record = {"cache_key": key, "payload_sha256": hashlib.sha256(encoded).hexdigest(),
                  "payload": payload}
        tmp_fd, tmp_name = tempfile.mkstemp(prefix="v11-cache-", suffix=".tmp", dir=str(self.cache_dir))
        os.close(tmp_fd)
        tmp_path = Path(tmp_name)
        try:
            with tmp_path.open("w", encoding="utf-8") as fh:
                json.dump(record, fh, indent=2, sort_keys=True)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return path


def _softmax(logits: Sequence[float], temperature: float = 1.0) -> List[float]:
    inv_t = 1.0 / max(temperature, 1e-6)
    scaled = [x * inv_t for x in logits]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    s = sum(exps)
    return [e / s for e in exps]


def _log_softmax(logits: Sequence[float], temperature: float = 1.0) -> List[float]:
    inv_t = 1.0 / max(temperature, 1e-6)
    scaled = [x * inv_t for x in logits]
    m = max(scaled)
    lse = m + math.log(sum(math.exp(x - m) for x in scaled))
    return [x - lse for x in scaled]


class CompactNeuralStudent:
    """Real pure-Python causal bigram/context neural LM for genuine CPU-first screening.

    Architecture (all parameters trained via exact analytical backpropagation):
    - Token embedding table ``E[vocab_size, d_model]``
    - Causal exponential-decay context mixer + MLP residual block ``W1[d_model, hidden]``,
      ``b1[hidden]``, ``W2[hidden, d_model]``, ``b2[d_model]`` (tanh activation)
    - Output projection ``W_out[d_model, vocab_size]``, ``b_out[vocab_size]``
    """

    def __init__(self, vocab_size: int, d_model: int = 16, hidden_dim: int = 24, seed: int = 42) -> None:
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        rng = random.Random(seed)
        s_e = 1.0 / math.sqrt(d_model)
        s_1 = 1.0 / math.sqrt(d_model)
        s_2 = 1.0 / math.sqrt(hidden_dim)
        self.E: List[List[float]] = [[rng.gauss(0.0, s_e * 0.5) for _ in range(d_model)] for _ in range(vocab_size)]
        self.W1: List[List[float]] = [[rng.gauss(0.0, s_1 * 0.5) for _ in range(hidden_dim)] for _ in range(d_model)]
        self.b1: List[float] = [0.0] * hidden_dim
        self.W2: List[List[float]] = [[rng.gauss(0.0, s_2 * 0.5) for _ in range(d_model)] for _ in range(hidden_dim)]
        self.b2: List[float] = [0.0] * d_model
        self.W_out: List[List[float]] = [[rng.gauss(0.0, s_e * 0.4) for _ in range(vocab_size)] for _ in range(d_model)]
        self.b_out: List[float] = [0.0] * vocab_size

    def state_dict(self) -> Dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "hidden_dim": self.hidden_dim,
            "E": [list(r) for r in self.E],
            "W1": [list(r) for r in self.W1],
            "b1": list(self.b1),
            "W2": [list(r) for r in self.W2],
            "b2": list(self.b2),
            "W_out": [list(r) for r in self.W_out],
            "b_out": list(self.b_out),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.vocab_size = int(state["vocab_size"])
        self.d_model = int(state["d_model"])
        self.hidden_dim = int(state["hidden_dim"])
        self.E = [list(r) for r in state["E"]]
        self.W1 = [list(r) for r in state["W1"]]
        self.b1 = list(state["b1"])
        self.W2 = [list(r) for r in state["W2"]]
        self.b2 = list(state["b2"])
        self.W_out = [list(r) for r in state["W_out"]]
        self.b_out = list(state["b_out"])

    def clone(self) -> "CompactNeuralStudent":
        c = CompactNeuralStudent(self.vocab_size, self.d_model, self.hidden_dim, seed=0)
        c.load_state_dict(self.state_dict())
        return c

    def weights_sha256(self) -> str:
        rounded = {
            k: [[round(v, 8) for v in row] for row in val]
            if isinstance(val, list) and val and isinstance(val[0], list)
            else ([round(v, 8) for v in val] if isinstance(val, list) else val)
            for k, val in self.state_dict().items()
        }
        return hashlib.sha256(json.dumps(rounded, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    def parameter_count(self) -> int:
        return (
            self.vocab_size * self.d_model
            + self.d_model * self.hidden_dim
            + self.hidden_dim
            + self.hidden_dim * self.d_model
            + self.d_model
            + self.d_model * self.vocab_size
            + self.vocab_size
        )

    def forward_sequence(self, input_ids: Sequence[int]) -> Dict[str, Any]:
        """Causal forward pass with cached activations for exact backpropagation."""
        d = self.d_model
        h_dim = self.hidden_dim
        v_sz = self.vocab_size
        decay = 0.65

        ctx_states: List[List[float]] = []
        pre_act: List[List[float]] = []
        hid_act: List[List[float]] = []
        final_h: List[List[float]] = []
        logits_seq: List[List[float]] = []

        running = [0.0] * d
        for tid in input_ids:
            emb = self.E[tid]
            running = [decay * running[j] + (1.0 - decay) * emb[j] for j in range(d)]
            ctx_states.append(running)

            z1 = list(self.b1)
            for j in range(d):
                rj = running[j]
                w1j = self.W1[j]
                for k in range(h_dim):
                    z1[k] += rj * w1j[k]
            a1 = [math.tanh(v) for v in z1]
            pre_act.append(z1)
            hid_act.append(a1)

            h_out = [running[j] + self.b2[j] for j in range(d)]
            for k in range(h_dim):
                ak = a1[k]
                w2k = self.W2[k]
                for j in range(d):
                    h_out[j] += ak * w2k[j]
            final_h.append(h_out)

            lg = list(self.b_out)
            for j in range(d):
                hj = h_out[j]
                woj = self.W_out[j]
                for v in range(v_sz):
                    lg[v] += hj * woj[v]
            logits_seq.append(lg)

        return {
            "input_ids": list(input_ids),
            "ctx": ctx_states,
            "a1": hid_act,
            "final_h": final_h,
            "logits": logits_seq,
        }

    def zero_grads(self) -> Dict[str, Any]:
        return {
            "E": [[0.0] * self.d_model for _ in range(self.vocab_size)],
            "W1": [[0.0] * self.hidden_dim for _ in range(self.d_model)],
            "b1": [0.0] * self.hidden_dim,
            "W2": [[0.0] * self.d_model for _ in range(self.hidden_dim)],
            "b2": [0.0] * self.d_model,
            "W_out": [[0.0] * self.vocab_size for _ in range(self.d_model)],
            "b_out": [0.0] * self.vocab_size,
        }

    def backward_from_dlogits(self, cache: Mapping[str, Any], dlogits_seq: Sequence[Sequence[float]], grads: Dict[str, Any]) -> None:
        """Exact analytical backpropagation through time through causal mixer + MLP + head."""
        d = self.d_model
        h_dim = self.hidden_dim
        v_sz = self.vocab_size
        decay = 0.65
        input_ids = cache["input_ids"]
        ctx_seq = cache["ctx"]
        a1_seq = cache["a1"]
        h_seq = cache["final_h"]
        n = len(input_ids)

        d_running = [0.0] * d
        for t in range(n - 1, -1, -1):
            dl = dlogits_seq[t]
            ht = h_seq[t]
            a1 = a1_seq[t]
            ct = ctx_seq[t]

            # Check if dlogits is non-zero at position t
            has_dl = any(abs(v) > 0.0 for v in dl)
            d_h = [0.0] * d
            if has_dl:
                for v in range(v_sz):
                    dv = dl[v]
                    if dv == 0.0:
                        continue
                    grads["b_out"][v] += dv
                for j in range(d):
                    hj = ht[j]
                    woj = self.W_out[j]
                    g_woj = grads["W_out"][j]
                    acc = 0.0
                    for v in range(v_sz):
                        dv = dl[v]
                        if dv != 0.0:
                            g_woj[v] += hj * dv
                            acc += woj[v] * dv
                    d_h[j] = acc

            d_ctx = [d_h[j] + d_running[j] for j in range(d)]
            if has_dl:
                for j in range(d):
                    grads["b2"][j] += d_h[j]
                d_a1 = [0.0] * h_dim
                for k in range(h_dim):
                    ak = a1[k]
                    w2k = self.W2[k]
                    g_w2k = grads["W2"][k]
                    acc = 0.0
                    for j in range(d):
                        dhj = d_h[j]
                        g_w2k[j] += ak * dhj
                        acc += w2k[j] * dhj
                    d_a1[k] = acc

                d_z1 = [d_a1[k] * (1.0 - a1[k] * a1[k]) for k in range(h_dim)]
                for k in range(h_dim):
                    grads["b1"][k] += d_z1[k]
                for j in range(d):
                    cj = ct[j]
                    w1j = self.W1[j]
                    g_w1j = grads["W1"][j]
                    acc = 0.0
                    for k in range(h_dim):
                        dz = d_z1[k]
                        g_w1j[k] += cj * dz
                        acc += w1j[k] * dz
                    d_ctx[j] += acc

            tid = input_ids[t]
            g_emb = grads["E"][tid]
            for j in range(d):
                g_emb[j] += (1.0 - decay) * d_ctx[j]
                d_running[j] = decay * d_ctx[j]

    def evaluate_ce(self, records: Sequence[FusedDistillationRecord]) -> Dict[str, Any]:
        total_nll = 0.0
        total_tok = 0
        for rec in records:
            out = self.forward_sequence(rec.input_ids)
            logits = out["logits"]
            for pos in range(len(rec.input_ids) - 1):
                tgt = rec.labels[pos + 1]
                if tgt == -100:
                    continue
                lsm = _log_softmax(logits[pos], 1.0)
                total_nll -= lsm[tgt]
                total_tok += 1
        mean_ce = total_nll / max(total_tok, 1)
        return {
            "records": len(records),
            "supervised_tokens": total_tok,
            "mean_ce": round(mean_ce, 6),
            "perplexity": round(math.exp(min(mean_ce, 20.0)), 4),
        }


class ResumableCPUScreeningTrainer:
    """CPU-first resumable trainer with AdamW, adaptive LR, early stopping, and SHA-256 checkpoints."""

    def __init__(
        self,
        parent_model: CompactNeuralStudent,
        config: TrainingOptimizationConfig,
    ) -> None:
        self.parent = parent_model.clone()
        self.parent_sha256 = self.parent.weights_sha256()
        self.student = parent_model.clone()
        self.config = config
        self.scheduler = AdaptiveCosinePlateauLR(
            base_lr=config.base_lr,
            min_lr=config.min_lr,
            total_steps=config.max_steps,
            warmup_steps=config.warmup_steps,
            plateau_patience=config.plateau_patience,
            plateau_factor=config.plateau_factor,
            min_delta=config.early_stop_min_delta,
        )
        self.early_stopper = EarlyStoppingController(
            patience=config.early_stop_patience,
            min_delta=config.early_stop_min_delta,
        )
        self.global_step: int = 0
        self.skipped_nonfinite_steps: int = 0
        self._data_sha256: Optional[str] = None
        self.m_state: Dict[str, Any] = self.student.zero_grads()
        self.v_state: Dict[str, Any] = self.student.zero_grads()

    def _compute_record_loss_and_dlogits(
        self,
        rec: FusedDistillationRecord,
        *,
        is_replay: bool,
        use_kd: bool,
    ) -> Tuple[Dict[str, float], Dict[str, Any], List[List[float]]]:
        cache = self.student.forward_sequence(rec.input_ids)
        logits = cache["logits"]
        n = len(rec.input_ids)
        v_sz = self.student.vocab_size
        dlogits = [[0.0] * v_sz for _ in range(n)]

        ce_positions = [p for p in range(n - 1) if rec.labels[p + 1] != -100]
        if not ce_positions:
            raise ValueError(f"Zero supervised tokens in record {rec.sample_id!r}")

        ce_scale = self.config.replay_ce_weight if is_replay else (
            self.config.sequence_kd_weight * rec.sequence_consensus_weight if (use_kd and rec.supervision_mode == "sequence_level") else 1.0
        )
        ce_loss = 0.0
        inv_ce_n = 1.0 / float(len(ce_positions))
        for p in ce_positions:
            tgt = rec.labels[p + 1]
            probs = _softmax(logits[p], 1.0)
            ce_loss -= math.log(max(probs[tgt], 1e-12)) * inv_ce_n
            for v in range(v_sz):
                grad_v = (probs[v] - (1.0 if v == tgt else 0.0)) * inv_ce_n * ce_scale
                dlogits[p][v] += grad_v

        kd_loss = 0.0
        if (not is_replay) and use_kd and self.config.kd_weight > 0.0 and rec.kd_positions:
            t = self.config.temperature
            w_sum = sum(w for _, _, w in rec.kd_positions.values() if w > 0.0)
            if w_sum > 0.0:
                for p, (k_ids, k_probs, pos_w) in rec.kd_positions.items():
                    if pos_w <= 0.0 or p >= n - 1:
                        continue
                    p_t = _softmax(logits[p], t)
                    l_t = _log_softmax(logits[p], t)
                    q_map = {kid: kp for kid, kp in zip(k_ids, k_probs) if kp > 0.0}
                    if self.config.temper_teacher:
                        q_map = {kid: qp ** (1 / t) for kid, qp in q_map.items()}
                        q_total = sum(q_map.values())
                        q_map = {kid: qp / q_total for kid, qp in q_map.items()}
                    kl_p = 0.0
                    for kid, qp in q_map.items():
                        kl_p += qp * (math.log(max(qp, 1e-12)) - l_t[kid])
                    kl_p = max(0.0, kl_p)
                    coeff = (pos_w / w_sum) * (t * t)
                    kd_loss += kl_p * coeff
                    # d(T^2 * KL(q || p_T)) / d(logit) = T * (p_T - q)
                    g_scale = self.config.kd_weight * (pos_w / w_sum) * t
                    for v in range(v_sz):
                        qv = q_map.get(v, 0.0)
                        dlogits[p][v] += (p_t[v] - qv) * g_scale

        replay_kl = 0.0
        if is_replay and self.config.replay_kl_weight > 0.0:
            t = self.config.temperature
            p_logits = self.parent.forward_sequence(rec.input_ids)["logits"]
            for p in ce_positions:
                s_p = _softmax(logits[p], t)
                s_l = _log_softmax(logits[p], t)
                par_p = _softmax(p_logits[p], t)
                par_l = _log_softmax(p_logits[p], t)
                kl_p = max(0.0, sum(par_p[v] * (par_l[v] - s_l[v]) for v in range(v_sz)))
                replay_kl += kl_p * inv_ce_n * (t * t)
                g_scale = self.config.replay_kl_weight * inv_ce_n * t
                for v in range(v_sz):
                    dlogits[p][v] += (s_p[v] - par_p[v]) * g_scale

        return (
            {
                "ce": ce_loss,
                "kd_kl": kd_loss,
                "replay_kl": replay_kl,
                "total": ce_scale * ce_loss + self.config.kd_weight * kd_loss + self.config.replay_kl_weight * replay_kl,
            },
            cache,
            dlogits,
        )

    def _grads_finite_and_norm(self, grads: Mapping[str, Any]) -> Tuple[bool, float]:
        sq = 0.0
        for val in grads.values():
            if isinstance(val, list) and val and isinstance(val[0], list):
                for row in val:
                    for x in row:
                        if not math.isfinite(x):
                            return False, float("nan")
                        sq += x * x
            else:
                for x in val:
                    if not math.isfinite(x):
                        return False, float("nan")
                    sq += x * x
        return True, math.sqrt(sq)

    def _adamw_step(self, grads: Mapping[str, Any], lr: float, scale: float) -> None:
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        wd = self.config.weight_decay
        t = self.global_step + 1
        bc1 = 1.0 - beta1**t
        bc2 = 1.0 - beta2**t

        for name in ("E", "W1", "b1", "W2", "b2", "W_out", "b_out"):
            param = getattr(self.student, name)
            g_arr = grads[name]
            m_arr = self.m_state[name]
            v_arr = self.v_state[name]
            apply_wd = not name.startswith("b")
            if isinstance(param[0], list):
                for i in range(len(param)):
                    prow = param[i]
                    grow = g_arr[i]
                    mrow = m_arr[i]
                    vrow = v_arr[i]
                    for j in range(len(prow)):
                        g = grow[j] * scale
                        m = beta1 * mrow[j] + (1.0 - beta1) * g
                        v = beta2 * vrow[j] + (1.0 - beta2) * (g * g)
                        mrow[j] = m
                        vrow[j] = v
                        upd = (m / bc1) / (math.sqrt(v / bc2) + eps)
                        if apply_wd:
                            prow[j] *= 1.0 - lr * wd
                        prow[j] -= lr * upd
            else:
                for i in range(len(param)):
                    g = g_arr[i] * scale
                    m = beta1 * m_arr[i] + (1.0 - beta1) * g
                    v = beta2 * v_arr[i] + (1.0 - beta2) * (g * g)
                    m_arr[i] = m
                    v_arr[i] = v
                    upd = (m / bc1) / (math.sqrt(v / bc2) + eps)
                    param[i] -= lr * upd

    def save_checkpoint(self, path: Path) -> Dict[str, Any]:
        """Atomically persist one checksummed file with the full trainer state."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "vincent.v11.resumable_checkpoint.v2",
            "config": asdict(self.config),
            "data_sha256": self._data_sha256,
            "parent_sha256": self.parent_sha256,
            "global_step": self.global_step,
            "skipped_nonfinite_steps": self.skipped_nonfinite_steps,
            "student_state": self.student.state_dict(),
            "m_state": self.m_state,
            "v_state": self.v_state,
            "scheduler_state": self.scheduler.state_dict(),
            "early_stopper_state": self.early_stopper.state_dict(),
            "early_stopper_best_state": self.early_stopper.best_state,
        }
        body = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        digest = hashlib.sha256(body).hexdigest()
        encoded = digest.encode("ascii") + b"\n" + body
        tmp_fd, tmp_name = tempfile.mkstemp(prefix="v11-ckpt-", suffix=".tmp", dir=str(path.parent))
        os.close(tmp_fd)
        tmp_path = Path(tmp_name)
        try:
            with tmp_path.open("wb") as fh:
                fh.write(encoded)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

        return {"global_step": self.global_step, "sha256": digest, "bytes": len(encoded)}

    def load_checkpoint(self, path: Path) -> int:
        """Verify checkpoint bytes, parent, schedule and step before resuming."""
        with Path(path).open("rb") as source:
            expected = source.readline(66).rstrip(b"\n")
            payload = source.read(32 * 1024**2 + 1)
        if (not 0 < len(payload) <= 32 * 1024**2
                or hashlib.sha256(payload).hexdigest().encode("ascii") != expected):
            raise ValueError("Checkpoint SHA-256 verification failed")
        data = json.loads(payload)
        if (data["schema"] != "vincent.v11.resumable_checkpoint.v2"
                or data["parent_sha256"] != self.parent_sha256
                or data["config"] != asdict(self.config)
                or type(data["global_step"]) is not int
                or not 0 <= data["global_step"] <= self.config.max_steps):
            raise ValueError("Checkpoint parent, schedule or step mismatch")
        self._data_sha256 = data["data_sha256"]
        self.student.load_state_dict(data["student_state"])
        self.m_state = data["m_state"]
        self.v_state = data["v_state"]
        self.scheduler.load_state_dict(data["scheduler_state"])
        self.early_stopper.load_state_dict(data["early_stopper_state"])
        self.early_stopper.best_state = data.get("early_stopper_best_state")
        self.global_step = int(data["global_step"])
        self.skipped_nonfinite_steps = int(data["skipped_nonfinite_steps"])
        return self.global_step

    def fit(
        self,
        train_records: Sequence[FusedDistillationRecord],
        *,
        val_records: Sequence[FusedDistillationRecord] = (),
        replay_records: Sequence[FusedDistillationRecord] = (),
        use_kd: bool = True,
        checkpoint_path: Optional[Path] = None,
        stop_at_step: Optional[int] = None,
        grad_hook: Optional[Callable[[int, Dict[str, Any]], None]] = None,
    ) -> Tuple[CompactNeuralStudent, Dict[str, Any]]:
        """Run bounded, resumable training with adaptive LR, early stopping, and NaN rollback."""
        if not train_records:
            raise ValueError("train_records cannot be empty")
        if self.config.dry_run:
            return self.student, {
                "schema": "vincent.v11.cpu_screening_receipt.v1",
                "status": "DRY_RUN_OK",
                "steps_applied": 0,
                "parent_sha256": self.parent_sha256,
                "parameter_count": self.student.parameter_count(),
            }

        data_identity = [use_kd, [[asdict(r) for r in rows]
                                  for rows in (train_records, val_records, replay_records)]]
        data_sha256 = hashlib.sha256(json.dumps(data_identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if self._data_sha256 not in (None, data_sha256):
            raise ValueError("Checkpoint training inputs differ from this run")
        self._data_sha256 = data_sha256

        budget = BudgetGuard(seconds=self.config.max_wall_seconds)
        t0 = time.perf_counter()
        history: List[Dict[str, Any]] = []
        stopped_early = self.early_stopper.stopped
        stopped_by_budget = False
        step_cap = min(self.config.max_steps, int(stop_at_step)) if stop_at_step is not None else self.config.max_steps
        paused_mid_run = False

        while self.global_step < step_cap and not stopped_early:
            if not budget.check("train_step", reserve=self.config.reserve_seconds):
                stopped_by_budget = True
                paused_mid_run = True
                break

            step = self.global_step
            rng = random.Random(self.config.seed + step * 1009)
            lr = self.scheduler.lr_for_step(step)
            grads = self.student.zero_grads()
            acc_metrics = {"ce": 0.0, "kd_kl": 0.0, "replay_kl": 0.0, "total": 0.0}
            n_items = 0

            for _ in range(self.config.grad_accum_steps):
                batch = [train_records[rng.randrange(len(train_records))] for _ in range(self.config.batch_size)]
                for rec in batch:
                    m, cache, dlogits = self._compute_record_loss_and_dlogits(rec, is_replay=False, use_kd=use_kd)
                    self.student.backward_from_dlogits(cache, dlogits, grads)
                    for k, v in m.items():
                        acc_metrics[k] += v
                    n_items += 1

                if replay_records:
                    r_cnt = min(self.config.batch_size, len(replay_records))
                    for _r in range(r_cnt):
                        r_rec = replay_records[rng.randrange(len(replay_records))]
                        rm, rcache, rdlogits = self._compute_record_loss_and_dlogits(r_rec, is_replay=True, use_kd=False)
                        self.student.backward_from_dlogits(rcache, rdlogits, grads)
                        acc_metrics["replay_kl"] += rm["replay_kl"]

            inv_n = 1.0 / float(max(n_items, 1))
            for k in acc_metrics:
                acc_metrics[k] *= inv_n

            if grad_hook is not None:
                grad_hook(step, grads)

            finite_ok, raw_norm = self._grads_finite_and_norm(grads)
            if not finite_ok:
                self.skipped_nonfinite_steps += 1
                self.global_step += 1
                history.append({"step": self.global_step, "lr": round(lr, 6), "skipped_nonfinite": True})
                continue

            scaled_norm = raw_norm * inv_n
            clip_mult = (
                self.config.max_grad_norm / scaled_norm
                if scaled_norm > self.config.max_grad_norm
                else 1.0
            )
            self._adamw_step(grads, lr, inv_n * clip_mult)
            self.global_step += 1

            step_entry: Dict[str, Any] = {
                "step": self.global_step,
                "lr": round(lr, 6),
                "skipped_nonfinite": False,
                "grad_norm": round(scaled_norm, 5),
                "train_ce": round(acc_metrics["ce"], 5),
                "train_kd_kl": round(acc_metrics["kd_kl"], 5),
                "replay_kl": round(acc_metrics["replay_kl"], 5),
            }

            if val_records and (self.global_step % self.config.eval_every == 0 or self.global_step == self.config.max_steps):
                val_eval = self.student.evaluate_ce(val_records)
                val_ce = float(val_eval["mean_ce"])
                step_entry["val_ce"] = val_ce
                if not self.config.fixed_budget:
                    step_entry["lr_decayed"] = self.scheduler.observe_validation(val_ce)["decayed"]
                if (not self.config.fixed_budget
                        and self.early_stopper.observe(self.global_step, val_ce, self.student.state_dict())):
                    stopped_early = True
                    history.append(step_entry)
                    break

            history.append(step_entry)
            if checkpoint_path is not None and self.config.checkpoint_every > 0 and (self.global_step % self.config.checkpoint_every == 0):
                self.save_checkpoint(checkpoint_path)

        if stop_at_step is not None and self.global_step < self.config.max_steps and not stopped_early:
            paused_mid_run = True

        ckpt_meta = self.save_checkpoint(checkpoint_path) if checkpoint_path is not None else None
        result_student = self.student
        if not paused_mid_run and self.early_stopper.best_state is not None:
            result_student = self.student.clone()
            result_student.load_state_dict(self.early_stopper.best_state)

        assert self.parent.weights_sha256() == self.parent_sha256, "Immutable parent weights mutated!"

        applied = [h for h in history if not h["skipped_nonfinite"]]
        return result_student, {
            "schema": "vincent.v11.cpu_screening_receipt.v1",
            "status": "EARLY_STOPPED" if stopped_early else ("BUDGET_PAUSED" if stopped_by_budget else ("PAUSED" if paused_mid_run else "COMPLETED")),
            "parent_sha256": self.parent_sha256,
            "parent_immutable_verified": self.parent.weights_sha256() == self.parent_sha256,
            "student_sha256": result_student.weights_sha256(),
            "global_step": self.global_step,
            "steps_applied_in_call": len(applied),
            "skipped_nonfinite_steps": self.skipped_nonfinite_steps,
            "lr_decay_events": self.scheduler.decay_events,
            "early_stopped": stopped_early,
            "best_val_step": self.early_stopper.best_step,
            "best_val_ce": round(self.early_stopper.best_loss, 6) if self.early_stopper.best_loss is not None else None,
            "elapsed_seconds": round(time.perf_counter() - t0, 4),
            "checkpoint": ckpt_meta,
            "history": history,
        }
