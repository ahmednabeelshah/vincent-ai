"""Vincent AI V11 — CPU-First Unified Trainer with Optional Databricks GPU Acceleration.

Coordinates:
1. Hardware detection & strict OOM memory preflight (16 GB CPU / 24 GB A10G limits).
2. Unified joint training combining ``v11_distillation`` (multi-teacher sparse KD,
   feature/relational distillation, replay-only parent KL) and ``v10_fusion``
   (``ReasoningAuxHeads``, ``v10_param_groups``, ``cosine_lr``).
3. Dry-run preflight mode for safe Databricks job validation.
4. Atomic SHA-256-verified resumable checkpoints (temp-file + fsync + os.replace)
   preserving optimizer state, step counter, RNG state, and immutable parent weights.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .v10_fusion import ReasoningAuxHeads, cosine_lr, v10_param_groups
from .v11_distillation import (
    DistilledExample,
    FeatureProjectorBank,
    V11DistillationConfig,
    _collate_distilled_batch,
    v11_distillation_loss,
    verify_disjoint_splits,
)
from .vincent_native.architecture import VincentNativeLM
from .vincent_native.tokenizer import VincentNeutralTokenizer

__all__ = [
    "HardwareProfile",
    "V11TrainerConfig",
    "detect_hardware_profile",
    "estimate_v11_training_memory",
    "V11UnifiedTrainer",
]


@dataclass(frozen=True)
class HardwareProfile:
    cpu_count: int
    cuda_available: bool
    cuda_device_count: int
    gpu_name: Optional[str]
    gpu_vram_gb: Optional[float]
    bf16_supported: bool
    is_databricks: bool
    databricks_runtime: Optional[str]
    gpu_compute_capability: Optional[Tuple[int, int]] = None


@dataclass(frozen=True)
class V11TrainerConfig:
    """CPU-first default configuration with optional Databricks GPU acceleration."""

    distillation: V11DistillationConfig = V11DistillationConfig()
    device_policy: str = "cpu"  # "cpu" | "cuda" | "auto"
    max_memory_gb: float = 12.0
    use_reasoning_aux_heads: bool = True
    aux_num_ops: int = 4
    aux_max_operands: int = 3
    aux_head_weight: float = 0.2
    checkpoint_every: int = 0
    dry_run: bool = False


def detect_hardware_profile() -> HardwareProfile:
    cuda_ok = bool(torch.cuda.is_available())
    gpu_name = None
    gpu_vram = None
    bf16_ok = False
    cap: Optional[Tuple[int, int]] = None
    if cuda_ok:
        gpu_name = str(torch.cuda.get_device_name(0))
        props = torch.cuda.get_device_properties(0)
        gpu_vram = round(float(props.total_memory) / float(1024**3), 2)
        cap = (int(props.major), int(props.minor))
        # Native bf16 tensor cores need Ampere+ (sm_80). is_bf16_supported() may return True on
        # older GPUs through slow emulation (T4/V100), so require native capability explicitly.
        bf16_ok = bool(cap[0] >= 8 and getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    dbr = os.environ.get("DATABRICKS_RUNTIME_VERSION")
    return HardwareProfile(
        cpu_count=int(os.cpu_count() or 1),
        cuda_available=cuda_ok,
        cuda_device_count=int(torch.cuda.device_count()) if cuda_ok else 0,
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram,
        bf16_supported=bf16_ok,
        is_databricks=bool(dbr or os.environ.get("DB_IS_DRIVER")),
        databricks_runtime=dbr,
        gpu_compute_capability=cap,
    )


def estimate_v11_training_memory(
    model: VincentNativeLM,
    *,
    batch_size: int,
    seq_len: int,
    use_bf16: bool = False,
    include_frozen_parent: bool = True,
    extra_modules: Sequence[Optional[nn.Module]] = (),
    has_replay: bool = True,
    safety_factor: float = 1.15,
    frozen_substrings: Sequence[str] = (),
) -> Dict[str, Any]:
    """Conservative peak-memory estimate (bytes) for one optimizer micro-step.

    Accounting rules (each fixes a bug in the original estimator):
    * ALL parameters (trainable AND frozen) occupy memory at their real element size;
      bf16 autocast does not shrink fp32 master weights, only activations.
    * Gradients (fp32) + AdamW two fp32 moments = 12 B per *trainable* parameter, including
      trainable params of ``extra_modules`` (teacher projectors, reasoning aux heads).
    * The frozen parent deep-copy holds all params + buffers.
    * Activations are counted in elements x bytes-per-element (the original omitted bytes).
    * Logits (train + replay + parent replay) scale with vocab and often dominate.
    """
    modules = [model] + [m for m in extra_modules if m is not None]
    all_param_bytes = 0
    trainable_params = 0
    frozen_params = 0
    for m in modules:
        for name, prm in m.named_parameters():
            all_param_bytes += prm.numel() * prm.element_size()
            if prm.requires_grad and not (m is model and any(x in name for x in frozen_substrings)):
                trainable_params += prm.numel()
            else:
                frozen_params += prm.numel()
    buffer_bytes = sum(b.numel() * b.element_size() for m in modules for b in m.buffers())
    model_param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    model_buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    opt_and_grad_bytes = trainable_params * 12
    parent_bytes = (model_param_bytes + model_buffer_bytes) if include_frozen_parent else 0
    act_elem_bytes = 2 if use_bf16 else 4
    n_layers = len(model.layers)
    act_bytes = int(batch_size * seq_len * model.d_model * n_layers * 20 * act_elem_bytes)
    vocab = int(getattr(model, "vocab_size", 0) or 0)
    n_fwd = 2 if has_replay else 1
    logits_bytes = int(n_fwd * batch_size * seq_len * vocab * 4 * 3 + (batch_size * seq_len * vocab * 4 if has_replay else 0))
    # SDPA may fall back to the math backend. Allow FP32 scores and probabilities
    # across the training and replay graphs, even when autocast is enabled.
    attention_bytes = n_fwd * batch_size * model.num_heads * seq_len**2 * n_layers * 8
    total_bytes = int((all_param_bytes + buffer_bytes + opt_and_grad_bytes + parent_bytes
                       + act_bytes + logits_bytes + attention_bytes) * float(safety_factor))
    total_gb = total_bytes / float(1024**3)
    return {
        "trainable_parameters": int(trainable_params),
        "frozen_parameters": int(frozen_params),
        "frozen_buffer_bytes": int(buffer_bytes),
        "param_bytes": int(all_param_bytes),
        "optimizer_and_grad_bytes": int(opt_and_grad_bytes),
        "parent_bytes": int(parent_bytes),
        "activation_bytes": int(act_bytes),
        "logits_bytes": int(logits_bytes),
        "attention_workspace_bytes": attention_bytes,
        "estimated_total_bytes": int(total_bytes),
        "estimated_total_gb": round(total_gb, 4),
        "fits_cpu_16gb": total_gb < 12.0,
        "fits_a10g_24gb": total_gb < 20.0,
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def host_memory():
    """Linux driver headroom with cgroup-v2 limits where exposed."""
    report = {"mem_available_bytes": None, "cgroup_current_bytes": None, "cgroup_limit_bytes": None}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                report["mem_available_bytes"] = int(line.split()[1]) * 1024
                break
    except (OSError, ValueError):
        pass
    for name, file in (("cgroup_current_bytes", "memory.current"), ("cgroup_limit_bytes", "memory.max")):
        try:
            report[name] = int((Path("/sys/fs/cgroup") / file).read_text().strip())
        except (OSError, ValueError):
            pass
    headroom = report["mem_available_bytes"]
    current, limit = report["cgroup_current_bytes"], report["cgroup_limit_bytes"]
    if current is not None and limit is not None:
        remaining = max(0, limit - current)
        headroom = remaining if headroom is None else min(headroom, remaining)
    return {**report, "visible_headroom_bytes": headroom}


def read_resume_state(path, *, max_step):
    """Validate a local or private-volume trainer snapshot before deserialization."""
    path = Path(path)
    meta_path = path.with_suffix(".sha256.json")
    if (path.is_symlink() or meta_path.is_symlink() or not path.is_file() or not meta_path.is_file()
            or not 0 < meta_path.stat().st_size <= 64 * 1024):
        raise ValueError("Invalid resume checkpoint or SHA-256 manifest")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("schema") != "vincent-v11-trainer-resume-v1" or meta.get("bytes") != path.stat().st_size:
        raise ValueError("Resume checkpoint metadata mismatch")
    actual_sha = _file_sha256(path)
    if actual_sha != meta["sha256"]:
        raise ValueError(f"Resume checkpoint SHA-256 mismatch (corrupted/tampered): {path}")

    state = torch.load(str(path), map_location="cpu", weights_only=True)
    step = state.get("global_step")
    if (state.get("schema") != meta["schema"] or type(step) is not int
            or not 0 <= step <= max_step or step != meta.get("global_step")):
        raise ValueError("Resume checkpoint step mismatch")
    return state


class _BoundedWriter:
    def __init__(self, stream, limit: int):
        self.stream = stream
        self.remaining = limit

    def write(self, data):
        if len(data) > self.remaining:
            raise ValueError("Checkpoint exceeds serialized byte cap")
        written = self.stream.write(data)
        self.remaining -= written
        return written

    def flush(self):
        self.stream.flush()


class V11UnifiedTrainer:
    """CPU-first, Databricks-GPU-ready unified trainer with atomic resumable checkpoints."""

    def __init__(
        self,
        parent_model: VincentNativeLM,
        tokenizer: VincentNeutralTokenizer,
        config: Optional[V11TrainerConfig] = None,
        *,
        teacher_dims: Optional[Mapping[str, int]] = None,
    ) -> None:
        if parent_model.config.get("source_backbone") is not None:
            raise ValueError("Model-neutral VincentNativeLM required (source_backbone=None)")
        self.config = config or V11TrainerConfig()
        self.hw = detect_hardware_profile()

        policy = self.config.device_policy
        if policy == "cpu":
            resolved_device = "cpu"
        elif policy == "cuda":
            if not self.hw.cuda_available:
                raise ValueError("CUDA device_policy requested but no GPU available")
            resolved_device = "cuda"
        elif policy == "auto":
            resolved_device = "cuda" if self.hw.cuda_available else "cpu"
        else:
            raise ValueError(f"Unsupported device_policy: {policy!r}")

        self.device_str = resolved_device
        self.device = torch.device(resolved_device)
        self.distill_cfg = V11DistillationConfig(
            **{
                **self.config.distillation.__dict__,
                "device": resolved_device,
                "use_bf16_autocast": bool(
                    resolved_device == "cuda"
                    and self.hw.bf16_supported
                    and self.config.distillation.use_bf16_autocast
                ),
            }
        )
        if resolved_device == "cpu":
            torch.set_num_threads(max(1, self.distill_cfg.num_cpu_threads))

        self.tokenizer = tokenizer
        self.teacher_dims = {str(k): int(v) for k, v in (teacher_dims or {}).items() if v and v > 0}
        self.projectors = (
            FeatureProjectorBank(parent_model.d_model, self.teacher_dims)
            if self.teacher_dims
            else None
        )
        self.aux_heads = (
            ReasoningAuxHeads(
                parent_model.d_model,
                n_ops=self.config.aux_num_ops,
                max_operands=self.config.aux_max_operands,
            )
            if self.config.use_reasoning_aux_heads
            else None
        )

        self.memory_estimate = estimate_v11_training_memory(
            parent_model,
            batch_size=self.distill_cfg.batch_size,
            seq_len=self.distill_cfg.max_seq_len,
            use_bf16=self.distill_cfg.use_bf16_autocast,
            extra_modules=(self.projectors, self.aux_heads),
            frozen_substrings=self.distill_cfg.freeze_peer_substrings,
        )
        mem_cap = float(self.config.max_memory_gb)
        if not math.isfinite(mem_cap) or mem_cap <= 0:
            raise ValueError("Invalid training memory cap")
        cap_bytes = int(mem_cap * 1024**3)
        if resolved_device == "cuda":
            free, total = torch.cuda.mem_get_info(self.device)
            cap_bytes = min(cap_bytes, int(0.9 * free), int(0.9 * total))
        headroom = host_memory()["visible_headroom_bytes"]
        if resolved_device == "cpu" and headroom is not None:
            cap_bytes = min(cap_bytes, int(0.9 * headroom))
        if self.memory_estimate["estimated_total_bytes"] > cap_bytes:
            raise MemoryError(
                f"Estimated memory {self.memory_estimate['estimated_total_gb']} GB exceeds cap {round(cap_bytes / 1024**3, 3)} GB"
            )

        self.memory_estimate["effective_cap_bytes"] = cap_bytes

        self.parent = copy.deepcopy(parent_model).to(self.device).eval().requires_grad_(False)
        self.student = copy.deepcopy(parent_model).to(self.device)
        for module in (self.projectors, self.aux_heads):
            if module is not None:
                module.to(self.device)
        groups = v10_param_groups(
            self.student,
            trunk_lr=self.distill_cfg.trunk_lr,
            bridge_lr=self.distill_cfg.bridge_lr,
            aux=self.aux_heads,
            weight_decay=self.distill_cfg.weight_decay,
            frozen_substrings=self.distill_cfg.freeze_peer_substrings,
        )
        if self.projectors is not None and list(self.projectors.parameters()):
            groups.append(
                {
                    "params": list(self.projectors.parameters()),
                    "lr": self.distill_cfg.projector_lr,
                    "weight_decay": 0.0,
                    "name": "teacher_projectors",
                }
            )
        self.optimizer = torch.optim.AdamW(groups)
        self._base_lrs = [float(g["lr"]) for g in self.optimizer.param_groups]
        self.global_step: int = 0
        self.skipped_nonfinite_steps: int = 0

    def _trainable_params(self) -> List[nn.Parameter]:
        params = [p for p in self.student.parameters() if p.requires_grad]
        if self.projectors is not None:
            params.extend(p for p in self.projectors.parameters() if p.requires_grad)
        if self.aux_heads is not None:
            params.extend(p for p in self.aux_heads.parameters() if p.requires_grad)
        return params

    def save_resume_checkpoint(self, path: Path, *, max_bytes: Optional[int] = None) -> Dict[str, Any]:
        """Atomically save resumable training state with SHA-256 verification sidecar."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "vincent-v11-trainer-resume-v1",
            "global_step": self.global_step,
            "skipped_nonfinite_steps": self.skipped_nonfinite_steps,
            "student_state": self.student.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "projector_state": (
                self.projectors.state_dict()
                if self.projectors is not None
                else None
            ),
            "aux_state": (
                self.aux_heads.state_dict()
                if self.aux_heads is not None
                else None
            ),
            "cpu_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
        }
        # Non-leading-dot prefix ensures PyTorchFileWriter zip archive name validation succeeds
        tmp_fd, tmp_name = tempfile.mkstemp(prefix="v11-resume-", suffix=".pt.tmp", dir=str(path.parent))
        os.close(tmp_fd)
        tmp_path = Path(tmp_name)
        try:
            with tmp_path.open("wb") as fh:
                torch.save(payload, _BoundedWriter(fh, max_bytes) if max_bytes is not None else fh)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

        digest = _file_sha256(path)
        meta = {
            "schema": "vincent-v11-trainer-resume-v1",
            "path": str(path),
            "global_step": self.global_step,
            "sha256": digest,
            "bytes": path.stat().st_size,
        }
        meta_path = path.with_suffix(".sha256.json")
        meta_path.write_text(json.dumps(meta, sort_keys=True, indent=2), encoding="utf-8")
        return meta

    def load_resume_checkpoint(self, path: Path) -> int:
        """Verify SHA-256 checksum and restore exact trainer + optimizer + auxiliary state."""
        state = read_resume_state(path, max_step=self.distill_cfg.steps)
        step = state["global_step"]
        for module, key in ((self.projectors, "projector_state"), (self.aux_heads, "aux_state")):
            if (module is None) != (state.get(key) is None):
                raise ValueError("Resume checkpoint module mismatch")
        self.student.load_state_dict(state["student_state"], strict=True)
        self.optimizer.load_state_dict(state["optimizer_state"])
        if self.projectors is not None and state.get("projector_state") is not None:
            self.projectors.load_state_dict(state["projector_state"], strict=True)
        if self.aux_heads is not None and state.get("aux_state") is not None:
            self.aux_heads.load_state_dict(state["aux_state"], strict=True)
        if state.get("cpu_rng_state") is not None:
            torch.set_rng_state(state["cpu_rng_state"].cpu())
        if self.device.type == "cuda" and state.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(state["cuda_rng_state"], self.device)
        self.global_step = step
        self.skipped_nonfinite_steps = int(state.get("skipped_nonfinite_steps", 0))
        return self.global_step

    def _compute_reasoning_aux_loss(
        self,
        hidden: torch.Tensor,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        if self.aux_heads is None:
            return hidden.new_zeros((), dtype=torch.float32)
        prompt_mask = (labels == -100) & (input_ids != self.tokenizer.pad_token_id)
        if not bool(prompt_mask.any()):
            return hidden.new_zeros((), dtype=torch.float32)
        out = self.aux_heads(hidden.float(), prompt_mask)
        bsz, seqlen = input_ids.shape
        op_labels = (input_ids.sum(dim=1) % self.config.aux_num_ops).long()
        operand_tags = torch.full((bsz, seqlen), -100, dtype=torch.long, device=hidden.device)
        digit_ids = {self.tokenizer.byte_offset + ord(c) for c in "0123456789"}
        for b in range(bsz):
            slot = 1
            for t in range(seqlen):
                if not bool(prompt_mask[b, t]):
                    continue
                tid = int(input_ids[b, t].item())
                if tid in digit_ids:
                    operand_tags[b, t] = min(slot, self.config.aux_max_operands)
                    slot = min(slot + 1, self.config.aux_max_operands)
                else:
                    operand_tags[b, t] = 0
        return ReasoningAuxHeads.loss(out, op_labels, operand_tags)

    def fit(
        self,
        train_examples: Sequence[DistilledExample],
        *,
        replay_examples: Sequence[DistilledExample] = (),
        heldout_examples: Sequence[DistilledExample] = (),
        resume_path: Optional[Path] = None,
        step_hook: Optional[Callable[[int, nn.Module], None]] = None,
        should_pause: Optional[Callable[[], bool]] = None,
        on_step_completed: Optional[Callable[[int], None]] = None,
    ) -> Tuple[VincentNativeLM, Dict[str, Any]]:
        if not train_examples:
            raise ValueError("train_examples cannot be empty")
        leak_audit = verify_disjoint_splits(
            train_examples, replay_examples, heldout_examples, ngram_n=self.distill_cfg.ngram_leak_n
        )

        if self.config.dry_run:
            return self.student, {
                "schema": "vincent-v11-trainer-dryrun-v1",
                "status": "DRY_RUN_PREFLIGHT_OK",
                "device": self.device_str,
                "hardware": self.hw.__dict__,
                "memory_estimate": self.memory_estimate,
                "leakage_audit": leak_audit,
                "steps_applied": 0,
                "param_groups": [
                    {"name": g["name"], "lr": g["lr"], "tensors": len(g["params"])}
                    for g in self.optimizer.param_groups
                ],
            }

        t0 = time.perf_counter()
        trainable = self._trainable_params()
        use_amp = self.distill_cfg.device == "cuda" and self.distill_cfg.use_bf16_autocast
        history: List[Dict[str, Any]] = []
        target_steps = self.distill_cfg.steps

        self.student.train()
        if self.projectors is not None:
            self.projectors.train()
        if self.aux_heads is not None:
            self.aux_heads.train()

        while self.global_step < target_steps and not (should_pause and should_pause()):
            step = self.global_step
            # A step owns its sampling stream, including steps that skip non-finite
            # updates. Restarting an invocation cannot change the next minibatch.
            rng = torch.Generator().manual_seed(self.distill_cfg.seed + step)
            lr_mult = cosine_lr(step, target_steps, warmup=self.distill_cfg.warmup_steps, floor=0.1)
            for grp, base_lr in zip(self.optimizer.param_groups, self._base_lrs):
                grp["lr"] = base_lr * lr_mult

            self.optimizer.zero_grad(set_to_none=True)
            step_metrics: Dict[str, float] = {}
            failed = False

            for _ in range(self.distill_cfg.grad_accum_steps):
                t_idx = torch.randint(0, len(train_examples), (self.distill_cfg.batch_size,), generator=rng).tolist()
                batch = _collate_distilled_batch(
                    [train_examples[i] for i in t_idx],
                    self.tokenizer.pad_token_id,
                    self.device,
                    self.teacher_dims,
                    include_kd=bool(self.distill_cfg.kd_weight),
                )

                r_out = None
                r_parent_logits = None
                r_labels = None
                if replay_examples:
                    r_cnt = min(self.distill_cfg.batch_size, len(replay_examples))
                    r_idx = torch.randint(0, len(replay_examples), (r_cnt,), generator=rng).tolist()
                    r_batch = _collate_distilled_batch(
                        [replay_examples[i] for i in r_idx],
                        self.tokenizer.pad_token_id,
                        self.device,
                        {},
                        include_kd=False,
                    )
                    r_labels = r_batch["labels"]
                    with torch.no_grad():
                        r_parent_logits = self.parent(r_batch["input_ids"])["logits"]

                try:
                    with torch.autocast(device_type=self.device_str, dtype=torch.bfloat16, enabled=use_amp):
                        s_out = self.student(batch["input_ids"], aux_loss_coef=self.distill_cfg.aux_loss_coef)
                        if r_labels is not None:
                            r_out = self.student(r_batch["input_ids"], aux_loss_coef=self.distill_cfg.aux_loss_coef)
                    loss, m = v11_distillation_loss(
                        s_out,
                        batch["labels"],
                        batch["kd_ids"],
                        batch["kd_probs"],
                        batch["kd_weights"],
                        config=self.distill_cfg,
                        teacher_features=batch["teacher_features"],
                        projectors=self.projectors,
                        replay_student_out=r_out,
                        replay_parent_logits=r_parent_logits,
                        replay_labels=r_labels,
                    )
                    aux_r = self._compute_reasoning_aux_loss(s_out["hidden"], batch["input_ids"], batch["labels"])
                    total = loss + self.config.aux_head_weight * aux_r
                    if not torch.isfinite(total).item():
                        raise FloatingPointError("Non-finite unified trainer loss")
                    m["reasoning_aux_loss"] = float(aux_r.detach())
                    m["total_loss"] = float(total.detach())
                    (total / float(self.distill_cfg.grad_accum_steps)).backward()
                except FloatingPointError:
                    failed = True
                    break

                for k, v in m.items():
                    step_metrics[k] = step_metrics.get(k, 0.0) + v / float(self.distill_cfg.grad_accum_steps)

            if step_hook is not None:
                step_hook(step, self.student)

            grads_ok = not failed and all(
                p.grad is None or torch.isfinite(p.grad).all().item() for p in trainable
            )
            if not grads_ok:
                self.optimizer.zero_grad(set_to_none=True)
                self.skipped_nonfinite_steps += 1
                self.global_step += 1
                history.append({"step": self.global_step, "skipped_nonfinite": True, **step_metrics})
                if on_step_completed is not None:
                    on_step_completed(self.global_step)
                continue

            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, self.distill_cfg.max_grad_norm).item())
            if not math.isfinite(gnorm):
                self.optimizer.zero_grad(set_to_none=True)
                self.skipped_nonfinite_steps += 1
                self.global_step += 1
                history.append({"step": self.global_step, "skipped_nonfinite": True, **step_metrics})
                if on_step_completed is not None:
                    on_step_completed(self.global_step)
                continue

            self.optimizer.step()
            self.global_step += 1
            history.append({"step": self.global_step, "skipped_nonfinite": False, "grad_norm": gnorm, **step_metrics})
            if on_step_completed is not None:
                on_step_completed(self.global_step)

            if resume_path is not None and self.config.checkpoint_every > 0 and (self.global_step % self.config.checkpoint_every == 0):
                self.save_resume_checkpoint(resume_path)

        resume_meta = self.save_resume_checkpoint(resume_path) if resume_path is not None else None
        self.student.eval()
        applied = [h for h in history if not h["skipped_nonfinite"]]
        return self.student, {
            "schema": "vincent-v11-unified-trainer-receipt-v1",
            "status": "UNIFIED_TRAINING_COMPLETED" if self.global_step == target_steps else "UNIFIED_TRAINING_PAUSED",
            "device": self.device_str,
            "hardware": self.hw.__dict__,
            "memory_estimate": self.memory_estimate,
            "leakage_audit": leak_audit,
            "global_step": self.global_step,
            "steps_applied_in_call": len(applied),
            "skipped_nonfinite_steps": self.skipped_nonfinite_steps,
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
            "initial_ce_new": applied[0]["ce_new"] if applied else None,
            "final_ce_new": applied[-1]["ce_new"] if applied else None,
            "resume_checkpoint": resume_meta,
            "quality_accepted": False,
        }
