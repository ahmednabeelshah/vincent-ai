"""Unified Training Orchestration compatible with Vincent's native training stack.

Reuses Vincent's authoritative contracts:
  - `experiments.vincent_unified.mode_contract` (`Tensor`, `scope`) for canonical
    `fast`, `adaptive`, and `full` training modes.
  - `NativeUnifiedBridge` wrapping `experiments.vincent_unified.engine.Unified`
    and `experiments.vincent_unified.snapshot` (`save`/`restore`) without
    replacing canonical optimizer or checkpoint contracts.

Provides for `VincentFactoryLM` and synthetic/modular candidates:
  - Deterministic ASCII codec (`AsciiCodec`) with assistant-only `-100` label masking
  - `fast`, `adaptive`, and `full` parameter-scoping modes
  - Selective parameter training & joint neural learning
  - Continual learning with replay mixing & anchor regularization
  - Gradient & optimizer telemetry with non-finite fail-closed protection
  - Atomic SHA-256 checkpoint save, interruption, and exact bit-for-bit continuation
  - Candidate lineage tracking and experiment deduplication
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

from experiments.vincent_unified.mode_contract import Tensor as ModeTensor, scope as canonical_scope

from .compiler import VincentFactoryLM
from .contracts import (
    FACTORY_SCHEMA_VERSION,
    ResourceBudget,
    model_state_digest,
    process_memory_stats,
    require,
    stable_digest,
    tensor_state_digest,
)
from .curriculum import CurriculumTask, normalize_answer


class AsciiCodec:
    """Lossless 128-token ASCII byte codec for bounded public synthetic experiments."""

    PAD_ID: int = 0
    BOS_ID: int = 1
    EOS_ID: int = 10  # '\n'
    VOCAB_SIZE: int = 128

    def encode_text(self, text: str) -> List[int]:
        ids = [b if 1 <= b < 128 else 32 for b in text.encode("ascii", errors="replace")]
        return ids

    def decode_ids(self, ids: Sequence[int]) -> str:
        chars: List[int] = []
        for tid in ids:
            t = int(tid)
            if t == self.EOS_ID or t == self.PAD_ID:
                break
            if 32 <= t < 127:
                chars.append(t)
        return bytes(chars).decode("ascii", errors="replace").strip()

    def encode_prompt(self, prompt: str, max_len: int = 80) -> List[int]:
        raw = [self.BOS_ID] + self.encode_text(prompt.rstrip() + " ")
        if len(raw) > max_len:
            raw = raw[-max_len:]
        return raw

    def encode_task(self, task: CurriculumTask, *, max_seq_len: int = 96, include_trace: bool = False) -> Tuple[List[int], List[int]]:
        """Encode task with assistant-only (-100 masked prompt) next-token labels."""
        prompt_ids = self.encode_prompt(task.prompt, max_len=max_seq_len - 16)
        target_str = f"{task.trace} | ANSWER: {task.answer}" if include_trace else str(task.answer)
        answer_ids = self.encode_text(target_str) + [self.EOS_ID]
        full = (prompt_ids + answer_ids)[:max_seq_len]
        p_len = min(len(prompt_ids), len(full))
        labels = [-100] * p_len + full[p_len:]
        require(any(lbl != -100 for lbl in labels[1:]), "Task produced zero supervised answer tokens")
        return full, labels

    def collate(
        self,
        tasks: Sequence[CurriculumTask],
        *,
        max_seq_len: int = 96,
        include_trace: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        encoded = [self.encode_task(t, max_seq_len=max_seq_len, include_trace=include_trace) for t in tasks]
        width = max(len(x) for x, _ in encoded)
        bsz = len(encoded)
        x = torch.full((bsz, width), self.PAD_ID, dtype=torch.long)
        y = torch.full((bsz, width), -100, dtype=torch.long)
        for i, (inp, lbl) in enumerate(encoded):
            x[i, : len(inp)] = torch.tensor(inp, dtype=torch.long)
            y[i, : len(lbl)] = torch.tensor(lbl, dtype=torch.long)
        return x, y

    def make_predict_fn(
        self,
        model: VincentFactoryLM,
        *,
        max_new_tokens: int = 12,
    ) -> Callable[[str], Tuple[str, float, int]]:
        """Build a deterministic evaluator/diagnostics prediction callable."""
        codec = self

        def _predict(prompt: str) -> Tuple[str, float, int]:
            p_ids = codec.encode_prompt(prompt, max_len=model.max_seq_len - max_new_tokens)
            inp = torch.tensor([p_ids], dtype=torch.long)
            gen, confs = model.generate_greedy(inp, max_new_tokens=max_new_tokens, stop_token_id=codec.EOS_ID)
            text = codec.decode_ids(gen[0].tolist())
            mean_conf = sum(confs) / max(len(confs), 1)
            return text, float(mean_conf), int(gen.shape[1])

        return _predict


@dataclass(frozen=True)
class TrainingConfig:
    """Reproducible training configuration supporting fast/adaptive/full modes."""

    mode: str = "full"  # "fast" | "adaptive" | "full"
    selected_prefixes: Tuple[str, ...] = ("extensions.", "lm_head.")
    optimizer_name: str = "adamw"  # "adamw" | "sgd"
    lr: float = 4e-3
    weight_decay: float = 0.01
    steps: int = 40
    batch_size: int = 12
    clip_norm: float = 1.0
    seed: int = 261218
    replay_ratio: float = 0.35
    include_trace: bool = False
    anchor_weight: float = 0.0
    checkpoint_every: int = 0

    def __post_init__(self) -> None:
        require(self.mode in ("fast", "adaptive", "full"), f"Invalid training mode: {self.mode}")
        require(self.optimizer_name in ("adamw", "sgd"), f"Unsupported optimizer: {self.optimizer_name}")
        require(math.isfinite(self.lr) and self.lr > 0, "lr must be positive finite")
        require(self.steps >= 1 and self.batch_size >= 1, "steps and batch_size must be >= 1")
        require(0.0 <= self.replay_ratio <= 1.0, "replay_ratio must be in [0, 1]")
        require(math.isfinite(self.clip_norm) and self.clip_norm > 0, "clip_norm must be positive finite")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def digest(self) -> str:
        return stable_digest(self.to_dict())


@dataclass
class TrainingReceipt:
    """Durable, machine-readable record of a completed or resumed training run."""

    run_id: str
    parent_state_digest: str
    final_state_digest: str
    config_digest: str
    mode: str
    active_parameter_count: int
    total_parameter_count: int
    steps_completed: int
    resumed_from_step: int
    tokens_processed: int
    loss_history: List[float]
    grad_norm_history: List[float]
    wall_seconds: float
    peak_rss_bytes: int
    checkpoint_sha256: Optional[str] = None
    deduplicated_hit: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class FactoryCheckpointStore:
    """Atomic SHA-256-verified training checkpoints with exact RNG & optimizer continuation."""

    @staticmethod
    def save_checkpoint(
        path: Path,
        *,
        binding: str,
        step: int,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        config: TrainingConfig,
    ) -> str:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        require(not dest.exists(), f"Refusing to overwrite existing immutable checkpoint: {dest}")

        opt_state_serialized: Dict[str, Any] = {}
        name_by_id = {id(p): n for n, p in model.named_parameters()}
        for p, st in optimizer.state.items():
            if id(p) not in name_by_id:
                continue
            pname = name_by_id[id(p)]
            opt_state_serialized[pname] = {
                k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v)
                for k, v in st.items()
            }

        payload = {
            "schema": FACTORY_SCHEMA_VERSION,
            "binding": binding,
            "step": int(step),
            "config": config.to_dict(),
            "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "optimizer_state": opt_state_serialized,
            "rng_state": torch.get_rng_state().clone(),
        }

        with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=".ckpt-", delete=False) as tf:
            tmp_path = Path(tf.name)
        try:
            # File objects avoid PyTorch's archive filename restriction on hidden temp files.
            with tmp_path.open("wb") as stream:
                torch.save(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            with tmp_path.open("rb") as stream:
                sha = hashlib.file_digest(stream, "sha256").hexdigest()
            require(tmp_path.stat().st_size > 0, "Empty checkpoint")
            os.link(tmp_path, dest)
            tmp_path.unlink(missing_ok=True)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return sha

    @staticmethod
    def restore_checkpoint(
        path: Path,
        *,
        expected_sha256: str,
        expected_binding: str,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
    ) -> int:
        src = Path(path)
        require(src.is_file() and not src.is_symlink(), f"Invalid checkpoint path: {src}")
        with src.open("rb") as stream:
            actual_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        require(actual_sha == expected_sha256, "Checkpoint SHA-256 integrity mismatch")

        payload = torch.load(src, map_location="cpu", weights_only=True)
        require(payload.get("schema") == FACTORY_SCHEMA_VERSION, "Checkpoint schema mismatch")
        require(payload.get("binding") == expected_binding, "Checkpoint lineage binding mismatch")

        model.load_state_dict(payload["model_state"], strict=True)
        optimizer.state.clear()
        param_by_name = dict(model.named_parameters())
        for pname, st in payload["optimizer_state"].items():
            require(pname in param_by_name, f"Unknown parameter in optimizer checkpoint: {pname}")
            p = param_by_name[pname]
            optimizer.state[p] = {
                k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v)
                for k, v in st.items()
            }
        torch.set_rng_state(payload["rng_state"])
        return int(payload["step"])


def resolve_parameter_scope(
    model: nn.Module,
    mode: str,
    *,
    fast_prefixes: Sequence[str] = ("extensions.", "lm_head.", "final_norm."),
    adaptive_prefixes: Sequence[str] = ("extensions.", "lm_head."),
) -> Tuple[str, ...]:
    """Use Vincent's canonical `mode_contract.scope()` to resolve active parameters."""
    inv: List[ModeTensor] = []
    selected: List[str] = []
    permanent_refs = {
        id(p) for m in model.modules()
        if getattr(m, "_vincent_permanent_reference", False)
        for p in m.parameters()
    }
    for name, p in model.named_parameters():
        if id(p) in permanent_refs:
            continue
        is_fast = any(name.startswith(pref) for pref in fast_prefixes)
        inv.append(ModeTensor(name=name, size=int(p.numel()), fast=is_fast))
        if any(name.startswith(pref) for pref in adaptive_prefixes):
            selected.append(name)
    if mode == "fast" and not any(t.fast for t in inv):
        raise ValueError("No authorized fast parameter scope")
    if mode == "adaptive" and not selected:
        raise ValueError("No authorized adaptive parameter scope")
    return canonical_scope(inv, mode, selected=selected)


class UnifiedTrainingOrchestrator:
    """Resource-aware training orchestrator with interruption recovery & lineage tracking."""

    def __init__(self, budget: Optional[ResourceBudget] = None, codec: Optional[AsciiCodec] = None) -> None:
        self.budget = budget or ResourceBudget()
        self.codec = codec or AsciiCodec()
        self._completed_runs: Dict[str, TrainingReceipt] = {}

    def _make_optimizer(self, model: nn.Module, config: TrainingConfig) -> torch.optim.Optimizer:
        params = list(model.parameters())
        if config.optimizer_name == "sgd":
            return torch.optim.SGD(params, lr=config.lr, weight_decay=config.weight_decay)
        return torch.optim.AdamW(params, lr=config.lr, weight_decay=config.weight_decay, foreach=False)

    def train_candidate(
        self,
        parent_model: VincentFactoryLM,
        train_tasks: Sequence[CurriculumTask],
        config: TrainingConfig,
        *,
        replay_tasks: Sequence[CurriculumTask] = (),
        checkpoint_path: Optional[Path] = None,
        resume_from: Optional[Tuple[Path, str]] = None,
        stop_at_step: Optional[int] = None,
        allow_dedup_cache: bool = False,
    ) -> Tuple[VincentFactoryLM, TrainingReceipt]:
        """Train an isolated candidate copy within budget without mutating parent_model."""
        require(len(train_tasks) > 0, "train_tasks must be non-empty")
        require(all(t.split == "train" for t in train_tasks), "Training may ONLY consume train split tasks")
        require(all(t.split == "train" for t in replay_tasks), "Replay may ONLY consume train split tasks")
        require(config.steps <= self.budget.max_steps_per_candidate, "Requested steps exceed budget")

        parent_digest = model_state_digest(parent_model)
        data_digest = stable_digest(
            [[t.problem_id for t in train_tasks], [t.problem_id for t in replay_tasks]]
        )
        binding = stable_digest([FACTORY_SCHEMA_VERSION, parent_digest, data_digest, config.digest()])
        run_id = f"run-{binding[:12]}"

        if allow_dedup_cache and binding in self._completed_runs and resume_from is None and stop_at_step is None:
            raise ValueError("Duplicate completed experiment: recover verified candidate checkpoint instead")

        require(torch.get_num_threads() <= self.budget.max_cpu_threads, "CPU thread budget exceeded")
        candidate = copy.deepcopy(parent_model)
        active_names = set(
            resolve_parameter_scope(
                candidate,
                config.mode,
                adaptive_prefixes=config.selected_prefixes,
            )
        )
        for name, p in candidate.named_parameters():
            p.requires_grad_(name in active_names)

        active_params = [p for n, p in candidate.named_parameters() if n in active_names]
        active_count = int(sum(p.numel() for p in active_params))
        total_count = int(sum(p.numel() for p in candidate.parameters()))

        anchor_weights = (
            {n: p.detach().clone() for n, p in candidate.named_parameters() if n in active_names}
            if config.anchor_weight > 0.0
            else {}
        )

        torch.manual_seed(config.seed)
        optimizer = self._make_optimizer(candidate, config)
        start_step = 0
        if resume_from is not None:
            ckpt_file, ckpt_sha = resume_from
            start_step = FactoryCheckpointStore.restore_checkpoint(
                ckpt_file,
                expected_sha256=ckpt_sha,
                expected_binding=binding,
                model=candidate,
                optimizer=optimizer,
            )
            require(start_step <= config.steps, "Refusing to rewind checkpoint beyond target steps")

        target_step = min(config.steps, stop_at_step) if stop_at_step is not None else config.steps
        loss_history: List[float] = []
        grad_norm_history: List[float] = []
        tokens_processed = 0
        t0 = time.perf_counter()

        candidate.train()
        n_train = len(train_tasks)
        n_replay = len(replay_tasks)

        for step in range(start_step, target_step):
            if (time.perf_counter() - t0) > self.budget.max_wall_seconds:
                break
            if tokens_processed >= self.budget.max_training_tokens:
                break

            # Deterministic batch sampling bound to (config.seed, step) so resume is bit-exact
            gen = torch.Generator().manual_seed(config.seed + step * 1009)
            n_rep_batch = int(round(config.batch_size * config.replay_ratio)) if n_replay > 0 else 0
            n_main_batch = max(1, config.batch_size - n_rep_batch)

            main_idx = torch.randint(0, n_train, (n_main_batch,), generator=gen).tolist()
            batch_tasks: List[CurriculumTask] = [train_tasks[i] for i in main_idx]
            if n_rep_batch > 0:
                rep_idx = torch.randint(0, n_replay, (n_rep_batch,), generator=gen).tolist()
                batch_tasks.extend(replay_tasks[i] for i in rep_idx)

            bx, by = self.codec.collate(
                batch_tasks,
                max_seq_len=candidate.max_seq_len,
                include_trace=config.include_trace,
            )
            batch_tokens = int(bx.numel())  # count processed input positions, including padding
            if tokens_processed + batch_tokens > self.budget.max_training_tokens:
                break
            if process_memory_stats()["peak_rss_bytes"] > self.budget.max_ram_mib * (1 << 20):
                raise ValueError("RAM budget exceeded")
            tokens_processed += batch_tokens

            optimizer.zero_grad(set_to_none=True)
            out = candidate(bx, labels=by)
            loss = out["loss"]
            if anchor_weights:
                reg = loss.new_zeros(())
                for n, p in candidate.named_parameters():
                    if n in anchor_weights:
                        reg = reg + (p - anchor_weights[n]).pow(2).mean()
                loss = loss + config.anchor_weight * reg

            require(bool(torch.isfinite(loss).item()), f"Non-finite loss at step {step}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                active_params, config.clip_norm, foreach=False
            )
            require(bool(torch.isfinite(grad_norm).item()), f"Non-finite gradient norm at step {step}")
            optimizer.step()

            loss_history.append(float(loss.detach().item()))
            grad_norm_history.append(float(grad_norm.item()))

        completed_step = start_step + len(loss_history)
        require(process_memory_stats()["peak_rss_bytes"] <= self.budget.max_ram_mib * (1 << 20), "RAM budget exceeded")
        # Verify immutable parent was never touched
        require(model_state_digest(parent_model) == parent_digest, "Parent model mutated during training")

        ckpt_sha_out: Optional[str] = None
        if checkpoint_path is not None:
            ckpt_sha_out = FactoryCheckpointStore.save_checkpoint(
                checkpoint_path,
                binding=binding,
                step=completed_step,
                model=candidate,
                optimizer=optimizer,
                config=config,
            )

        candidate.eval()
        wall_s = time.perf_counter() - t0
        mem = process_memory_stats()
        receipt = TrainingReceipt(
            run_id=run_id,
            parent_state_digest=parent_digest,
            final_state_digest=model_state_digest(candidate),
            config_digest=config.digest(),
            mode=config.mode,
            active_parameter_count=active_count,
            total_parameter_count=total_count,
            steps_completed=completed_step,
            resumed_from_step=start_step,
            tokens_processed=tokens_processed,
            loss_history=loss_history,
            grad_norm_history=grad_norm_history,
            wall_seconds=round(wall_s, 5),
            peak_rss_bytes=mem["peak_rss_bytes"],
            checkpoint_sha256=ckpt_sha_out,
        )
        if stop_at_step is None and completed_step == config.steps:
            self._completed_runs[binding] = receipt
        return candidate, receipt


class NativeUnifiedBridge:
    """Thin authoritative adapter directly reusing Vincent's native `Unified` & `snapshot`."""

    @staticmethod
    def run_native_fixture_step_and_resume(
        scratch_dir: Path,
        *,
        scale: float = 0.03,
        seed: int = 261218,
        mode_sequence: Sequence[str] = ("fast", "adaptive", "full"),
    ) -> Dict[str, Any]:
        """Exercise real 27-bank/56-block VincentNativeLM via canonical Unified + snapshot."""
        from experiments.v9b_engine.workload import fixture, stress
        from experiments.vincent_unified.engine import Unified
        from experiments.vincent_unified.snapshot import restore as unified_restore, save as unified_save

        scratch_dir = Path(scratch_dir)
        scratch_dir.mkdir(parents=True, exist_ok=True)
        model, info = fixture(scale, seed=seed)
        engine = Unified(model, scratch_dir, chunk=4096)
        try:
            adaptive_names = [n for n in engine.opt.params if n not in engine.fast][:4] + ["lm_head.weight"]
            losses: List[float] = []
            for idx, mode in enumerate(mode_sequence):
                engine.switch(mode, adaptive_names if mode == "adaptive" else ())
                x, y = stress(1, 12, seed + idx)
                rep = engine.update(lambda m, _x=x, _y=y: m(_x, labels=_y)["loss"])
                losses.append(rep["loss"])

            snap_path = scratch_dir / "native_snapshot.bin"
            parent_sha = "a" * 64
            plan_sha = "b" * 64
            pin = unified_save(engine, parent_sha, plan_sha, snap_path)

            # Verify exact restoration in a fresh native Unified instance
            model2, _ = fixture(scale, seed=seed)
            engine2 = Unified(model2, scratch_dir, chunk=4096)
            try:
                restored_steps = unified_restore(engine2, parent_sha, plan_sha, snap_path, pin)
                require(restored_steps == len(mode_sequence), "Native snapshot step mismatch")
                orig_state = tensor_state_digest(engine.opt.params.items())
                rest_state = tensor_state_digest(engine2.opt.params.items())
                require(orig_state == rest_state, "Native snapshot weight restore mismatch")
            finally:
                engine2.close()
        finally:
            engine.close()

        return {
            "native_peers": info["peers"],
            "native_blocks": info["blocks"],
            "modes_exercised": list(mode_sequence),
            "losses": losses,
            "snapshot_sha256": pin,
            "exact_restore_verified": True,
        }
