"""Unified Training Orchestration compatible with Vincent's native Unified & Journal contracts.

Supports:
- Fast, adaptive, and full parameter-scope modes reusing
  `experiments.vincent_unified.mode_contract` (`Tensor`, `scope`).
- Native bridge (`NativeUnifiedOrchestrator`) directly delegating to
  `experiments.vincent_unified.engine.Unified` and `snapshot.save`/`restore`
  so canonical optimizer and checkpoint contracts remain authoritative.
- `FactoryTrainer` + `FactoryCheckpointJournal` for `VincentFactoryLM` and
  synthetic models with exact FP32 single-tensor AdamW, continual replay mixing,
  retention protection, gradient/optimizer telemetry, atomic SHA-256 checkpoints,
  and bit-exact mid-run interruption & continuation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from time import perf_counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

from experiments.vincent_unified.mode_contract import Tensor as ModeTensor, scope as resolve_mode_scope
from .contracts import (
    FACTORY_SCHEMA_VERSION,
    ResourceBudget,
    model_state_digest,
    process_memory_stats,
    require,
    stable_digest,
    tensor_state_digest,
)
from .curriculum import CurriculumTask
from .diagnostics import PredictionRecord


class FactoryCharTokenizer:
    """Compact lossless ASCII+special character tokenizer for bounded public CPU models."""

    SPECIAL_TOKENS: Tuple[str, ...] = ("<PAD>", "<BOS>", "<EOS>", "<SEP>")

    def __init__(self) -> None:
        self.chars: Tuple[str, ...] = tuple(chr(c) for c in range(32, 127)) + ("\n", "\t")
        self.id_to_tok: List[str] = list(self.SPECIAL_TOKENS) + list(self.chars)
        self.tok_to_id: Dict[str, int] = {t: i for i, t in enumerate(self.id_to_tok)}
        self.pad_id = 0
        self.bos_id = 1
        self.eos_id = 2
        self.sep_id = 3
        self.vocab_size = len(self.id_to_tok)

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids: List[int] = [self.bos_id] if add_bos else []
        for ch in text:
            ids.append(self.tok_to_id.get(ch, self.tok_to_id[" "]))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Sequence[int], *, skip_special: bool = True) -> str:
        out: List[str] = []
        for idx in ids:
            i = int(idx)
            if i < len(self.SPECIAL_TOKENS):
                if not skip_special:
                    out.append(self.id_to_tok[i])
                continue
            if 0 <= i < len(self.id_to_tok):
                out.append(self.id_to_tok[i])
        return "".join(out)

    def encode_task(self, task: CurriculumTask, max_len: int = 96, include_trace: bool = False) -> Tuple[List[int], List[int]]:
        """Encode prompt + answer with assistant-only (-100 masked prompt) supervision."""
        prompt_ids = self.encode(task.prompt + " ", add_bos=True, add_eos=False)
        target_text = f"{task.trace} | ANSWER: {task.answer}" if include_trace and task.trace else task.answer
        ans_ids = self.encode(target_text, add_bos=False, add_eos=True)
        full = prompt_ids + ans_ids
        if len(full) > max_len:
            overflow = len(full) - max_len
            prompt_ids = prompt_ids[min(overflow, max(len(prompt_ids) - 4, 0)) :]
            full = (prompt_ids + ans_ids)[:max_len]
        labels = [-100] * len(prompt_ids) + full[len(prompt_ids) :]
        return full, labels

    def sha256(self) -> str:
        return stable_digest({"schema": "factory-char-v1", "tokens": self.id_to_tok})


def collate_tasks(
    tasks: Sequence[CurriculumTask],
    tokenizer: FactoryCharTokenizer,
    *,
    max_len: int = 96,
    include_trace: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    encoded = [tokenizer.encode_task(t, max_len=max_len, include_trace=include_trace) for t in tasks]
    width = max(len(x) for x, _ in encoded)
    bsz = len(encoded)
    x = torch.full((bsz, width), tokenizer.pad_id, dtype=torch.long)
    y = torch.full((bsz, width), -100, dtype=torch.long)
    for i, (inp, lbl) in enumerate(encoded):
        x[i, : len(inp)] = torch.tensor(inp, dtype=torch.long)
        y[i, : len(lbl)] = torch.tensor(lbl, dtype=torch.long)
    return x, y


def make_task_predictor(
    model: nn.Module,
    tokenizer: FactoryCharTokenizer,
    *,
    max_new_tokens: int = 12,
) -> Callable[[CurriculumTask], PredictionRecord]:
    """Build a deterministic greedy generated-answer predictor compatible with Evaluator & Diagnostics."""

    @torch.no_grad()
    def _predict(task: CurriculumTask) -> PredictionRecord:
        t0 = perf_counter()
        model.eval()
        prompt_ids = tokenizer.encode(task.prompt + " ", add_bos=True, add_eos=False)
        max_ctx = int(getattr(model, "max_seq_len", 96))
        if len(prompt_ids) >= max_ctx - 2:
            prompt_ids = prompt_ids[-(max_ctx - max_new_tokens - 1) :]
        cur = torch.tensor([prompt_ids], dtype=torch.long)
        generated: List[int] = []
        confs: List[float] = []
        hit_eos = False
        for _ in range(max_new_tokens):
            if cur.shape[1] >= max_ctx:
                break
            out = model(cur)
            next_logits = out["logits"][:, -1, :]
            probs = torch.softmax(next_logits, dim=-1)
            p_max, tok = probs.max(dim=-1)
            tok_id = int(tok.item())
            confs.append(float(p_max.item()))
            if tok_id == tokenizer.eos_id:
                hit_eos = True
                break
            generated.append(tok_id)
            cur = torch.cat([cur, tok.view(1, 1)], dim=1)
        pred_text = tokenizer.decode(generated, skip_special=True).strip()
        mean_conf = sum(confs) / max(len(confs), 1)
        return PredictionRecord(
            task=task,
            prediction=pred_text,
            correct=task.verify(pred_text),
            confidence=round(mean_conf, 4),
            generated_tokens=len(generated),
            latency_s=perf_counter() - t0,
            truncated=(not hit_eos and len(generated) >= max_new_tokens),
        )

    return _predict


class CanonicalAdamW:
    """Single-tensor FP32 AdamW matching Vincent's canonical StreamAdam/Adam math order."""

    def __init__(self, model: nn.Module, lr: float = 3e-3, weight_decay: float = 0.01) -> None:
        require(math.isfinite(lr) and lr > 0.0, "Positive finite lr required")
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.params: Dict[str, nn.Parameter] = dict(model.named_parameters())
        self.moments: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        self.count: Dict[str, int] = {}

    def state_dict_named(self) -> Dict[str, Dict[str, Any]]:
        return {
            name: {"m": self.moments[name][0].clone(), "v": self.moments[name][1].clone(), "step": int(self.count[name])}
            for name in self.count
        }

    def load_state_dict_named(self, state: Dict[str, Dict[str, Any]]) -> None:
        self.moments.clear()
        self.count.clear()
        for name, entry in state.items():
            if name in self.params and tuple(entry["m"].shape) == tuple(self.params[name].shape):
                self.moments[name] = (entry["m"].detach().clone(), entry["v"].detach().clone())
                self.count[name] = int(entry["step"])

    def moment_digest(self) -> str:
        items: List[Tuple[str, torch.Tensor]] = []
        for name in sorted(self.count):
            m, v = self.moments[name]
            items.append((f"m.{name}", m))
            items.append((f"v.{name}", v))
        return tensor_state_digest(items)

    @torch.no_grad()
    def step(self, active_names: Sequence[str], max_norm: float = 1.0) -> Dict[str, Any]:
        leaves = [self.params[n] for n in active_names if self.params[n].grad is not None]
        require(len(leaves) > 0, "No gradients present for active parameter scope")
        grad_norm = float(torch.nn.utils.clip_grad_norm_(leaves, max_norm, foreach=False, error_if_nonfinite=True))
        changed = 0
        for name in active_names:
            p = self.params[name]
            g = p.grad
            if g is None:
                continue
            require(torch.isfinite(g).all().item(), f"Non-finite gradient on {name}")
            step_n = self.count.get(name, 0) + 1
            if name in self.moments:
                m, v = self.moments[name]
            else:
                m, v = torch.zeros_like(p), torch.zeros_like(p)
            before = p.clone()
            p.mul_(1.0 - self.lr * self.weight_decay)
            m.lerp_(g, 1.0 - 0.9)
            v.mul_(0.999).addcmul_(g, g, value=1.0 - 0.999)
            denom = v.sqrt().div_((1.0 - 0.999 ** step_n) ** 0.5).add_(1e-8)
            p.addcdiv_(m, denom, value=-(self.lr / (1.0 - 0.9 ** step_n)))
            require(torch.isfinite(p).all().item() and torch.isfinite(m).all().item() and torch.isfinite(v).all().item(),
                    f"Non-finite optimizer update on {name}")
            self.moments[name] = (m, v)
            self.count[name] = step_n
            if not torch.equal(before, p):
                changed += 1
            p.grad = None
        return {"grad_norm": grad_norm, "changed_tensors": changed}


@dataclass(frozen=True)
class TrainingConfig:
    mode: str = "full"  # "fast" | "adaptive" | "full"
    selected_params: Tuple[str, ...] = ()
    lr: float = 3e-3
    weight_decay: float = 0.01
    steps: int = 80
    batch_size: int = 8
    max_seq_len: int = 96
    max_grad_norm: float = 1.0
    replay_ratio: float = 0.35
    retention_l2_coef: float = 0.0
    include_trace: bool = False
    seed: int = 261218
    checkpoint_interval: int = 20

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def digest(self) -> str:
        return stable_digest(self.to_dict())


class FactoryCheckpointJournal:
    """Atomic, SHA-256-verified checkpoint journal for exact mid-run continuation."""

    def __init__(self, directory: Path, run_identity: str) -> None:
        self.directory = Path(directory)
        self.run_identity = run_identity
        self.directory.mkdir(parents=True, exist_ok=True)

    def _ckpt_path(self, step: int) -> Path:
        return self.directory / f"step-{step:06d}.pt"

    def _meta_path(self, step: int) -> Path:
        return self.directory / f"step-{step:06d}.json"

    def save(
        self,
        *,
        step: int,
        model: nn.Module,
        optimizer: CanonicalAdamW,
        losses: Sequence[float],
        tokens_seen: int,
    ) -> Dict[str, Any]:
        payload = {
            "schema": FACTORY_SCHEMA_VERSION,
            "run_identity": self.run_identity,
            "step": int(step),
            "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "optimizer_state": optimizer.state_dict_named(),
            "rng_state": torch.get_rng_state().clone(),
            "losses": list(losses),
            "tokens_seen": int(tokens_seen),
        }
        ckpt_file = self._ckpt_path(step)
        meta_file = self._meta_path(step)
        with tempfile.NamedTemporaryFile(dir=self.directory, delete=False, suffix=".tmp") as tmp:
            tmp_path = Path(tmp.name)
        try:
            torch.save(payload, tmp_path)
            raw = tmp_path.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            os.replace(tmp_path, ckpt_file)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

        meta = {
            "schema": FACTORY_SCHEMA_VERSION,
            "run_identity": self.run_identity,
            "step": int(step),
            "file": ckpt_file.name,
            "bytes": int(ckpt_file.stat().st_size),
            "sha256": sha,
            "model_digest": model_state_digest(model),
            "moment_digest": optimizer.moment_digest(),
            "tokens_seen": int(tokens_seen),
        }
        meta_file.write_text(json.dumps(meta, sort_keys=True, indent=2), encoding="utf-8")
        return meta

    def latest_step(self) -> Optional[int]:
        steps = []
        for p in self.directory.glob("step-*.json"):
            try:
                steps.append(int(p.stem.split("-")[1]))
            except (IndexError, ValueError):
                continue
        return max(steps) if steps else None

    def restore_latest(self, model: nn.Module, optimizer: CanonicalAdamW) -> Optional[Dict[str, Any]]:
        step = self.latest_step()
        if step is None:
            return None
        meta = json.loads(self._meta_path(step).read_text(encoding="utf-8"))
        require(meta["run_identity"] == self.run_identity, "Checkpoint run_identity mismatch")
        ckpt_file = self.directory / meta["file"]
        actual_sha = hashlib.sha256(ckpt_file.read_bytes()).hexdigest()
        require(actual_sha == meta["sha256"], "Checkpoint payload SHA-256 corruption detected")

        payload = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        require(payload["run_identity"] == self.run_identity and int(payload["step"]) == step, "Payload lineage mismatch")
        model.load_state_dict(payload["model_state"], strict=True)
        optimizer.load_state_dict_named(payload["optimizer_state"])
        torch.set_rng_state(payload["rng_state"])
        require(model_state_digest(model) == meta["model_digest"], "Restored model digest mismatch")
        require(optimizer.moment_digest() == meta["moment_digest"], "Restored optimizer moment digest mismatch")
        return {
            "restored_step": step,
            "losses": list(payload["losses"]),
            "tokens_seen": int(payload["tokens_seen"]),
            "meta": meta,
        }


class FactoryTrainer:
    """Unified CPU trainer with mode contract, replay protection, and exact checkpoint recovery."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: FactoryCharTokenizer,
        config: TrainingConfig,
        *,
        budget: Optional[ResourceBudget] = None,
        fast_param_names: Optional[Sequence[str]] = None,
        initial_optimizer_state: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.budget = budget or ResourceBudget()
        self.fast_names = frozenset(fast_param_names) if fast_param_names is not None else frozenset(
            n for n, _ in model.named_parameters() if n.startswith(("extensions.", "lm_head."))
        )
        if not self.fast_names:
            self.fast_names = frozenset(dict(model.named_parameters()))
        self.optimizer = CanonicalAdamW(model, lr=config.lr, weight_decay=config.weight_decay)
        if initial_optimizer_state:
            self.optimizer.load_state_dict_named(initial_optimizer_state)
        self.active_names: Tuple[str, ...] = self.switch_mode(config.mode, config.selected_params)
        self._anchor_weights: Optional[Dict[str, torch.Tensor]] = None
        if config.retention_l2_coef > 0.0:
            self._anchor_weights = {n: p.detach().clone() for n, p in model.named_parameters() if n in self.active_names}

    def switch_mode(self, mode: str, selected: Sequence[str] = ()) -> Tuple[str, ...]:
        inv = [ModeTensor(n, p.numel(), n in self.fast_names) for n, p in self.model.named_parameters()]
        active = resolve_mode_scope(inv, mode, selected)
        active_set = set(active)
        for n, p in self.model.named_parameters():
            p.requires_grad_(n in active_set)
        self.active_names = active
        return active

    def train(
        self,
        train_tasks: Sequence[CurriculumTask],
        *,
        replay_tasks: Sequence[CurriculumTask] = (),
        journal: Optional[FactoryCheckpointJournal] = None,
        stop_after_step: Optional[int] = None,
        early_reject_loss: float = 50.0,
    ) -> Dict[str, Any]:
        """Run bounded deterministic training with optional checkpoint resume & early rejection."""
        require(len(train_tasks) > 0, "train_tasks must be non-empty")
        require(all(t.split == "train" for t in train_tasks), "Refusing non-train tasks in training")
        require(all(t.split == "train" for t in replay_tasks), "Refusing non-train replay tasks")

        t0 = perf_counter()
        torch.manual_seed(self.config.seed)
        losses: List[float] = []
        grad_norms: List[float] = []
        tokens_seen = 0
        start_step = 0
        resumed_from: Optional[int] = None

        if journal is not None:
            restored = journal.restore_latest(self.model, self.optimizer)
            if restored is not None:
                start_step = int(restored["restored_step"])
                resumed_from = start_step
                losses = list(restored["losses"])
                tokens_seen = int(restored["tokens_seen"])

        target_steps = min(self.config.steps, self.budget.max_steps_per_candidate)
        if stop_after_step is not None:
            target_steps = min(target_steps, stop_after_step)

        early_rejected = False
        early_reject_reason: Optional[str] = None
        bsz = min(self.config.batch_size, len(train_tasks) + len(replay_tasks))
        n_replay = min(len(replay_tasks), int(round(bsz * self.config.replay_ratio))) if replay_tasks else 0
        n_main = max(1, bsz - n_replay)

        self.model.train()
        for step in range(start_step, target_steps):
            if perf_counter() - t0 > self.budget.max_wall_seconds:
                early_rejected = True
                early_reject_reason = "wall_time_budget_exceeded"
                break
            if tokens_seen >= self.budget.max_training_tokens:
                early_rejected = True
                early_reject_reason = "token_budget_exceeded"
                break

            # Deterministic batch selection bound only to step index & seed
            batch: List[CurriculumTask] = []
            for j in range(n_main):
                batch.append(train_tasks[(step * n_main + j) % len(train_tasks)])
            for j in range(n_replay):
                batch.append(replay_tasks[(step * n_replay + j) % len(replay_tasks)])

            x, y = collate_tasks(
                batch,
                self.tokenizer,
                max_len=self.config.max_seq_len,
                include_trace=self.config.include_trace,
            )
            tokens_seen += int((y[:, 1:] != -100).sum().item())

            self.model.zero_grad(set_to_none=True)
            out = self.model(x, labels=y)
            loss = out["loss"]
            if self._anchor_weights and self.config.retention_l2_coef > 0.0:
                reg = loss.new_zeros(())
                for n, anchor in self._anchor_weights.items():
                    reg = reg + (self.optimizer.params[n] - anchor).pow(2).mean()
                loss = loss + self.config.retention_l2_coef * reg

            loss_val = float(loss.detach().item())
            if not math.isfinite(loss_val) or loss_val > early_reject_loss:
                early_rejected = True
                early_reject_reason = f"loss_diverged:{loss_val}"
                break

            loss.backward()
            step_stats = self.optimizer.step(self.active_names, max_norm=self.config.max_grad_norm)
            losses.append(round(loss_val, 6))
            grad_norms.append(round(step_stats["grad_norm"], 6))

            completed = step + 1
            if journal is not None and (completed % self.config.checkpoint_interval == 0 or completed == target_steps):
                journal.save(
                    step=completed,
                    model=self.model,
                    optimizer=self.optimizer,
                    losses=losses,
                    tokens_seen=tokens_seen,
                )

        elapsed_s = perf_counter() - t0
        mem = process_memory_stats()
        return {
            "mode": self.config.mode,
            "active_tensor_count": len(self.active_names),
            "completed_steps": len(losses),
            "resumed_from_step": resumed_from,
            "early_rejected": early_rejected,
            "early_reject_reason": early_reject_reason,
            "initial_loss": losses[0] if losses else None,
            "final_loss": losses[-1] if losses else None,
            "losses": losses,
            "mean_grad_norm": round(sum(grad_norms) / max(len(grad_norms), 1), 6),
            "tokens_seen": int(tokens_seen),
            "wall_seconds": round(elapsed_s, 4),
            "peak_rss_mib": round(mem["peak_rss_bytes"] / (1 << 20), 2),
            "final_model_digest": model_state_digest(self.model),
            "final_moment_digest": self.optimizer.moment_digest(),
            "optimizer_clocks": dict(self.optimizer.count),
        }


class NativeUnifiedOrchestrator:
    """Direct adapter to Vincent's canonical Unified engine + atomic snapshot contract."""

    def __init__(self, native_model: nn.Module, scratch_dir: Path, *, lr: float = 3e-4, chunk: int = 4096) -> None:
        from experiments.vincent_unified.engine import Unified

        self.scratch_dir = Path(scratch_dir)
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        self.engine = Unified(native_model, self.scratch_dir, lr=lr, chunk=chunk)

    def switch(self, mode: str, selected: Sequence[str] = ()) -> None:
        self.engine.switch(mode, selected)

    def expand_residual(self, rank: int) -> None:
        self.engine.expand(rank)

    def step(self, objective: Callable[[nn.Module], torch.Tensor]) -> Dict[str, Any]:
        return self.engine.update(objective)

    def save_snapshot(self, parent_sha: str, plan_sha: str, dest: Path) -> str:
        from experiments.vincent_unified.snapshot import save

        return save(self.engine, parent_sha, plan_sha, dest)

    def restore_snapshot(self, parent_sha: str, plan_sha: str, src: Path, expected_sha: str) -> int:
        from experiments.vincent_unified.snapshot import restore

        return restore(self.engine, parent_sha, plan_sha, src, expected_sha)

    def close(self) -> None:
        self.engine.close()
