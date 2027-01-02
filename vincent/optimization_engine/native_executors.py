"""Concrete PyTorch native method_runner and stack_runner for Stages C and F.

Uses the repository's existing read-only V9B checkpoint loader
(`vincent.neural_fusion.vincent_native.architecture.load_vincent_checkpoint`),
exact `BridgeFolder`, and `CompiledArtifactStore` to measure genuine native
performance, cross-entropy, accuracy, retention CE, optimizer memory, and RSS.

Zero simulated metrics: raises/returns blocked when torch, safetensors, or the
read-only checkpoint are unavailable.
"""

from __future__ import annotations

import os
import resource
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .native_runner import (
    MethodBenchmarkFn,
    StackSeedTrainFn,
    check_native_dependencies,
)


@dataclass
class NativeExecutionConfig:
    steps: int = 8
    batch_size: int = 2
    seq_len: int = 64
    eval_batches: int = 2
    lr: float = 1e-4
    retention_every: int = 3
    retention_weight: float = 0.5
    cpu_threads: int = 4
    artifact_cache_dir: Optional[str] = None
    data_source: str = "deterministic_seeded_panel"


def _peak_rss_bytes() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def _make_deterministic_batches(
    torch_mod: Any,
    *,
    vocab_size: int,
    batch_size: int,
    seq_len: int,
    n_batches: int,
    seed: int,
) -> List[Any]:
    gen = torch_mod.Generator(device="cpu").manual_seed(int(seed))
    return [
        torch_mod.randint(0, max(2, vocab_size), (batch_size, seq_len), generator=gen, dtype=torch_mod.long)
        for _ in range(max(1, n_batches))
    ]


def _extract_logits(output: Any) -> Any:
    if isinstance(output, tuple):
        return output[0]
    if isinstance(output, dict) and "logits" in output:
        return output["logits"]
    return getattr(output, "logits", output)


def _eval_panel(torch_mod: Any, model: Any, batches: List[Any], vocab_size: int) -> Tuple[float, float, float]:
    """Return (mean_ce, token_acc, tok_per_s) on held-out eval batches."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0
    t0 = time.perf_counter()
    with torch_mod.no_grad():
        for ids in batches:
            inp = ids[:, :-1]
            tgt = ids[:, 1:]
            logits = _extract_logits(model(inp))
            loss = torch_mod.nn.functional.cross_entropy(
                logits.reshape(-1, vocab_size),
                tgt.reshape(-1),
                reduction="sum",
            )
            preds = logits.argmax(dim=-1)
            total_loss += float(loss.item())
            total_correct += int((preds == tgt).sum().item())
            total_tokens += int(tgt.numel())
    elapsed = max(time.perf_counter() - t0, 1e-9)
    denom = max(1, total_tokens)
    return total_loss / denom, total_correct / denom, total_tokens / elapsed


def _int8_quantize_tensor(torch_mod: Any, t: Any) -> Tuple[Any, Any]:
    """Per-tensor symmetric INT8 compression for optimizer moment states."""
    amax = t.abs().max()
    scale = torch_mod.clamp(amax / 127.0, min=1e-12)
    q = torch_mod.clamp(torch_mod.round(t / scale), -127, 127).to(torch_mod.int8)
    return q, scale


def _step_int8_adamw(
    torch_mod: Any,
    params: List[Any],
    state: Dict[int, Dict[str, Any]],
    *,
    step_idx: int,
    lr: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
) -> int:
    """Lightweight block/tensor-quantized INT8-moment AdamW step; returns state bytes."""
    state_bytes = 0
    bc1 = 1.0 - beta1 ** step_idx
    bc2 = 1.0 - beta2 ** step_idx
    with torch_mod.no_grad():
        for p in params:
            if p.grad is None:
                continue
            g = p.grad.float()
            pid = id(p)
            if pid not in state:
                m_q, m_s = _int8_quantize_tensor(torch_mod, torch_mod.zeros_like(g))
                v_q, v_s = _int8_quantize_tensor(torch_mod, torch_mod.zeros_like(g))
                state[pid] = {"m_q": m_q, "m_s": m_s, "v_q": v_q, "v_s": v_s}
            st = state[pid]
            m = st["m_q"].float() * st["m_s"]
            v = st["v_q"].float() * st["v_s"]
            m = beta1 * m + (1.0 - beta1) * g
            v = beta2 * v + (1.0 - beta2) * (g * g)
            v = torch_mod.clamp(v, min=0.0)
            m_hat = m / bc1
            v_hat = v / bc2
            if weight_decay != 0.0:
                p.mul_(1.0 - lr * weight_decay)
            p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)
            st["m_q"], st["m_s"] = _int8_quantize_tensor(torch_mod, m)
            st["v_q"], st["v_s"] = _int8_quantize_tensor(torch_mod, v)
            state_bytes += (
                st["m_q"].numel() * st["m_q"].element_size()
                + st["v_q"].numel() * st["v_q"].element_size()
                + st["m_s"].numel() * st["m_s"].element_size()
                + st["v_s"].numel() * st["v_s"].element_size()
            )
    return state_bytes


def _estimate_adamw_state_bytes(params: List[Any]) -> int:
    return sum(int(p.numel()) * int(p.element_size()) * 2 for p in params)


def _methods_to_flags(methods: List[str]) -> Dict[str, Any]:
    s = set(methods)
    return {
        "fold_bridges": ("OPT-001" in s) or ("OPT-009" in s),
        "artifact_cache": "OPT-009" in s,
        "use_bf16": "OPT-012" in s,
        "activation_checkpoint": "OPT-016" in s,
        "grad_accum_steps": 2 if "OPT-018" in s else 1,
        "int8_optimizer": "OPT-029" in s,
        "retention_kl": "OPT-033" in s,
    }


def _execute_native_run(
    *,
    ckpt_dir: Path,
    seed: int,
    flags: Dict[str, Any],
    applied_methods: List[str],
    cfg: NativeExecutionConfig,
) -> Dict[str, Any]:
    import torch
    from vincent.neural_fusion.bridge_fold import BridgeFolder
    from vincent.neural_fusion.compiled_artifact_store import CompiledArtifactStore
    from vincent.neural_fusion.vincent_native.architecture import load_vincent_checkpoint

    torch.set_num_threads(max(1, int(cfg.cpu_threads)))
    torch.manual_seed(int(seed))

    t_load0 = time.perf_counter()
    model, _tokenizer, manifest = load_vincent_checkpoint(ckpt_dir)
    restore_s = time.perf_counter() - t_load0

    vocab_size = int(getattr(model, "vocab_size", 777))
    if hasattr(model, "config") and isinstance(model.config, dict):
        vocab_size = int(model.config.get("vocab_size", vocab_size))

    train_batches = _make_deterministic_batches(
        torch, vocab_size=vocab_size, batch_size=cfg.batch_size, seq_len=cfg.seq_len,
        n_batches=cfg.steps * max(1, int(flags["grad_accum_steps"])), seed=seed * 31 + 7,
    )
    eval_batches = _make_deterministic_batches(
        torch, vocab_size=vocab_size, batch_size=cfg.batch_size, seq_len=cfg.seq_len,
        n_batches=cfg.eval_batches, seed=seed * 31 + 101,
    )
    ret_batches = _make_deterministic_batches(
        torch, vocab_size=vocab_size, batch_size=cfg.batch_size, seq_len=cfg.seq_len,
        n_batches=cfg.eval_batches, seed=seed * 31 + 211,
    )

    # Capture frozen parent logits for retention KL anchoring before any updates.
    parent_ret_logits: List[Any] = []
    if flags["retention_kl"]:
        model.eval()
        with torch.no_grad():
            for rb in ret_batches:
                parent_ret_logits.append(_extract_logits(model(rb[:, :-1])).detach().float())

    artifact_store = None
    folder = None
    try:
        if flags["fold_bridges"]:
            if flags["artifact_cache"] and cfg.artifact_cache_dir:
                artifact_store = CompiledArtifactStore(cfg.artifact_cache_dir)
            compute_dtype = torch.bfloat16 if flags["use_bf16"] else None
            folder = BridgeFolder(
                model,
                compute_dtype=compute_dtype,
                activation_checkpoint=bool(flags["activation_checkpoint"]),
                artifact_store=artifact_store,
            )

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        total_params = sum(int(p.numel()) for p in model.parameters())
        trainable_count = sum(int(p.numel()) for p in trainable_params)

        use_int8_opt = bool(flags["int8_optimizer"])
        int8_state: Dict[int, Dict[str, Any]] = {}
        opt = None if use_int8_opt else torch.optim.AdamW(trainable_params, lr=cfg.lr)
        opt_state_bytes = 0

        model.train()
        accum = max(1, int(flags["grad_accum_steps"]))
        t_train0 = time.perf_counter()
        batch_cursor = 0
        last_loss = 0.0
        finite = True

        for step_idx in range(1, cfg.steps + 1):
            if opt is not None:
                opt.zero_grad(set_to_none=True)
            else:
                for p in trainable_params:
                    p.grad = None

            step_loss_val = 0.0
            for _ in range(accum):
                ids = train_batches[batch_cursor % len(train_batches)]
                batch_cursor += 1
                inp, tgt = ids[:, :-1], ids[:, 1:]
                logits = _extract_logits(model(inp))
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, vocab_size), tgt.reshape(-1))
                if flags["retention_kl"] and (step_idx % max(1, cfg.retention_every) == 0):
                    r_idx = (step_idx // max(1, cfg.retention_every)) % len(ret_batches)
                    r_logits = _extract_logits(model(ret_batches[r_idx][:, :-1])).float()
                    p_log_probs = torch.nn.functional.log_softmax(parent_ret_logits[r_idx], dim=-1)
                    r_log_probs = torch.nn.functional.log_softmax(r_logits, dim=-1)
                    kl = torch.nn.functional.kl_div(r_log_probs, p_log_probs.exp(), reduction="batchmean")
                    loss = loss + float(cfg.retention_weight) * kl
                (loss / accum).backward()
                step_loss_val += float(loss.item()) / accum

            if folder is not None:
                folder.unfold()

            if not torch.isfinite(torch.tensor(step_loss_val)):
                finite = False
                break
            last_loss = step_loss_val

            if use_int8_opt:
                opt_state_bytes = _step_int8_adamw(torch, trainable_params, int8_state, step_idx=step_idx, lr=cfg.lr)
            else:
                opt.step()
                opt_state_bytes = _estimate_adamw_state_bytes(trainable_params)

        train_elapsed = time.perf_counter() - t_train0
        s_per_step = train_elapsed / max(1, cfg.steps)
        eval_ce, eval_acc, eval_tok_s = _eval_panel(torch, model, eval_batches, vocab_size)
        ret_ce, ret_acc, _ = _eval_panel(torch, model, ret_batches, vocab_size)

        return {
            "actual_model": True,
            "measured": True,
            "finite": finite,
            "applied_methods": list(applied_methods),
            "flags": flags,
            "restore_s": round(restore_s, 4),
            "train_elapsed_s": round(train_elapsed, 4),
            "s_per_step": round(s_per_step, 4),
            "train_loss_last": round(last_loss, 6),
            "eval_ce": round(eval_ce, 6),
            "eval_acc": round(eval_acc, 6),
            "ret_ce": round(ret_ce, 6),
            "ret_acc": round(ret_acc, 6),
            "tok_s_eval": round(eval_tok_s, 3),
            "trainable_params": trainable_count,
            "total_params": total_params,
            "optimizer_state_bytes": opt_state_bytes,
            "peak_rss_bytes": _peak_rss_bytes(),
            "checkpoint_schema": manifest.get("schema"),
            "data_source": cfg.data_source,
        }
    finally:
        if folder is not None:
            folder.close()
        if artifact_store is not None:
            artifact_store.close()


def build_native_method_runner(cfg: Optional[NativeExecutionConfig] = None) -> MethodBenchmarkFn:
    exec_cfg = cfg or NativeExecutionConfig()

    def _run_method(method_id: str, ckpt_dir: Path, seed: int) -> Dict[str, Any]:
        flags = _methods_to_flags([method_id])
        return _execute_native_run(
            ckpt_dir=ckpt_dir,
            seed=seed,
            flags=flags,
            applied_methods=[method_id],
            cfg=exec_cfg,
        )

    return _run_method


def build_native_stack_runner(cfg: Optional[NativeExecutionConfig] = None) -> StackSeedTrainFn:
    exec_cfg = cfg or NativeExecutionConfig()

    def _run_stack(methods: List[str], ckpt_dir: Path, seed: int, is_control: bool) -> Dict[str, Any]:
        flags = _methods_to_flags([] if is_control else methods)
        return _execute_native_run(
            ckpt_dir=ckpt_dir,
            seed=seed,
            flags=flags,
            applied_methods=[] if is_control else list(methods),
            cfg=exec_cfg,
        )

    return _run_stack


def build_default_native_runners(
    cfg: Optional[NativeExecutionConfig] = None,
) -> Tuple[Optional[MethodBenchmarkFn], Optional[StackSeedTrainFn]]:
    """Return concrete native runners iff torch and safetensors are importable."""
    deps = check_native_dependencies()
    if not deps["ok"]:
        return None, None
    return build_native_method_runner(cfg), build_native_stack_runner(cfg)
