"""Tiny-model trial functions for the autonomous experimenter: ``fn(config, seed) -> metrics``.

Seed controls model init and batch order; training data and the held-out evaluation set are FIXED across seeds (so
seed variance = optimisation variance, the quantity the hypotheses are about). Held-out items come from the hash-
partitioned ``gate`` split of ``skills`` and never overlap training prompts.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Dict

import torch

from vincent.training import algos, lora, recipes as R, tasks

from . import skills as S

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path(os.environ.get("VINCENT_IMPROVE_CACHE", ROOT / "runs" / "improve_cache"))
ADD = ["add_2d_nocarry", "add_2d_carry"]
SUB = ["sub_2d_noborrow", "sub_2d_borrow"]


def _acc(model, data) -> float:
    return algos.accuracy(model, data, tasks.correct, max_new=6)


def sft_add_trial(config: Dict[str, Any], seed: int) -> Dict[str, float]:
    """Train a fresh TinyLM on 2-digit addition for ``steps`` at ``lr``/``weight_decay``; metric = held-out accuracy."""
    torch.manual_seed(seed)
    m = R.fresh(seed)
    tr = R.sft(m, S.make_mix(ADD, 3000, "ptrain", "train"), steps=int(config.get("steps", 300)), lr=float(config["lr"]),
               bs=int(config.get("bs", 64)), seed=seed, weight_decay=float(config.get("weight_decay", 0.0)))
    return {"acc": _acc(m, S.make_mix(ADD, 200, "peval", "gate")), "final_loss": float(tr.history[-1]["loss"])}


def lora_base_path(steps: int = 600) -> Path:
    return CACHE / f"lora_base_add_{steps}.pt"


def ensure_lora_base(steps: int = 600) -> Path:
    """Deterministic base model (addition only), trained once and cached; LoRA trials adapt it to subtraction."""
    p = lora_base_path(steps)
    if not p.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        m = R.fresh(0)
        R.sft(m, S.make_mix(ADD, 3000, "lbase", "train"), steps=steps, lr=3e-3, seed=0)
        tmp = p.with_suffix(".tmp")
        torch.save(m.state_dict(), tmp)
        os.replace(tmp, p)
    return p


def lora_sub_trial(config: Dict[str, Any], seed: int) -> Dict[str, float]:
    """LoRA (alpha = 2r, so the update scale alpha/r is constant across ranks) on the cached addition model, trained on
    2-digit subtraction; metric = held-out subtraction accuracy (+ retained addition accuracy)."""
    m = R.fresh(0)
    m.load_state_dict(torch.load(lora_base_path(int(config.get("base_steps", 600))), weights_only=True))
    torch.manual_seed(seed)
    r = int(config["r"])
    lora.apply_lora(m, r=r, alpha=2 * r)
    R.sft(m, S.make_mix(SUB, 3000, "ltrain", "train"), steps=int(config.get("steps", 200)), lr=float(config.get("lr", 3e-3)), seed=seed)
    return {"acc": _acc(m, S.make_mix(SUB, 200, "leval", "gate")), "add_retained": _acc(m, S.make_mix(ADD, 100, "leval", "gate")),
            "trainable": float(sum(p.numel() for p in m.parameters() if p.requires_grad))}


REGISTRY = {"sft_add": sft_add_trial, "lora_sub": lora_sub_trial}


def config_hash(cfg: Dict[str, Any]) -> str:
    return hashlib.sha1(repr(sorted(cfg.items())).encode()).hexdigest()[:8]
