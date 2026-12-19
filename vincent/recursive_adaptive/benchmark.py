"""Progressive Matched-Compute Benchmark Suite (Stages B & C) for Recursive & Adaptive Compute.

Evaluates 6 controlled arms on a multi-difficulty verified reasoning + trading + retention
task suite with strictly disjoint train / dev / test / OOD / retention splits:
  1. `baseline_1pass`            : standard 1-pass backbone (N updates)
  2. `baseline_compute_matched`  : standard 1-pass backbone trained for >=2.4x updates (wall-clock matched)
  3. `uniform_naive_loop`        : naive uniform shared-layer loop (no input injection, no deep sup, no halting)
  4. `trm_recursive_deep_sup`    : TRM input-injected recursive refiner + deep sup + self-distill (fixed depth=3)
  5. `adaptive_recursive_direct` : TRM/HRM input-injected refiner + calibrated ACT/confidence early exit (1..4 steps)
  6. `adaptive_recursive_trace`  : same adaptive recursive architecture trained with verified reasoning-trace supervision

Every score is generated-answer exact match verified by an independent pure-Python oracle.
Public synthetic CPU benchmark only — NOT actual 617M private-checkpoint evidence.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
import random
import resource
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .config import RecursiveAdaptiveConfig, require
from .recursive_core import RecursiveVincentAdapter


@dataclass(frozen=True)
class ReasoningTask:
    task_id: str
    semantic_id: str
    split: str
    tier: str
    family: str
    depth: int
    prompt: str
    answer: str
    trace: str

    def verify(self, prediction: str) -> bool:
        s = prediction.strip()
        if "ANS:" in s:
            s = s.rsplit("ANS:", 1)[-1].strip()
        elif "|" in s:
            s = s.rsplit("|", 1)[-1].strip()
        return s == self.answer.strip()


def _apply_op(state: int, op: str, arg: int) -> int:
    if op == "A":
        return (state + arg) % 16
    if op == "S":
        return (state - arg) % 16
    if op == "X":
        return (state ^ arg) % 16
    if op == "D":
        return (2 * state + arg) % 16
    raise ValueError(f"Unknown op: {op}")


def oracle_solve(prompt: str) -> str:
    """Independent pure-Python oracle recomputing exact ground truth directly from prompt text."""
    parts = prompt.strip().split()
    kind = parts[0]
    if kind == "STATE":
        s = int(parts[1].split("=")[1])
        idx = parts.index("OPS") + 1
        end = parts.index("|")
        for tok in parts[idx:end]:
            s = _apply_op(s, tok[0], int(tok[1:]))
        return str(s)
    if kind == "TRADE":
        kv = {p.split("=")[0]: int(p.split("=")[1]) for p in parts[1:] if "=" in p}
        gross = kv["q"] * kv["d"]
        net = gross - 2 * kv["q"] * kv["f"]
        notional = kv["q"] * kv["p"]
        code = 0 if net < 0 else (1 if (notional > kv["cap"] or net == 0) else 2)
        return f"{code}:{net}"
    if kind == "RET":
        kv = {p.split("=")[0]: int(p.split("=")[1]) for p in parts[1:] if "=" in p}
        return str((kv["k"] * kv["m"] + kv["b"]) % 16)
    raise ValueError(f"Unsupported prompt kind: {prompt!r}")


def _split_from_sid(sid: str) -> str:
    b = int(sid[:8], 16) % 100
    return "train" if b < 72 else "dev" if b < 84 else "test"


def build_benchmark_datasets(
    *,
    seed: int = 261219,
    n_train: int = 360,
    n_dev: int = 72,
    n_test: int = 120,
    n_ood: int = 48,
    n_retention_train: int = 120,
    n_retention_test: int = 48,
) -> Dict[str, List[ReasoningTask]]:
    """Build strictly semantic-disjoint datasets across Easy/Medium/Hard/OOD/Retention."""
    rng = random.Random(seed)
    ops_pool = ("A", "S", "X", "D")

    splits: Dict[str, List[ReasoningTask]] = {"train": [], "dev": [], "test": []}
    quotas = {"train": n_train, "dev": n_dev, "test": n_test}
    seen_sids: set[str] = set()

    cells = [
        ("easy", "state_chain", 1),
        ("medium", "state_chain", 2),
        ("medium", "state_chain", 3),
        ("hard", "state_chain", 4),
        ("hard", "trading_risk", 4),
    ]
    attempts = 0
    while any(len(splits[k]) < quotas[k] for k in quotas):
        attempts += 1
        require(attempts < 100_000, "Dataset generation exhausted")
        tier, family, depth = cells[attempts % len(cells)]
        if family == "state_chain":
            s0 = rng.randrange(16)
            seq = tuple((rng.choice(ops_pool), rng.randint(1, 7)) for _ in range(depth))
            sem_key = f"state|{depth}|{s0}|" + ",".join(f"{o}{a}" for o, a in seq)
            prompt = f"STATE s={s0} OPS " + " ".join(f"{o}{a}" for o, a in seq) + " | ANS:"
            cur = s0
            tr = [str(cur)]
            for o, a in seq:
                cur = _apply_op(cur, o, a)
                tr.append(str(cur))
            ans = str(cur)
            trace = ">".join(tr)
        else:
            p = rng.randint(10, 40)
            q = rng.randint(1, 5)
            f = rng.randint(1, 3)
            mode = rng.randrange(3)
            d = -rng.randint(1, 6) if mode == 0 else (2 * f if mode == 1 else rng.randint(2 * f + 1, 2 * f + 8))
            cap = rng.choice([60, 90, 120, 180])
            sem_key = f"trade|{p}|{d}|{q}|{f}|{cap}"
            prompt = f"TRADE p={p} d={d} q={q} f={f} cap={cap} | ANS:"
            ans = oracle_solve(prompt)
            trace = f"g={q*d};n={q*d-2*q*f};c={int(q*p<=cap)}"

        sid = hashlib.sha256(sem_key.encode()).hexdigest()[:16]
        if sid in seen_sids:
            continue
        sp = _split_from_sid(sid)
        if len(splits[sp]) >= quotas[sp]:
            continue
        require(oracle_solve(prompt) == ans, f"Oracle mismatch on {prompt}")
        seen_sids.add(sid)
        splits[sp].append(
            ReasoningTask(f"{sp}-{sid[:10]}", sid, sp, tier, family, depth, prompt, ans, trace)
        )

    ood: List[ReasoningTask] = []
    while len(ood) < n_ood:
        depth = 5 if len(ood) % 2 == 0 else 6
        s0 = rng.randrange(16)
        seq = tuple((rng.choice(ops_pool), rng.randint(1, 7)) for _ in range(depth))
        sem_key = f"state_ood|{depth}|{s0}|" + ",".join(f"{o}{a}" for o, a in seq)
        sid = hashlib.sha256(sem_key.encode()).hexdigest()[:16]
        if sid in seen_sids:
            continue
        prompt = f"STATE s={s0} OPS " + " ".join(f"{o}{a}" for o, a in seq) + " | ANS:"
        cur = s0
        tr = [str(cur)]
        for o, a in seq:
            cur = _apply_op(cur, o, a)
            tr.append(str(cur))
        ans = oracle_solve(prompt)
        seen_sids.add(sid)
        ood.append(ReasoningTask(f"ood-{sid[:10]}", sid, "ood", "ood", "state_chain", depth, prompt, ans, ">".join(tr)))

    ret_train: List[ReasoningTask] = []
    ret_test: List[ReasoningTask] = []
    while len(ret_train) < n_retention_train or len(ret_test) < n_retention_test:
        k = rng.randrange(16)
        m = rng.randint(1, 7)
        b = rng.randrange(16)
        sem_key = f"ret|{k}|{m}|{b}"
        sid = hashlib.sha256(sem_key.encode()).hexdigest()[:16]
        if sid in seen_sids:
            continue
        prompt = f"RET k={k} m={m} b={b} | ANS:"
        ans = oracle_solve(prompt)
        seen_sids.add(sid)
        target_bucket = "train" if (int(sid[:8], 16) % 100) < 70 else "test"
        t_obj = ReasoningTask(f"ret-{sid[:10]}", sid, "retention", "retention", "retention_rule", 1, prompt, ans, f"p={k*m}")
        if target_bucket == "train" and len(ret_train) < n_retention_train:
            ret_train.append(t_obj)
        elif target_bucket == "test" and len(ret_test) < n_retention_test:
            ret_test.append(t_obj)

    return {
        "train": splits["train"],
        "dev": splits["dev"],
        "test": splits["test"],
        "ood": ood,
        "retention_train": ret_train,
        "retention_test": ret_test,
    }


class CompactAsciiCodec:
    PAD_ID = 0
    BOS_ID = 1
    EOS_ID = 10
    VOCAB_SIZE = 128

    def encode_text(self, s: str) -> List[int]:
        return [b if 1 <= b < 128 else 32 for b in s.encode("ascii", errors="replace")]

    def decode_ids(self, ids: Sequence[int]) -> str:
        out: List[int] = []
        for t in ids:
            v = int(t)
            if v in (self.EOS_ID, self.PAD_ID):
                break
            if 32 <= v < 127:
                out.append(v)
        return bytes(out).decode("ascii", errors="replace").strip()

    def encode_prompt(self, prompt: str) -> List[int]:
        return [self.BOS_ID] + self.encode_text(prompt.rstrip() + " ")

    def target_text(self, task: ReasoningTask, include_trace: bool) -> str:
        if include_trace and task.trace:
            return f"{task.trace} | ANS: {task.answer}"
        return task.answer

    def collate(
        self, tasks: Sequence[ReasoningTask], *, max_seq_len: int = 128, include_trace: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        seqs: List[Tuple[List[int], List[int]]] = []
        for t in tasks:
            p = self.encode_prompt(t.prompt)
            a = self.encode_text(self.target_text(t, include_trace)) + [self.EOS_ID]
            full = p + a
            require(len(full) <= max_seq_len, f"Sequence {len(full)} > max_seq_len={max_seq_len}")
            lbl = [-100] * len(p) + a
            seqs.append((full, lbl))
        width = max(len(x) for x, _ in seqs)
        x = torch.full((len(seqs), width), self.PAD_ID, dtype=torch.long)
        y = torch.full((len(seqs), width), -100, dtype=torch.long)
        for i, (inp, lbl) in enumerate(seqs):
            x[i, : len(inp)] = torch.tensor(inp, dtype=torch.long)
            y[i, : len(lbl)] = torch.tensor(lbl, dtype=torch.long)
        return x, y


class _CausalBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, ffn_dim: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.n1 = nn.Parameter(torch.ones(d_model))
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.n2 = nn.Parameter(torch.ones(d_model))
        self.gate = nn.Linear(d_model, ffn_dim, bias=False)
        self.up = nn.Linear(d_model, ffn_dim, bias=False)
        self.down = nn.Linear(ffn_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        bsz, seqlen, dim = x.shape
        h = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.n1
        qkv = self.qkv(h).view(bsz, seqlen, 3, self.num_heads, self.head_dim)
        q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(attn.transpose(1, 2).contiguous().view(bsz, seqlen, dim))
        fh = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.n2
        x = x + self.down(F.silu(self.gate(fh)) * self.up(fh))
        return x, x.new_zeros(()), {}


class CompactScreeningLM(nn.Module):
    """Lightweight Vincent-contract-compatible causal LM for fast CPU Stage B/C screening."""

    def __init__(
        self,
        *,
        vocab_size: int = 128,
        d_model: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        ffn_dim: int = 128,
        max_seq_len: int = 128,
        seed: int = 261219,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.ffn_dim = ffn_dim
        self.max_seq_len = max_seq_len
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_seq_len, d_model)
        self.layers = nn.ModuleList([_CausalBlock(d_model, num_heads, ffn_dim) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        bsz, seqlen = input_ids.shape
        pos = torch.arange(seqlen, device=input_ids.device).unsqueeze(0).expand(bsz, seqlen)
        h = self.embed(input_ids) + self.pos_embed(pos)
        aux = h.new_zeros(())
        for layer in self.layers:
            h, a, _ = layer(h)
            aux = aux + a
        h = self.final_norm(h)
        logits = self.lm_head(h)
        out: Dict[str, torch.Tensor] = {"logits": logits, "hidden": h, "aux_loss": aux}
        if labels is not None:
            ce = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, self.vocab_size),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
            out["ce_loss"] = ce
            out["loss"] = ce + 0.01 * aux
        return out


def question_clustered_paired_test(
    ctrl_by_seed: Sequence[Sequence[bool]],
    cand_by_seed: Sequence[Sequence[bool]],
    *,
    resamples: int = 2048,
    rng_seed: int = 261219,
) -> Dict[str, Any]:
    s = len(ctrl_by_seed)
    n = len(ctrl_by_seed[0])
    deltas = [
        sum(int(cand_by_seed[k][j]) - int(ctrl_by_seed[k][j]) for k in range(s)) / s
        for j in range(n)
    ]
    obs = sum(deltas) / n
    rng = random.Random(rng_seed)
    boot = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    lo = boot[int(0.025 * (len(boot) - 1))]
    hi = boot[int(0.975 * (len(boot) - 1))]
    nz = [x for x in deltas if x != 0.0]
    if not nz:
        p = 1.0
    elif len(nz) <= 14:
        extreme = sum(
            abs(sum(x * sgn for x, sgn in zip(nz, signs))) >= abs(sum(nz)) - 1e-12
            for signs in itertools.product((-1, 1), repeat=len(nz))
        )
        p = extreme / (2 ** len(nz))
    else:
        extreme = sum(
            abs(sum(x * (1 if rng.getrandbits(1) else -1) for x in nz)) >= abs(sum(nz)) - 1e-12
            for _ in range(resamples)
        )
        p = (extreme + 1) / (resamples + 1)
    return {
        "question_clusters": n,
        "paired_seeds": s,
        "mean_delta": round(obs, 5),
        "ci95_low": round(lo, 5),
        "ci95_high": round(hi, 5),
        "two_sided_signflip_p": round(float(p), 6),
    }


@torch.no_grad()
def evaluate_adapter(
    adapter: RecursiveVincentAdapter,
    tasks: Sequence[ReasoningTask],
    codec: CompactAsciiCodec,
    *,
    max_new_tokens: int = 10,
) -> Dict[str, Any]:
    adapter.eval()
    t0 = time.perf_counter()
    correct: List[bool] = []
    by_tier: Dict[str, List[bool]] = {}
    steps_by_tier: Dict[str, List[float]] = {}
    all_steps: List[float] = []
    early_exits = 0
    early_exit_wrong = 0
    max_steps = adapter.config.max_steps if adapter.config.enabled else 1

    for task in tasks:
        p_ids = codec.encode_prompt(task.prompt)
        inp = torch.tensor([p_ids], dtype=torch.long)
        gen_ids, trace = adapter.generate_greedy(inp, max_new_tokens=max_new_tokens, stop_token_id=codec.EOS_ID)
        pred = codec.decode_ids(gen_ids[0].tolist())
        ok = task.verify(pred)
        correct.append(ok)
        by_tier.setdefault(task.tier, []).append(ok)

        mean_s = sum(row["mean_effective_steps"] for row in trace) / len(trace) if trace else 1.0
        all_steps.append(mean_s)
        steps_by_tier.setdefault(task.tier, []).append(mean_s)
        if adapter.config.enabled and mean_s < (max_steps - 1e-6):
            early_exits += 1
            if not ok:
                early_exit_wrong += 1

    wall_s = time.perf_counter() - t0
    em = sum(correct) / max(len(correct), 1)
    mean_steps = sum(all_steps) / max(len(all_steps), 1)
    return {
        "n": len(tasks),
        "hits": sum(correct),
        "em": round(em, 5),
        "correct_flags": correct,
        "by_tier": {k: round(sum(v) / max(len(v), 1), 5) for k, v in sorted(by_tier.items())},
        "mean_steps": round(mean_steps, 4),
        "steps_by_tier": {k: round(sum(v) / max(len(v), 1), 4) for k, v in sorted(steps_by_tier.items())},
        "early_exit_rate": round(early_exits / max(len(tasks), 1), 4),
        "false_confidence_rate": round(early_exit_wrong / max(early_exits, 1), 4) if early_exits > 0 else 0.0,
        "eval_seconds": round(wall_s, 4),
    }


def _train_steps(
    adapter: RecursiveVincentAdapter,
    *,
    main_tasks: Sequence[ReasoningTask],
    replay_tasks: Sequence[ReasoningTask],
    codec: CompactAsciiCodec,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    replay_ratio: float,
    include_trace: bool = False,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    opt = torch.optim.AdamW([p for p in adapter.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    t0 = time.perf_counter()
    losses: List[float] = []
    grad_norms: List[float] = []
    tokens_sup = 0

    adapter.train()
    for step in range(steps):
        cos_f = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * step / max(steps, 1)))
        for grp in opt.param_groups:
            grp["lr"] = lr * cos_f

        n_rep = int(round(batch_size * replay_ratio)) if replay_tasks else 0
        n_main = max(1, batch_size - n_rep)
        batch = [main_tasks[rng.randrange(len(main_tasks))] for _ in range(n_main)]
        if n_rep > 0:
            batch.extend(replay_tasks[rng.randrange(len(replay_tasks))] for _ in range(n_rep))

        bx, by = codec.collate(batch, max_seq_len=adapter.max_seq_len, include_trace=include_trace)
        tokens_sup += int((by[:, 1:] != -100).sum().item())

        opt.zero_grad(set_to_none=True)
        out = adapter(bx, labels=by)
        loss = out["loss"]
        require(bool(torch.isfinite(loss).item()), f"Non-finite loss at step {step}")
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(
            [p for p in adapter.parameters() if p.requires_grad], 1.0
        )
        require(bool(torch.isfinite(gn).item()), f"Non-finite grad norm at step {step}")
        opt.step()
        adapter.notify_weights_updated()
        losses.append(float(loss.detach().item()))
        grad_norms.append(float(gn.item()))

    return {
        "steps": steps,
        "supervised_tokens": tokens_sup,
        "train_seconds": round(time.perf_counter() - t0, 4),
        "final_loss": round(losses[-1], 5) if losses else 0.0,
        "max_grad_norm": round(max(grad_norms), 4) if grad_norms else 0.0,
    }


def run_matched_compute_study(
    *,
    seeds: Sequence[int] = (261219, 261233, 261251),
    pretrain_steps: int = 80,
    base_steps: int = 200,
    compute_matched_steps: int = 480,
    batch_size: int = 16,
    lr: float = 3e-3,
    d_model: int = 64,
    n_train: int = 360,
    n_test: int = 100,
    n_ood: int = 40,
) -> Dict[str, Any]:
    """Run Stages B & C: multi-seed matched-compute screening & replication on CPU."""
    t_all = time.perf_counter()
    codec = CompactAsciiCodec()
    data = build_benchmark_datasets(
        seed=261219, n_train=n_train, n_dev=60, n_test=n_test, n_ood=n_ood,
        n_retention_train=120, n_retention_test=40,
    )

    arm_defs: List[Tuple[str, RecursiveAdaptiveConfig, int, float, bool, int]] = [
        ("baseline_1pass", RecursiveAdaptiveConfig(enabled=False, mode="baseline", max_steps=1), base_steps, 0.30, False, 10),
        ("baseline_compute_matched", RecursiveAdaptiveConfig(enabled=False, mode="baseline", max_steps=1), compute_matched_steps, 0.30, False, 10),
        (
            "uniform_naive_loop",
            RecursiveAdaptiveConfig(
                enabled=True, mode="uniform_loop", max_steps=3, min_steps=3,
                use_input_injection=False, use_antithetic_zero_init=False,
                share_backbone_layers=True, halt_policy="none",
                deep_supervision=False, self_distill_weight=0.0, detach_between_steps=False,
            ),
            base_steps, 0.30, False, 10,
        ),
        (
            "trm_recursive_deep_sup",
            RecursiveAdaptiveConfig(
                enabled=True, mode="trm_latent", max_steps=3, min_steps=3,
                bottleneck_rank=24, use_input_injection=True, use_antithetic_zero_init=True,
                use_dual_timescale=False, halt_policy="none", deep_supervision=True,
                detach_between_steps=True, self_distill_weight=0.12,
            ),
            base_steps, 0.30, False, 10,
        ),
        (
            "adaptive_recursive_direct",
            RecursiveAdaptiveConfig(
                enabled=True, mode="adaptive_halting", max_steps=4, min_steps=1,
                inner_cycles=1, bottleneck_rank=24, use_input_injection=True,
                use_antithetic_zero_init=True, use_dual_timescale=False,
                halt_policy="hybrid_error_aware", halt_prob_threshold=0.75,
                confidence_margin_threshold=2.2, entropy_threshold=0.30,
                convergence_delta_threshold=0.12, ponder_penalty=0.015,
                deep_supervision=True, detach_between_steps=True,
                self_distill_weight=0.12, halt_calibration_weight=0.25,
            ),
            base_steps, 0.30, False, 10,
        ),
        (
            "adaptive_recursive_trace",
            RecursiveAdaptiveConfig(
                enabled=True, mode="adaptive_halting", max_steps=4, min_steps=1,
                inner_cycles=1, bottleneck_rank=24, use_input_injection=True,
                use_antithetic_zero_init=True, use_dual_timescale=False,
                halt_policy="hybrid_error_aware", halt_prob_threshold=0.75,
                confidence_margin_threshold=2.2, entropy_threshold=0.30,
                convergence_delta_threshold=0.12, ponder_penalty=0.015,
                deep_supervision=True, detach_between_steps=True,
                self_distill_weight=0.12, halt_calibration_weight=0.25,
            ),
            base_steps, 0.30, True, 36,
        ),
    ]

    parents: Dict[int, CompactScreeningLM] = {}
    base_ret_scores: Dict[int, float] = {}
    for s in seeds:
        base_m = CompactScreeningLM(d_model=d_model, num_heads=4, num_layers=2, ffn_dim=2 * d_model, max_seq_len=128, seed=int(s))
        pre_ad = RecursiveVincentAdapter(base_m, RecursiveAdaptiveConfig(enabled=False, mode="baseline", max_steps=1))
        _train_steps(
            pre_ad, main_tasks=data["retention_train"], replay_tasks=(),
            codec=codec, steps=pretrain_steps, batch_size=batch_size, lr=lr, seed=int(s) + 11, replay_ratio=0.0,
        )
        ret_ev = evaluate_adapter(pre_ad, data["retention_test"], codec)
        parents[int(s)] = base_m
        base_ret_scores[int(s)] = ret_ev["em"]

    arm_summaries: Dict[str, Any] = {}
    test_flags_by_arm: Dict[str, List[List[bool]]] = {}

    for arm_name, cfg, n_steps, rep_ratio, use_trace, max_gen in arm_defs:
        per_seed = []
        flags_rows: List[List[bool]] = []
        overhead = None

        for s in seeds:
            clone = copy.deepcopy(parents[int(s)])
            ad = RecursiveVincentAdapter(clone, cfg)
            if overhead is None:
                overhead = ad.parameter_overhead_report()
            tr_info = _train_steps(
                ad, main_tasks=data["train"], replay_tasks=data["retention_train"],
                codec=codec, steps=n_steps, batch_size=batch_size, lr=lr,
                seed=int(s) + 101, replay_ratio=rep_ratio, include_trace=use_trace,
            )
            ev_test = evaluate_adapter(ad, data["test"], codec, max_new_tokens=max_gen)
            ev_ood = evaluate_adapter(ad, data["ood"], codec, max_new_tokens=max_gen)
            ev_ret = evaluate_adapter(ad, data["retention_test"], codec, max_new_tokens=max_gen)

            flags_rows.append(ev_test["correct_flags"])
            per_seed.append({
                "seed": int(s),
                "train_seconds": tr_info["train_seconds"],
                "steps": tr_info["steps"],
                "supervised_tokens": tr_info["supervised_tokens"],
                "final_loss": tr_info["final_loss"],
                "max_grad_norm": tr_info["max_grad_norm"],
                "test_em": ev_test["em"],
                "test_by_tier": ev_test["by_tier"],
                "test_mean_steps": ev_test["mean_steps"],
                "test_steps_by_tier": ev_test["steps_by_tier"],
                "early_exit_rate": ev_test["early_exit_rate"],
                "false_confidence_rate": ev_test["false_confidence_rate"],
                "eval_seconds": ev_test["eval_seconds"],
                "ood_em": ev_ood["em"],
                "ood_mean_steps": ev_ood["mean_steps"],
                "retention_before": base_ret_scores[int(s)],
                "retention_after": ev_ret["em"],
                "retention_delta": round(ev_ret["em"] - base_ret_scores[int(s)], 5),
            })

        test_flags_by_arm[arm_name] = flags_rows
        mean_em = sum(r["test_em"] for r in per_seed) / len(per_seed)
        mean_ood = sum(r["ood_em"] for r in per_seed) / len(per_seed)
        mean_ret_d = sum(r["retention_delta"] for r in per_seed) / len(per_seed)
        mean_train_s = sum(r["train_seconds"] for r in per_seed) / len(per_seed)
        mean_eval_s = sum(r["eval_seconds"] for r in per_seed) / len(per_seed)
        mean_steps = sum(r["test_mean_steps"] for r in per_seed) / len(per_seed)
        easy_steps = sum(r["test_steps_by_tier"].get("easy", 1.0) for r in per_seed) / len(per_seed)
        hard_steps = sum(r["test_steps_by_tier"].get("hard", 1.0) for r in per_seed) / len(per_seed)
        total_p = overhead["base_trainable_params"] + overhead["adapter_trainable_params"]

        arm_summaries[arm_name] = {
            "config_digest": cfg.digest(),
            "include_trace": use_trace,
            "parameter_overhead": overhead,
            "test_em_mean": round(mean_em, 5),
            "test_em_per_seed": [r["test_em"] for r in per_seed],
            "ood_em_mean": round(mean_ood, 5),
            "retention_delta_mean": round(mean_ret_d, 5),
            "mean_train_seconds": round(mean_train_s, 4),
            "mean_eval_seconds": round(mean_eval_s, 4),
            "mean_reasoning_steps": round(mean_steps, 4),
            "easy_tier_mean_steps": round(easy_steps, 4),
            "hard_tier_mean_steps": round(hard_steps, 4),
            "adaptive_step_gap_hard_minus_easy": round(hard_steps - easy_steps, 4),
            "early_exit_rate_mean": round(sum(r["early_exit_rate"] for r in per_seed) / len(per_seed), 4),
            "false_confidence_rate_mean": round(sum(r["false_confidence_rate"] for r in per_seed) / len(per_seed), 4),
            "em_per_100k_trainable_params": round(mean_em / max(total_p / 100_000.0, 1e-6), 5),
            "em_per_train_cpu_second": round(mean_em / max(mean_train_s, 1e-6), 5),
            "per_seed": per_seed,
        }

    comparisons: List[Dict[str, Any]] = []
    ctrl = "baseline_compute_matched"
    for cand in ("uniform_naive_loop", "trm_recursive_deep_sup", "adaptive_recursive_direct", "adaptive_recursive_trace"):
        st = question_clustered_paired_test(test_flags_by_arm[ctrl], test_flags_by_arm[cand])
        paired_seed_deltas = [
            round(a - b, 5)
            for a, b in zip(arm_summaries[cand]["test_em_per_seed"], arm_summaries[ctrl]["test_em_per_seed"])
        ]
        all_seeds_positive = all(d > 0 for d in paired_seed_deltas)
        ret_ok = arm_summaries[cand]["retention_delta_mean"] >= -0.02
        qualified = bool(all_seeds_positive and st["mean_delta"] >= 0.02 and st["ci95_low"] > 0.0 and ret_ok)
        comparisons.append({
            "control": ctrl,
            "candidate": cand,
            "paired_seed_deltas": paired_seed_deltas,
            "all_seeds_improved": all_seeds_positive,
            "retention_preserved": ret_ok,
            "qualified_matched_compute": qualified,
            **st,
        })

    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return {
        "schema": "vincent-recursive-adaptive-benchmark-v1",
        "scope": "public_synthetic_cpu_screening_and_replication",
        "actual_617m_claimed": False,
        "auto_promoted": False,
        "seeds": list(seeds),
        "dataset_sizes": {k: len(v) for k, v in data.items()},
        "arms": arm_summaries,
        "matched_compute_comparisons": comparisons,
        "total_elapsed_seconds": round(time.perf_counter() - t_all, 3),
        "peak_rss_bytes": int(peak_rss),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Vincent Recursive & Adaptive Compute Benchmark")
    parser.add_argument("--seeds", default="261219,261233,261251")
    parser.add_argument("--base-steps", type=int, default=200)
    parser.add_argument("--matched-steps", type=int, default=480)
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())
    receipt = run_matched_compute_study(seeds=seeds, base_steps=args.base_steps, compute_matched_steps=args.matched_steps)
    payload = json.dumps(receipt, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print("RECURSIVE_ADAPTIVE_BENCHMARK_RECEIPT", payload, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
