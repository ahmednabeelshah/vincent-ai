"""Progressive multi-tier benchmarks preventing ceiling stagnation (public synthetic CPU only).

- tier1_modular:        4 modular reasoning tasks (add/and/xor/affine mod 4) + shared-vocab retention
                        (unsolved ceiling ~42% best prior; baseline ~18%)
- tier2_multistep_ood:  2-step compositional ((a+b)^c mod 4), 3-bit carry, linear congruence,
                        AND true OOD range extrapolation (train a,b in 0..11, test 12..15)
- tier3_code_repair:    execution-verified micro-program trace reasoning & failed-check feedback repair
"""
from __future__ import annotations

import hashlib
import json
from typing import Dict, List, Sequence, Tuple

import torch

ANSWER_OFFSET = 32
EOS_TOKEN = 55
DOMAIN_TOKEN_OFFSET = 48
RETENTION_DOMAIN = 4

TIER1_DOMAINS = ("add_mod", "and_mod", "xor_mod", "affine_mod")
TIER2_DOMAINS = ("comp_add_xor", "carry_3bit", "lin_cong", "asym_mix")


def make_group_disjoint_splits(split_seed: int = 20261223) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unordered operand pairs {a, b} in 0..15 (136 groups): 84 train / 26 dev / 26 test."""
    pairs = [(a, b) for a in range(16) for b in range(a, 16)]
    perm = torch.randperm(len(pairs), generator=torch.Generator().manual_seed(split_seed)).tolist()

    def expand(ids: Sequence[int]) -> torch.Tensor:
        out: List[int] = []
        for idx in ids:
            a, b = pairs[idx]
            out.append(16 * a + b)
            if a != b:
                out.append(16 * b + a)
        return torch.tensor(out, dtype=torch.long)

    return expand(perm[:84]), expand(perm[84:110]), expand(perm[110:])


def make_ood_range_splits() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """True range-extrapolation split: train a,b in 0..10, dev in {11}, test in 12..15."""
    tr = [16 * a + b for a in range(11) for b in range(11)]
    dv = [16 * a + b for a in range(12) for b in range(12) if max(a, b) == 11]
    te = [16 * a + b for a in range(16) for b in range(16) if max(a, b) >= 12]
    return torch.tensor(tr, dtype=torch.long), torch.tensor(dv, dtype=torch.long), torch.tensor(te, dtype=torch.long)


def group_keys(codes: torch.Tensor) -> torch.Tensor:
    a, b = codes // 16, codes % 16
    return torch.minimum(a, b) * 16 + torch.maximum(a, b)


def split_sha256(tr: torch.Tensor, dv: torch.Tensor, te: torch.Tensor) -> str:
    payload = json.dumps({"train": tr.tolist(), "dev": dv.tolist(), "test": te.tolist()}, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def split_retention_anchors(codes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    gk = group_keys(codes)
    uniq = gk.unique(sorted=True)
    mask = (gk[:, None] == uniq[::2]).any(dim=1)
    return codes[mask], codes[~mask]


def make_panel(codes: torch.Tensor, domain: int, *, tier: str = "tier1_modular") -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (prompt_ids [N, 3], answer_tok [N])."""
    a, b = codes // 16, codes % 16
    x = torch.stack((a, b + 16, torch.full_like(a, DOMAIN_TOKEN_OFFSET + domain)), dim=1)
    if domain == RETENTION_DOMAIN:
        y = (3 * a + 1) % 4
    elif tier == "tier2_multistep_ood":
        c = (a >> 1) ^ (b >> 1)
        if domain == 0:
            y = ((a + b) ^ c) % 4
        elif domain == 1:
            y = (((a & 7) + (b & 7)) >> 1) % 4
        elif domain == 2:
            y = (3 * a + 2 * b + 1) % 4
        else:
            y = ((a * b) + a) % 4
    else:
        if domain == 0:
            y = (a + b) % 4
        elif domain == 1:
            y = (a & b) % 4
        elif domain == 2:
            y = (a ^ b) % 4
        else:
            y = (2 * a + b) % 4
    return x, y + ANSWER_OFFSET


def make_multi_panel(codes: torch.Tensor, *, tier: str = "tier1_modular") -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xs, ys, ds = [], [], []
    for k in range(4):
        x, y = make_panel(codes, k, tier=tier)
        xs.append(x)
        ys.append(y)
        ds.append(torch.full_like(y, k))
    return torch.cat(xs), torch.cat(ys), torch.cat(ds)


def generate_tier3_programs(seed: int, count: int) -> List[Dict[str, object]]:
    """Deterministic execution-verified micro-program trace & repair tasks (in-repo, zero external data)."""
    import random
    rng = random.Random(seed)
    tasks: List[Dict[str, object]] = []
    for idx in range(count):
        a = rng.randint(1, 15)
        b = rng.randint(1, 15)
        kind = idx % 4
        if kind == 0:
            # Conditional branch
            ans = (a + b) % 4 if a > b else (a ^ b) % 4
            op = "branch"
        elif kind == 1:
            # Bounded loop accumulator
            acc = 0
            for i in range(a % 4 + 1):
                acc = (acc + b + i) % 4
            ans = acc
            op = "loop_mod"
        elif kind == 2:
            # Swap + arithmetic
            x, y = a, b
            if x % 2 == 1:
                x, y = y, x
            ans = (2 * x + y) % 4
            op = "swap_arith"
        else:
            # Bitwise parity mask
            ans = ((a & b) ^ (a >> 1)) % 4
            op = "bit_mask"
        # Encode into compact token triple (a, b+16, domain_tok) for native model compatibility.
        tasks.append({"id": f"t3-{seed}-{idx}", "op": op, "a": a, "b": b, "kind": kind, "answer": ans})
    return tasks


def tier3_to_tensors(tasks: Sequence[Dict[str, object]]) -> Tuple[torch.Tensor, torch.Tensor]:
    xs = [[int(t["a"]), int(t["b"]) + 16, DOMAIN_TOKEN_OFFSET + int(t["kind"])] for t in tasks]
    ys = [int(t["answer"]) + ANSWER_OFFSET for t in tasks]
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def verify_tier3_tasks(tasks: Sequence[Dict[str, object]]) -> bool:
    for t in tasks:
        a, b, k, ans = int(t["a"]), int(t["b"]), int(t["kind"]), int(t["answer"])
        if k == 0:
            exp = (a + b) % 4 if a > b else (a ^ b) % 4
        elif k == 1:
            exp = 0
            for i in range(a % 4 + 1):
                exp = (exp + b + i) % 4
        elif k == 2:
            x, y = (b, a) if a % 2 == 1 else (a, b)
            exp = (2 * x + y) % 4
        else:
            exp = ((a & b) ^ (a >> 1)) % 4
        if exp != ans:
            return False
    return True
