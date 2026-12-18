"""Synthetic trading cohort audit adapted from Gemini; no training entrypoint."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import random
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from vincent.factory.contracts import require, stable_digest


_TRADING_LONG_RE = re.compile(
    r"TRADING long qty=(\d+) entry=(\d+) exit=(\d+) "
    r"fee_per_side=(\d+) funding=(\d+) net_pnl \| ANSWER:"
)
_ANSWER_RE = re.compile(r"ANSWER\s*:\s*([^\n\r]+)", flags=re.IGNORECASE)
_INT_RE = re.compile(r"-?\d+")


def normalize_trading_answer(text: str) -> str:
    s = str(text).strip()
    m = _ANSWER_RE.search(s)
    if m:
        s = m.group(1).strip()
    return re.sub(r"\s+", " ", s).strip().rstrip(".").upper()


def trading_net_pnl_oracle(prompt: str) -> Tuple[int, str]:
    """Independently compute canonical net PnL and exact arithmetic trace."""
    m = _TRADING_LONG_RE.fullmatch(prompt.strip())
    if m is None:
        raise ValueError(f"Unsupported trading prompt format: {prompt!r}")
    qty, entry, exit_px, fee_per_side, funding = (int(x) for x in m.groups())
    gross = qty * (exit_px - entry)
    fees = 2 * qty * fee_per_side
    net = gross - fees - funding
    trace = f"gross={gross} fees={fees} funding={funding} net={net}"
    return net, trace


@dataclass(frozen=True)
class TradingCohortItem:
    split: str
    item_id: str
    semantic_key: str
    seed: int
    sign_class: str  # "positive" | "negative" | "zero"
    is_ood: bool
    prompt: str
    trace: str
    answer: str

    def verify(self, prediction: str) -> bool:
        return normalize_trading_answer(prediction) == normalize_trading_answer(self.answer)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _solve_exact_zero_item(rng: random.Random, is_ood: bool) -> Tuple[int, int, int, int, int]:
    """Construct exact net_pnl == 0 with positive integer qty, entry, exit, fee, funding."""
    qty = rng.randint(6, 10) if is_ood else rng.randint(1, 5)
    fee = rng.randint(2, 5) if is_ood else rng.randint(1, 3)
    funding = rng.randint(1, 4) * qty if is_ood else 0
    # gross - 2*qty*fee - funding == 0 => qty*(exit - entry) == 2*qty*fee + funding
    delta = 2 * fee + (funding // qty)
    entry = rng.randint(120, 260) * 2 if is_ood else rng.randint(50, 120) * 2
    exit_px = entry + delta
    return qty, entry, exit_px, fee, funding


def _sample_signed_params(
    rng: random.Random, sign_class: str, is_ood: bool
) -> Tuple[int, int, int, int, int]:
    if sign_class == "zero":
        return _solve_exact_zero_item(rng, is_ood)
    for _ in range(200):
        qty = rng.randint(6, 10) if is_ood else rng.randint(1, 5)
        entry = rng.randint(120, 260) * 2 if is_ood else rng.randint(50, 120) * 2
        fee = rng.randint(2, 5) if is_ood else rng.randint(1, 3)
        funding = rng.randint(1, 8) if is_ood else rng.randint(0, 3)
        if sign_class == "positive":
            delta = rng.randint(2 * fee + 2, 2 * fee + 24)
        else:
            delta = -rng.randint(1, 20)
        exit_px = entry + delta
        if exit_px <= 0:
            continue
        net = qty * (exit_px - entry) - 2 * qty * fee - funding
        if (sign_class == "positive" and net > 0) or (sign_class == "negative" and net < 0):
            return qty, entry, exit_px, fee, funding
    raise RuntimeError(f"Failed to sample {sign_class} trading item (is_ood={is_ood})")


def build_sign_balanced_trading_cohorts(
    *,
    master_seed: int = 261901,
    train_per_sign: int = 36,
    dev_per_sign: int = 8,
    confirm_per_sign: int = 12,
    ood_per_sign: int = 8,
    retention_per_sign: int = 8,
) -> Dict[str, List[TradingCohortItem]]:
    """Build strictly disjoint, sign-balanced (pos/neg/zero) trading cohorts.

    Different random seeds do not prove historical disjointness. Cross-split semantic
    separation is verified here; historical panels require explicit exclusion.
    """
    require(all(type(n) is int and 0 < n <= 128 for n in (train_per_sign, dev_per_sign, confirm_per_sign, ood_per_sign, retention_per_sign)), "bounded cohort sizes")
    specs = [
        ("train", train_per_sign, False),
        ("dev", dev_per_sign, False),
        ("confirmation", confirm_per_sign, False),
        ("ood", ood_per_sign, True),
        ("retention", retention_per_sign, False),
    ]
    used_prompts: set[str] = set()
    used_semantics: set[str] = set()
    cohorts: Dict[str, List[TradingCohortItem]] = {}

    for split_idx, (split, per_sign, is_ood) in enumerate(specs):
        items: List[TradingCohortItem] = []
        for sign_idx, sign_class in enumerate(("positive", "negative", "zero")):
            rng = random.Random(master_seed + split_idx * 100_003 + sign_idx * 10_007)
            produced = 0
            attempts = 0
            while produced < per_sign:
                attempts += 1
                require(attempts <= per_sign * 400, f"Exhausted sampling for {split}/{sign_class}")
                qty, entry, exit_px, fee, funding = _sample_signed_params(rng, sign_class, is_ood)
                sem_key = f"{qty}:{entry}:{exit_px}:{fee}:{funding}"
                prompt = (
                    f"TRADING long qty={qty} entry={entry} exit={exit_px} "
                    f"fee_per_side={fee} funding={funding} net_pnl | ANSWER:"
                )
                if prompt in used_prompts or sem_key in used_semantics:
                    continue
                net, trace = trading_net_pnl_oracle(prompt)
                if sign_class == "positive":
                    require(net > 0, "Sign invariant violated (positive)")
                elif sign_class == "negative":
                    require(net < 0, "Sign invariant violated (negative)")
                else:
                    require(net == 0, "Sign invariant violated (zero)")
                used_prompts.add(prompt)
                used_semantics.add(sem_key)
                item_seed = master_seed + split_idx * 100_003 + sign_idx * 10_007 + attempts
                item_id = stable_digest([split, sem_key, item_seed])[:16]
                items.append(
                    TradingCohortItem(
                        split=split,
                        item_id=item_id,
                        semantic_key=sem_key,
                        seed=item_seed,
                        sign_class=sign_class,
                        is_ood=is_ood,
                        prompt=prompt,
                        trace=trace,
                        answer=str(net),
                    )
                )
                produced += 1
        cohorts[split] = items

    # Verify strict cross-split disjointness
    split_names = list(cohorts)
    for i, a in enumerate(split_names):
        sa = {x.semantic_key for x in cohorts[a]}
        pa = {x.prompt for x in cohorts[a]}
        for b in split_names[i + 1 :]:
            sb = {x.semantic_key for x in cohorts[b]}
            pb = {x.prompt for x in cohorts[b]}
            require(not (sa & sb), f"Semantic overlap between {a} and {b}")
            require(not (pa & pb), f"Prompt overlap between {a} and {b}")
    return cohorts


class BoundedAsciiCodec:
    """Lossless ASCII byte codec with explicit NO-SILENT-TRUNCATION admission support."""

    PAD_ID: int = 0
    BOS_ID: int = 1
    EOS_ID: int = 10
    VOCAB_SIZE: int = 128

    def encode_text(self, text: str) -> List[int]:
        raw = text.encode("ascii", errors="strict")
        require(all(32 <= b < 127 for b in raw), "nonprintable input")
        return list(raw)

    def decode_ids(self, ids: Sequence[int]) -> str:
        chars: List[int] = []
        for tid in ids:
            t = int(tid)
            if t == self.EOS_ID or t == self.PAD_ID:
                break
            if 32 <= t < 127:
                chars.append(t)
        return bytes(chars).decode("ascii", errors="replace").strip()

    def encode_prompt(self, prompt: str, *, max_len: Optional[int] = None, allow_truncate: bool = False) -> List[int]:
        raw = [self.BOS_ID] + self.encode_text(prompt.rstrip() + " ")
        require(not allow_truncate, "truncation forbidden")
        if max_len is not None and len(raw) > max_len:
            raise ValueError(f"Prompt length {len(raw)} exceeds max_len={max_len}")
        return raw

    def target_string(self, item: TradingCohortItem, include_trace: bool) -> str:
        return f"{item.trace} | ANSWER: {item.answer}" if include_trace else str(item.answer)

    def encode_item(
        self,
        item: TradingCohortItem,
        *,
        max_seq_len: int,
        include_trace: bool,
        allow_truncate: bool = False,
    ) -> Tuple[List[int], List[int]]:
        target_str = self.target_string(item, include_trace)
        answer_ids = self.encode_text(target_str) + [self.EOS_ID]
        require(not allow_truncate, "truncation forbidden")
        prompt_ids = self.encode_prompt(item.prompt)
        full = prompt_ids + answer_ids
        require(len(full) <= max_seq_len, "sequence overflow")
        p_len = min(len(prompt_ids), len(full))
        labels = [-100] * p_len + full[p_len:]
        require(any(v != -100 for v in labels[1:]), "Zero supervised answer tokens")
        return full, labels

    def collate(
        self,
        items: Sequence[TradingCohortItem],
        *,
        max_seq_len: int,
        include_trace: bool,
        allow_truncate: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        enc = [
            self.encode_item(it, max_seq_len=max_seq_len, include_trace=include_trace, allow_truncate=allow_truncate)
            for it in items
        ]
        width = max(len(x) for x, _ in enc)
        x = torch.full((len(enc), width), self.PAD_ID, dtype=torch.long)
        y = torch.full((len(enc), width), -100, dtype=torch.long)
        for i, (inp, lbl) in enumerate(enc):
            x[i, : len(inp)] = torch.tensor(inp, dtype=torch.long)
            y[i, : len(lbl)] = torch.tensor(lbl, dtype=torch.long)
        return x, y


def verify_trace_admission_preflight(
    cohorts: Dict[str, List[TradingCohortItem]],
    *,
    max_seq_len: int,
    max_new_tokens: int,
    include_trace: bool,
) -> Dict[str, Any]:
    """Fail-closed preflight checking oracle, truncation, EOS, labels, operands & decode budget."""
    codec = BoundedAsciiCodec()
    required_operands = ("TRADING long", "qty=", "entry=", "exit=", "fee_per_side=", "funding=", "ANSWER:")
    require(type(max_seq_len) is int and type(max_new_tokens) is int and 0 < max_new_tokens < max_seq_len <= 512, "context budget")
    require(set(cohorts) == {"train","dev","confirmation","ood","retention"} and all(cohorts.values()), "required splits")
    observed = set()
    total = 0
    max_prompt_len = 0
    max_target_len = 0
    max_full_len = 0
    failures: List[str] = []

    for split, items in cohorts.items():
        for it in items:
            total += 1
            if it.split != split or it.prompt in observed:
                failures.append(f"duplicate_or_mislabeled:{split}:{it.item_id}")
            observed.add(it.prompt)
            oracle_net, oracle_trace = trading_net_pnl_oracle(it.prompt)
            sign = "positive" if oracle_net > 0 else "negative" if oracle_net < 0 else "zero"
            if sign != it.sign_class or str(oracle_net) != it.answer or oracle_trace != it.trace:
                failures.append(f"oracle_mismatch:{split}:{it.item_id}")
            p_ids = codec.encode_prompt(it.prompt, max_len=None, allow_truncate=False)
            t_str = codec.target_string(it, include_trace)
            t_ids = codec.encode_text(t_str) + [codec.EOS_ID]
            max_prompt_len = max(max_prompt_len, len(p_ids))
            max_target_len = max(max_target_len, len(t_ids))
            max_full_len = max(max_full_len, len(p_ids) + len(t_ids))

            if len(p_ids) + len(t_ids) > max_seq_len:
                failures.append(f"train_context_overflow:{split}:{it.item_id}:{len(p_ids)+len(t_ids)}>{max_seq_len}")
            if len(t_ids) > max_new_tokens:
                failures.append(f"decode_budget_too_small:{split}:{it.item_id}:{len(t_ids)}>{max_new_tokens}")
            if len(p_ids) + max_new_tokens > max_seq_len:
                failures.append(f"decode_context_overflow:{split}:{it.item_id}:{len(p_ids)+max_new_tokens}>{max_seq_len}")

            if len(p_ids)+len(t_ids) <= max_seq_len:
                seq, labels = codec.encode_item(it,max_seq_len=max_seq_len,include_trace=include_trace)
                if seq != p_ids+t_ids or labels != [-100]*len(p_ids)+t_ids:
                    failures.append(f"mask_or_eos:{split}:{it.item_id}")
            decoded_p = codec.decode_ids(p_ids)
            for tok in required_operands:
                if tok not in decoded_p:
                    failures.append(f"operand_missing:{split}:{it.item_id}:{tok}")
            decoded_t = codec.decode_ids(t_ids)
            if normalize_trading_answer(decoded_t) != normalize_trading_answer(it.answer):
                failures.append(f"target_roundtrip_fail:{split}:{it.item_id}")

    passed = len(failures) == 0
    return {
        "admitted": passed,
        "include_trace": include_trace,
        "max_seq_len": max_seq_len,
        "max_new_tokens": max_new_tokens,
        "items_checked": total,
        "max_prompt_tokens": max_prompt_len,
        "max_target_tokens_with_eos": max_target_len,
        "max_full_train_tokens": max_full_len,
        "failure_count": len(failures),
        "sample_failures": failures[:10],
    }


