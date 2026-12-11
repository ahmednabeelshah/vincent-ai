"""Synthetic two-capability tasks and tiny source models for the CPU fusion prototypes.

Capability ``add`` (learned by the dense side): digit-wise modular addition of two
two-digit numbers, each answer digit ``(a_i + b_i) mod 10``: ``"M47+38=75"``. Capability ``rev`` (learned by the MoE side): reverse a 4-letter
string, ``"Rabcd|dcba"``. The two sides use *different tokenizers*: the dense side is
character-level, the MoE side merges operators with digits (``chunk_tokenizer``) or, in
the stress case, uses one token per two-digit string (``pair_tokenizer``); the same text
tokenizes differently and fusion must align through character offsets.

Scoring is teacher-forced exact match over the answer tokens, which equals greedy
decoding exact match (every answer token is the argmax given a correct prefix).
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from vincent.fusion.tokenization import VocabTokenizer, encode_batch

LETTERS = "abcdefgh"
BASE_CHARS = list("0123456789") + list(LETTERS) + list("MR+=|")
SEPARATORS = {"add": "=", "rev": "|"}


def char_tokenizer() -> VocabTokenizer:
    return VocabTokenizer(BASE_CHARS)


def chunk_tokenizer() -> VocabTokenizer:
    """Different segmentation with the same answer granularity: operator/digit merges
    (``M4``, ``+3``, ``8=``), so ``M47+38=75`` -> ``M4|7|+3|8=|7|5`` (character-level: 9 tokens)."""
    d = "0123456789"
    return VocabTokenizer(BASE_CHARS + [f"M{x}" for x in d] + [f"+{x}" for x in d] + [f"{x}=" for x in d])


def pair_tokenizer() -> VocabTokenizer:
    """Coarser segmentation (stress case): every two-digit string is one token, so the
    two answer digits form a single token the receiver must emit in one step."""
    return VocabTokenizer(BASE_CHARS + [f"{i:02d}" for i in range(100)])


def make_add(a: int, b: int) -> str:
    da, db = f"{a:02d}", f"{b:02d}"
    return f"M{da}+{db}=" + "".join(str((int(x) + int(y)) % 10) for x, y in zip(da, db))


def make_rev(s: str) -> str:
    return f"R{s}|{s[::-1]}"


def task_split(seed: int = 0, n_add_train: int = 2000, n_add_test: int = 300,
               n_rev_train: int = 2000, n_rev_test: int = 300) -> Dict[str, Dict[str, List[str]]]:
    rng = random.Random(seed)
    pairs = [(a, b) for a in range(100) for b in range(100)]
    rng.shuffle(pairs)
    add_test = [make_add(a, b) for a, b in pairs[:n_add_test]]
    add_train = [make_add(a, b) for a, b in pairs[n_add_test:n_add_test + n_add_train]]
    strs = ["".join(p) for p in _product(LETTERS, 4)]
    rng.shuffle(strs)
    rev_test = [make_rev(s) for s in strs[:n_rev_test]]
    rev_train = [make_rev(s) for s in strs[n_rev_test:n_rev_test + n_rev_train]]
    return {"add": {"train": add_train, "test": add_test}, "rev": {"train": rev_train, "test": rev_test}}


def _product(chars: str, n: int) -> List[Tuple[str, ...]]:
    import itertools
    return list(itertools.product(chars, repeat=n))


@dataclass
class TaskBatch:
    ids: torch.Tensor          # (B, T)
    ends: torch.Tensor         # (B, T) char end offsets, -1 pad
    target_mask: torch.Tensor  # (B, T-1) True where ids[:, 1:] is an answer token


def build_batch(tokenizer: VocabTokenizer, texts: Sequence[str]) -> TaskBatch:
    enc = encode_batch(tokenizer, texts)
    ans_start = torch.tensor([t.index(SEPARATORS["add"] if t[0] == "M" else SEPARATORS["rev"]) + 1 for t in texts])
    is_ans = (enc.ends > ans_start.unsqueeze(1)) & (enc.ends >= 0)
    return TaskBatch(ids=enc.ids, ends=enc.ends, target_mask=is_ans[:, 1:])


def answer_loss(logits: torch.Tensor, batch: TaskBatch, reduction: str = "mean") -> torch.Tensor:
    lg = logits[:, :-1].float()
    tgt = batch.ids[:, 1:]
    ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="none").view_as(tgt)
    m = batch.target_mask.float()
    if reduction == "per_example":
        return (ce * m).sum(1) / m.sum(1).clamp(min=1)
    return (ce * m).sum() / m.sum().clamp(min=1)


def exact_match(logits: torch.Tensor, batch: TaskBatch) -> torch.Tensor:
    pred = logits[:, :-1].argmax(-1)
    ok = (pred == batch.ids[:, 1:]) | ~batch.target_mask
    return ok.all(1).float()


def make_tiny_qwen3(vocab: int, hidden: int = 96, layers: int = 4, seed: int = 0):
    """Dense side: wider and deeper than the MoE side, mirroring the real pair's shape."""
    import transformers
    torch.manual_seed(seed)
    cfg = transformers.Qwen3Config(vocab_size=vocab, hidden_size=hidden, intermediate_size=2 * hidden,
                                   num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
                                   head_dim=hidden // 4, max_position_embeddings=64, rope_theta=1e6,
                                   tie_word_embeddings=False, attn_implementation="eager")
    return transformers.Qwen3ForCausalLM(cfg)


def make_tiny_gptoss(vocab: int, hidden: int = 64, layers: int = 2, experts: int = 8, top_k: int = 2, seed: int = 1):
    import transformers
    from vincent.gptoss.spec import tiny_config
    torch.manual_seed(seed)
    cfg = tiny_config(layers=layers, hidden=hidden, experts=experts, top_k=top_k, vocab=vocab,
                      heads=4, kv_heads=2, sliding_window=4, max_positions=64)
    return transformers.GptOssForCausalLM(cfg)


def train_lm(forward: Callable[[TaskBatch], torch.Tensor], params, tokenizer: VocabTokenizer,
             texts: Sequence[str], steps: int, lr: float = 3e-3, batch_size: int = 64, seed: int = 0,
             log_every: int = 50) -> List[Dict[str, float]]:
    """Plain AdamW training of ``forward(batch) -> logits`` on answer tokens."""
    rng = random.Random(seed)
    params = [p for p in params if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * max(0.1, 1 - s / max(1, steps)))
    log = []
    for step in range(steps):
        b = build_batch(tokenizer, rng.sample(list(texts), min(batch_size, len(texts))))
        loss = answer_loss(forward(b), b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % log_every == 0 or step == steps - 1:
            log.append({"step": step, "loss": float(loss.detach()), "grad_norm": float(gn)})
    return log


@torch.no_grad()
def evaluate(forward: Callable[[TaskBatch], torch.Tensor], tokenizer: VocabTokenizer, texts: Sequence[str],
             batch_size: int = 256) -> Dict[str, float]:
    accs, losses = [], []
    for i in range(0, len(texts), batch_size):
        b = build_batch(tokenizer, texts[i:i + batch_size])
        lg = forward(b)
        accs.append(exact_match(lg, b))
        losses.append(answer_loss(lg, b, reduction="per_example"))
    return {"accuracy": float(torch.cat(accs).mean()), "loss": float(torch.cat(losses).mean()), "n": len(texts)}
