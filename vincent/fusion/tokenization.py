"""Tokenizers with character offsets and cross-tokenizer alignment.

Two models with different tokenizers see the same text as different token sequences.
Fusion aligns them through character offsets: receiver token ``i`` (covering text up to
char ``end_i``) may only read donor tokens ``j`` with ``end_j <= end_i``. This keeps the
fused model causal: nothing to the right of the receiver's current token leaks in.

``VocabTokenizer`` is a deterministic greedy longest-match tokenizer used for the
small-scale CPU prototypes. ``HFTokenizerWrapper`` adapts any Hugging Face *fast*
tokenizer (``return_offsets_mapping``) to the same interface.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import torch

Offsets = List[Tuple[int, int]]


class VocabTokenizer:
    """Greedy longest-match tokenizer over an explicit vocabulary, with char offsets."""

    kind = "vocab_greedy"

    def __init__(self, vocab: Sequence[str], pad_token: str = "<pad>", unk_token: str = "<unk>"):
        specials = [pad_token, unk_token]
        seen, toks = set(), []
        for t in specials + list(vocab):
            if t not in seen:
                seen.add(t)
                toks.append(t)
        self.tokens = toks
        self.pad_token, self.unk_token = pad_token, unk_token
        self.index = {t: i for i, t in enumerate(toks)}
        self.max_len = max(len(t) for t in toks if t not in specials)

    @property
    def pad_id(self) -> int:
        return self.index[self.pad_token]

    @property
    def unk_id(self) -> int:
        return self.index[self.unk_token]

    def __len__(self) -> int:
        return len(self.tokens)

    def encode_with_offsets(self, text: str) -> Tuple[List[int], Offsets]:
        ids, offs, i = [], [], 0
        while i < len(text):
            for L in range(min(self.max_len, len(text) - i), 0, -1):
                piece = text[i:i + L]
                if piece in self.index and piece not in (self.pad_token, self.unk_token):
                    ids.append(self.index[piece])
                    offs.append((i, i + L))
                    i += L
                    break
            else:
                ids.append(self.unk_id)
                offs.append((i, i + 1))
                i += 1
        return ids, offs

    def encode(self, text: str) -> List[int]:
        return self.encode_with_offsets(text)[0]

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(self.tokens[int(i)] for i in ids if int(i) != self.pad_id)

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "tokens": self.tokens, "pad_token": self.pad_token, "unk_token": self.unk_token}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "VocabTokenizer":
        if d.get("kind") != cls.kind:
            raise ValueError(f"not a {cls.kind} tokenizer: {d.get('kind')!r}")
        return cls(d["tokens"][2:], pad_token=d["pad_token"], unk_token=d["unk_token"])

    def fingerprint(self) -> Dict[str, Any]:
        blob = json.dumps(self.to_dict(), sort_keys=True).encode()
        return {"kind": self.kind, "vocab_size": len(self), "sha256": hashlib.sha256(blob).hexdigest()}


class HFTokenizerWrapper:
    """Wraps a Hugging Face fast tokenizer to the offset interface used here."""

    kind = "hf_fast"

    def __init__(self, tok: Any):
        self.tok = tok

    @property
    def pad_id(self) -> int:
        return int(self.tok.pad_token_id if self.tok.pad_token_id is not None else 0)

    def __len__(self) -> int:
        return len(self.tok)

    def encode_with_offsets(self, text: str) -> Tuple[List[int], Offsets]:
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]

    def decode(self, ids: Sequence[int]) -> str:
        return self.tok.decode(list(ids))

    def fingerprint(self) -> Dict[str, Any]:
        vocab = json.dumps(sorted(self.tok.get_vocab().items()), sort_keys=True).encode()
        return {"kind": self.kind, "vocab_size": len(self.tok), "sha256": hashlib.sha256(vocab).hexdigest()}


def tokenizer_from_dict(d: Dict[str, Any]) -> VocabTokenizer:
    if d.get("kind") == VocabTokenizer.kind:
        return VocabTokenizer.from_dict(d)
    raise ValueError(f"cannot rebuild tokenizer of kind {d.get('kind')!r} from a manifest")


@dataclass
class EncodedBatch:
    """Right-padded ids plus per-token char end offsets (``-1`` marks padding)."""

    ids: torch.Tensor          # (B, T) long
    ends: torch.Tensor         # (B, T) long, char end offset of each token, -1 for pad
    lengths: List[int]


def encode_batch(tokenizer: Any, texts: Sequence[str]) -> EncodedBatch:
    enc = [tokenizer.encode_with_offsets(t) for t in texts]
    T = max(len(ids) for ids, _ in enc)
    ids = torch.full((len(texts), T), tokenizer.pad_id, dtype=torch.long)
    ends = torch.full((len(texts), T), -1, dtype=torch.long)
    for b, (ii, oo) in enumerate(enc):
        ids[b, :len(ii)] = torch.tensor(ii, dtype=torch.long)
        ends[b, :len(oo)] = torch.tensor([e for _, e in oo], dtype=torch.long)
    return EncodedBatch(ids=ids, ends=ends, lengths=[len(ii) for ii, _ in enc])


def causal_alignment(recv_ends: torch.Tensor, donor_ends: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Cross-tokenizer causal alignment.

    Returns ``(index, mask)``: ``index[b, i]`` is the last donor token whose char end is
    ``<= recv_ends[b, i]`` (``-1`` if none or if ``i`` is padding); ``mask[b, i, j]`` is True
    when receiver token ``i`` may attend donor token ``j``.
    """
    r = recv_ends.unsqueeze(-1)            # (B, T, 1)
    d = donor_ends.unsqueeze(1)            # (B, 1, Td)
    mask = (d >= 0) & (r >= 0) & (d <= r)
    any_ok = mask.any(-1)
    pos = torch.arange(donor_ends.shape[1]).view(1, 1, -1).expand_as(mask)
    idx = torch.where(mask, pos, torch.full_like(pos, -1)).max(-1).values
    idx = torch.where(any_ok, idx, torch.full_like(idx, -1))
    return idx, mask


def exact_boundary_pairs(recv_ends: torch.Tensor, donor_ends: torch.Tensor) -> List[Tuple[int, int, int]]:
    """``(b, i, j)`` triples where receiver token i and donor token j end at the same char.

    Used to pair hidden states for alignment analysis: both models have read exactly the
    same text prefix at these positions.
    """
    out = []
    for b in range(recv_ends.shape[0]):
        dpos = {int(e): j for j, e in enumerate(donor_ends[b].tolist()) if e >= 0}
        for i, e in enumerate(recv_ends[b].tolist()):
            if e >= 0 and e in dpos:
                out.append((b, i, dpos[e]))
    return out
