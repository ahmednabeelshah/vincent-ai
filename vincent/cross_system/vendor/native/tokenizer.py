# Vendored actual implementation. Source: vincent/neural_fusion/vincent_native/tokenizer.py @ research/vincent-unified-native-20261219 (11b6371320d340593e0b06bd3ea1bd15edc9ce4b).
# Original SHA-256: 3c908d33a4abd3adfe7e1b08f590d01748d7ab042c1dc2f5e9b54252beb943de. Import rewrites: none.
"""Model-neutral Vincent byte-level BPE tokenizer and embedding-space alignment.

No source model tokenizer is adopted as a backbone. Trains natively on staged
corpora with guaranteed lossless UTF-8 round-trip, exact assistant-only loss
masking (-100), and orthogonal Procrustes vocabulary-subspace alignment.
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SPECIAL_TOKENS: Tuple[str, ...] = (
    "<|vincent_pad|>",
    "<|vincent_bos|>",
    "<|vincent_eos|>",
    "<|vincent_system|>",
    "<|vincent_user|>",
    "<|vincent_assistant|>",
    "<|vincent_end|>",
    "<|vincent_think|>",
    "<|vincent_end_think|>",
)

PRETOKEN_RE = re.compile(r"\s+|[A-Za-z0-9_]+|[^\sA-Za-z0-9_]+")


class VincentNeutralTokenizer:
    """Lossless byte-level BPE tokenizer owned natively by Vincent."""

    def __init__(
        self,
        merges: Sequence[Tuple[int, int]],
        special_tokens: Sequence[str] = SPECIAL_TOKENS,
    ) -> None:
        self.special_tokens: List[str] = list(special_tokens)
        self.special_to_id: Dict[str, int] = {tok: i for i, tok in enumerate(self.special_tokens)}
        self.byte_offset: int = len(self.special_tokens)
        self.merges: List[Tuple[int, int]] = [(int(a), int(b)) for a, b in merges]
        self.merge_to_id: Dict[Tuple[int, int], int] = {
            pair: self.byte_offset + 256 + idx for idx, pair in enumerate(self.merges)
        }
        self.id_to_bytes: Dict[int, bytes] = {
            self.byte_offset + b: bytes([b]) for b in range(256)
        }
        for pair, tid in self.merge_to_id.items():
            self.id_to_bytes[tid] = self.id_to_bytes[pair[0]] + self.id_to_bytes[pair[1]]
        self.id_to_special: Dict[int, str] = {i: tok for i, tok in enumerate(self.special_tokens)}
        self.vocab_size: int = self.byte_offset + 256 + len(self.merges)
        self._chunk_cache: Dict[bytes, Tuple[int, ...]] = {}
        self._special_re = re.compile(
            "(" + "|".join(re.escape(s) for s in self.special_tokens) + ")"
        )

    @property
    def pad_token_id(self) -> int:
        return self.special_to_id["<|vincent_pad|>"]

    @property
    def bos_token_id(self) -> int:
        return self.special_to_id["<|vincent_bos|>"]

    @property
    def eos_token_id(self) -> int:
        return self.special_to_id["<|vincent_eos|>"]

    @classmethod
    def train(
        cls,
        texts: Sequence[str],
        *,
        num_merges: int = 1024,
        max_word_types: int = 12000,
        min_pair_freq: int = 2,
    ) -> "VincentNeutralTokenizer":
        if not texts:
            raise ValueError("Cannot train VincentNeutralTokenizer on empty corpus")
        if num_merges < 0:
            raise ValueError("num_merges must be non-negative")

        byte_offset = len(SPECIAL_TOKENS)
        word_counts: collections.Counter[Tuple[int, ...]] = collections.Counter()
        for text in texts:
            for chunk in PRETOKEN_RE.findall(text):
                raw = chunk.encode("utf-8")
                if raw:
                    word_counts[tuple(byte_offset + b for b in raw)] += 1

        top_words = word_counts.most_common(max_word_types)
        words: List[List[int]] = [list(w) for w, _ in top_words]
        freqs: List[int] = [c for _, c in top_words]

        pair_counts: collections.Counter[Tuple[int, int]] = collections.Counter()
        pair_to_words: Dict[Tuple[int, int], set[int]] = collections.defaultdict(set)
        for idx, seq in enumerate(words):
            f = freqs[idx]
            for j in range(len(seq) - 1):
                p = (seq[j], seq[j + 1])
                pair_counts[p] += f
                pair_to_words[p].add(idx)

        merges: List[Tuple[int, int]] = []
        next_id = byte_offset + 256

        for _ in range(num_merges):
            best_pair: Optional[Tuple[int, int]] = None
            best_freq = min_pair_freq - 1
            for pair, cnt in pair_counts.items():
                if cnt > best_freq or (cnt == best_freq and best_pair is not None and pair < best_pair):
                    best_freq = cnt
                    best_pair = pair
            if best_pair is None or best_freq < min_pair_freq:
                break

            merges.append(best_pair)
            a, b = best_pair
            affected = list(pair_to_words.pop(best_pair, ()))
            pair_counts.pop(best_pair, None)

            for w_idx in affected:
                seq = words[w_idx]
                if len(seq) < 2:
                    continue
                f = freqs[w_idx]
                for j in range(len(seq) - 1):
                    old_p = (seq[j], seq[j + 1])
                    if old_p != best_pair:
                        pair_counts[old_p] -= f
                        if pair_counts[old_p] <= 0:
                            pair_counts.pop(old_p, None)
                            pair_to_words.pop(old_p, None)

                merged: List[int] = []
                i = 0
                n = len(seq)
                while i < n:
                    if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                        merged.append(next_id)
                        i += 2
                    else:
                        merged.append(seq[i])
                        i += 1
                words[w_idx] = merged

                for j in range(len(merged) - 1):
                    new_p = (merged[j], merged[j + 1])
                    pair_counts[new_p] += f
                    pair_to_words[new_p].add(w_idx)

            next_id += 1

        return cls(merges=merges, special_tokens=SPECIAL_TOKENS)

    def _encode_chunk_bytes(self, raw: bytes) -> Tuple[int, ...]:
        cached = self._chunk_cache.get(raw)
        if cached is not None:
            return cached
        seq = [self.byte_offset + b for b in raw]
        while len(seq) >= 2:
            best_pos = -1
            best_id = 1 << 30
            for i in range(len(seq) - 1):
                mid = self.merge_to_id.get((seq[i], seq[i + 1]))
                if mid is not None and mid < best_id:
                    best_id = mid
                    best_pos = i
            if best_pos < 0:
                break
            pair = (seq[best_pos], seq[best_pos + 1])
            merged: List[int] = []
            i = 0
            n = len(seq)
            while i < n:
                if i + 1 < n and seq[i] == pair[0] and seq[i + 1] == pair[1]:
                    merged.append(best_id)
                    i += 2
                else:
                    merged.append(seq[i])
                    i += 1
            seq = merged
        out = tuple(seq)
        if len(self._chunk_cache) < 65536:
            self._chunk_cache[raw] = out
        return out

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids: List[int] = [self.bos_token_id] if add_bos else []
        for segment in self._special_re.split(text):
            if not segment:
                continue
            sid = self.special_to_id.get(segment)
            if sid is not None:
                ids.append(sid)
            else:
                for chunk in PRETOKEN_RE.findall(segment):
                    ids.extend(self._encode_chunk_bytes(chunk.encode("utf-8")))
        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        out_parts: List[str] = []
        byte_buf = bytearray()
        for tid in ids:
            tid_i = int(tid)
            if tid_i in self.id_to_special:
                if byte_buf:
                    out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                if not skip_special_tokens:
                    out_parts.append(self.id_to_special[tid_i])
            elif tid_i in self.id_to_bytes:
                byte_buf.extend(self.id_to_bytes[tid_i])
            else:
                raise ValueError(f"Unknown token id: {tid_i}")
        if byte_buf:
            out_parts.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(out_parts)

    def render_chat(self, messages: Sequence[Dict[str, str]], *, add_generation_prompt: bool = False) -> str:
        role_map = {
            "system": "<|vincent_system|>",
            "user": "<|vincent_user|>",
            "assistant": "<|vincent_assistant|>",
        }
        parts = ["<|vincent_bos|>"]
        for m in messages:
            role = m.get("role")
            content = m.get("content")
            if role not in role_map or not isinstance(content, str) or not content.strip():
                raise ValueError(f"Invalid chat message schema: {role!r}")
            parts.append(role_map[role] + content + "<|vincent_end|>")
        if add_generation_prompt:
            parts.append("<|vincent_assistant|>")
        else:
            parts.append("<|vincent_eos|>")
        return "".join(parts)

    def encode_chat(
        self,
        messages: Sequence[Dict[str, str]],
        *,
        max_length: int = 512,
    ) -> Optional[Dict[str, Any]]:
        if len(messages) < 2 or messages[-1].get("role") != "assistant":
            raise ValueError("Chat must terminate with an assistant turn")
        prompt_text = self.render_chat(messages[:-1], add_generation_prompt=True)
        full_text = self.render_chat(messages, add_generation_prompt=False)
        prompt_ids = self.encode(prompt_text)
        full_ids = self.encode(full_text)
        if not prompt_ids or len(full_ids) <= len(prompt_ids) or full_ids[: len(prompt_ids)] != prompt_ids:
            raise ValueError("Exact assistant prefix boundary failed")
        if len(full_ids) > max_length:
            return None
        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
        return {
            "input_ids": full_ids,
            "labels": labels,
            "prompt_tokens": len(prompt_ids),
            "supervised_tokens": len(full_ids) - len(prompt_ids),
        }

    def sha256(self) -> str:
        payload = json.dumps(
            {"schema": "vincent-neutral-bpe-v1", "special_tokens": self.special_tokens, "merges": self.merges},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def save(self, path: Path) -> str:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "schema": "vincent-neutral-bpe-v1",
            "source_tokenizer_backbone": None,
            "vocab_size": self.vocab_size,
            "special_tokens": self.special_tokens,
            "merges": [list(p) for p in self.merges],
            "tokenizer_sha256": self.sha256(),
        }
        raw = json.dumps(doc, sort_keys=True, indent=2).encode("utf-8")
        path.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    @classmethod
    def load(cls, path: Path) -> "VincentNeutralTokenizer":
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        if doc.get("schema") != "vincent-neutral-bpe-v1" or doc.get("source_tokenizer_backbone") is not None:
            raise ValueError("Invalid VincentNeutralTokenizer artifact")
        tok = cls(merges=[tuple(p) for p in doc["merges"]], special_tokens=doc["special_tokens"])
        if tok.sha256() != doc["tokenizer_sha256"]:
            raise ValueError("Tokenizer checksum mismatch on reload")
        return tok


def align_embedding_spaces_procrustes(source_anchors, target_anchors):
    """Solve orthogonal Procrustes min ||A Q - B||_F s.t. Q^T Q = I for vocabulary transfer."""
    import torch

    if source_anchors.ndim != 2 or target_anchors.ndim != 2:
        raise ValueError("Anchor matrices must be 2D")
    if source_anchors.shape[0] != target_anchors.shape[0] or source_anchors.shape[0] < 2:
        raise ValueError("Anchor row count mismatch")
    a = source_anchors.to(torch.float64)
    b = target_anchors.to(torch.float64)
    m = a.T @ b
    u, _, vh = torch.linalg.svd(m, full_matrices=False)
    q = (u @ vh).to(source_anchors.dtype)
    residual = float(torch.linalg.norm(a @ q.to(torch.float64) - b) / max(float(torch.linalg.norm(b)), 1e-12))
    return q, residual
