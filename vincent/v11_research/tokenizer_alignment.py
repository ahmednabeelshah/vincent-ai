"""Vincent AI V11 — Verified Cross-Tokenizer UTF-8 Byte-Span Alignment.

Provides:
1. ``NeutralByteTokenizer``: zero-dependency, deterministic UTF-8 byte + BPE-merge
   tokenizer matching the ``VincentNeutralTokenizer`` contract (``encode``, ``decode``,
   ``render_chat``, ``encode_chat``, ``sha256``, ``save``, ``load``) for CPU-first
   offline research and testing when PyTorch/repo tokenizer is not imported.
2. Exact UTF-8 byte-span round-trip validation and cross-tokenizer vocabulary mapping
   supporting SentencePiece (``▁``), GPT/Byte-BPE (``Ġ``/``Ċ``), WordPiece (``##``),
   and raw UTF-8 / multi-byte Unicode tokens.
3. Probability-conserving projection onto student causal shift positions with explicit
   low-coverage masking and automatic recommendation to fall back to sequence-level
   supervision when mapped probability mass is insufficient.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "SPECIAL_TOKENS",
    "NeutralByteTokenizer",
    "CrossTokenizerVocabMap",
    "AlignmentQualityReport",
    "normalize_token_string",
    "extract_student_byte_spans",
    "build_cross_tokenizer_vocab_map",
    "align_sparse_teacher_steps",
    "recommend_supervision_mode",
]

SPECIAL_TOKENS: Tuple[str, ...] = (
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|vincent_user|>",
    "<|vincent_assistant|>",
    "<|vincent_end|>",
)


def normalize_token_string(token: str) -> str:
    """Mirror ``v10_fusion.normalize_token_string`` deterministically across tokenizers."""
    s = unicodedata.normalize("NFKC", token)
    s = s.replace("\u2581", " ").replace("\u0120", " ").replace("\u010a", "\n")
    if s.startswith("##") and len(s) > 2:
        s = s[2:]
    return s.strip().lower()


class NeutralByteTokenizer:
    """Lossless UTF-8 byte + deterministic BPE tokenizer matching VincentNeutralTokenizer."""

    def __init__(self, merges: Sequence[Tuple[int, int]] = ()) -> None:
        self.special_to_id: Dict[str, int] = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
        self.id_to_special: Dict[int, str] = {idx: tok for idx, tok in enumerate(SPECIAL_TOKENS)}
        self.pad_token_id: int = self.special_to_id["<|pad|>"]
        self.bos_token_id: int = self.special_to_id["<|bos|>"]
        self.eos_token_id: int = self.special_to_id["<|eos|>"]
        self.byte_offset: int = len(SPECIAL_TOKENS)

        self.id_to_bytes: Dict[int, bytes] = {
            self.byte_offset + b: bytes([b]) for b in range(256)
        }
        self.merges: List[Tuple[int, int]] = []
        self._merge_rank: Dict[Tuple[int, int], int] = {}
        self._pair_to_id: Dict[Tuple[int, int], int] = {}

        next_id = self.byte_offset + 256
        for rank, (a, b) in enumerate(merges):
            if a not in self.id_to_bytes or b not in self.id_to_bytes:
                raise ValueError(f"Invalid merge pair ({a}, {b}) at rank {rank}")
            self.merges.append((int(a), int(b)))
            self._merge_rank[(int(a), int(b))] = rank
            self._pair_to_id[(int(a), int(b))] = next_id
            self.id_to_bytes[next_id] = self.id_to_bytes[a] + self.id_to_bytes[b]
            next_id += 1

        self.vocab_size: int = next_id

    @classmethod
    def train(cls, texts: Sequence[str], *, num_merges: int = 64) -> "NeutralByteTokenizer":
        if num_merges < 0:
            raise ValueError("num_merges must be >= 0")
        base = cls()
        seqs: List[List[int]] = [
            [base.byte_offset + b for b in t.encode("utf-8")] for t in texts if t
        ]
        merges: List[Tuple[int, int]] = []
        next_id = base.byte_offset + 256
        for _ in range(num_merges):
            counts: Dict[Tuple[int, int], int] = {}
            for seq in seqs:
                for i in range(len(seq) - 1):
                    pair = (seq[i], seq[i + 1])
                    counts[pair] = counts.get(pair, 0) + 1
            if not counts:
                break
            best_pair, best_cnt = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))
            if best_cnt < 2:
                break
            merges.append(best_pair)
            new_seqs: List[List[int]] = []
            for seq in seqs:
                merged: List[int] = []
                i = 0
                while i < len(seq):
                    if i + 1 < len(seq) and (seq[i], seq[i + 1]) == best_pair:
                        merged.append(next_id)
                        i += 2
                    else:
                        merged.append(seq[i])
                        i += 1
                new_seqs.append(merged)
            seqs = new_seqs
            next_id += 1
        return cls(merges=merges)

    def _encode_bytes_segment(self, text: str) -> List[int]:
        ids = [self.byte_offset + b for b in text.encode("utf-8")]
        if not self._merge_rank or len(ids) < 2:
            return ids
        while len(ids) >= 2:
            best_rank = None
            best_pair = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = self._merge_rank.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            new_id = self._pair_to_id[best_pair]
            merged: List[int] = []
            i = 0
            while i < len(ids):
                if i + 1 < len(ids) and (ids[i], ids[i + 1]) == best_pair:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        return ids

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids: List[int] = [self.bos_token_id] if add_bos else []
        cursor = 0
        n = len(text)
        while cursor < n:
            matched_tok = None
            for stok in SPECIAL_TOKENS:
                if text.startswith(stok, cursor):
                    matched_tok = stok
                    break
            if matched_tok is not None:
                ids.append(self.special_to_id[matched_tok])
                cursor += len(matched_tok)
                continue
            next_special = n
            for stok in SPECIAL_TOKENS:
                pos = text.find(stok, cursor)
                if pos != -1 and pos < next_special:
                    next_special = pos
            ids.extend(self._encode_bytes_segment(text[cursor:next_special]))
            cursor = next_special
        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        buf = bytearray()
        parts: List[str] = []
        for tid in ids:
            if tid in self.id_to_special:
                if buf:
                    parts.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                if not skip_special_tokens:
                    parts.append(self.id_to_special[tid])
            elif tid in self.id_to_bytes:
                buf.extend(self.id_to_bytes[tid])
        if buf:
            parts.append(buf.decode("utf-8", errors="replace"))
        return "".join(parts)

    def render_chat(
        self, messages: Sequence[Mapping[str, str]], *, add_generation_prompt: bool = False
    ) -> str:
        chunks: List[str] = ["<|bos|>"]
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            tag = "<|vincent_user|>" if role == "user" else "<|vincent_assistant|>"
            chunks.append(f"{tag}{content}<|vincent_end|>")
        if add_generation_prompt:
            chunks.append("<|vincent_assistant|>")
        return "".join(chunks)

    def encode_chat(
        self, messages: Sequence[Mapping[str, str]], *, max_length: int = 512
    ) -> Optional[Dict[str, Any]]:
        if len(messages) < 2 or messages[-1].get("role") != "assistant":
            return None
        prefix_text = self.render_chat(messages[:-1], add_generation_prompt=True)
        resp_text = str(messages[-1].get("content", ""))
        prompt_ids = self.encode(prefix_text)
        resp_ids = self.encode(resp_text) + [
            self.special_to_id["<|vincent_end|>"],
            self.eos_token_id,
        ]
        full_ids = prompt_ids + resp_ids
        if len(full_ids) > max_length:
            return None
        labels = [-100] * len(prompt_ids) + list(resp_ids)
        return {
            "input_ids": full_ids,
            "labels": labels,
            "prompt_tokens": len(prompt_ids),
            "supervised_tokens": len(resp_ids),
        }

    def sha256(self) -> str:
        payload = json.dumps(
            {"special": list(SPECIAL_TOKENS), "merges": [list(p) for p in self.merges]},
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "schema": "vincent.v11.neutral_byte_tokenizer.v1",
                    "special": list(SPECIAL_TOKENS),
                    "merges": [list(p) for p in self.merges],
                    "sha256": self.sha256(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "NeutralByteTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls(merges=[tuple(pair) for pair in data.get("merges", [])])
        if data.get("sha256") and tok.sha256() != data["sha256"]:
            raise ValueError("Tokenizer SHA-256 verification failed on load")
        return tok


@dataclass(frozen=True)
class CrossTokenizerVocabMap:
    """Verified projection table from a teacher vocabulary to student token IDs."""

    teacher_id: str
    teacher_tokenizer_sha256: str
    student_tokenizer_sha256: str
    teacher_to_student: Mapping[int, int]
    exact_byte_matches: int
    prefix_byte_matches: int
    unmapped_tokens: int
    collision_merges: int
    coverage_ratio: float
    map_sha256: str


@dataclass(frozen=True)
class AlignmentQualityReport:
    """Diagnostic summary deciding whether sparse logit KD is trustworthy or sequence-level is required."""

    teacher_steps: int
    student_response_tokens: int
    boundary_matched_steps: int
    exact_span_steps: int
    active_kd_positions: int
    low_mass_masked_steps: int
    mean_mapped_mass: float
    recommended_mode: str


def _student_token_bytes(student_tokenizer: Any, token_id: int) -> bytes:
    if hasattr(student_tokenizer, "id_to_bytes") and token_id in student_tokenizer.id_to_bytes:
        return bytes(student_tokenizer.id_to_bytes[token_id])
    if hasattr(student_tokenizer, "id_to_special") and token_id in student_tokenizer.id_to_special:
        return str(student_tokenizer.id_to_special[token_id]).encode("utf-8")
    return str(student_tokenizer.decode([token_id])).encode("utf-8")


def extract_student_byte_spans(
    student_tokenizer: Any, text: str
) -> Tuple[List[int], List[Tuple[int, int]]]:
    """Encode ``text`` and prove exact lossless UTF-8 byte-span coverage."""
    ids = list(student_tokenizer.encode(text))
    expected = text.encode("utf-8")
    spans: List[Tuple[int, int]] = []
    rebuilt = bytearray()
    cursor = 0
    for tid in ids:
        raw = _student_token_bytes(student_tokenizer, tid)
        if not raw:
            raise ValueError(f"Zero-length byte span for student token_id={tid}")
        rebuilt.extend(raw)
        spans.append((cursor, cursor + len(raw)))
        cursor += len(raw)
    if bytes(rebuilt) != expected:
        raise ValueError("Student tokenizer failed lossless UTF-8 byte-span round-trip")
    return ids, spans


def _byte_bpe_alphabet() -> Dict[str, int]:
    # GPT-2 places the remaining bytes on code points starting at U+0100.
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    mapping = {chr(byte): byte for byte in visible}
    mapping.update({chr(256 + index): byte for index, byte in
                    enumerate(b for b in range(256) if chr(b) not in mapping)})
    return mapping


_BPE_TO_BYTE = _byte_bpe_alphabet()
_SPECIAL_PIECES = frozenset(("<s>", "</s>", "<unk>", "<pad>", "<bos>", "<eos>",
                            "[CLS]", "[SEP]", "[PAD]", "[UNK]", "[MASK]"))


def _teacher_piece_to_bytes(piece: str, whitespace_style: str) -> Optional[bytes]:
    if not piece or piece in _SPECIAL_PIECES or (piece.startswith("<|") and piece.endswith("|>")):
        return None
    if whitespace_style in ("auto", "sentencepiece"):
        match = re.fullmatch(r"<0x([0-9a-fA-F]{2})>", piece)
        if match:
            return bytes.fromhex(match[1])
    if whitespace_style == "byte_bpe" or (whitespace_style == "auto" and ("Ġ" in piece or "Ċ" in piece)):
        if all(char in _BPE_TO_BYTE for char in piece):
            return bytes(_BPE_TO_BYTE[char] for char in piece)
        if whitespace_style == "byte_bpe":
            return None
    if whitespace_style in ("auto", "sentencepiece"):
        piece = piece.replace("▁", " ")
    if whitespace_style in ("auto", "wordpiece") and piece.startswith("##") and len(piece) > 2:
        piece = piece[2:]
    return piece.encode("utf-8")


def build_cross_tokenizer_vocab_map(
    student_tokenizer: Any,
    *,
    teacher_id: str,
    teacher_tokenizer_sha256: str,
    teacher_vocab_size: int,
    id_to_token: Mapping[int, str],
    id_to_bytes: Optional[Mapping[int, bytes]] = None,
    whitespace_style: str = "auto",
) -> CrossTokenizerVocabMap:
    """Deterministically project a teacher vocab onto student token IDs with coverage audit."""
    bytes_to_student: Dict[bytes, int] = {}
    norm_to_student: Dict[str, int] = {}
    for sid, raw_b in sorted(student_tokenizer.id_to_bytes.items()):
        if raw_b not in bytes_to_student:
            bytes_to_student[raw_b] = int(sid)
        try:
            dec = raw_b.decode("utf-8")
        except UnicodeDecodeError:
            dec = ""
        if dec:
            nk = normalize_token_string(dec)
            if nk and nk not in norm_to_student:
                norm_to_student[nk] = int(sid)

    mapping: Dict[int, int] = {}
    exact_cnt = 0
    prefix_cnt = 0
    unmapped_cnt = 0
    seen_targets: Dict[int, int] = {}
    all_tids = sorted(set(id_to_token.keys()) | set((id_to_bytes or {}).keys()))

    for tid in all_tids:
        if not 0 <= int(tid) < teacher_vocab_size:
            raise ValueError(f"Teacher token_id={tid} outside vocab_size={teacher_vocab_size}")
        raw_b: Optional[bytes] = None
        if id_to_bytes is not None and tid in id_to_bytes:
            raw_b = bytes(id_to_bytes[tid])
        elif tid in id_to_token:
            raw_b = _teacher_piece_to_bytes(id_to_token[tid], whitespace_style)

        target_sid: Optional[int] = None
        if raw_b:
            if raw_b in bytes_to_student:
                target_sid = bytes_to_student[raw_b]
                exact_cnt += 1
            else:
                try:
                    encoded = student_tokenizer.encode(raw_b.decode("utf-8"))
                except UnicodeDecodeError:
                    encoded = [student_tokenizer.byte_offset + raw_b[0]]
                if encoded:
                    target_sid = int(encoded[0])
                    prefix_cnt += 1
        elif tid in id_to_token:
            tok_s = id_to_token[tid]
            if hasattr(student_tokenizer, "special_to_id") and tok_s in student_tokenizer.special_to_id:
                target_sid = int(student_tokenizer.special_to_id[tok_s])
                exact_cnt += 1
            elif whitespace_style != "byte_bpe" and tok_s not in _SPECIAL_PIECES:
                nk = normalize_token_string(tok_s)
                if nk and nk in norm_to_student:
                    target_sid = norm_to_student[nk]
                    prefix_cnt += 1

        if target_sid is not None:
            mapping[int(tid)] = target_sid
            seen_targets[target_sid] = seen_targets.get(target_sid, 0) + 1
        else:
            unmapped_cnt += 1

    collisions = sum(cnt - 1 for cnt in seen_targets.values() if cnt > 1)
    student_sha = student_tokenizer.sha256()
    digest = hashlib.sha256(
        json.dumps(
            {
                "teacher_id": teacher_id,
                "teacher_tok_sha": teacher_tokenizer_sha256,
                "student_tok_sha": student_sha,
                "pairs": [[k, mapping[k]] for k in sorted(mapping)],
            },
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    return CrossTokenizerVocabMap(
        teacher_id=teacher_id,
        teacher_tokenizer_sha256=teacher_tokenizer_sha256,
        student_tokenizer_sha256=student_sha,
        teacher_to_student=mapping,
        exact_byte_matches=exact_cnt,
        prefix_byte_matches=prefix_cnt,
        unmapped_tokens=unmapped_cnt,
        collision_merges=collisions,
        coverage_ratio=round((exact_cnt + prefix_cnt) / float(max(len(all_tids), 1)), 4),
        map_sha256=digest,
    )


def recommend_supervision_mode(
    mean_mapped_mass: float,
    active_ratio: float,
    *,
    min_mapped_mass: float = 0.60,
    min_active_ratio: float = 0.40,
) -> str:
    """Prefer sequence-level supervision whenever compatible sparse logits cannot be verified."""
    if mean_mapped_mass >= min_mapped_mass and active_ratio >= min_active_ratio:
        return "top_k_logits"
    return "sequence_level"


def align_sparse_teacher_steps(
    student_tokenizer: Any,
    *,
    prompt: str,
    target_response: str,
    teacher_byte_spans: Sequence[Tuple[int, int]],
    step_distributions: Sequence[Tuple[Sequence[int], Sequence[float]]],
    vocab_map: CrossTokenizerVocabMap,
    max_seq_len: int = 512,
    min_mapped_mass: float = 0.50,
    require_exact_span_end: bool = False,
) -> Optional[Dict[str, Any]]:
    """Project teacher sparse next-token distributions onto exact student shift positions."""
    encoded = student_tokenizer.encode_chat(
        [{"role": "user", "content": prompt}, {"role": "assistant", "content": target_response}],
        max_length=max_seq_len,
    )
    if encoded is None:
        return None

    prompt_len = int(encoded["prompt_tokens"])
    full_ids = list(encoded["input_ids"])
    labels = list(encoded["labels"])
    resp_ids, s_spans = extract_student_byte_spans(student_tokenizer, target_response)
    if full_ids[prompt_len : prompt_len + len(resp_ids)] != resp_ids:
        raise ValueError("Assistant response token slice mismatch after chat encoding")

    s_start_map: Dict[int, Tuple[int, int]] = {st: (idx, en) for idx, (st, en) in enumerate(s_spans)}
    aligned_positions: Dict[int, Dict[str, Any]] = {}
    boundary_matched = 0
    exact_span = 0
    low_mass_masked = 0
    masses: List[float] = []

    for (tb, te), (t_ids, t_probs) in zip(teacher_byte_spans, step_distributions):
        if tb not in s_start_map:
            continue
        k, se = s_start_map[tb]
        exact_end = se == te
        if se > te or (require_exact_span_end and not exact_end):
            continue
        boundary_matched += 1
        if exact_end:
            exact_span += 1

        projected: Dict[int, float] = {}
        mapped_mass = 0.0
        for tid, prob in zip(t_ids, t_probs):
            sid = vocab_map.teacher_to_student.get(int(tid))
            if sid is None:
                continue
            p = float(prob)
            projected[sid] = projected.get(sid, 0.0) + p
            mapped_mass += p

        masses.append(min(1.0, mapped_mass))
        if mapped_mass < min_mapped_mass or not projected:
            low_mass_masked += 1
            continue

        inv_mass = 1.0 / mapped_mass
        norm_probs = {sid: p * inv_mass for sid, p in projected.items()}
        entropy = -sum(p * math.log(max(p, 1e-12)) for p in norm_probs.values())
        shift_pos = prompt_len + k - 1
        if not 0 <= shift_pos < len(full_ids) - 1:
            raise ValueError(f"Invalid causal shift position: {shift_pos}")
        aligned_positions[shift_pos] = {
            "probs": norm_probs,
            "mapped_mass": min(1.0, mapped_mass),
            "entropy": max(0.0, entropy),
            "exact_span_end": exact_end,
        }

    mean_mass = sum(masses) / len(masses) if masses else 0.0
    active_ratio = len(aligned_positions) / float(max(len(resp_ids), 1))
    quality = AlignmentQualityReport(
        teacher_steps=len(teacher_byte_spans),
        student_response_tokens=len(resp_ids),
        boundary_matched_steps=boundary_matched,
        exact_span_steps=exact_span,
        active_kd_positions=len(aligned_positions),
        low_mass_masked_steps=low_mass_masked,
        mean_mapped_mass=round(mean_mass, 4),
        recommended_mode=recommend_supervision_mode(mean_mass, active_ratio),
    )
    return {
        "input_ids": full_ids,
        "labels": labels,
        "prompt_tokens": prompt_len,
        "supervised_tokens": int(encoded["supervised_tokens"]),
        "aligned_positions": aligned_positions,
        "quality": quality,
    }
