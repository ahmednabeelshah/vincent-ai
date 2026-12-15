"""Vincent AI V11 — Extended Context (YaRN RoPE + Sink Windowing) & Persistent Semantic Memory.

Provides:
1. YaRN NTK-by-parts RoPE scaling directly on ``VincentNativeLM`` attention layers,
   recording exact config keys compatible with ``architecture.py``.
2. Bounded-memory attention-sink streaming context manager for long sequences.
3. Tamper-evident SQLite ``PersistentSemanticMemory`` with hybrid dense + BM25
   Reciprocal Rank Fusion retrieval, entity/key conflict versioning, strict
   split-isolation leakage guards, and bounded LRU/importance eviction.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .vincent_native.architecture import VincentLatentAttention, VincentNativeLM
from .vincent_native.tokenizer import VincentNeutralTokenizer

__all__ = [
    "apply_v11_yarn_rope",
    "StreamingContextWindow",
    "MemoryRecord",
    "deterministic_hashed_embedding",
    "native_model_embedding",
    "PersistentSemanticMemory",
]

_WORD_RE = re.compile(r"[a-z0-9_]+")


def apply_v11_yarn_rope(
    model: VincentNativeLM,
    target_max_seq_len: int,
    *,
    original_max_seq_len: Optional[int] = None,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> Dict[str, Any]:
    """Extend ``VincentNativeLM`` RoPE buffers via YaRN NTK-by-parts frequency interpolation."""
    if model.config.get("source_backbone") is not None:
        raise ValueError("Model-neutral VincentNativeLM required (source_backbone=None)")
    orig_len = int(original_max_seq_len or model.config.get("rope_yarn_original_length") or model.max_seq_len)
    if target_max_seq_len < 16 or orig_len < 16:
        raise ValueError("Sequence lengths must be >= 16")
    if beta_fast <= beta_slow or beta_slow <= 0.0:
        raise ValueError("Require beta_fast > beta_slow > 0")

    scale = max(1.0, float(target_max_seq_len) / float(orig_len))
    updated_layers = 0

    for layer in model.layers:
        attn: VincentLatentAttention = layer.attn
        dim = attn.head_dim
        idx = torch.arange(0, dim, 2, dtype=torch.float32)
        base_inv = 1.0 / (10000.0 ** (idx / dim))

        if scale > 1.0:
            wavelengths = 2.0 * math.pi / base_inv
            low_w = orig_len / float(beta_fast)
            high_w = orig_len / float(beta_slow)
            ramp = ((wavelengths - low_w) / max(high_w - low_w, 1e-6)).clamp(0.0, 1.0)
            inv_freq = base_inv * (1.0 - ramp) + (base_inv / scale) * ramp
            mscale = 0.1 * math.log(scale) + 1.0
        else:
            inv_freq = base_inv
            mscale = 1.0

        t = torch.arange(target_max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        device = attn.rope_cos.device
        attn.register_buffer("rope_cos", (freqs.cos() * mscale)[None, None, :, :].to(device), persistent=False)
        attn.register_buffer("rope_sin", (freqs.sin() * mscale)[None, None, :, :].to(device), persistent=False)
        updated_layers += 1

    model.max_seq_len = int(target_max_seq_len)
    model.config["max_seq_len"] = int(target_max_seq_len)
    model.config["rope_yarn_scale"] = float(scale)
    model.config["rope_yarn_original_length"] = int(orig_len)
    model.config["rope_yarn_beta_fast"] = float(beta_fast)
    model.config["rope_yarn_beta_slow"] = float(beta_slow)

    return {
        "original_max_seq_len": orig_len,
        "target_max_seq_len": int(target_max_seq_len),
        "scale_factor": round(scale, 4),
        "mscale": round(0.1 * math.log(scale) + 1.0 if scale > 1.0 else 1.0, 6),
        "layers_updated": updated_layers,
    }


class StreamingContextWindow:
    """Bounded-memory attention-sink context window for long sequences."""

    def __init__(self, window_size: int = 512, num_sink_tokens: int = 8) -> None:
        if window_size < 16 or not 0 <= num_sink_tokens < window_size // 2:
            raise ValueError("Invalid StreamingContextWindow dimensions")
        self.window_size = int(window_size)
        self.num_sink_tokens = int(num_sink_tokens)

    def compact_ids(self, token_ids: Sequence[int]) -> Tuple[List[int], Dict[str, int]]:
        ids = list(token_ids)
        n = len(ids)
        if n <= self.window_size:
            return ids, {"original_tokens": n, "kept_tokens": n, "evicted_tokens": 0}
        tail_cap = self.window_size - self.num_sink_tokens
        compacted = ids[: self.num_sink_tokens] + ids[-tail_cap:]
        return compacted, {
            "original_tokens": n,
            "kept_tokens": len(compacted),
            "evicted_tokens": n - len(compacted),
        }

    def iter_prefill_chunks(self, token_ids: Sequence[int], *, chunk_size: int = 128) -> List[List[int]]:
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        compacted, _ = self.compact_ids(token_ids)
        return [compacted[i : i + chunk_size] for i in range(0, len(compacted), chunk_size)]


def deterministic_hashed_embedding(text: str, dim: int = 64) -> np.ndarray:
    """Offline L2-normalized word + character-trigram signed-hash embedding."""
    if dim < 8:
        raise ValueError("Embedding dim must be >= 8")
    vec = np.zeros(dim, dtype=np.float32)
    low = text.lower()
    words = _WORD_RE.findall(low)
    features: List[str] = list(words)
    for w in words:
        if len(w) >= 3:
            for i in range(len(w) - 2):
                features.append(f"c3:{w[i:i+3]}")
    if not features:
        features = [low.strip() or "<empty>"]
    for feat in features:
        h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(h, "little")
        idx = val % dim
        sign = 1.0 if ((val >> 17) & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        vec /= norm
    return vec


@torch.no_grad()
def native_model_embedding(
    model: VincentNativeLM,
    tokenizer: VincentNeutralTokenizer,
    text: str,
    *,
    max_tokens: int = 128,
) -> np.ndarray:
    """Compute an L2-normalized dense embedding from ``VincentNativeLM`` final hidden states."""
    model.eval()
    device = next(model.parameters()).device
    ids = tokenizer.encode(text, add_bos=True)[: min(max_tokens, model.max_seq_len)]
    if len(ids) < 2:
        ids = ids + [tokenizer.eos_token_id]
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    hidden = model(inp)["hidden"].float().mean(dim=1).squeeze(0).cpu().numpy()
    norm = float(np.linalg.norm(hidden))
    if norm > 1e-12 and np.isfinite(norm):
        hidden = hidden / norm
    return hidden.astype(np.float32)


@dataclass(frozen=True)
class MemoryRecord:
    record_id: str
    content: str
    entity: Optional[str]
    fact_key: Optional[str]
    split_tag: str
    source: str
    importance: float
    version: int
    superseded_by: Optional[str]
    created_at: float
    last_accessed: float
    record_sha256: str


def _compute_record_sha(
    record_id: str,
    content: str,
    entity: Optional[str],
    fact_key: Optional[str],
    split_tag: str,
    source: str,
    version: int,
    embedding: Optional[bytes] = None,
) -> str:
    payload = json.dumps(
        {
            "emb": hashlib.sha256(embedding).hexdigest() if embedding is not None else None,
            "id": record_id,
            "content": content,
            "entity": entity,
            "fact_key": fact_key,
            "split_tag": split_tag,
            "source": source,
            "version": int(version),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class PersistentSemanticMemory:
    """Tamper-evident SQLite semantic memory with hybrid retrieval, conflict versioning & split isolation."""

    def __init__(
        self,
        db_path: Path,
        *,
        embed_dim: int = 64,
        embed_fn: Optional[Callable[[str], np.ndarray]] = None,
        max_entries: int = 4096,
        max_total_bytes: int = 16 * 1024 * 1024,
        max_record_bytes: int = 8192,
    ) -> None:
        if max_entries < 2 or max_total_bytes < 1024:
            raise ValueError("Invalid memory capacity bounds")
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embed_dim = int(embed_dim)
        self.embed_fn = embed_fn or (lambda txt: deterministic_hashed_embedding(txt, dim=self.embed_dim))
        self.max_entries = int(max_entries)
        self.max_total_bytes = int(max_total_bytes)
        self.max_record_bytes = int(max_record_bytes)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                record_id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                content_sha256 TEXT NOT NULL,
                entity TEXT,
                fact_key TEXT,
                split_tag TEXT NOT NULL,
                source TEXT NOT NULL,
                importance REAL NOT NULL,
                version INTEGER NOT NULL,
                superseded_by TEXT,
                created_at REAL NOT NULL,
                last_accessed REAL NOT NULL,
                byte_size INTEGER NOT NULL,
                embedding BLOB NOT NULL,
                record_sha256 TEXT NOT NULL
            )
            """
        )
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_mem_entity_key ON memories(entity, fact_key)")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_mem_split ON memories(split_tag)")
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "PersistentSemanticMemory":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _embed(self, text: str) -> np.ndarray:
        vec = np.asarray(self.embed_fn(text), dtype=np.float32).reshape(-1)
        if vec.shape[0] != self.embed_dim or not np.isfinite(vec).all():
            raise ValueError(f"Embedding shape/finiteness error: expected ({self.embed_dim},)")
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-12 else vec

    def add(
        self,
        content: str,
        *,
        entity: Optional[str] = None,
        fact_key: Optional[str] = None,
        split_tag: str = "general",
        source: str = "verified",
        importance: float = 1.0,
    ) -> Dict[str, Any]:
        clean = content.strip()
        if not clean:
            raise ValueError("Memory content cannot be empty")
        if split_tag not in ("general", "train", "replay", "heldout"):
            raise ValueError(f"Invalid split_tag: {split_tag!r}")
        if not math.isfinite(importance) or importance <= 0.0:
            raise ValueError("importance must be finite and positive")

        if len(clean.encode("utf-8")) > self.max_record_bytes:
            raise ValueError(f"Memory record exceeds max_record_bytes ({self.max_record_bytes})")
        content_sha = hashlib.sha256(clean.encode("utf-8")).hexdigest()
        now = time.time()

        row = self._conn.execute(
            """
            SELECT record_id, version FROM memories
            WHERE content_sha256 = ? AND split_tag = ? AND superseded_by IS NULL
            """,
            (content_sha, split_tag),
        ).fetchone()
        if row is not None:
            self._conn.execute(
                "UPDATE memories SET last_accessed = ?, importance = MAX(importance, ?) WHERE record_id = ?",
                (now, float(importance), row[0]),
            )
            self._conn.commit()
            return {"record_id": row[0], "status": "deduplicated", "version": int(row[1]), "conflicts_superseded": 0}

        version = 1
        prior_ids: List[str] = []
        if entity is not None and fact_key is not None:
            priors = self._conn.execute(
                """
                SELECT record_id, version FROM memories
                WHERE entity = ? AND fact_key = ? AND split_tag = ? AND superseded_by IS NULL
                ORDER BY version DESC
                """,
                (entity, fact_key, split_tag),
            ).fetchall()
            if priors:
                version = int(priors[0][1]) + 1
                prior_ids = [r[0] for r in priors]

        record_id = hashlib.sha256(
            f"{content_sha}|{entity}|{fact_key}|{split_tag}|{version}|{now}".encode("utf-8")
        ).hexdigest()[:24]
        emb = self._embed(clean)
        rec_sha = _compute_record_sha(record_id, clean, entity, fact_key, split_tag, source, version, emb.tobytes())
        bsize = len(clean.encode("utf-8")) + emb.nbytes

        self._conn.execute(
            """
            INSERT INTO memories (
                record_id, content, content_sha256, entity, fact_key, split_tag,
                source, importance, version, superseded_by, created_at, last_accessed,
                byte_size, embedding, record_sha256
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?)
            """,
            (
                record_id,
                clean,
                content_sha,
                entity,
                fact_key,
                split_tag,
                source,
                float(importance),
                version,
                now,
                now,
                bsize,
                emb.tobytes(),
                rec_sha,
            ),
        )
        for pid in prior_ids:
            self._conn.execute("UPDATE memories SET superseded_by = ? WHERE record_id = ?", (record_id, pid))

        evicted = self._enforce_bounds()
        self._conn.commit()
        survived = self._conn.execute("SELECT 1 FROM memories WHERE record_id = ?", (record_id,)).fetchone() is not None
        return {
            "record_id": record_id,
            "status": ("updated_conflict" if prior_ids else "inserted") if survived else "evicted_immediately",
            "version": version,
            "conflicts_superseded": len(prior_ids),
            "evicted": evicted,
        }

    def _enforce_bounds(self) -> int:
        evicted = 0
        while True:
            cnt, total_b = self._conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(byte_size), 0) FROM memories"
            ).fetchone()
            if cnt <= self.max_entries and total_b <= self.max_total_bytes:
                break
            victim = self._conn.execute(
                """
                SELECT record_id FROM memories
                ORDER BY (superseded_by IS NULL) ASC, importance ASC, last_accessed ASC
                LIMIT 1
                """
            ).fetchone()
            if victim is None:
                break
            self._conn.execute("DELETE FROM memories WHERE record_id = ?", (victim[0],))
            evicted += 1
        return evicted

    def verify_integrity(self) -> Dict[str, Any]:
        """Verify SHA-256 checksum on every stored memory row; raises ValueError on tampering."""
        rows = self._conn.execute(
            """
            SELECT record_id, content, entity, fact_key, split_tag, source, version, record_sha256,
                   embedding, superseded_by
            FROM memories
            """
        ).fetchall()
        ids = {r[0]: (r[2], r[3], int(r[6])) for r in rows}
        for rid, content, entity, fact_key, split_tag, source, version, stored_sha, emb_blob, sup in rows:
            actual = _compute_record_sha(rid, content, entity, fact_key, split_tag, source, int(version), bytes(emb_blob))
            if actual != stored_sha:
                raise ValueError(f"Memory integrity check failed (tampered record): {rid}")
            if sup is not None and sup in ids:
                # Supersession must point forward in the same (entity, fact_key) chain.
                s_ent, s_key, s_ver = ids[sup]
                if (s_ent, s_key) != (entity, fact_key) or s_ver <= int(version):
                    raise ValueError(f"Memory integrity check failed (inconsistent supersession): {rid}")
        return {"records_checked": len(rows), "integrity_ok": True}

    def query(
        self,
        query_text: str,
        *,
        top_k: int = 5,
        exclude_splits: Sequence[str] = ("heldout",),
        include_superseded: bool = False,
        rrf_k: int = 60,
    ) -> List[Dict[str, Any]]:
        if top_k < 1:
            return []
        self.verify_integrity()

        excl = set(exclude_splits)
        sql = """
            SELECT record_id, content, entity, fact_key, split_tag, source,
                   importance, version, superseded_by, embedding
            FROM memories
        """
        if not include_superseded:
            sql += " WHERE superseded_by IS NULL"
        rows = [r for r in self._conn.execute(sql).fetchall() if r[4] not in excl]
        if not rows:
            return []

        q_vec = self._embed(query_text)
        q_terms = _WORD_RE.findall(query_text.lower())

        doc_tokens = [_WORD_RE.findall(r[1].lower()) for r in rows]
        avg_dl = sum(len(dt) for dt in doc_tokens) / max(len(doc_tokens), 1)
        df: Dict[str, int] = {}
        for dt in doc_tokens:
            for t in set(dt):
                df[t] = df.get(t, 0) + 1
        n_docs = len(rows)

        dense_scores: List[Tuple[int, float]] = []
        bm25_scores: List[Tuple[int, float]] = []
        for idx, row in enumerate(rows):
            emb = np.frombuffer(row[9], dtype=np.float32)
            cos = float(np.dot(q_vec, emb)) if emb.shape == q_vec.shape else 0.0
            dense_scores.append((idx, cos))

            dt = doc_tokens[idx]
            dl = len(dt)
            tf: Dict[str, int] = {}
            for t in dt:
                tf[t] = tf.get(t, 0) + 1
            bm25 = 0.0
            for qt in q_terms:
                f = tf.get(qt, 0)
                if f == 0:
                    continue
                idf = math.log((n_docs - df.get(qt, 0) + 0.5) / (df.get(qt, 0) + 0.5) + 1.0)
                bm25 += idf * (f * 2.5) / (f + 1.5 * (0.25 + 0.75 * dl / max(avg_dl, 1.0)))
            bm25_scores.append((idx, bm25))

        dense_rank = {idx: rank for rank, (idx, _) in enumerate(sorted(dense_scores, key=lambda x: -x[1]), start=1)}
        bm25_rank = {idx: rank for rank, (idx, _) in enumerate(sorted(bm25_scores, key=lambda x: -x[1]), start=1)}
        dense_map = dict(dense_scores)
        bm25_map = dict(bm25_scores)

        scored = []
        for idx, row in enumerate(rows):
            rrf = (1.0 / (rrf_k + dense_rank[idx])) + (1.0 / (rrf_k + bm25_rank[idx]))
            final = rrf * (1.0 + 0.05 * math.log1p(float(row[6])))
            scored.append((final, idx, row))
        scored.sort(key=lambda x: -x[0])

        now = time.time()
        results: List[Dict[str, Any]] = []
        for final, idx, row in scored[:top_k]:
            self._conn.execute("UPDATE memories SET last_accessed = ? WHERE record_id = ?", (now, row[0]))
            results.append(
                {
                    "record_id": row[0],
                    "content": row[1],
                    "entity": row[2],
                    "fact_key": row[3],
                    "split_tag": row[4],
                    "source": row[5],
                    "version": int(row[7]),
                    "rrf_score": round(final, 6),
                    "dense_cosine": round(dense_map[idx], 4),
                    "bm25_score": round(bm25_map[idx], 4),
                }
            )
        self._conn.commit()
        return results

    def build_memory_augmented_prompt(
        self,
        prompt: str,
        tokenizer: VincentNeutralTokenizer,
        *,
        max_memory_tokens: int = 128,
        top_k: int = 4,
        exclude_splits: Sequence[str] = ("heldout",),
    ) -> Tuple[str, List[Dict[str, Any]]]:
        hits = self.query(prompt, top_k=top_k, exclude_splits=exclude_splits)
        selected: List[Dict[str, Any]] = []
        used_tokens = 0
        lines: List[str] = []
        for h in hits:
            # Collapse whitespace/newlines and cap length so a stored record cannot forge prompt
            # section headers (e.g. a fake "Query:" block) or smuggle multi-line instructions.
            flat = " ".join(str(h["content"]).split())[:400]
            line = f"- [v{h['version']}] {flat}"
            tlen = len(tokenizer.encode(line + "\n"))
            if used_tokens + tlen > max_memory_tokens:
                continue
            lines.append(line)
            selected.append(h)
            used_tokens += tlen
        if not lines:
            return prompt, []
        augmented = "Verified Context Memory:\n" + "\n".join(lines) + "\n\nQuery:\n" + prompt
        return augmented, selected
