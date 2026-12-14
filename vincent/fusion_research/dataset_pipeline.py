"""Complete 29-dataset preparation, cleaning, deduplication, contamination guard, and packed streaming.

Preserves all 29 registered datasets, enforces Trading Phase 1 before General
Phase 2, keeps independent test partitions cryptographically separated from
training/validation, and writes zero-copy numpy.memmap packed token shards for
Databricks Free Edition efficiency.
"""
from __future__ import annotations

import collections
import gzip
import hashlib
import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np

from ..neural_fusion.fusion_architecture import blueprint
from ..neural_fusion.frontier_datasets import registered_primary_phases
from ..neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer

NF_ROOT = Path(__file__).resolve().parent.parent / "neural_fusion"

_STUB_PATTERNS = re.compile(
    r"(?:NotImplementedError|\bTODO\b|\bFIXME\b|placeholder\s+implementation|\.\.\.\s*#\s*stub)",
    re.IGNORECASE,
)
_THINK_OPEN = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE = re.compile(r"</think>", re.IGNORECASE)
_WS_COLLAPSE = re.compile(r"[ \t]+")
_MULTI_NL = re.compile(r"\n{3,}")
_WORD_RE = re.compile(r"[a-z0-9_]+")

# Deterministic 64-hash linear congruential coefficients modulo Mersenne prime 2^61 - 1
_MERSENNE_P = (1 << 61) - 1
_RNG = np.random.default_rng(20261214)
_MH_A = _RNG.integers(1, _MERSENNE_P - 1, size=64, dtype=np.uint64)
_MH_B = _RNG.integers(0, _MERSENNE_P - 1, size=64, dtype=np.uint64)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_for_match(text: str) -> str:
    s = unicodedata.normalize("NFKC", text).lower()
    return " ".join(_WORD_RE.findall(s))


def resolve_all_29_datasets() -> Dict[str, Any]:
    """Classify all 29 registered datasets with provenance, access, rights, and phase gates.

    Reuses existing dataset_evidence_receipt_2026-12-13.json without dropping any dataset.
    """
    bp = blueprint()
    ds_list = bp["datasets"]
    if len(ds_list) != 29:
        raise ValueError(f"Expected 29 registered datasets, found {len(ds_list)}")
    ev_doc = json.loads((NF_ROOT / "dataset_evidence_receipt_2026-12-13.json").read_text(encoding="utf-8"))
    ev_by_repo = {row["repo"]: row for row in ev_doc["sources"]}

    phases = registered_primary_phases()
    rows: List[Dict[str, Any]] = []
    triage_counts: Dict[str, int] = {}
    phase1_count = 0
    phase2_count = 0

    for item in ds_list:
        repo = item["repo"]
        ev = ev_by_repo.get(repo, {})
        status = ev.get("status", "UNRESOLVED")
        triage = ev.get("triage", "UNRESOLVED")
        counts = ev.get("evidence_counts", {})
        is_trading = phases[repo] == 1
        phase = "phase_1_trading_finance" if is_trading else "phase_2_general_intelligence"
        if is_trading:
            phase1_count += 1
        else:
            phase2_count += 1

        if triage == "REVIEW_UPSTREAM_RIGHTS":
            next_action = "Verify upstream license/teacher provenance and run 13-gram decontamination before admission"
            access_state = "ACCESSIBLE_PINNED_CARD"
        elif triage == "HOLD_CUSTOM_OR_MIXED_TERMS":
            next_action = "Resolve multi-teacher/custom redistribution & distillation terms per upstream card"
            access_state = "ACCESSIBLE_TERMS_GATED"
        elif triage == "HOLD_NONCOMMERCIAL":
            next_action = "Retain for non-commercial research benchmarks only unless commercial license granted"
            access_state = "ACCESSIBLE_NONCOMMERCIAL"
        elif triage == "HOLD_ACCESS":
            next_action = "Request authorized dataset access or replace with cleared finance subset"
            access_state = "ACCESS_GATED"
        elif triage == "HOLD_UNAVAILABLE":
            next_action = "Monitor/recover mirror or retain as tombstone provenance entry without dropping registry slot"
            access_state = "UPSTREAM_UNAVAILABLE"
        elif triage == "HOLD_LICENSE_MISSING":
            next_action = "Obtain explicit upstream license attestation before training admission"
            access_state = "LICENSE_UNSPECIFIED"
        else:
            next_action = "Inspect pinned card and provenance"
            access_state = "NEEDS_INSPECTION"

        triage_counts[triage] = triage_counts.get(triage, 0) + 1
        rows.append(
            {
                "repo": repo,
                "retained": True,
                "phase": phase,
                "evidence_status": status,
                "rights_triage": triage,
                "access_state": access_state,
                "split_risk_markers": int(counts.get("split_risk", 0)),
                "provenance_markers": int(counts.get("provenance", 0)),
                "rights_markers": int(counts.get("rights", 0)),
                "admitted_for_training": False,
                "required_resolution": next_action,
            }
        )

    return {
        "schema": "vincent-29-dataset-resolution-v1",
        "total_datasets": len(rows),
        "excluded_datasets": 0,
        "phase_1_trading_finance_count": phase1_count,
        "phase_2_general_intelligence_count": phase2_count,
        "triage_counts": triage_counts,
        "trading_first_enforced": True,
        "general_phase_locked_until_trading_acceptance": True,
        "datasets": rows,
    }


def normalize_text(text: str) -> str:
    """Unicode NFKC normalization, native <think> tag conversion, whitespace cleanup."""
    s = unicodedata.normalize("NFKC", text)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = _THINK_OPEN.sub("<|vincent_think|>", s)
    s = _THINK_CLOSE.sub("<|vincent_end_think|>", s)
    lines = [_WS_COLLAPSE.sub(" ", line).rstrip() for line in s.split("\n")]
    s = "\n".join(lines).strip()
    return _MULTI_NL.sub("\n\n", s)


def normalize_chat_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Normalize heterogeneous dataset formats into canonical Vincent chat schema."""
    messages = record.get("messages")
    if not messages:
        if "prompt" in record and "response" in record:
            messages = [
                {"role": "user", "content": str(record["prompt"])},
                {"role": "assistant", "content": str(record["response"])},
            ]
        elif "question" in record and "answer" in record:
            messages = [
                {"role": "user", "content": str(record["question"])},
                {"role": "assistant", "content": str(record["answer"])},
            ]
        elif "instruction" in record and "output" in record:
            inp = str(record.get("input", "")).strip()
            prompt = str(record["instruction"]).strip() + (f"\n\n{inp}" if inp else "")
            messages = [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": str(record["output"])},
            ]
        else:
            return None

    clean_msgs: List[Dict[str, str]] = []
    for m in messages:
        role = str(m.get("role", "")).strip().lower()
        if role in ("human", "user"):
            role = "user"
        elif role in ("gpt", "model", "assistant"):
            role = "assistant"
        elif role == "system":
            role = "system"
        else:
            return None
        content = normalize_text(str(m.get("content", "")))
        if not content:
            return None
        clean_msgs.append({"role": role, "content": content})

    if len(clean_msgs) < 2 or clean_msgs[-1]["role"] != "assistant":
        return None
    if not any(m["role"] == "user" for m in clean_msgs):
        return None

    prov = dict(record.get("provenance") or {})
    source_repo = str(prov.get("source_repo") or record.get("source_repo") or "internal_trading_corpus")
    domain = str(prov.get("domain") or record.get("domain") or "trading")
    user_text = "\n".join(m["content"] for m in clean_msgs if m["role"] == "user")
    asst_text = clean_msgs[-1]["content"]
    rec_id = str(record.get("id") or _sha256_text(f"{source_repo}|{user_text}|{asst_text}"))

    return {
        "id": rec_id,
        "messages": clean_msgs,
        "provenance": {
            **prov,
            "source_repo": source_repo,
            "domain": domain,
            "prompt_sha256": _sha256_text(_normalize_for_match(user_text)),
            "full_sha256": _sha256_text(_normalize_for_match(user_text + "\n" + asst_text)),
        },
    }


def evaluate_record_quality(record: Dict[str, Any], *, min_chars: int = 12, max_chars: int = 32000) -> Dict[str, Any]:
    """Deterministic quality filter rejecting stubs, repetition loops, and broken formatting."""
    asst = record["messages"][-1]["content"]
    user = "\n".join(m["content"] for m in record["messages"] if m["role"] == "user")
    reasons: List[str] = []

    if len(user) < min_chars or len(asst) < min_chars:
        reasons.append("too_short")
    if len(user) + len(asst) > max_chars:
        reasons.append("too_long")
    if _STUB_PATTERNS.search(asst):
        reasons.append("stub_or_placeholder")
    if asst.count("```") % 2 != 0:
        reasons.append("unclosed_code_fence")

    words = _WORD_RE.findall(asst.lower())
    if len(words) >= 16:
        trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
        uniq_ratio = len(set(trigrams)) / max(len(trigrams), 1)
        if uniq_ratio < 0.45:
            reasons.append("repetitive_text")
    else:
        uniq_ratio = 1.0

    # Difficulty tiering (1=foundational, 2=intermediate, 3=hard multi-step/code/reasoning)
    has_think = "<|vincent_think|>" in asst
    has_code = "```" in asst or "def " in asst
    has_math = bool(re.search(r"[=+\-*/^]|\\frac|sharpe|drawdown|margin|pnl", asst, re.IGNORECASE))
    token_est = len(words)
    if has_think or (has_code and token_est >= 40) or token_est >= 120:
        difficulty = 3
    elif has_math or has_code or token_est >= 30:
        difficulty = 2
    else:
        difficulty = 1

    score = min(1.0, 0.4 + 0.3 * uniq_ratio + (0.15 if has_math or has_code else 0.0) + (0.15 if has_think else 0.0))
    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "quality_score": round(score, 4),
        "difficulty_tier": difficulty,
        "trigram_uniqueness": round(uniq_ratio, 4),
    }


def _shingles(text: str, k: int = 5) -> Set[int]:
    words = _WORD_RE.findall(unicodedata.normalize("NFKC", text).lower())
    if len(words) < k:
        tok = " ".join(words)
        return {int(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).hexdigest(), 16)} if tok else set()
    out: Set[int] = set()
    for i in range(len(words) - k + 1):
        sh = " ".join(words[i : i + k]).encode("utf-8")
        out.add(int(hashlib.blake2b(sh, digest_size=8).hexdigest(), 16) & ((1 << 60) - 1))
    return out


def _minhash_signature(shingles: Set[int]) -> np.ndarray:
    if not shingles:
        return np.zeros(64, dtype=np.uint64)
    arr = np.fromiter(shingles, dtype=np.uint64, count=len(shingles))[:, None]  # [S, 1]
    # Vectorized (a * x + b) mod P across 64 permutations
    vals = (arr * _MH_A[None, :] + _MH_B[None, :]) % np.uint64(_MERSENNE_P)
    return vals.min(axis=0)


class MinHashDeduplicator:
    """Exact SHA-256 + LSH MinHash near-duplicate remover with exact Jaccard check."""

    def __init__(self, *, jaccard_threshold: float = 0.85, bands: int = 16, shingle_k: int = 5) -> None:
        if 64 % bands != 0:
            raise ValueError("bands must divide 64")
        self.jaccard_threshold = jaccard_threshold
        self.bands = bands
        self.rows_per_band = 64 // bands
        self.shingle_k = shingle_k
        self._exact_hashes: Set[str] = set()
        self._buckets: Dict[Tuple[int, bytes], List[int]] = collections.defaultdict(list)
        self._stored_shingles: List[Set[int]] = []

    def is_duplicate_and_add(self, text: str) -> Tuple[bool, str]:
        norm = _normalize_for_match(text)
        h = _sha256_text(norm)
        if h in self._exact_hashes:
            return True, "exact"

        sh = _shingles(norm, k=self.shingle_k)
        sig = _minhash_signature(sh)
        candidate_ids: Set[int] = set()
        band_keys: List[Tuple[int, bytes]] = []
        for b in range(self.bands):
            sl = sig[b * self.rows_per_band : (b + 1) * self.rows_per_band].tobytes()
            key = (b, sl)
            band_keys.append(key)
            for cid in self._buckets.get(key, ()):
                candidate_ids.add(cid)

        for cid in candidate_ids:
            other = self._stored_shingles[cid]
            inter = len(sh & other)
            union = len(sh | other)
            if union > 0 and (inter / union) >= self.jaccard_threshold:
                return True, "near_lsh"

        doc_id = len(self._stored_shingles)
        self._exact_hashes.add(h)
        self._stored_shingles.append(sh)
        for key in band_keys:
            self._buckets[key].append(doc_id)
        return False, "unique"


class ContaminationGuard:
    """Multi-layer decontamination against held-out/independent test sets.

    Blocks:
    1. Exact normalized prompt/text SHA-256 matches
    2. 13-gram word substring overlaps
    3. Structured trading key collisions (parameter_signature, trade_id)
    4. Temporal boundary crossings (train timestamp >= earliest test timestamp)
    """

    def __init__(
        self,
        reference_texts: Sequence[str] = (),
        *,
        ngram_n: int = 13,
        blocked_param_signatures: Sequence[str] = (),
        blocked_trade_ids: Sequence[str] = (),
        earliest_test_timestamp_ms: Optional[int] = None,
    ) -> None:
        self.ngram_n = ngram_n
        self.exact_hashes: Set[str] = set()
        self.ngrams: Set[str] = set()
        self.blocked_param_signatures: Set[str] = set(blocked_param_signatures)
        self.blocked_trade_ids: Set[str] = set(blocked_trade_ids)
        self.earliest_test_timestamp_ms = earliest_test_timestamp_ms

        for txt in reference_texts:
            self.add_protected_text(txt)

    def add_protected_text(self, text: str) -> None:
        norm = _normalize_for_match(text)
        if not norm:
            return
        self.exact_hashes.add(_sha256_text(norm))
        words = norm.split()
        if len(words) >= self.ngram_n:
            for i in range(len(words) - self.ngram_n + 1):
                self.ngrams.add(" ".join(words[i : i + self.ngram_n]))

    def check(self, record: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        prov = record.get("provenance") or {}
        if prov.get("parameter_signature") and str(prov["parameter_signature"]) in self.blocked_param_signatures:
            return True, "parameter_signature_leak"
        if prov.get("trade_id") and str(prov["trade_id"]) in self.blocked_trade_ids:
            return True, "trade_id_leak"
        ts = prov.get("created_ms") or prov.get("timestamp_ms")
        if self.earliest_test_timestamp_ms is not None and ts is not None:
            if int(ts) >= self.earliest_test_timestamp_ms:
                return True, "temporal_boundary_crossing"

        full_text = " ".join(m["content"] for m in record.get("messages", []))
        norm = _normalize_for_match(full_text)
        if _sha256_text(norm) in self.exact_hashes:
            return True, "exact_test_overlap"
        for m in record.get("messages", []):
            mnorm = _normalize_for_match(m["content"])
            if _sha256_text(mnorm) in self.exact_hashes:
                return True, "message_exact_test_overlap"

        words = norm.split()
        if self.ngrams and len(words) >= self.ngram_n:
            for i in range(len(words) - self.ngram_n + 1):
                if " ".join(words[i : i + self.ngram_n]) in self.ngrams:
                    return True, f"{self.ngram_n}gram_test_overlap"
        return False, None


class PackedMemmapDataset:
    """Zero-copy streaming reader for packed uint32 tokens + int32 labels shards."""

    def __init__(self, shard_dir: Path) -> None:
        self.shard_dir = Path(shard_dir)
        meta = json.loads((self.shard_dir / "pack_manifest.json").read_text(encoding="utf-8"))
        self.meta = meta
        self.offsets: List[Tuple[int, int]] = [(int(a), int(b)) for a, b in meta["offsets"]]
        self.difficulties: List[int] = [int(d) for d in meta["difficulties"]]
        self.total_tokens = int(meta["total_tokens"])
        self._tokens = np.memmap(self.shard_dir / "tokens.bin", dtype=np.uint32, mode="r", shape=(self.total_tokens,))
        self._labels = np.memmap(self.shard_dir / "labels.bin", dtype=np.int32, mode="r", shape=(self.total_tokens,))

    def __len__(self) -> int:
        return len(self.offsets)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        start, end = self.offsets[idx]
        return {
            "input_ids": self._tokens[start:end].astype(np.int64),
            "labels": self._labels[start:end].astype(np.int64),
            "difficulty_tier": self.difficulties[idx],
        }


def write_packed_memmap_split(
    encoded_rows: Sequence[Dict[str, Any]],
    out_dir: Path,
    tokenizer_sha256: str,
) -> Dict[str, Any]:
    """Pack variable-length tokenized examples into contiguous memmap-ready binary files."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    total_tokens = sum(len(r["input_ids"]) for r in encoded_rows)
    tokens_path = out_dir / "tokens.bin"
    labels_path = out_dir / "labels.bin"

    offsets: List[List[int]] = []
    difficulties: List[int] = []
    if total_tokens > 0:
        tok_arr = np.memmap(tokens_path, dtype=np.uint32, mode="w+", shape=(total_tokens,))
        lab_arr = np.memmap(labels_path, dtype=np.int32, mode="w+", shape=(total_tokens,))
        cursor = 0
        for row in encoded_rows:
            ids = row["input_ids"]
            labs = row["labels"]
            n = len(ids)
            tok_arr[cursor : cursor + n] = np.asarray(ids, dtype=np.uint32)
            lab_arr[cursor : cursor + n] = np.asarray(labs, dtype=np.int32)
            offsets.append([cursor, cursor + n])
            difficulties.append(int(row.get("difficulty_tier", 1)))
            cursor += n
        tok_arr.flush()
        lab_arr.flush()
    else:
        tokens_path.write_bytes(b"")
        labels_path.write_bytes(b"")

    manifest = {
        "schema": "vincent-packed-memmap-v1",
        "tokenizer_sha256": tokenizer_sha256,
        "num_examples": len(encoded_rows),
        "total_tokens": total_tokens,
        "supervised_tokens": sum(int(r["supervised_tokens"]) for r in encoded_rows),
        "offsets": offsets,
        "difficulties": difficulties,
    }
    (out_dir / "pack_manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2), encoding="utf-8")
    return manifest


def process_and_partition_stream(
    raw_records: Iterable[Dict[str, Any]],
    tokenizer: VincentNeutralTokenizer,
    out_dir: Path,
    *,
    contamination_guard: Optional[ContaminationGuard] = None,
    max_length: int = 512,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    jaccard_threshold: float = 0.85,
) -> Dict[str, Any]:
    """End-to-end streaming preparation: normalize -> quality -> dedup -> decontam -> split -> pack."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dedup = MinHashDeduplicator(jaccard_threshold=jaccard_threshold)
    guard = contamination_guard or ContaminationGuard()

    stats = collections.Counter()
    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "validation": [], "independent_test": []}
    encoded_splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "validation": [], "independent_test": []}

    for raw in raw_records:
        stats["input_records"] += 1
        rec = normalize_chat_record(raw)
        if rec is None:
            stats["rejected_schema"] += 1
            continue

        qual = evaluate_record_quality(rec)
        if not qual["passed"]:
            stats["rejected_quality"] += 1
            continue

        full_str = "\n".join(m["content"] for m in rec["messages"])
        is_dup, dup_kind = dedup.is_duplicate_and_add(full_str)
        if is_dup:
            stats[f"rejected_dup_{dup_kind}"] += 1
            continue

        leaked, leak_reason = guard.check(rec)
        if leaked:
            stats["rejected_contaminated"] += 1
            stats[f"leak_{leak_reason}"] += 1
            continue

        enc = tokenizer.encode_chat(rec["messages"], max_length=max_length)
        if enc is None:
            stats["rejected_oversize"] += 1
            continue

        # Deterministic hash-grouped partitioning by prompt SHA-256 so paraphrases/same-prompt
        # items never straddle train and independent_test
        group_key = rec["provenance"].get("parameter_signature") or rec["provenance"]["prompt_sha256"]
        bucket = int(_sha256_text(str(group_key))[:8], 16) / float(0xFFFFFFFF)
        if bucket < test_ratio:
            split_name = "independent_test"
        elif bucket < test_ratio + val_ratio:
            split_name = "validation"
        else:
            split_name = "train"

        rec["quality"] = qual
        rec["partition"] = split_name
        splits[split_name].append(rec)
        encoded_splits[split_name].append({**enc, "difficulty_tier": qual["difficulty_tier"], "id": rec["id"]})
        stats[f"retained_{split_name}"] += 1

    # Write compressed JSONL splits + packed memmap binary shards
    split_manifests: Dict[str, Any] = {}
    for split_name in ("train", "validation", "independent_test"):
        gz_path = out_dir / f"{split_name}.jsonl.gz"
        h = hashlib.sha256()
        with gzip.GzipFile(filename=str(gz_path), mode="wb", mtime=0) as gzf:
            for row in splits[split_name]:
                line = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
                gzf.write(line)
                h.update(line)
        pack_meta = write_packed_memmap_split(
            encoded_splits[split_name], out_dir / f"packed_{split_name}", tokenizer.sha256()
        )
        split_manifests[split_name] = {
            "count": len(splits[split_name]),
            "jsonl_payload_sha256": h.hexdigest(),
            "packed_tokens": pack_meta["total_tokens"],
            "supervised_tokens": pack_meta["supervised_tokens"],
        }

    # Verify zero prompt overlap across final train vs validation vs independent_test
    train_hashes = {r["provenance"]["prompt_sha256"] for r in splits["train"]}
    val_hashes = {r["provenance"]["prompt_sha256"] for r in splits["validation"]}
    test_hashes = {r["provenance"]["prompt_sha256"] for r in splits["independent_test"]}
    if (train_hashes & test_hashes) or (val_hashes & test_hashes) or (train_hashes & val_hashes):
        raise RuntimeError("Cross-partition prompt leakage detected after splitting")

    report = {
        "schema": "vincent-dataset-preparation-receipt-v1",
        "status": "DATASET_PREPARED_AND_DECONTAMINATED",
        "stats": dict(stats),
        "splits": split_manifests,
        "zero_cross_partition_overlap_verified": True,
        "tokenizer_sha256": tokenizer.sha256(),
    }
    (out_dir / "preparation_receipt.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
