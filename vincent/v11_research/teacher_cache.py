"""Vincent AI V11 — Immutable Cached Multi-Teacher Schema, Validation & Fusion.

Implements:
1. Immutable cached-teacher shard schema (``vincent.v11.cached_teacher_shard.v2``)
   with mandatory provenance: teacher repo, 40-hex source revision, declared AND
   verified license receipt SHA-256, lineage metadata, tokenizer SHA-256, exact
   shard SHA-256, and explicit ``train``-only split enforcement (rejecting any
   heldout/eval/test contamination inside teacher caches).
2. Dual supervision support:
   - ``top_k_logits``: verified sparse next-token distributions aligned via exact
     UTF-8 byte spans.
   - ``sequence_level``: preferred supervision mode whenever compatible teacher
     logits cannot be obtained or byte-span coverage falls below threshold.
3. Uncertainty- and consensus-weighted multi-teacher fusion using inverse-entropy
   weighting and generalized Jensen-Shannon disagreement damping, plus deterministic
   deranged shuffled-teacher control generation and exact + n-gram + parameter
   signature leakage screening.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import tempfile
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .tokenizer_alignment import (
    CrossTokenizerVocabMap,
    align_sparse_teacher_steps,
    build_cross_tokenizer_vocab_map,
)

__all__ = [
    "CACHED_TEACHER_SCHEMA",
    "TeacherLineage",
    "CachedTeacherRow",
    "CachedTeacherShard",
    "FusedDistillationRecord",
    "compute_shard_sha256",
    "validate_cached_teacher_shard",
    "save_cached_teacher_shard",
    "load_cached_teacher_shard",
    "fuse_cached_teachers",
    "build_shuffled_teacher_control",
    "screen_split_leakage",
]

MAX_CACHE_FILE_BYTES = 64 * 1024**2
CACHED_TEACHER_SCHEMA = "vincent.v11.cached_teacher_shard.v2"
_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA64_RE = re.compile(r"^[0-9a-f]{64}$")
_WORD_RE = re.compile(r"[a-z0-9_]+")
_ALLOWED_CACHE_SPLITS = ("train", "replay")
_ALLOWED_SUPERVISION_MODES = ("top_k_logits", "sequence_level")


@dataclass(frozen=True)
class TeacherLineage:
    """Immutable provenance and rights metadata for a cached teacher shard."""

    teacher_id: str
    source_repo: str
    source_revision: str
    declared_license: str
    verified_license_receipt_sha256: str
    admitted: bool
    lineage_origin: str
    supervision_mode: str  # "top_k_logits" | "sequence_level"
    vocab_size: int
    tokenizer_sha256: str
    whitespace_style: str = "auto"
    base_weight: float = 1.0
    id_to_token: Mapping[int, str] = field(default_factory=dict)


@dataclass(frozen=True)
class CachedTeacherRow:
    """Single cached teacher output row (training/replay only — never heldout)."""

    sample_id: str
    domain: str
    split: str  # "train" | "replay" ONLY
    prompt: str
    teacher_response: str
    parameter_signature: Optional[str] = None
    expected_answer: Optional[str] = None
    teacher_byte_spans: Tuple[Tuple[int, int], ...] = ()
    step_token_ids: Tuple[Tuple[int, ...], ...] = ()
    step_token_probs: Tuple[Tuple[float, ...], ...] = ()
    verifier_passed: Optional[bool] = None


@dataclass(frozen=True)
class CachedTeacherShard:
    """Immutable, SHA-256-sealed cached teacher shard."""

    schema: str
    lineage: TeacherLineage
    rows: Tuple[CachedTeacherRow, ...]
    shard_sha256: str


@dataclass
class FusedDistillationRecord:
    """Student-tokenized training record with fused sparse logits or sequence-level supervision."""

    sample_id: str
    domain: str
    split: str
    prompt: str
    target_response: str
    expected_answer: Optional[str]
    parameter_signature: Optional[str]
    supervision_mode: str  # "top_k_logits" | "sequence_level"
    input_ids: List[int]
    labels: List[int]
    prompt_tokens: int
    supervised_tokens: int
    kd_positions: Dict[int, Tuple[List[int], List[float], float]]
    mean_mapped_mass: float
    mean_teacher_jsd: float
    active_teachers: Tuple[str, ...]
    sequence_consensus_weight: float


def _canonical_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _norm_text(text: str) -> str:
    return " ".join(_WORD_RE.findall(unicodedata.normalize("NFKC", text).lower()))


def compute_shard_sha256(lineage: TeacherLineage, rows: Sequence[CachedTeacherRow]) -> str:
    """Compute deterministic SHA-256 over lineage metadata and every cached row."""
    payload = {
        "schema": CACHED_TEACHER_SCHEMA,
        "lineage": {
            "teacher_id": lineage.teacher_id,
            "source_repo": lineage.source_repo,
            "source_revision": lineage.source_revision,
            "declared_license": lineage.declared_license,
            "verified_license_receipt_sha256": lineage.verified_license_receipt_sha256,
            "admitted": lineage.admitted,
            "lineage_origin": lineage.lineage_origin,
            "supervision_mode": lineage.supervision_mode,
            "vocab_size": int(lineage.vocab_size),
            "tokenizer_sha256": lineage.tokenizer_sha256,
            "whitespace_style": lineage.whitespace_style,
            "base_weight": float(lineage.base_weight),
            "id_to_token": {str(k): v for k, v in lineage.id_to_token.items()},
        },
        "rows": [
            {
                "sample_id": r.sample_id,
                "domain": r.domain,
                "split": r.split,
                "prompt": r.prompt,
                "teacher_response": r.teacher_response,
                "parameter_signature": r.parameter_signature,
                "expected_answer": r.expected_answer,
                "spans": [list(sp) for sp in r.teacher_byte_spans],
                "ids": [list(step) for step in r.step_token_ids],
                "probs": [[float(p) for p in step] for step in r.step_token_probs],
                "verifier_passed": r.verifier_passed,
            }
            for r in rows
        ],
    }
    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


def _estimate_shard_bytes(shard: CachedTeacherShard) -> int:
    total = sum(24 + len(token.encode("utf-8")) for token in shard.lineage.id_to_token.values())
    for r in shard.rows:
        total += sum(len(value.encode("utf-8")) for value in
                     (r.sample_id, r.domain, r.split, r.prompt, r.teacher_response,
                      r.expected_answer or "", r.parameter_signature or ""))
        total += len(r.teacher_byte_spans) * 16
        for step in r.step_token_ids:
            total += len(step) * 16
    return total


def validate_cached_teacher_shard(
    shard: CachedTeacherShard,
    *,
    max_shard_bytes: int = 64 * 1024 * 1024,
    max_rows: int = 8192,
    max_top_k: int = 64,
    require_train_only: bool = False,
) -> Dict[str, Any]:
    """Fail-closed validation of cached teacher provenance, licensing, splits, spans, and SHA-256."""
    if shard.schema != CACHED_TEACHER_SCHEMA:
        raise ValueError(f"Unsupported shard schema: {shard.schema!r}")

    lin = shard.lineage
    if lin.admitted is not True:
        raise PermissionError(
            f"Teacher shard {lin.teacher_id!r} ({lin.source_repo}) is not admitted (admitted={lin.admitted})"
        )
    if not lin.teacher_id or not lin.source_repo or not lin.lineage_origin:
        raise ValueError("Missing teacher_id, source_repo, or lineage_origin")
    if not _SHA40_RE.fullmatch(lin.source_revision):
        raise ValueError(f"Non-immutable source_revision (requires 40-hex): {lin.source_revision!r}")
    if not _SHA64_RE.fullmatch(lin.verified_license_receipt_sha256):
        raise ValueError("Missing or invalid verified_license_receipt_sha256 (requires 64-hex)")
    if not _SHA64_RE.fullmatch(lin.tokenizer_sha256):
        raise ValueError("Missing or invalid tokenizer_sha256 (requires 64-hex)")
    if not _SHA64_RE.fullmatch(shard.shard_sha256):
        raise ValueError("Invalid shard_sha256 format")
    if lin.supervision_mode not in _ALLOWED_SUPERVISION_MODES:
        raise ValueError(f"Unsupported supervision_mode: {lin.supervision_mode!r}")
    if (type(lin.vocab_size) is not int or not 2 <= lin.vocab_size <= 2_000_000
            or not math.isfinite(lin.base_weight) or lin.base_weight <= 0.0):
        raise ValueError("Invalid vocab_size or base_weight")
    if any(type(k) is not int or not 0 <= k < lin.vocab_size or not isinstance(v, str)
           for k, v in lin.id_to_token.items()):
        raise ValueError("Invalid teacher vocabulary map")
    if not shard.rows or len(shard.rows) > max_rows:
        raise ValueError(f"Row count out of bounds: {len(shard.rows)}")

    est_bytes = _estimate_shard_bytes(shard)
    if est_bytes > max_shard_bytes:
        raise ValueError(f"Shard byte cap exceeded ({est_bytes} > {max_shard_bytes})")

    expected_sha = compute_shard_sha256(lin, shard.rows)
    if shard.shard_sha256 != expected_sha:
        raise ValueError(f"Shard SHA-256 mismatch (tampered/corrupted): {lin.teacher_id!r}")

    allowed_splits = ("train",) if require_train_only else _ALLOWED_CACHE_SPLITS
    seen_ids: Set[str] = set()
    split_counts: Dict[str, int] = {}
    for row in shard.rows:
        if not row.sample_id or row.sample_id in seen_ids:
            raise ValueError(f"Duplicate or empty sample_id: {row.sample_id!r}")
        seen_ids.add(row.sample_id)
        if row.split not in allowed_splits:
            raise ValueError(
                f"Forbidden split {row.split!r} in teacher cache {lin.teacher_id!r}; "
                f"allowed={allowed_splits} (heldout/eval rows are strictly prohibited in teacher caches)"
            )
        split_counts[row.split] = split_counts.get(row.split, 0) + 1
        if not row.prompt.strip() or not row.teacher_response.strip():
            raise ValueError(f"Empty prompt or teacher_response in {row.sample_id!r}")

        if lin.supervision_mode == "top_k_logits":
            resp_bytes = len(row.teacher_response.encode("utf-8"))
            if (
                not row.teacher_byte_spans
                or len(row.teacher_byte_spans) != len(row.step_token_ids)
                or len(row.teacher_byte_spans) != len(row.step_token_probs)
            ):
                raise ValueError(f"top_k_logits span/distribution mismatch in {row.sample_id!r}")
            if row.teacher_byte_spans[0][0] != 0 or row.teacher_byte_spans[-1][1] != resp_bytes:
                raise ValueError(f"Byte spans do not cover exact response bytes in {row.sample_id!r}")
            prev_end = 0
            for st, en in row.teacher_byte_spans:
                if type(st) is not int or type(en) is not int or st != prev_end or en <= st:
                    raise ValueError(f"Non-contiguous byte span ({st}, {en}) in {row.sample_id!r}")
                prev_end = en
            for step_idx, (tids, probs) in enumerate(zip(row.step_token_ids, row.step_token_probs)):
                k = len(tids)
                if k == 0 or k != len(probs) or k > max_top_k or len(set(tids)) != k:
                    raise ValueError(f"Invalid sparse top-K distribution at {row.sample_id}[{step_idx}]")
                p_sum = 0.0
                for tid, prob in zip(tids, probs):
                    if type(tid) is not int or not 0 <= tid < lin.vocab_size:
                        raise ValueError(f"Token id {tid} out of range [0, {lin.vocab_size})")
                    if type(prob) not in (float, int) or not math.isfinite(prob) or prob <= 0.0 or prob > 1.0 + 1e-5:
                        raise ValueError(f"Invalid probability {prob} at {row.sample_id}[{step_idx}]")
                    p_sum += float(prob)
                if p_sum > 1.0 + 1e-4:
                    raise ValueError(f"Probability mass {p_sum} > 1.0 at {row.sample_id}[{step_idx}]")

    return {
        "teacher_id": lin.teacher_id,
        "source_repo": lin.source_repo,
        "source_revision": lin.source_revision,
        "supervision_mode": lin.supervision_mode,
        "rows": len(shard.rows),
        "split_counts": split_counts,
        "estimated_bytes": est_bytes,
        "shard_sha256": shard.shard_sha256,
        "verified": True,
    }


def save_cached_teacher_shard(shard: CachedTeacherShard, path: Path) -> Dict[str, Any]:
    """Validate and atomically persist a cached teacher shard to JSON."""
    audit = validate_cached_teacher_shard(shard)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serial = {
        "schema": shard.schema,
        "shard_sha256": shard.shard_sha256,
        "lineage": {
            "teacher_id": shard.lineage.teacher_id,
            "source_repo": shard.lineage.source_repo,
            "source_revision": shard.lineage.source_revision,
            "declared_license": shard.lineage.declared_license,
            "verified_license_receipt_sha256": shard.lineage.verified_license_receipt_sha256,
            "admitted": shard.lineage.admitted,
            "lineage_origin": shard.lineage.lineage_origin,
            "supervision_mode": shard.lineage.supervision_mode,
            "vocab_size": shard.lineage.vocab_size,
            "tokenizer_sha256": shard.lineage.tokenizer_sha256,
            "whitespace_style": shard.lineage.whitespace_style,
            "base_weight": shard.lineage.base_weight,
            "id_to_token": {str(k): v for k, v in shard.lineage.id_to_token.items()},
        },
        "rows": [
            {
                "sample_id": r.sample_id,
                "domain": r.domain,
                "split": r.split,
                "prompt": r.prompt,
                "teacher_response": r.teacher_response,
                "parameter_signature": r.parameter_signature,
                "expected_answer": r.expected_answer,
                "teacher_byte_spans": [list(sp) for sp in r.teacher_byte_spans],
                "step_token_ids": [list(s) for s in r.step_token_ids],
                "step_token_probs": [list(s) for s in r.step_token_probs],
                "verifier_passed": r.verifier_passed,
            }
            for r in shard.rows
        ],
    }
    tmp_fd, tmp_name = tempfile.mkstemp(prefix="v11-shard-", suffix=".tmp", dir=str(path.parent))
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump(serial, fh, indent=2, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return audit


def load_cached_teacher_shard(path: Path, *, require_train_only: bool = False) -> CachedTeacherShard:
    """Load and cryptographically verify a cached teacher shard from disk."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular cache file")
    with path.open("rb") as source:
        data = source.read(MAX_CACHE_FILE_BYTES + 1)
    if not 0 < len(data) <= MAX_CACHE_FILE_BYTES:
        raise ValueError("Cache file exceeds byte cap")
    return decode_cached_teacher_shard(json.loads(data), require_train_only=require_train_only)


def decode_cached_teacher_shard(raw: Mapping[str, Any], *, require_train_only: bool = False) -> CachedTeacherShard:
    lin_raw = raw["lineage"]
    token_map = lin_raw["id_to_token"]
    if any(not re.fullmatch("0|[1-9][0-9]{0,6}", key) or not isinstance(value, str)
           for key, value in token_map.items()):
        raise ValueError("Invalid serialized teacher vocabulary map")
    lineage = TeacherLineage(
        teacher_id=str(lin_raw["teacher_id"]),
        source_repo=str(lin_raw["source_repo"]),
        source_revision=str(lin_raw["source_revision"]),
        declared_license=str(lin_raw["declared_license"]),
        verified_license_receipt_sha256=str(lin_raw["verified_license_receipt_sha256"]),
        admitted=lin_raw["admitted"],
        lineage_origin=str(lin_raw["lineage_origin"]),
        supervision_mode=str(lin_raw["supervision_mode"]),
        vocab_size=lin_raw["vocab_size"],
        tokenizer_sha256=str(lin_raw["tokenizer_sha256"]),
        whitespace_style=str(lin_raw.get("whitespace_style", "auto")),
        base_weight=float(lin_raw.get("base_weight", 1.0)),
        id_to_token={int(k): v for k, v in token_map.items()},
    )
    rows = tuple(
        CachedTeacherRow(
            sample_id=str(r["sample_id"]),
            domain=str(r["domain"]),
            split=str(r["split"]),
            prompt=str(r["prompt"]),
            teacher_response=str(r["teacher_response"]),
            parameter_signature=r.get("parameter_signature"),
            expected_answer=r.get("expected_answer"),
            teacher_byte_spans=tuple((a, b) for a, b in r.get("teacher_byte_spans", [])),
            step_token_ids=tuple(tuple(st) for st in r.get("step_token_ids", [])),
            step_token_probs=tuple(tuple(st) for st in r.get("step_token_probs", [])),
            verifier_passed=r.get("verifier_passed"),
        )
        for r in raw["rows"]
    )
    shard = CachedTeacherShard(
        schema=str(raw["schema"]),
        lineage=lineage,
        rows=rows,
        shard_sha256=str(raw["shard_sha256"]),
    )
    validate_cached_teacher_shard(shard, require_train_only=require_train_only)
    return shard


def fuse_cached_teachers(
    student_tokenizer: Any,
    shards: Sequence[CachedTeacherShard],
    *,
    max_seq_len: int = 512,
    min_mapped_mass: float = 0.50,
    entropy_gamma: float = 0.25,
    disagreement_beta: float = 1.0,
    max_fused_top_k: int = 16,
    prefer_sequence_level_fallback: bool = True,
) -> Tuple[List[FusedDistillationRecord], Dict[str, Any]]:
    """Validate, align, and fuse M >= 1 cached teacher shards with automatic sequence-level fallback."""
    if not shards:
        raise ValueError("At least one CachedTeacherShard is required")
    if len({s.lineage.teacher_id for s in shards}) != len(shards):
        raise ValueError("Duplicate teacher_id across shards")

    teacher_audits: List[Dict[str, Any]] = []
    vocab_maps: Dict[str, CrossTokenizerVocabMap] = {}
    grouped: Dict[str, Dict[str, Dict[str, Any]]] = {}
    order: List[str] = []

    for shard in shards:
        audit = validate_cached_teacher_shard(shard)
        lin = shard.lineage
        vmap: Optional[CrossTokenizerVocabMap] = None
        if lin.supervision_mode == "top_k_logits":
            vmap = build_cross_tokenizer_vocab_map(
                student_tokenizer,
                teacher_id=lin.teacher_id,
                teacher_tokenizer_sha256=lin.tokenizer_sha256,
                teacher_vocab_size=lin.vocab_size,
                id_to_token=lin.id_to_token,
                whitespace_style=lin.whitespace_style,
            )
            vocab_maps[lin.teacher_id] = vmap
            audit["vocab_coverage_ratio"] = vmap.coverage_ratio
            audit["vocab_map_sha256"] = vmap.map_sha256
        else:
            audit["vocab_coverage_ratio"] = None
            audit["vocab_map_sha256"] = None
        teacher_audits.append(audit)

        for row in shard.rows:
            if lin.supervision_mode == "top_k_logits" and vmap is not None:
                aligned = align_sparse_teacher_steps(
                    student_tokenizer,
                    prompt=row.prompt,
                    target_response=row.teacher_response,
                    teacher_byte_spans=row.teacher_byte_spans,
                    step_distributions=list(zip(row.step_token_ids, row.step_token_probs)),
                    vocab_map=vmap,
                    max_seq_len=max_seq_len,
                    min_mapped_mass=min_mapped_mass,
                )
                if aligned is None:
                    continue
                entry = {
                    "row": row,
                    "mode": "top_k_logits"
                    if (aligned["aligned_positions"] and (not prefer_sequence_level_fallback or aligned["quality"].recommended_mode == "top_k_logits"))
                    else "sequence_level",
                    "input_ids": aligned["input_ids"],
                    "labels": aligned["labels"],
                    "prompt_tokens": aligned["prompt_tokens"],
                    "supervised_tokens": aligned["supervised_tokens"],
                    "aligned_positions": aligned["aligned_positions"],
                    "base_weight": float(lin.base_weight),
                }
            else:
                enc = student_tokenizer.encode_chat(
                    [{"role": "user", "content": row.prompt}, {"role": "assistant", "content": row.teacher_response}],
                    max_length=max_seq_len,
                )
                if enc is None:
                    continue
                entry = {
                    "row": row,
                    "mode": "sequence_level",
                    "input_ids": list(enc["input_ids"]),
                    "labels": list(enc["labels"]),
                    "prompt_tokens": int(enc["prompt_tokens"]),
                    "supervised_tokens": int(enc["supervised_tokens"]),
                    "aligned_positions": {},
                    "base_weight": float(lin.base_weight),
                }

            if row.sample_id not in grouped:
                grouped[row.sample_id] = {}
                order.append(row.sample_id)
            else:
                first_row: CachedTeacherRow = next(iter(grouped[row.sample_id].values()))["row"]
                if first_row.prompt != row.prompt or first_row.split != row.split:
                    raise ValueError(f"Cross-teacher prompt/split mismatch on sample_id={row.sample_id!r}")
            grouped[row.sample_id][lin.teacher_id] = entry

    records: List[FusedDistillationRecord] = []
    logit_mode_count = 0
    seq_mode_count = 0
    all_jsds: List[float] = []
    all_masses: List[float] = []

    for sid in order:
        t_map = grouped[sid]
        # Choose canonical reference response by weighted agreement (preferring verifier_passed=True)
        resp_weights: Dict[str, float] = {}
        for entry in t_map.values():
            r_txt = entry["row"].teacher_response
            bonus = 1.5 if entry["row"].verifier_passed is True else 1.0
            resp_weights[r_txt] = resp_weights.get(r_txt, 0.0) + entry["base_weight"] * bonus
        best_resp = max(resp_weights.items(), key=lambda kv: (kv[1], kv[0]))[0]
        total_rw = sum(resp_weights.values())
        seq_consensus = resp_weights[best_resp] / max(total_rw, 1e-8)

        compatible_entries = {
            tid: ent for tid, ent in sorted(t_map.items()) if ent["row"].teacher_response == best_resp
        }
        ref = next(iter(compatible_entries.values()))
        ref_row: CachedTeacherRow = ref["row"]
        shift_len = len(ref["input_ids"]) - 1

        kd_positions: Dict[int, Tuple[List[int], List[float], float]] = {}
        sample_jsds: List[float] = []
        sample_masses: List[float] = []

        for pos in range(shift_len):
            active: List[Tuple[str, Dict[str, Any], float]] = []
            for tid, ent in compatible_entries.items():
                if ent["mode"] != "top_k_logits":
                    continue
                info = ent["aligned_positions"].get(pos)
                if info is None:
                    continue
                w = ent["base_weight"] * info["mapped_mass"] * math.exp(-entropy_gamma * info["entropy"])
                if w > 0.0 and math.isfinite(w):
                    active.append((tid, info, w))
            if not active:
                continue
            w_sum = sum(w for _, _, w in active)
            mixture: Dict[int, float] = {}
            weighted_h = 0.0
            weighted_mass = 0.0
            for _, info, raw_w in active:
                alpha = raw_w / w_sum
                weighted_h += alpha * info["entropy"]
                weighted_mass += alpha * info["mapped_mass"]
                for tok_id, prob in info["probs"].items():
                    mixture[tok_id] = mixture.get(tok_id, 0.0) + alpha * prob
            mix_sum = sum(mixture.values())
            if mix_sum <= 0.0:
                continue
            h_mix = -sum((v / mix_sum) * math.log(max(v / mix_sum, 1e-12)) for v in mixture.values())
            jsd = max(0.0, h_mix - weighted_h)
            pos_weight = float(math.exp(-disagreement_beta * jsd) * weighted_mass)
            top_items = sorted(mixture.items(), key=lambda kv: (-kv[1], kv[0]))[:max_fused_top_k]
            top_sum = sum(v for _, v in top_items)
            kd_positions[pos] = (
                [int(k) for k, _ in top_items],
                [float(v / top_sum) for _, v in top_items],
                pos_weight,
            )
            sample_jsds.append(jsd)
            sample_masses.append(weighted_mass)
            all_jsds.append(jsd)
            all_masses.append(weighted_mass)

        mode = "top_k_logits" if kd_positions else "sequence_level"
        if mode == "top_k_logits":
            logit_mode_count += 1
        else:
            seq_mode_count += 1

        records.append(
            FusedDistillationRecord(
                sample_id=sid,
                domain=ref_row.domain,
                split=ref_row.split,
                prompt=ref_row.prompt,
                target_response=best_resp,
                expected_answer=ref_row.expected_answer,
                parameter_signature=ref_row.parameter_signature,
                supervision_mode=mode,
                input_ids=list(ref["input_ids"]),
                labels=list(ref["labels"]),
                prompt_tokens=ref["prompt_tokens"],
                supervised_tokens=ref["supervised_tokens"],
                kd_positions=kd_positions,
                mean_mapped_mass=sum(sample_masses) / len(sample_masses) if sample_masses else 0.0,
                mean_teacher_jsd=sum(sample_jsds) / len(sample_jsds) if sample_jsds else 0.0,
                active_teachers=tuple(sorted(compatible_entries.keys())),
                sequence_consensus_weight=round(seq_consensus, 4),
            )
        )

    return records, {
        "schema": "vincent.v11.cached_teacher_fusion_audit.v1",
        "teacher_count": len(shards),
        "fused_records": len(records),
        "top_k_logits_records": logit_mode_count,
        "sequence_level_records": seq_mode_count,
        "mean_mapped_mass": round(sum(all_masses) / len(all_masses), 4) if all_masses else 0.0,
        "mean_teacher_jsd": round(sum(all_jsds) / len(all_jsds), 4) if all_jsds else 0.0,
        "teachers": teacher_audits,
    }


def build_shuffled_teacher_control(
    records: Sequence[FusedDistillationRecord], *, seed: int = 20261215, match_support: bool = False
) -> List[FusedDistillationRecord]:
    """Deterministic deranged permutation of teacher targets for compute-matched control."""
    n = len(records)
    if n < 2:
        raise ValueError("Shuffled-teacher control requires >= 2 records")
    rng = random.Random(seed)
    perm = list(range(n))
    rng.shuffle(perm)
    for i in range(n):
        if perm[i] == i:
            j = (i + 1) % n
            perm[i], perm[j] = perm[j], perm[i]

    if match_support:
        active = [i for i, r in enumerate(records) if r.kd_positions]
        if len(active) < 2:
            raise ValueError("At least two active KD records are needed for the shuffled null")
        rng.shuffle(active)
        perm = list(range(n))
        for source, donor in zip(active, active[1:] + active[:1]):
            perm[source] = donor

    out: List[FusedDistillationRecord] = []
    for i, rec in enumerate(records):
        donor = records[perm[i]]
        donor_vals = list(donor.kd_positions.values())
        new_kd: Dict[int, Tuple[List[int], List[float], float]] = {}
        if donor_vals:
            for idx, pos in enumerate(sorted(rec.kd_positions.keys())):
                ids, probs, w = donor_vals[idx % len(donor_vals)]
                new_kd[pos] = (list(ids), list(probs), float(w))
        out.append(
            FusedDistillationRecord(
                sample_id=rec.sample_id,
                domain=rec.domain,
                split=rec.split,
                prompt=rec.prompt,
                target_response=rec.target_response,
                expected_answer=rec.expected_answer,
                parameter_signature=rec.parameter_signature,
                supervision_mode=rec.supervision_mode,
                input_ids=list(rec.input_ids),
                labels=list(rec.labels),
                prompt_tokens=rec.prompt_tokens,
                supervised_tokens=rec.supervised_tokens,
                kd_positions=new_kd,
                mean_mapped_mass=donor.mean_mapped_mass,
                mean_teacher_jsd=donor.mean_teacher_jsd,
                active_teachers=rec.active_teachers,
                sequence_consensus_weight=donor.sequence_consensus_weight,
            )
        )
    return out


def screen_split_leakage(
    train_or_replay_texts: Sequence[Tuple[str, str, Optional[str]]],
    heldout_texts: Sequence[Tuple[str, str, Optional[str]]],
    *,
    ngram_n: int = 8,
    fail_on_leak: bool = True,
) -> Dict[str, Any]:
    """Check exact text, word n-gram, and structured parameter-signature leakage against heldout."""
    if ngram_n < 3:
        raise ValueError("ngram_n must be >= 3")

    def _ngrams(txt: str) -> Set[str]:
        words = _norm_text(txt).split()
        if len(words) < ngram_n:
            return set()
        return {" ".join(words[i : i + ngram_n]) for i in range(len(words) - ngram_n + 1)}

    held_hashes: Set[str] = set()
    held_ngrams: Set[str] = set()
    held_sigs: Set[str] = set()
    for _, prompt, sig in heldout_texts:
        nt = _norm_text(prompt)
        if nt:
            held_hashes.add(hashlib.sha256(nt.encode("utf-8")).hexdigest())
            held_ngrams.update(_ngrams(prompt))
        if sig:
            held_sigs.add(str(sig))

    exact_leaks: List[str] = []
    ngram_leaks: List[str] = []
    sig_leaks: List[str] = []
    for sample_id, prompt, sig in train_or_replay_texts:
        nt = _norm_text(prompt)
        h = hashlib.sha256(nt.encode("utf-8")).hexdigest() if nt else ""
        if h and h in held_hashes:
            exact_leaks.append(sample_id)
        elif held_ngrams and (_ngrams(prompt) & held_ngrams):
            ngram_leaks.append(sample_id)
        if sig and str(sig) in held_sigs:
            sig_leaks.append(sample_id)

    clean = not (exact_leaks or ngram_leaks or sig_leaks)
    report = {
        "schema": "vincent.v11.split_leakage_audit.v1",
        "train_or_replay_checked": len(train_or_replay_texts),
        "heldout_checked": len(heldout_texts),
        "ngram_n": ngram_n,
        "exact_leaks": exact_leaks,
        "ngram_leaks": ngram_leaks,
        "parameter_signature_leaks": sig_leaks,
        "contamination_clean": clean,
    }
    if fail_on_leak and not clean:
        raise ValueError(
            f"Leakage detected against heldout split: exact={exact_leaks[:5]}, "
            f"ngram={ngram_leaks[:5]}, param_sig={sig_leaks[:5]}"
        )
    return report
