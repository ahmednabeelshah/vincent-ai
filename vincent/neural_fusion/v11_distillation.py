"""Vincent AI V11 — Auditable Multi-Teacher Knowledge Distillation.

Model-neutral, CPU-first (with optional CUDA/Databricks acceleration) multi-teacher
distillation for standalone ``VincentNativeLM`` checkpoints:

1. Provenance & rights enforcement: immutable 40-hex revision, explicit
   ``admitted=True``, SHA-256 verification, and bounded byte/sample caps.
2. Verified cross-tokenizer alignment: aligns arbitrary heterogeneous teacher
   tokenizers to ``VincentNeutralTokenizer`` via exact UTF-8 byte-span boundaries
   and probability-conserving vocabulary projection, masking low-coverage steps.
3. Uncertainty- & consensus-weighted fusion: combines M >= 1 peer teachers using
   inverse-entropy weighting and generalized Jensen-Shannon disagreement damping,
   without privileging any source backbone.
4. NaN-safe sparse KL + relational feature distillation + replay-only retention:
   all probability math runs in FP32, empty masks return exact zero, parent KL is
   applied exclusively to verified replay rows, and non-finite gradients trigger
   step rollback rather than corrupting weights.
5. Leakage prevention & matched-control auditing: verifies train/replay/heldout
   disjointness (exact + word n-gram) and evaluates ``parent`` vs ``sft_control``
   vs ``shuffled_teacher_control`` vs ``multi_teacher_kd`` under identical budgets.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .native_contextual_research import paired_exact_report
from .v10_fusion import anchor_bridge, cosine_lr, normalize_token_string, v10_param_groups
from .vincent_native.architecture import VincentNativeLM
from .vincent_native.tokenizer import VincentNeutralTokenizer

__all__ = [
    "TeacherSpec",
    "SparseStepDistribution",
    "TeacherSample",
    "TeacherArtifact",
    "VerifiedVocabMap",
    "DistilledExample",
    "V11DistillationConfig",
    "compute_artifact_sha256",
    "validate_teacher_artifact",
    "student_token_bytes",
    "student_byte_spans",
    "build_verified_vocab_map",
    "align_teacher_sample_to_student",
    "fuse_multi_teacher_targets",
    "shuffle_teacher_targets",
    "verify_disjoint_splits",
    "FeatureProjectorBank",
    "v11_distillation_loss",
    "V11MultiTeacherDistiller",
    "evaluate_model_split",
    "evaluate_matched_controls",
]

_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA64_RE = re.compile(r"^[0-9a-f]{64}$")
_WORD_RE = re.compile(r"[a-z0-9_]+")


@dataclass(frozen=True)
class TeacherSpec:
    """Immutable identity and admission metadata for one peer teacher."""

    teacher_id: str
    repo: str
    revision: str
    admitted: bool
    vocab_size: int
    tokenizer_sha256: str
    id_to_token: Mapping[int, str]
    id_to_bytes: Optional[Mapping[int, bytes]] = None
    hidden_dim: Optional[int] = None
    base_weight: float = 1.0
    whitespace_style: str = "auto"  # "auto" | "sentencepiece" | "byte_bpe" | "raw"


@dataclass(frozen=True)
class SparseStepDistribution:
    """Memory-bounded top-K next-token distribution at one teacher response step."""

    token_ids: Tuple[int, ...]
    probs: Tuple[float, ...]


@dataclass(frozen=True)
class TeacherSample:
    """Auditable per-example teacher output aligned by exact UTF-8 byte spans."""

    sample_id: str
    prompt: str
    target_response: str
    split: str  # "train" | "replay" | "heldout"
    teacher_byte_spans: Tuple[Tuple[int, int], ...]
    step_distributions: Tuple[SparseStepDistribution, ...]
    expected_answer: Optional[str] = None
    pooled_feature: Optional[Tuple[float, ...]] = None


@dataclass(frozen=True)
class TeacherArtifact:
    """Complete verified bundle of offline teacher outputs for one peer."""

    spec: TeacherSpec
    samples: Tuple[TeacherSample, ...]
    artifact_sha256: str


@dataclass(frozen=True)
class VerifiedVocabMap:
    """Deterministic teacher-vocab -> student-next-token projection table."""

    teacher_id: str
    student_tokenizer_sha256: str
    teacher_to_student: Mapping[int, int]
    exact_byte_matches: int
    prefix_byte_matches: int
    unmapped_tokens: int
    collision_merges: int
    coverage_ratio: float
    map_sha256: str


@dataclass
class DistilledExample:
    """Tokenized student example with fused sparse multi-teacher targets."""

    sample_id: str
    split: str
    prompt: str
    target_response: str
    expected_answer: Optional[str]
    input_ids: List[int]
    labels: List[int]
    prompt_tokens: int
    supervised_tokens: int
    kd_ids: List[List[int]]
    kd_probs: List[List[float]]
    kd_weights: List[float]
    mean_mapped_mass: float
    mean_teacher_jsd: float
    active_teachers: Tuple[str, ...]
    teacher_features: Dict[str, List[float]] = field(default_factory=dict)


@dataclass(frozen=True)
class V11DistillationConfig:
    """CPU-first bounded hyperparameters for V11 multi-teacher distillation."""

    steps: int = 16
    batch_size: int = 2
    grad_accum_steps: int = 1
    max_seq_len: int = 256
    trunk_lr: float = 1e-3
    bridge_lr: float = 3e-3
    projector_lr: float = 3e-3
    warmup_steps: int = 3
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    temperature: float = 2.0
    kd_weight: float = 0.5
    feature_weight: float = 0.2
    relational_weight: float = 0.1
    replay_ce_weight: float = 0.5
    replay_kl_weight: float = 0.4
    aux_loss_coef: float = 0.01
    entropy_gamma: float = 0.25
    disagreement_beta: float = 1.0
    min_mapped_mass: float = 0.5
    max_fused_top_k: int = 16
    require_exact_span_end: bool = False
    # Negative-transfer guard: a teacher's weight at a position is scaled by
    # max(p_teacher(gold student token), gold_floor) ** gold_agreement_power, so a teacher that
    # contradicts the verified response is damped. Set power to 0.0 to disable.
    gold_agreement_power: float = 0.5
    gold_floor: float = 0.02
    ngram_leak_n: int = 8
    max_artifact_bytes: int = 64 * 1024 * 1024
    max_samples_per_teacher: int = 4096
    max_top_k_per_step: int = 64
    device: str = "cpu"
    use_bf16_autocast: bool = False
    num_cpu_threads: int = 2
    seed: int = 20261215
    freeze_peer_substrings: Tuple[str, ...] = ("expert",)


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _normalize_text_for_leakage(text: str) -> str:
    return " ".join(_WORD_RE.findall(unicodedata.normalize("NFKC", text).lower()))


def compute_artifact_sha256(spec: TeacherSpec, samples: Sequence[TeacherSample]) -> str:
    """Deterministic content digest covering teacher identity and every sample."""
    payload = {
        "schema": "vincent-v11-teacher-artifact-v1",
        "teacher_id": spec.teacher_id,
        "repo": spec.repo,
        "revision": spec.revision,
        "vocab_size": int(spec.vocab_size),
        "tokenizer_sha256": spec.tokenizer_sha256,
        "hidden_dim": spec.hidden_dim,
        "samples": [
            {
                "id": s.sample_id,
                "split": s.split,
                "prompt": s.prompt,
                "resp": s.target_response,
                "spans": [list(sp) for sp in s.teacher_byte_spans],
                "steps": [
                    {"ids": list(d.token_ids), "probs": [round(float(p), 8) for p in d.probs]}
                    for d in s.step_distributions
                ],
                "feat": [round(float(v), 6) for v in s.pooled_feature] if s.pooled_feature is not None else None,
            }
            for s in samples
        ],
    }
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def _estimate_artifact_bytes(artifact: TeacherArtifact) -> int:
    total = 0
    for s in artifact.samples:
        total += len(s.prompt.encode("utf-8")) + len(s.target_response.encode("utf-8"))
        total += len(s.teacher_byte_spans) * 16
        for d in s.step_distributions:
            total += len(d.token_ids) * 16
        if s.pooled_feature is not None:
            total += len(s.pooled_feature) * 4
    return total


def validate_teacher_artifact(
    artifact: TeacherArtifact,
    *,
    max_artifact_bytes: int = 64 * 1024 * 1024,
    max_samples: int = 4096,
    max_top_k: int = 64,
) -> Dict[str, Any]:
    """Fail-closed validation of teacher admission, revision, SHA-256, bounds, and finiteness."""
    spec = artifact.spec
    if spec.admitted is not True:
        raise PermissionError(f"Teacher {spec.teacher_id} ({spec.repo}) is not explicitly admitted")
    if not spec.teacher_id or not spec.repo or not _SHA40_RE.fullmatch(spec.revision):
        raise ValueError(f"Invalid immutable teacher revision for {spec.teacher_id}")
    if not _SHA64_RE.fullmatch(spec.tokenizer_sha256):
        raise ValueError(f"Invalid tokenizer_sha256 for {spec.teacher_id}")
    if not _SHA64_RE.fullmatch(artifact.artifact_sha256):
        raise ValueError(f"Invalid artifact_sha256 format for {spec.teacher_id}")
    if spec.vocab_size < 2 or not math.isfinite(spec.base_weight) or spec.base_weight <= 0.0:
        raise ValueError(f"Invalid vocab_size or base_weight for {spec.teacher_id}")
    if not artifact.samples or len(artifact.samples) > max_samples:
        raise ValueError(f"Sample count out of bounds for {spec.teacher_id}: {len(artifact.samples)}")

    est_bytes = _estimate_artifact_bytes(artifact)
    if est_bytes > max_artifact_bytes:
        raise ValueError(f"Teacher artifact {spec.teacher_id} exceeds byte cap ({est_bytes} > {max_artifact_bytes})")

    expected_sha = compute_artifact_sha256(spec, artifact.samples)
    if artifact.artifact_sha256 != expected_sha:
        raise ValueError(f"Teacher artifact SHA-256 mismatch for {spec.teacher_id}")

    seen_ids: Set[str] = set()
    for s in artifact.samples:
        if not s.sample_id or s.sample_id in seen_ids:
            raise ValueError(f"Duplicate or empty sample_id in {spec.teacher_id}: {s.sample_id!r}")
        seen_ids.add(s.sample_id)
        if s.split not in ("train", "replay", "heldout"):
            raise ValueError(f"Invalid split {s.split!r} in {spec.teacher_id}:{s.sample_id}")
        if not s.prompt.strip() or not s.target_response.strip():
            raise ValueError(f"Empty prompt/response in {spec.teacher_id}:{s.sample_id}")

        resp_len = len(s.target_response.encode("utf-8"))
        spans = s.teacher_byte_spans
        if not spans or len(spans) != len(s.step_distributions):
            raise ValueError(f"Span/distribution length mismatch in {spec.teacher_id}:{s.sample_id}")
        if spans[0][0] != 0 or spans[-1][1] != resp_len:
            raise ValueError(f"Teacher byte spans do not cover exact response bytes in {spec.teacher_id}:{s.sample_id}")
        prev_end = 0
        for st, en in spans:
            if type(st) is not int or type(en) is not int or st != prev_end or en <= st:
                raise ValueError(f"Non-contiguous or invalid byte span ({st}, {en}) in {spec.teacher_id}:{s.sample_id}")
            prev_end = en

        for step_idx, dist in enumerate(s.step_distributions):
            k = len(dist.token_ids)
            if k == 0 or k != len(dist.probs) or k > max_top_k:
                raise ValueError(f"Invalid sparse top-K size at {spec.teacher_id}:{s.sample_id}[{step_idx}]")
            if len(set(dist.token_ids)) != k:
                raise ValueError(f"Duplicate token_ids in sparse step at {spec.teacher_id}:{s.sample_id}[{step_idx}]")
            prob_sum = 0.0
            for tid, prob in zip(dist.token_ids, dist.probs):
                if type(tid) is not int or not 0 <= tid < spec.vocab_size:
                    raise ValueError(f"Teacher token id {tid} out of range [0, {spec.vocab_size})")
                if not math.isfinite(prob) or prob <= 0.0 or prob > 1.0 + 1e-5:
                    raise ValueError(f"Invalid probability {prob} at {spec.teacher_id}:{s.sample_id}[{step_idx}]")
                prob_sum += float(prob)
            if prob_sum > 1.0 + 1e-4:
                raise ValueError(f"Step probability mass {prob_sum} exceeds 1.0 in {spec.teacher_id}:{s.sample_id}")

        if s.pooled_feature is not None:
            if spec.hidden_dim is None or len(s.pooled_feature) != spec.hidden_dim:
                raise ValueError(f"Feature dimension mismatch in {spec.teacher_id}:{s.sample_id}")
            if any(not math.isfinite(v) for v in s.pooled_feature):
                raise ValueError(f"Non-finite pooled feature in {spec.teacher_id}:{s.sample_id}")

    return {
        "teacher_id": spec.teacher_id,
        "repo": spec.repo,
        "revision": spec.revision,
        "samples": len(artifact.samples),
        "estimated_bytes": est_bytes,
        "artifact_sha256": artifact.artifact_sha256,
        "verified": True,
    }


def student_token_bytes(tokenizer: VincentNeutralTokenizer, token_id: int) -> bytes:
    """Return exact UTF-8 byte sequence emitted by one VincentNeutralTokenizer id."""
    if token_id in tokenizer.id_to_bytes:
        return tokenizer.id_to_bytes[token_id]
    if token_id in tokenizer.id_to_special:
        return tokenizer.id_to_special[token_id].encode("utf-8")
    raise ValueError(f"Unknown VincentNeutralTokenizer token_id: {token_id}")


def student_byte_spans(tokenizer: VincentNeutralTokenizer, text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
    """Encode ``text`` and return exact contiguous UTF-8 byte spans, verified losslessly."""
    ids = tokenizer.encode(text)
    raw_expected = text.encode("utf-8")
    spans: List[Tuple[int, int]] = []
    rebuilt = bytearray()
    cursor = 0
    for tid in ids:
        b = student_token_bytes(tokenizer, tid)
        if not b:
            raise ValueError(f"Empty byte span for token_id {tid}")
        rebuilt.extend(b)
        spans.append((cursor, cursor + len(b)))
        cursor += len(b)
    if bytes(rebuilt) != raw_expected:
        raise ValueError("Student tokenizer failed exact UTF-8 byte-span round-trip")
    return ids, spans


def _gpt2_unicode_to_byte() -> Dict[str, int]:
    """Inverse of the GPT-2 byte-level BPE ``bytes_to_unicode`` table (exact, 256 entries)."""
    keep = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    bs = list(keep)
    cs = list(keep)
    n = 0
    for b in range(256):
        if b not in keep:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_U2B = _gpt2_unicode_to_byte()
# G-dot (space), C-dot (LF), TAB and CR markers of GPT-2 style byte-level BPE.
_BYTE_BPE_MARKERS = frozenset(chr(c) for c in (0x120, 0x10A, 0x109, 0x10D))
_NAMED_SPECIALS = frozenset(
    {"<s>", "</s>", "<unk>", "<pad>", "<bos>", "<eos>", "<mask>", "<sep>", "<cls>", "[cls]", "[sep]", "[pad]", "[unk]", "[mask]"}
)
_BYTE_FALLBACK_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


def _is_teacher_special_token(token: str) -> bool:
    low = token.lower()
    if token.startswith("<|") and token.endswith("|>"):
        return True
    return low in _NAMED_SPECIALS


def _teacher_token_to_bytes(token: str, style: str) -> Optional[bytes]:
    """Exact bytes for one teacher token string, or None when it is a control/special token.

    Corrections over the first V11 version: GPT-2 byte-level BPE is decoded with the real
    256-entry table (so non-ASCII characters such as U+00E9 are two bytes, not four), SentencePiece
    byte-fallback pieces ``<0xHH>`` map to the single byte, and ordinary angle-bracket text such as
    ``<div>`` is no longer misclassified as a special token.
    """
    if not token:
        return None
    if _is_teacher_special_token(token):
        return None
    m = _BYTE_FALLBACK_RE.match(token)
    if m is not None and style in ("auto", "sentencepiece"):
        return bytes([int(m.group(1), 16)])
    if style == "byte_bpe" or (style == "auto" and any(ch in _BYTE_BPE_MARKERS for ch in token)):
        if all(ch in _GPT2_U2B for ch in token):
            return bytes(_GPT2_U2B[ch] for ch in token) or None
        if style == "byte_bpe":
            return None  # not a valid byte-level token: refuse instead of guessing
    s = token
    if style in ("auto", "sentencepiece") and "\u2581" in s:
        s = s.replace("\u2581", " ")
    if style in ("auto", "byte_bpe"):
        if "\u0120" in s:
            s = s.replace("\u0120", " ")
        if "\u010a" in s:
            s = s.replace("\u010a", "\n")
    if style == "auto" and s.startswith("##") and len(s) > 2:
        s = s[2:]
    raw = s.encode("utf-8")
    return raw if raw else None


def build_verified_vocab_map(
    student_tokenizer: VincentNeutralTokenizer,
    teacher_spec: TeacherSpec,
) -> VerifiedVocabMap:
    """Build deterministic teacher_id -> Vincent next-token-id map with coverage audit."""
    bytes_to_student: Dict[bytes, int] = {}
    norm_to_student: Dict[str, int] = {}
    for sid, b in sorted(student_tokenizer.id_to_bytes.items()):
        if b not in bytes_to_student:
            bytes_to_student[b] = sid
        try:
            decoded = b.decode("utf-8")
        except UnicodeDecodeError:
            decoded = ""
        if decoded:
            nk = normalize_token_string(decoded)
            if nk and nk not in norm_to_student:
                norm_to_student[nk] = sid

    mapping: Dict[int, int] = {}
    exact_cnt = 0
    prefix_cnt = 0
    unmapped_cnt = 0
    student_targets_seen: Dict[int, int] = {}

    all_tids = sorted(set(teacher_spec.id_to_token.keys()) | set((teacher_spec.id_to_bytes or {}).keys()))
    for tid in all_tids:
        if not 0 <= tid < teacher_spec.vocab_size:
            raise ValueError(f"Vocab entry {tid} outside teacher vocab_size {teacher_spec.vocab_size}")
        raw_b: Optional[bytes] = None
        if teacher_spec.id_to_bytes is not None and tid in teacher_spec.id_to_bytes:
            raw_b = teacher_spec.id_to_bytes[tid]
        elif tid in teacher_spec.id_to_token:
            raw_b = _teacher_token_to_bytes(teacher_spec.id_to_token[tid], teacher_spec.whitespace_style)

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
        elif tid in teacher_spec.id_to_token:
            tok_str = teacher_spec.id_to_token[tid]
            if tok_str in student_tokenizer.special_to_id:
                target_sid = student_tokenizer.special_to_id[tok_str]
                exact_cnt += 1
            else:
                nk = normalize_token_string(tok_str)
                if nk and nk in norm_to_student:
                    target_sid = norm_to_student[nk]
                    prefix_cnt += 1

        if target_sid is not None:
            mapping[int(tid)] = int(target_sid)
            student_targets_seen[target_sid] = student_targets_seen.get(target_sid, 0) + 1
        else:
            unmapped_cnt += 1

    total = max(len(all_tids), 1)
    collisions = sum(cnt - 1 for cnt in student_targets_seen.values() if cnt > 1)
    map_digest = hashlib.sha256(
        _canonical_json_bytes(
            {
                "teacher_id": teacher_spec.teacher_id,
                "student_sha": student_tokenizer.sha256(),
                "pairs": [[k, mapping[k]] for k in sorted(mapping)],
            }
        )
    ).hexdigest()

    return VerifiedVocabMap(
        teacher_id=teacher_spec.teacher_id,
        student_tokenizer_sha256=student_tokenizer.sha256(),
        teacher_to_student=mapping,
        exact_byte_matches=exact_cnt,
        prefix_byte_matches=prefix_cnt,
        unmapped_tokens=unmapped_cnt,
        collision_merges=collisions,
        coverage_ratio=round((exact_cnt + prefix_cnt) / float(total), 4),
        map_sha256=map_digest,
    )


def align_teacher_sample_to_student(
    student_tokenizer: VincentNeutralTokenizer,
    sample: TeacherSample,
    vocab_map: VerifiedVocabMap,
    *,
    max_seq_len: int = 256,
    min_mapped_mass: float = 0.5,
    require_exact_span_end: bool = False,
) -> Optional[Dict[str, Any]]:
    """Align one teacher sample onto student causal shift positions via exact byte boundaries."""
    messages = [
        {"role": "user", "content": sample.prompt},
        {"role": "assistant", "content": sample.target_response},
    ]
    encoded = student_tokenizer.encode_chat(messages, max_length=max_seq_len)
    if encoded is None:
        return None

    prompt_len = int(encoded["prompt_tokens"])
    full_ids: List[int] = list(encoded["input_ids"])
    labels: List[int] = list(encoded["labels"])
    resp_ids, s_spans = student_byte_spans(student_tokenizer, sample.target_response)
    if full_ids[prompt_len : prompt_len + len(resp_ids)] != resp_ids:
        raise ValueError(f"Assistant response token slice mismatch for sample {sample.sample_id}")

    s_start_map: Dict[int, Tuple[int, int]] = {st: (idx, en) for idx, (st, en) in enumerate(s_spans)}
    aligned_positions: Dict[int, Dict[str, Any]] = {}
    matched_steps = 0
    exact_span_steps = 0
    low_mass_masked = 0
    longer_span_skipped = 0

    for (tb, te), step_dist in zip(sample.teacher_byte_spans, sample.step_distributions):
        if tb not in s_start_map:
            continue
        k, se = s_start_map[tb]
        exact_end = se == te
        if se > te:
            # The student's canonical token is longer than the teacher's token. The teacher
            # distribution here covers only a byte prefix of the student's token, so projecting it
            # would put mass on non-canonical shorter student tokens. Marginalising correctly needs
            # the teacher's chained continuation, which is not in a top-K step artifact: skip.
            longer_span_skipped += 1
            continue
        if require_exact_span_end and not exact_end:
            continue
        matched_steps += 1
        if exact_end:
            exact_span_steps += 1

        projected: Dict[int, float] = {}
        mapped_mass = 0.0
        for t_tid, prob in zip(step_dist.token_ids, step_dist.probs):
            s_tid = vocab_map.teacher_to_student.get(t_tid)
            if s_tid is None:
                continue
            p_val = float(prob)
            projected[s_tid] = projected.get(s_tid, 0.0) + p_val
            mapped_mass += p_val

        if mapped_mass < min_mapped_mass or not projected:
            low_mass_masked += 1
            continue

        inv_mass = 1.0 / mapped_mass
        norm_probs = {sid: p * inv_mass for sid, p in projected.items()}
        entropy = -sum(p * math.log(max(p, 1e-12)) for p in norm_probs.values())

        shift_pos = prompt_len + k - 1
        if not 0 <= shift_pos < len(full_ids) - 1:
            raise ValueError(f"Computed invalid shift_pos={shift_pos} for sample {sample.sample_id}")
        aligned_positions[shift_pos] = {
            "probs": norm_probs,
            "mapped_mass": min(1.0, mapped_mass),
            "entropy": max(0.0, entropy),
            "exact_span_end": exact_end,
        }

    return {
        "sample_id": sample.sample_id,
        "split": sample.split,
        "prompt": sample.prompt,
        "target_response": sample.target_response,
        "expected_answer": sample.expected_answer,
        "input_ids": full_ids,
        "labels": labels,
        "prompt_tokens": prompt_len,
        "supervised_tokens": int(encoded["supervised_tokens"]),
        "aligned_positions": aligned_positions,
        "pooled_feature": list(sample.pooled_feature) if sample.pooled_feature is not None else None,
        "audit": {
            "teacher_steps": len(sample.teacher_byte_spans),
            "student_resp_tokens": len(resp_ids),
            "boundary_matched_steps": matched_steps,
            "exact_span_steps": exact_span_steps,
            "low_mass_masked_steps": low_mass_masked,
            "longer_student_span_skipped": longer_span_skipped,
            "active_kd_positions": len(aligned_positions),
        },
    }


def fuse_multi_teacher_targets(
    student_tokenizer: VincentNeutralTokenizer,
    artifacts: Sequence[TeacherArtifact],
    *,
    config: V11DistillationConfig,
) -> Tuple[List[DistilledExample], Dict[str, Any]]:
    """Validate, align, and fuse M >= 1 heterogeneous teachers into model-neutral targets."""
    if not artifacts:
        raise ValueError("At least one TeacherArtifact is required")
    if len({a.spec.teacher_id for a in artifacts}) != len(artifacts):
        raise ValueError("Duplicate teacher_id across TeacherArtifacts")

    teacher_audits: List[Dict[str, Any]] = []
    vocab_maps: Dict[str, VerifiedVocabMap] = {}
    per_sample_teachers: Dict[str, Dict[str, Dict[str, Any]]] = {}
    sample_order: List[str] = []
    longer_skipped_total = 0

    for art in artifacts:
        t_audit = validate_teacher_artifact(
            art,
            max_artifact_bytes=config.max_artifact_bytes,
            max_samples=config.max_samples_per_teacher,
            max_top_k=config.max_top_k_per_step,
        )
        vmap = build_verified_vocab_map(student_tokenizer, art.spec)
        vocab_maps[art.spec.teacher_id] = vmap
        teacher_audits.append(
            {
                **t_audit,
                "vocab_exact_matches": vmap.exact_byte_matches,
                "vocab_prefix_matches": vmap.prefix_byte_matches,
                "vocab_unmapped": vmap.unmapped_tokens,
                "vocab_coverage_ratio": vmap.coverage_ratio,
                "vocab_map_sha256": vmap.map_sha256,
            }
        )

        for s in art.samples:
            aligned = align_teacher_sample_to_student(
                student_tokenizer,
                s,
                vmap,
                max_seq_len=config.max_seq_len,
                min_mapped_mass=config.min_mapped_mass,
                require_exact_span_end=config.require_exact_span_end,
            )
            if aligned is None:
                continue
            if s.sample_id not in per_sample_teachers:
                per_sample_teachers[s.sample_id] = {}
                sample_order.append(s.sample_id)
            else:
                first = next(iter(per_sample_teachers[s.sample_id].values()))
                if (
                    first["prompt"] != aligned["prompt"]
                    or first["target_response"] != aligned["target_response"]
                    or first["split"] != aligned["split"]
                ):
                    raise ValueError(f"Cross-teacher text/split conflict on sample_id={s.sample_id}")
            longer_skipped_total += int(aligned["audit"]["longer_student_span_skipped"])
            per_sample_teachers[s.sample_id][art.spec.teacher_id] = aligned

    base_weights = {a.spec.teacher_id: float(a.spec.base_weight) for a in artifacts}
    fused_examples: List[DistilledExample] = []
    total_kd_positions = 0
    jsd_accum: List[float] = []
    mass_accum: List[float] = []

    for sid in sample_order:
        t_dict = per_sample_teachers[sid]
        ref = next(iter(t_dict.values()))
        seq_len = len(ref["input_ids"])
        shift_len = seq_len - 1
        k_cap = config.max_fused_top_k

        kd_ids: List[List[int]] = []
        kd_probs: List[List[float]] = []
        kd_weights: List[float] = []
        sample_jsds: List[float] = []
        sample_masses: List[float] = []

        for p in range(shift_len):
            active: List[Tuple[str, Dict[str, Any], float]] = []
            for tid, aligned in sorted(t_dict.items()):
                info = aligned["aligned_positions"].get(p)
                if info is None:
                    continue
                raw_w = base_weights[tid] * info["mapped_mass"] * math.exp(-config.entropy_gamma * info["entropy"])
                if config.gold_agreement_power > 0.0 and p + 1 < len(aligned["labels"]):
                    gold = aligned["labels"][p + 1]
                    if gold != -100:
                        p_gold = info["probs"].get(int(gold), 0.0)
                        raw_w *= max(p_gold, config.gold_floor) ** config.gold_agreement_power
                if raw_w > 0.0 and math.isfinite(raw_w):
                    active.append((tid, info, raw_w))

            if not active:
                kd_ids.append([0] * k_cap)
                kd_probs.append([0.0] * k_cap)
                kd_weights.append(0.0)
                continue

            w_sum = sum(w for _, _, w in active)
            norm_active = [(tid, info, w / w_sum) for tid, info, w in active]

            mixture: Dict[int, float] = {}
            weighted_h = 0.0
            weighted_mass = 0.0
            for _, info, alpha in norm_active:
                weighted_h += alpha * info["entropy"]
                weighted_mass += alpha * info["mapped_mass"]
                for tok_id, prob in info["probs"].items():
                    mixture[tok_id] = mixture.get(tok_id, 0.0) + alpha * prob

            mix_total = sum(mixture.values())
            if mix_total <= 0.0:
                kd_ids.append([0] * k_cap)
                kd_probs.append([0.0] * k_cap)
                kd_weights.append(0.0)
                continue
            h_mix = -sum((v / mix_total) * math.log(max(v / mix_total, 1e-12)) for v in mixture.values())
            jsd = max(0.0, h_mix - weighted_h)
            consensus_damp = math.exp(-config.disagreement_beta * jsd)
            pos_weight = float(consensus_damp * weighted_mass)

            top_items = sorted(mixture.items(), key=lambda kv: (-kv[1], kv[0]))[:k_cap]
            top_sum = sum(v for _, v in top_items)
            row_ids = [int(k) for k, _ in top_items] + [0] * (k_cap - len(top_items))
            row_probs = [float(v / top_sum) for _, v in top_items] + [0.0] * (k_cap - len(top_items))

            kd_ids.append(row_ids)
            kd_probs.append(row_probs)
            kd_weights.append(pos_weight)
            total_kd_positions += 1
            sample_jsds.append(jsd)
            sample_masses.append(weighted_mass)
            jsd_accum.append(jsd)
            mass_accum.append(weighted_mass)

        features: Dict[str, List[float]] = {}
        for tid, aligned in sorted(t_dict.items()):
            if aligned["pooled_feature"] is not None:
                features[tid] = list(aligned["pooled_feature"])

        fused_examples.append(
            DistilledExample(
                sample_id=sid,
                split=ref["split"],
                prompt=ref["prompt"],
                target_response=ref["target_response"],
                expected_answer=ref["expected_answer"],
                input_ids=list(ref["input_ids"]),
                labels=list(ref["labels"]),
                prompt_tokens=ref["prompt_tokens"],
                supervised_tokens=ref["supervised_tokens"],
                kd_ids=kd_ids,
                kd_probs=kd_probs,
                kd_weights=kd_weights,
                mean_mapped_mass=sum(sample_masses) / len(sample_masses) if sample_masses else 0.0,
                mean_teacher_jsd=sum(sample_jsds) / len(sample_jsds) if sample_jsds else 0.0,
                active_teachers=tuple(sorted(t_dict.keys())),
                teacher_features=features,
            )
        )

    audit = {
        "schema": "vincent-v11-multi-teacher-fusion-audit-v1",
        "teacher_count": len(artifacts),
        "privileged_backbone": None,
        "fused_examples": len(fused_examples),
        "total_active_kd_positions": total_kd_positions,
        "longer_student_span_skipped": longer_skipped_total,
        "mean_mapped_mass": round(sum(mass_accum) / len(mass_accum), 4) if mass_accum else 0.0,
        "mean_teacher_jsd": round(sum(jsd_accum) / len(jsd_accum), 4) if jsd_accum else 0.0,
        "teachers": teacher_audits,
    }
    return fused_examples, audit


def shuffle_teacher_targets(examples: Sequence[DistilledExample], *, seed: int = 20261215) -> List[DistilledExample]:
    """Build a deterministic deranged shuffled-teacher control preserving marginal statistics."""
    n = len(examples)
    if n < 2:
        raise ValueError("Shuffled-teacher control requires at least 2 examples")
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g).tolist()
    for i in range(n):
        if perm[i] == i:
            j = (i + 1) % n
            perm[i], perm[j] = perm[j], perm[i]

    out: List[DistilledExample] = []
    for i, ex in enumerate(examples):
        donor = examples[perm[i]]
        shift_len = len(ex.input_ids) - 1
        k_cap = len(ex.kd_ids[0]) if ex.kd_ids else 1
        donor_active = [
            (donor.kd_ids[p], donor.kd_probs[p], donor.kd_weights[p])
            for p in range(len(donor.kd_weights))
            if donor.kd_weights[p] > 0.0
        ]
        new_ids: List[List[int]] = []
        new_probs: List[List[float]] = []
        new_weights: List[float] = []
        cursor = 0
        for p in range(shift_len):
            if ex.kd_weights[p] > 0.0 and donor_active:
                d_ids, d_probs, d_w = donor_active[cursor % len(donor_active)]
                new_ids.append(list(d_ids))
                new_probs.append(list(d_probs))
                new_weights.append(float(d_w))
                cursor += 1
            else:
                new_ids.append([0] * k_cap)
                new_probs.append([0.0] * k_cap)
                new_weights.append(0.0)

        out.append(
            DistilledExample(
                sample_id=ex.sample_id,
                split=ex.split,
                prompt=ex.prompt,
                target_response=ex.target_response,
                expected_answer=ex.expected_answer,
                input_ids=list(ex.input_ids),
                labels=list(ex.labels),
                prompt_tokens=ex.prompt_tokens,
                supervised_tokens=ex.supervised_tokens,
                kd_ids=new_ids,
                kd_probs=new_probs,
                kd_weights=new_weights,
                mean_mapped_mass=donor.mean_mapped_mass,
                mean_teacher_jsd=donor.mean_teacher_jsd,
                active_teachers=ex.active_teachers,
                teacher_features=copy.deepcopy(donor.teacher_features),
            )
        )
    return out


def verify_disjoint_splits(
    train_examples: Sequence[DistilledExample],
    replay_examples: Sequence[DistilledExample],
    heldout_examples: Sequence[DistilledExample],
    *,
    ngram_n: int = 8,
) -> Dict[str, Any]:
    """Fail-closed contamination check preventing held-out leakage into train or replay."""
    if ngram_n < 3:
        raise ValueError("ngram_n must be >= 3")

    def _ngrams(text: str) -> Set[str]:
        words = _normalize_text_for_leakage(text).split()
        if len(words) < ngram_n:
            return set()
        return {" ".join(words[i : i + ngram_n]) for i in range(len(words) - ngram_n + 1)}

    held_hashes = {
        hashlib.sha256(_normalize_text_for_leakage(e.prompt).encode("utf-8")).hexdigest()
        for e in heldout_examples
    }
    held_ngrams: Set[str] = set()
    for e in heldout_examples:
        held_ngrams.update(_ngrams(e.prompt))

    exact_leaks: List[str] = []
    ngram_leaks: List[str] = []
    for split_name, bucket in (("train", train_examples), ("replay", replay_examples)):
        for e in bucket:
            h = hashlib.sha256(_normalize_text_for_leakage(e.prompt).encode("utf-8")).hexdigest()
            if h in held_hashes:
                exact_leaks.append(f"{split_name}:{e.sample_id}")
            elif held_ngrams and (_ngrams(e.prompt) & held_ngrams):
                ngram_leaks.append(f"{split_name}:{e.sample_id}")

    if exact_leaks or ngram_leaks:
        raise ValueError(
            f"Data leakage detected against heldout split (exact={exact_leaks[:5]}, ngram={ngram_leaks[:5]})"
        )

    return {
        "train_count": len(train_examples),
        "replay_count": len(replay_examples),
        "heldout_count": len(heldout_examples),
        "ngram_n": ngram_n,
        "exact_leaks": 0,
        "ngram_leaks": 0,
        "disjoint_verified": True,
    }


class FeatureProjectorBank(nn.Module):
    """Training-only linear projectors mapping Vincent hidden states to peer teacher spaces."""

    def __init__(self, d_model: int, teacher_dims: Mapping[str, int]) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.teacher_dims = {str(k): int(v) for k, v in sorted(teacher_dims.items()) if v is not None and v > 0}
        self.projectors = nn.ModuleDict(
            {tid: nn.Linear(self.d_model, dim, bias=False) for tid, dim in self.teacher_dims.items()}
        )

    @torch.no_grad()
    def initialize_from_anchors(
        self,
        teacher_id: str,
        student_anchors: torch.Tensor,
        teacher_anchors: torch.Tensor,
        *,
        ridge: float = 1e-2,
    ) -> Dict[str, float]:
        if teacher_id not in self.projectors:
            raise ValueError(f"Unknown teacher projector: {teacher_id}")
        w, stats = anchor_bridge(student_anchors, teacher_anchors, ridge=ridge)
        lin = self.projectors[teacher_id]
        if tuple(lin.weight.shape) != (w.shape[1], w.shape[0]):
            raise ValueError("Anchor dimensions do not match projector")
        lin.weight.copy_(w.T.to(lin.weight.dtype))
        return stats

    def forward(self, teacher_id: str, pooled_hidden: torch.Tensor) -> torch.Tensor:
        return self.projectors[teacher_id](pooled_hidden)


def _safe_masked_ce(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid = shift_labels != -100
    targets = shift_labels[valid]
    if targets.numel() == 0:
        raise ValueError("Batch contains zero supervised tokens (labels all -100)")
    if ((targets < 0) | (targets >= shift_logits.shape[-1])).any():
        raise ValueError("Supervised label outside student vocabulary range")
    # Gather supervised positions before casting and normalizing the vocabulary.
    return F.cross_entropy(shift_logits[valid].float(), targets)


def _sparse_forward_kl(
    student_logits: torch.Tensor,
    kd_ids: torch.Tensor,
    kd_probs: torch.Tensor,
    kd_weights: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    if not math.isfinite(temperature) or not 0.5 <= temperature <= 5.0:
        raise ValueError(f"Temperature out of safe range [0.5, 5.0]: {temperature}")
    shift_logits = student_logits[:, :-1, :].float()
    if not torch.isfinite(shift_logits).all():
        raise FloatingPointError("Non-finite student logits encountered before KD KL")

    weight_sum = kd_weights.float().sum()
    if float(weight_sum.item()) <= 0.0:
        return shift_logits.new_zeros(())

    vocab = shift_logits.shape[-1]
    log_p = F.log_softmax(shift_logits / temperature, dim=-1)
    safe_ids = kd_ids.clamp(min=0, max=vocab - 1)
    gathered_log_p = log_p.gather(-1, safe_ids)

    valid_slot = kd_probs > 0.0
    q = kd_probs.float()
    if temperature != 1.0:
        # Soften the sparse teacher target with the same temperature as the student:
        # q_T is proportional to q ** (1 / T) on the retained support. Without this the student
        # at temperature T is pulled toward the teacher at T=1 and ends up over-sharpened.
        q_t = torch.where(valid_slot, q.clamp_min(1e-12).pow(1.0 / temperature), torch.zeros_like(q))
        q = q_t / q_t.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        valid_slot = q > 0.0
    safe_q = torch.where(valid_slot, q, torch.ones_like(q))
    kl_slot = torch.where(valid_slot, q * (torch.log(safe_q) - gathered_log_p), torch.zeros_like(q))
    kl_pos = kl_slot.sum(dim=-1).clamp(min=0.0)
    kl = (kl_pos * kd_weights.float()).sum() / weight_sum.clamp_min(1e-8)
    return kl * (temperature * temperature)


def _feature_and_relational_loss(
    student_hidden: torch.Tensor,
    labels: torch.Tensor,
    teacher_features: Mapping[str, Tuple[torch.Tensor, torch.Tensor]],
    projectors: Optional[FeatureProjectorBank],
) -> Tuple[torch.Tensor, torch.Tensor]:
    device = student_hidden.device
    feat_loss = torch.zeros((), device=device, dtype=torch.float32)
    rel_loss = torch.zeros((), device=device, dtype=torch.float32)
    if not teacher_features:
        return feat_loss, rel_loss

    mask = (labels != -100).to(torch.float32).unsqueeze(-1)
    denom = mask.sum(dim=1).clamp_min(1.0)
    pooled_s = (student_hidden.float() * mask).sum(dim=1) / denom

    feat_terms = 0
    rel_terms = 0
    for tid, (t_feat, valid_mask) in sorted(teacher_features.items()):
        idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            continue
        hs = pooled_s[idx]
        ht = t_feat[idx].float()
        if not torch.isfinite(ht).all():
            raise FloatingPointError(f"Non-finite teacher feature tensor for {tid}")

        if projectors is not None and tid in projectors.projectors:
            proj = projectors(tid, hs.to(projectors.projectors[tid].weight.dtype)).float()
            cos_sim = F.cosine_similarity(proj, ht, dim=-1, eps=1e-6)
            feat_loss = feat_loss + (1.0 - cos_sim).mean()
            feat_terms += 1

        if idx.numel() >= 2:
            hs_n = F.normalize(hs, p=2, dim=-1, eps=1e-6)
            ht_n = F.normalize(ht, p=2, dim=-1, eps=1e-6)
            rel_loss = rel_loss + F.mse_loss(hs_n @ hs_n.T, ht_n @ ht_n.T)
            rel_terms += 1

    if feat_terms > 0:
        feat_loss = feat_loss / float(feat_terms)
    if rel_terms > 0:
        rel_loss = rel_loss / float(rel_terms)
    return feat_loss, rel_loss


def v11_distillation_loss(
    student_out: Mapping[str, torch.Tensor],
    labels: torch.Tensor,
    kd_ids: torch.Tensor,
    kd_probs: torch.Tensor,
    kd_weights: torch.Tensor,
    *,
    config: V11DistillationConfig,
    teacher_features: Optional[Mapping[str, Tuple[torch.Tensor, torch.Tensor]]] = None,
    projectors: Optional[FeatureProjectorBank] = None,
    replay_student_out: Optional[Mapping[str, torch.Tensor]] = None,
    replay_parent_logits: Optional[torch.Tensor] = None,
    replay_labels: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Combined FP32 loss: task CE + multi-teacher sparse KD + feature/relational + replay-only retention."""
    ce_new = _safe_masked_ce(student_out["logits"], labels)
    kd_kl = (
        _sparse_forward_kl(student_out["logits"], kd_ids, kd_probs, kd_weights, temperature=config.temperature)
        if config.kd_weight else ce_new.new_zeros(())
    )
    aux_new = student_out["aux_loss"].float()

    feat_l, rel_l = _feature_and_relational_loss(
        student_out["hidden"], labels, teacher_features or {}, projectors
    )

    total = (
        ce_new
        + config.kd_weight * kd_kl
        + config.feature_weight * feat_l
        + config.relational_weight * rel_l
        + config.aux_loss_coef * aux_new
    )
    metrics: Dict[str, float] = {
        "ce_new": float(ce_new.detach()),
        "kd_kl": float(kd_kl.detach()),
        "feature_loss": float(feat_l.detach()),
        "relational_loss": float(rel_l.detach()),
        "aux_loss": float(aux_new.detach()),
        "replay_ce": 0.0,
        "replay_kl": 0.0,
    }

    if replay_student_out is not None and replay_parent_logits is not None and replay_labels is not None:
        rep_ce = _safe_masked_ce(replay_student_out["logits"], replay_labels)
        r_shift_s = replay_student_out["logits"][:, :-1, :].float()
        r_shift_p = replay_parent_logits[:, :-1, :].detach().float()
        if r_shift_s.shape != r_shift_p.shape:
            raise ValueError("Replay parent/student logit shape mismatch")
        r_mask = replay_labels[:, 1:] != -100
        t = float(config.temperature)
        if bool(r_mask.any()):
            s_log = F.log_softmax(r_shift_s[r_mask] / t, dim=-1)
            p_log = F.log_softmax(r_shift_p[r_mask] / t, dim=-1)
            rep_kl = F.kl_div(s_log, p_log, log_target=True, reduction="batchmean").clamp(min=0.0) * (t * t)
        else:
            # No supervised replay positions: batchmean over 0 rows is NaN and would skip every step.
            rep_kl = r_shift_s.new_zeros(())
        total = total + config.replay_ce_weight * rep_ce + config.replay_kl_weight * rep_kl
        metrics["replay_ce"] = float(rep_ce.detach())
        metrics["replay_kl"] = float(rep_kl.detach())

    if not torch.isfinite(total).item():
        raise FloatingPointError(f"Non-finite V11 distillation loss: {metrics}")
    metrics["total_loss"] = float(total.detach())
    return total, metrics


def _collate_distilled_batch(
    batch: Sequence[DistilledExample],
    pad_id: int,
    device: torch.device,
    teacher_dims: Mapping[str, int],
    *,
    include_kd: bool = True,
) -> Dict[str, Any]:
    bsz = len(batch)
    max_len = max(len(e.input_ids) for e in batch)
    shift_len = max_len - 1
    k_cap = len(batch[0].kd_ids[0]) if include_kd and batch[0].kd_ids else 0

    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long, device=device)
    kd_ids = torch.zeros((bsz, shift_len, k_cap), dtype=torch.long, device=device)
    kd_probs = torch.zeros((bsz, shift_len, k_cap), dtype=torch.float32, device=device)
    kd_weights = torch.zeros((bsz, shift_len if k_cap else 0), dtype=torch.float32, device=device)

    for i, ex in enumerate(batch):
        n = len(ex.input_ids)
        input_ids[i, :n] = torch.tensor(ex.input_ids, dtype=torch.long, device=device)
        labels[i, :n] = torch.tensor(ex.labels, dtype=torch.long, device=device)
        m = n - 1
        if k_cap and ex.kd_ids and m > 0:
            kd_ids[i, :m, :] = torch.tensor(ex.kd_ids[:m], dtype=torch.long, device=device)
            kd_probs[i, :m, :] = torch.tensor(ex.kd_probs[:m], dtype=torch.float32, device=device)
            kd_weights[i, :m] = torch.tensor(ex.kd_weights[:m], dtype=torch.float32, device=device)

    t_feats: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for tid, dim in teacher_dims.items():
        mat = torch.zeros((bsz, dim), dtype=torch.float32, device=device)
        vmask = torch.zeros((bsz,), dtype=torch.bool, device=device)
        for i, ex in enumerate(batch):
            vec = ex.teacher_features.get(tid)
            if vec is not None and len(vec) == dim:
                mat[i] = torch.tensor(vec, dtype=torch.float32, device=device)
                vmask[i] = True
        if bool(vmask.any()):
            t_feats[tid] = (mat, vmask)

    return {
        "input_ids": input_ids,
        "labels": labels,
        "kd_ids": kd_ids,
        "kd_probs": kd_probs,
        "kd_weights": kd_weights,
        "teacher_features": t_feats,
    }


class V11MultiTeacherDistiller:
    """Runs bounded, NaN-safe multi-teacher distillation without mutating parent."""

    def __init__(
        self,
        parent_model: VincentNativeLM,
        tokenizer: VincentNeutralTokenizer,
        config: V11DistillationConfig,
        *,
        teacher_dims: Optional[Mapping[str, int]] = None,
    ) -> None:
        if parent_model.config.get("source_backbone") is not None:
            raise ValueError("Model-neutral VincentNativeLM required (source_backbone=None)")
        if config.device not in ("cpu", "cuda"):
            raise ValueError(f"Unsupported device: {config.device}")
        if config.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable; fail-closed without silent fallback")
        if config.steps < 1 or config.batch_size < 1 or config.grad_accum_steps < 1:
            raise ValueError("steps, batch_size, and grad_accum_steps must be >= 1")

        self.config = config
        self.device = torch.device(config.device)
        if config.device == "cpu":
            torch.set_num_threads(max(1, config.num_cpu_threads))
        self.tokenizer = tokenizer

        self.parent = copy.deepcopy(parent_model).to(self.device).eval().requires_grad_(False)
        self.student = copy.deepcopy(parent_model).to(self.device)
        self.teacher_dims = {str(k): int(v) for k, v in (teacher_dims or {}).items() if v and v > 0}
        self.projectors = (
            FeatureProjectorBank(self.student.d_model, self.teacher_dims).to(self.device)
            if self.teacher_dims
            else None
        )

        groups = v10_param_groups(
            self.student,
            trunk_lr=config.trunk_lr,
            bridge_lr=config.bridge_lr,
            weight_decay=config.weight_decay,
            frozen_substrings=config.freeze_peer_substrings,
        )
        if self.projectors is not None and list(self.projectors.parameters()):
            groups.append(
                {
                    "params": list(self.projectors.parameters()),
                    "lr": config.projector_lr,
                    "weight_decay": 0.0,
                    "name": "teacher_projectors",
                }
            )
        self.optimizer = torch.optim.AdamW(groups)
        self._base_lrs = [float(g["lr"]) for g in self.optimizer.param_groups]

    def _trainable_params(self) -> List[nn.Parameter]:
        params = [p for p in self.student.parameters() if p.requires_grad]
        if self.projectors is not None:
            params.extend(p for p in self.projectors.parameters() if p.requires_grad)
        return params

    def _all_grads_finite(self, params: Sequence[nn.Parameter]) -> bool:
        for p in params:
            if p.grad is not None and not torch.isfinite(p.grad).all().item():
                return False
        return True

    def train(
        self,
        train_examples: Sequence[DistilledExample],
        *,
        replay_examples: Sequence[DistilledExample] = (),
        heldout_examples: Sequence[DistilledExample] = (),
        step_hook: Optional[Callable[[int, nn.Module], None]] = None,
    ) -> Tuple[VincentNativeLM, Dict[str, Any]]:
        if not train_examples:
            raise ValueError("train_examples cannot be empty")
        leak_report = verify_disjoint_splits(
            train_examples, replay_examples, heldout_examples, ngram_n=self.config.ngram_leak_n
        )

        rng = torch.Generator().manual_seed(self.config.seed)
        trainable = self._trainable_params()
        history: List[Dict[str, Any]] = []
        skipped_nonfinite = 0
        use_amp = self.config.device == "cuda" and self.config.use_bf16_autocast

        self.student.train()
        if self.projectors is not None:
            self.projectors.train()

        for step in range(self.config.steps):
            lr_mult = cosine_lr(step, self.config.steps, warmup=self.config.warmup_steps, floor=0.1)
            for grp, base_lr in zip(self.optimizer.param_groups, self._base_lrs):
                grp["lr"] = base_lr * lr_mult

            self.optimizer.zero_grad(set_to_none=True)
            step_metrics: Dict[str, float] = {}
            failed_step = False

            for _ in range(self.config.grad_accum_steps):
                t_idx = torch.randint(0, len(train_examples), (self.config.batch_size,), generator=rng).tolist()
                batch = _collate_distilled_batch(
                    [train_examples[i] for i in t_idx],
                    self.tokenizer.pad_token_id,
                    self.device,
                    self.teacher_dims,
                )

                replay_s_out = None
                replay_p_logits = None
                replay_labels = None
                if replay_examples:
                    r_cnt = min(self.config.batch_size, len(replay_examples))
                    r_idx = torch.randint(0, len(replay_examples), (r_cnt,), generator=rng).tolist()
                    r_batch = _collate_distilled_batch(
                        [replay_examples[i] for i in r_idx],
                        self.tokenizer.pad_token_id,
                        self.device,
                        {},
                    )
                    replay_labels = r_batch["labels"]
                    with torch.no_grad():
                        replay_p_logits = self.parent(r_batch["input_ids"])["logits"]

                try:
                    with torch.autocast(device_type=self.config.device, dtype=torch.bfloat16, enabled=use_amp):
                        s_out = self.student(batch["input_ids"], aux_loss_coef=self.config.aux_loss_coef)
                        if replay_labels is not None:
                            replay_s_out = self.student(r_batch["input_ids"], aux_loss_coef=self.config.aux_loss_coef)
                    loss, m = v11_distillation_loss(
                        s_out,
                        batch["labels"],
                        batch["kd_ids"],
                        batch["kd_probs"],
                        batch["kd_weights"],
                        config=self.config,
                        teacher_features=batch["teacher_features"],
                        projectors=self.projectors,
                        replay_student_out=replay_s_out,
                        replay_parent_logits=replay_p_logits,
                        replay_labels=replay_labels,
                    )
                    (loss / float(self.config.grad_accum_steps)).backward()
                except FloatingPointError:
                    failed_step = True
                    break

                for k, v in m.items():
                    step_metrics[k] = step_metrics.get(k, 0.0) + v / float(self.config.grad_accum_steps)

            if step_hook is not None:
                step_hook(step, self.student)

            if failed_step or not self._all_grads_finite(trainable):
                self.optimizer.zero_grad(set_to_none=True)
                skipped_nonfinite += 1
                history.append({"step": step + 1, "skipped_nonfinite": True, **step_metrics})
                continue

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, self.config.max_grad_norm).item())
            if not math.isfinite(grad_norm):
                self.optimizer.zero_grad(set_to_none=True)
                skipped_nonfinite += 1
                history.append({"step": step + 1, "skipped_nonfinite": True, **step_metrics})
                continue

            self.optimizer.step()
            history.append({"step": step + 1, "skipped_nonfinite": False, "grad_norm": grad_norm, **step_metrics})

        valid_steps = [h for h in history if not h["skipped_nonfinite"]]
        self.student.eval()
        report = {
            "schema": "vincent-v11-distillation-train-receipt-v1",
            "device": self.config.device,
            "steps_requested": self.config.steps,
            "steps_applied": len(valid_steps),
            "skipped_nonfinite_steps": skipped_nonfinite,
            "leakage_audit": leak_report,
            "initial_ce_new": valid_steps[0]["ce_new"] if valid_steps else None,
            "final_ce_new": valid_steps[-1]["ce_new"] if valid_steps else None,
            "initial_kd_kl": valid_steps[0]["kd_kl"] if valid_steps else None,
            "final_kd_kl": valid_steps[-1]["kd_kl"] if valid_steps else None,
            "history": history,
            "quality_accepted": False,
        }
        return self.student, report


@torch.no_grad()
def evaluate_model_split(
    model: VincentNativeLM,
    tokenizer: VincentNeutralTokenizer,
    examples: Sequence[DistilledExample],
    *,
    device: torch.device,
    generate_answers: bool = False,
    max_new_tokens: int = 24,
) -> Dict[str, Any]:
    if not examples:
        return {"count": 0, "mean_ce": None, "perplexity": None, "answers": []}
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    answers: List[str] = []

    for ex in examples:
        ids = torch.tensor([ex.input_ids], dtype=torch.long, device=device)
        labels = torch.tensor([ex.labels], dtype=torch.long, device=device)
        logits = model(ids)["logits"]
        shift_logits = logits[:, :-1, :].float()
        shift_labels = labels[:, 1:]
        valid = shift_labels != -100
        n_tok = int(valid.sum().item())
        if n_tok > 0:
            ce = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.shape[-1]),
                shift_labels.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            total_nll += float(ce.item())
            total_tokens += n_tok
        if generate_answers:
            gen = model.generate(tokenizer, ex.prompt, max_new_tokens=max_new_tokens, temperature=0.0)
            answers.append(gen["generated_text"].strip())

    mean_ce = total_nll / max(total_tokens, 1)
    return {
        "count": len(examples),
        "supervised_tokens": total_tokens,
        "mean_ce": round(mean_ce, 6),
        "perplexity": round(math.exp(min(mean_ce, 20.0)), 4),
        "answers": answers,
    }


def evaluate_matched_controls(
    parent_model: VincentNativeLM,
    tokenizer: VincentNeutralTokenizer,
    artifacts: Sequence[TeacherArtifact],
    *,
    config: V11DistillationConfig,
    generate_answers: bool = False,
    retention_ce_tolerance: float = 0.25,
) -> Dict[str, Any]:
    """Run parent, SFT-only, shuffled-teacher, and multi-teacher KD under identical budgets."""
    examples, fusion_audit = fuse_multi_teacher_targets(tokenizer, artifacts, config=config)
    train_ex = [e for e in examples if e.split == "train"]
    replay_ex = [e for e in examples if e.split == "replay"]
    heldout_ex = [e for e in examples if e.split == "heldout"]
    if not train_ex or not heldout_ex:
        raise ValueError("Matched control evaluation requires non-empty train and heldout splits")

    leak_report = verify_disjoint_splits(train_ex, replay_ex, heldout_ex, ngram_n=config.ngram_leak_n)
    device = torch.device(config.device)
    teacher_dims = {a.spec.teacher_id: a.spec.hidden_dim for a in artifacts if a.spec.hidden_dim}

    parent_eval_held = evaluate_model_split(
        parent_model.to(device), tokenizer, heldout_ex, device=device, generate_answers=generate_answers
    )
    parent_eval_rep = evaluate_model_split(
        parent_model.to(device), tokenizer, replay_ex, device=device, generate_answers=generate_answers
    )

    sft_cfg = V11DistillationConfig(
        **{**config.__dict__, "kd_weight": 0.0, "feature_weight": 0.0, "relational_weight": 0.0}
    )
    sft_student, sft_train_rep = V11MultiTeacherDistiller(parent_model, tokenizer, sft_cfg).train(
        train_ex, replay_examples=replay_ex, heldout_examples=heldout_ex
    )
    sft_eval_held = evaluate_model_split(
        sft_student, tokenizer, heldout_ex, device=device, generate_answers=generate_answers
    )
    sft_eval_rep = evaluate_model_split(
        sft_student, tokenizer, replay_ex, device=device, generate_answers=generate_answers
    )

    shuffled_train = shuffle_teacher_targets(train_ex, seed=config.seed + 7)
    shuf_student, shuf_train_rep = V11MultiTeacherDistiller(
        parent_model, tokenizer, config, teacher_dims=teacher_dims
    ).train(shuffled_train, replay_examples=replay_ex, heldout_examples=heldout_ex)
    shuf_eval_held = evaluate_model_split(
        shuf_student, tokenizer, heldout_ex, device=device, generate_answers=generate_answers
    )
    shuf_eval_rep = evaluate_model_split(
        shuf_student, tokenizer, replay_ex, device=device, generate_answers=generate_answers
    )

    kd_student, kd_train_rep = V11MultiTeacherDistiller(
        parent_model, tokenizer, config, teacher_dims=teacher_dims
    ).train(train_ex, replay_examples=replay_ex, heldout_examples=heldout_ex)
    kd_eval_held = evaluate_model_split(
        kd_student, tokenizer, heldout_ex, device=device, generate_answers=generate_answers
    )
    kd_eval_rep = evaluate_model_split(
        kd_student, tokenizer, replay_ex, device=device, generate_answers=generate_answers
    )

    paired_exact = None
    if generate_answers and all(e.expected_answer is not None for e in heldout_ex):
        expected = [str(e.expected_answer) for e in heldout_ex]
        paired_exact = {
            "kd_vs_parent": paired_exact_report(expected, parent_eval_held["answers"], kd_eval_held["answers"]),
            "kd_vs_sft": paired_exact_report(expected, sft_eval_held["answers"], kd_eval_held["answers"]),
            "kd_vs_shuffled": paired_exact_report(expected, shuf_eval_held["answers"], kd_eval_held["answers"]),
        }

    beats_parent = kd_eval_held["mean_ce"] < parent_eval_held["mean_ce"]
    beats_sft = kd_eval_held["mean_ce"] < sft_eval_held["mean_ce"]
    beats_shuffled = kd_eval_held["mean_ce"] < shuf_eval_held["mean_ce"]
    retention_ok = (
        True
        if not replay_ex
        else (kd_eval_rep["mean_ce"] <= parent_eval_rep["mean_ce"] + retention_ce_tolerance)
    )
    all_finite = (
        kd_train_rep["skipped_nonfinite_steps"] == 0
        and kd_train_rep["steps_applied"] == config.steps
    )
    gates_passed = bool(beats_parent and beats_sft and beats_shuffled and retention_ok and all_finite)

    return {
        "schema": "vincent-v11-matched-control-distillation-report-v1",
        "fusion_audit": fusion_audit,
        "leakage_audit": leak_report,
        "heldout_comparison": {
            "parent": {k: v for k, v in parent_eval_held.items() if k != "answers"},
            "sft_control": {k: v for k, v in sft_eval_held.items() if k != "answers"},
            "shuffled_teacher_control": {k: v for k, v in shuf_eval_held.items() if k != "answers"},
            "multi_teacher_kd": {k: v for k, v in kd_eval_held.items() if k != "answers"},
        },
        "replay_retention_comparison": {
            "parent": {k: v for k, v in parent_eval_rep.items() if k != "answers"},
            "sft_control": {k: v for k, v in sft_eval_rep.items() if k != "answers"},
            "shuffled_teacher_control": {k: v for k, v in shuf_eval_rep.items() if k != "answers"},
            "multi_teacher_kd": {k: v for k, v in kd_eval_rep.items() if k != "answers"},
        },
        "paired_exact_answers": paired_exact,
        "gates": {
            "beats_parent_heldout_ce": beats_parent,
            "beats_sft_control_heldout_ce": beats_sft,
            "beats_shuffled_control_heldout_ce": beats_shuffled,
            "replay_retention_within_tolerance": retention_ok,
            "zero_nonfinite_steps": all_finite,
            "quality_accepted": gates_passed,
        },
        "training_receipts": {
            "sft_control": {k: v for k, v in sft_train_rep.items() if k != "history"},
            "shuffled_teacher_control": {k: v for k, v in shuf_train_rep.items() if k != "history"},
            "multi_teacher_kd": {k: v for k, v in kd_train_rep.items() if k != "history"},
        },
        "candidate_model": kd_student,
    }
