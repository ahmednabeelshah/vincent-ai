"""Teacher registry, checkpoint fingerprints and provenance-carrying distillation records.

Every distillation record is produced by actually running a registered teacher (see :mod:`.teacher`). A record
carries the teacher id, the fingerprint of the exact weights that produced it, the tokenizer fingerprint, the
generation configuration, a UTC timestamp and a digest over all of its content. :meth:`TeacherRegistry.validate`
refuses a record when any of these is missing, when the fingerprint does not match the teacher loaded in this
process, when the digest does not match (tampering), and, with ``rescore=True``, when re-running the loaded teacher
on the record does not reproduce its recorded log-probabilities (fabricated or edited outputs).

With a registry ``signing_key`` the digest is an HMAC-SHA256, so a record cannot be re-sealed after editing by
anyone who lacks the key. Without a key it is a plain SHA-256 (tamper evidence, not authentication); the fingerprint
check and re-scoring remain the defence against fabricated outputs.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import hmac
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

SCHEMA_VERSION = 1
FUTURE_SKEW = _dt.timedelta(minutes=5)


class ProvenanceError(ValueError):
    """A record failed provenance validation. ``reason`` is a short machine-readable code."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


# ------------------------------------------------------------------ fingerprints
def fingerprint_state_dict(model_or_state: Any) -> str:
    """sha256 over every tensor of a state dict (sorted names, dtype, shape, raw bytes)."""
    sd = model_or_state.state_dict() if hasattr(model_or_state, "state_dict") else model_or_state
    h = hashlib.sha256()
    for name in sorted(sd):
        t = sd[name].detach().to("cpu").contiguous()
        h.update(name.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return "sha256:" + h.hexdigest()


CHECKPOINT_SUFFIXES = (".safetensors", ".bin", ".pt", ".json")


def fingerprint_files(path: Any, suffixes: Sequence[str] = CHECKPOINT_SUFFIXES) -> str:
    """sha256 over a checkpoint file or directory (relative names + per-file sha256, sorted), streamed."""
    p = Path(path)
    files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file() and f.suffix in suffixes)
    if not files:
        raise ProvenanceError("empty_checkpoint", str(p))
    h = hashlib.sha256()
    for f in files:
        fh = hashlib.sha256()
        with open(f, "rb") as fd:
            for chunk in iter(lambda: fd.read(1 << 20), b""):
                fh.update(chunk)
        h.update((f.name if p.is_file() else str(f.relative_to(p))).encode())
        h.update(fh.digest())
    return "sha256:" + h.hexdigest()


def tokenizer_fingerprint(tok: Any) -> str:
    """sha256 of the full tokenizer definition (vocab + merges + specials + chat template)."""
    backend = getattr(tok, "backend_tokenizer", None)
    body = backend.to_str() if backend is not None else json.dumps(sorted(tok.get_vocab().items()))
    extra = json.dumps({"special": {k: str(v) for k, v in sorted((tok.special_tokens_map or {}).items())},
                        "chat_template": getattr(tok, "chat_template", None) or ""}, sort_keys=True)
    return "sha256:" + hashlib.sha256((body + "\x00" + extra).encode()).hexdigest()


def _software() -> Dict[str, str]:
    import transformers
    return {"torch": torch.__version__, "transformers": transformers.__version__}


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


# ------------------------------------------------------------------ record types
@dataclass(frozen=True)
class GenerationSpec:
    max_new_tokens: int = 16
    do_sample: bool = True
    temperature: float = 0.7
    top_p: float = 1.0
    top_k: int = 0
    num_samples: int = 1
    seed: int = 0
    topk_logprobs: int = 8            # teacher top-k next-token distribution stored per response token

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Provenance:
    teacher_id: str
    fingerprint: str
    fingerprint_kind: str             # "state_dict" | "files"
    tokenizer_fingerprint: str
    generation: Dict[str, Any]
    timestamp: str
    software: Dict[str, str] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    REQUIRED = ("teacher_id", "fingerprint", "fingerprint_kind", "tokenizer_fingerprint", "generation", "timestamp")


@dataclass
class TeacherScores:
    """Teacher-forced scores of the response text under its canonical teacher tokenization (given the prompt).

    ``offsets`` are character offsets into ``response``; ``logprobs[i]`` is log p_teacher(token_ids[i] | prefix);
    ``topk_ids/topk_logprobs[i]`` is the teacher's top-k next-token distribution at that position."""
    token_ids: List[int]
    offsets: List[Tuple[int, int]]
    logprobs: List[float]
    topk_ids: List[List[int]]
    topk_logprobs: List[List[float]]


@dataclass
class TeacherRecord:
    item_id: str
    family: str
    prompt: str                       # task prompt (user content)
    prompt_text: str                  # prompt as rendered for the teacher (chat template applied)
    response: str                     # decoded teacher generation (special tokens removed)
    sample_index: int
    gen_token_ids: List[int]          # tokens actually sampled (eos included when generated)
    gen_logprobs: List[float]         # log p_teacher of each sampled token, unmodified distribution
    scores: TeacherScores
    provenance: Optional[Provenance]
    digest: str = ""

    # ---- serialisation
    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["scores"]["offsets"] = [list(o) for o in self.scores.offsets]
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TeacherRecord":
        d = dict(d)
        s = dict(d.pop("scores"))
        s["offsets"] = [tuple(o) for o in s["offsets"]]
        prov = d.pop("provenance", None)
        return cls(scores=TeacherScores(**s), provenance=Provenance(**prov) if prov else None, **d)

    def content_bytes(self) -> bytes:
        d = self.to_dict()
        d.pop("digest")
        return json.dumps(d, sort_keys=True, separators=(",", ":")).encode()

    def compute_digest(self, key: Optional[bytes] = None) -> str:
        if key:
            return "hmac-sha256:" + hmac.new(key, self.content_bytes(), hashlib.sha256).hexdigest()
        return "sha256:" + hashlib.sha256(self.content_bytes()).hexdigest()

    def seal(self, key: Optional[bytes] = None) -> "TeacherRecord":
        self.digest = self.compute_digest(key)
        return self

    @property
    def mean_logprob(self) -> float:
        lp = self.gen_logprobs
        return float(sum(lp) / len(lp)) if lp else float("-inf")


def save_records(records: Iterable[TeacherRecord], path: Any) -> int:
    n = 0
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r.to_dict(), sort_keys=True) + "\n")
            n += 1
    return n


def load_records(path: Any) -> List[TeacherRecord]:
    with open(path) as f:
        return [TeacherRecord.from_dict(json.loads(line)) for line in f if line.strip()]


# ------------------------------------------------------------------ registry
@dataclass
class RegisteredTeacher:
    teacher_id: str
    model: Any
    tokenizer: Any
    fingerprint: str
    fingerprint_kind: str
    tokenizer_fingerprint: str
    meta: Dict[str, Any] = field(default_factory=dict)
    runner: Any = None                # set by HFTeacher; used for re-scoring


class TeacherRegistry:
    """Teachers loaded in this process, keyed by id, with the fingerprint of the weights actually loaded."""

    def __init__(self, signing_key: Optional[bytes] = None):
        self._t: Dict[str, RegisteredTeacher] = {}
        self.signing_key = signing_key

    def register(self, teacher_id: str, model: Any, tokenizer: Any, *, checkpoint_path: Any = None,
                 meta: Optional[Dict[str, Any]] = None) -> RegisteredTeacher:
        """Freeze ``model`` and fingerprint it: the files under ``checkpoint_path`` if given (fast for large
        checkpoints; the loaded weights must come from those files), else the in-memory state dict."""
        if not teacher_id or not isinstance(teacher_id, str):
            raise ValueError("teacher_id must be a non-empty string")
        if teacher_id in self._t:
            raise ValueError(f"teacher {teacher_id!r} already registered")
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        if checkpoint_path is not None:
            fp, kind = fingerprint_files(checkpoint_path), "files"
        else:
            fp, kind = fingerprint_state_dict(model), "state_dict"
        t = RegisteredTeacher(teacher_id, model, tokenizer, fp, kind, tokenizer_fingerprint(tokenizer), dict(meta or {}))
        self._t[teacher_id] = t
        return t

    def __contains__(self, teacher_id: str) -> bool:
        return teacher_id in self._t

    def get(self, teacher_id: str) -> RegisteredTeacher:
        if teacher_id not in self._t:
            raise ProvenanceError("unknown_teacher", teacher_id)
        return self._t[teacher_id]

    def ids(self) -> List[str]:
        return sorted(self._t)

    def check_live(self, teacher_id: str) -> None:
        """Re-fingerprint the in-memory weights: refuse if they changed since registration."""
        t = self.get(teacher_id)
        if t.fingerprint_kind == "state_dict" and fingerprint_state_dict(t.model) != t.fingerprint:
            raise ProvenanceError("teacher_weights_changed", teacher_id)

    def provenance(self, teacher_id: str, spec: GenerationSpec) -> Provenance:
        t = self.get(teacher_id)
        return Provenance(teacher_id, t.fingerprint, t.fingerprint_kind, t.tokenizer_fingerprint, spec.to_dict(),
                          utc_now(), _software())

    # ---- validation
    def validate(self, rec: TeacherRecord, rescore: bool = False, atol: float = 1e-3) -> None:
        p = rec.provenance
        if p is None:
            raise ProvenanceError("missing_provenance", rec.item_id)
        for k in Provenance.REQUIRED:
            if getattr(p, k, None) in (None, "", {}):
                raise ProvenanceError("incomplete_provenance", k)
        t = self.get(p.teacher_id)
        if p.fingerprint_kind != t.fingerprint_kind or not hmac.compare_digest(p.fingerprint, t.fingerprint):
            raise ProvenanceError("fingerprint_mismatch", f"{p.teacher_id}: record {p.fingerprint[:19]} != loaded {t.fingerprint[:19]}")
        if p.tokenizer_fingerprint != t.tokenizer_fingerprint:
            raise ProvenanceError("tokenizer_mismatch", p.teacher_id)
        try:
            ts = _dt.datetime.fromisoformat(p.timestamp)
        except (TypeError, ValueError):
            raise ProvenanceError("bad_timestamp", str(p.timestamp))
        if ts.tzinfo is None or ts > _dt.datetime.now(_dt.timezone.utc) + FUTURE_SKEW:
            raise ProvenanceError("bad_timestamp", p.timestamp)
        if not rec.digest or not hmac.compare_digest(rec.digest, rec.compute_digest(self.signing_key)):
            raise ProvenanceError("digest_mismatch", rec.item_id)
        s = rec.scores
        consistent = (len(rec.gen_token_ids) == len(rec.gen_logprobs)
                      and len(s.token_ids) == len(s.offsets) == len(s.logprobs) == len(s.topk_ids) == len(s.topk_logprobs)
                      and t.tokenizer.decode(s.token_ids) == rec.response)
        if not consistent:
            raise ProvenanceError("inconsistent_record", rec.item_id)
        if rescore:
            if t.runner is None:
                raise ProvenanceError("cannot_rescore", f"{p.teacher_id} has no runner")
            diff = t.runner.rescore_diff(rec)
            if diff > atol:
                raise ProvenanceError("rescore_mismatch", f"max |dlogprob| = {diff:.3g}")

    def filter_valid(self, records: Iterable[TeacherRecord], rescore: bool = False) -> Tuple[List[TeacherRecord], Counter]:
        ok, bad = [], Counter()
        for r in records:
            try:
                self.validate(r, rescore=rescore)
                ok.append(r)
            except ProvenanceError as e:
                bad[e.reason] += 1
        return ok, bad
