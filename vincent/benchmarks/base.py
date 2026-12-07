"""Core types for benchmark adapters.

An adapter turns one benchmark's local files into a uniform pipeline:

    records (official schema) --parse--> BenchmarkItem --build_request--> Request --model--> text | log-likelihoods
                                                                                  --score_sample / score_loglik-->
    per-sample metric dict --aggregate--> benchmark-level metrics

Two evaluation protocols exist because the "official" numbers in the literature use both:

* ``generate``: the model writes free text, an answer is extracted with the benchmark's extraction rule and scored.
  Works with any model exposing ``generate(prompt) -> str``.
* ``loglikelihood``: lm-evaluation-harness style multiple choice (ARC, HellaSwag, TruthfulQA MC1/MC2): the model scores
  ``log p(continuation | prompt)`` for each choice. Requires a model with ``loglikelihood(context, continuation)``.

Which protocol produced a number is always recorded in the results (``mode``), because the two are not comparable.
"""
from __future__ import annotations

import hashlib
import importlib.util
import shutil
import string
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import metrics as M
from .io import PathLike, load_records

FIXTURE_MARKER = "_fixture"


class CapabilityError(RuntimeError):
    """Raised when an adapter's execution requirements (e.g. a docker daemon) are not met. Never caught and turned
    into a score: a benchmark that cannot be executed is reported as skipped, not as 0."""


@dataclass(frozen=True)
class BenchmarkMeta:
    name: str
    full_name: str
    source: str                       # canonical HF dataset id / repo
    split: str                        # split used for reporting
    n_items: str                      # official size (string: some are release-dependent)
    primary_metric: str
    metrics: Tuple[str, ...]
    prompt_format: str
    license: str
    access: str                       # "open" | "gated"
    terms: str                        # redistribution / usage terms in one sentence
    canary: str                       # canary-string policy
    citation: str
    execution: str                    # "none" | "python_sandbox" | "docker"
    modes: Tuple[str, ...] = ("generate",)
    notes: str = ""
    license_verified: bool = False    # licences were transcribed from dataset cards; a human must verify

    def to_json(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BenchmarkItem:
    id: str
    benchmark: str
    raw: Dict[str, Any]
    gold: Any = None
    choices: Optional[List[str]] = None
    subset: str = ""                  # category / BBH task / LongBench dataset / difficulty
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_fixture(self) -> bool:
        return bool(self.raw.get(FIXTURE_MARKER) or (self.raw.get("_file_meta") or {}).get(FIXTURE_MARKER))


@dataclass
class Request:
    kind: str                                    # "generate" | "loglikelihood"
    prompt: str
    continuations: List[str] = field(default_factory=list)
    stop: List[str] = field(default_factory=list)
    max_new_tokens: int = 1024
    system: Optional[str] = None

    @property
    def prompt_hash(self) -> str:
        return hashlib.sha256((self.system or "").encode() + b"\x00" + self.prompt.encode()).hexdigest()[:16]


@dataclass
class Capability:
    ok: bool
    requirements: List[str]
    missing: List[str] = field(default_factory=list)

    @property
    def reason(self) -> str:
        return "ok" if self.ok else "missing: " + "; ".join(self.missing)


# ------------------------------------------------------------------ helpers shared by adapters
LETTERS = string.ascii_uppercase


def letters(n: int) -> str:
    if n > len(LETTERS):
        raise ValueError(f"too many choices ({n})")
    return LETTERS[:n]


def apply_stop(text: str, stop: Sequence[str]) -> str:
    """Truncate at the earliest stop sequence (what a serving engine does when given ``stop=``)."""
    cut = len(text)
    for s in stop:
        if s:
            i = text.find(s)
            if i != -1:
                cut = min(cut, i)
    return text[:cut]


def python_sandbox_capability() -> Capability:
    req = ["python interpreter for vincent.verifiers.run_python (rlimit sandbox)",
           "NOTE: the rlimit sandbox does not block network; run untrusted generations in a disposable container"]
    return Capability(True, req)


def docker_capability(timeout: float = 10.0) -> Capability:
    """Checks that a docker CLI exists AND a daemon answers (``docker info``) AND the ``swebench`` harness is importable."""
    import subprocess
    req = ["docker CLI on PATH", "reachable docker daemon (docker info)", "python package `swebench` (official harness)",
           "~120 GB free disk for SWE-bench env/instance images"]
    missing: List[str] = []
    if shutil.which("docker") is None:
        missing.append("docker CLI not found")
    else:
        try:
            r = subprocess.run(["docker", "info"], capture_output=True, text=True, timeout=timeout)
            if r.returncode != 0:
                missing.append("docker daemon not reachable (`docker info` failed)")
        except (subprocess.TimeoutExpired, OSError) as e:
            missing.append(f"docker daemon not reachable ({type(e).__name__})")
    if importlib.util.find_spec("swebench") is None:
        missing.append("python package `swebench` not installed")
    return Capability(not missing, req, missing)


# ------------------------------------------------------------------ the adapter contract
class BenchmarkAdapter(ABC):
    """Base class. Subclasses set ``meta`` and implement ``parse``, ``build_request``, ``score_sample`` and
    ``reference_response``; log-likelihood benchmarks also implement ``score_loglik``."""

    meta: BenchmarkMeta
    binary_primary: bool = True        # primary metric is 0/1 per sample -> pass@k is meaningful
    default_max_new_tokens: int = 1024

    def __init__(self, fewshot_path: Optional[PathLike] = None, n_shot: Optional[int] = None, **options: Any):
        self.options: Dict[str, Any] = dict(options)
        self.n_shot = n_shot
        self.fewshot: List[BenchmarkItem] = []
        if fewshot_path is not None:
            self.fewshot = self.load(fewshot_path)

    # ---- loading
    def load(self, path: PathLike, limit: Optional[int] = None) -> List[BenchmarkItem]:
        recs = load_records(path)
        items = [self.parse(r, i) for i, r in enumerate(recs)]
        items = [it for it in items if self.keep(it)]
        return items[:limit] if limit is not None else items

    def keep(self, item: BenchmarkItem) -> bool:
        """Subset filter hook (e.g. LiveCodeBench contest-date window, AIME year)."""
        return True

    @abstractmethod
    def parse(self, record: Dict[str, Any], index: int) -> BenchmarkItem: ...

    # ---- prompting
    @abstractmethod
    def build_request(self, item: BenchmarkItem, mode: str = "generate") -> Request: ...

    def fewshot_for(self, item: BenchmarkItem, k: int, same_subset: bool = False) -> List[BenchmarkItem]:
        pool = [f for f in self.fewshot if f.id != item.id and (not same_subset or f.subset == item.subset)]
        return pool[:k]

    # ---- scoring
    def primary_for(self, mode: str) -> str:
        """Primary metric under a protocol (HellaSwag: acc_norm only exists in log-likelihood mode)."""
        return self.meta.primary_metric

    @abstractmethod
    def score_sample(self, item: BenchmarkItem, text: str) -> Dict[str, Any]:
        """Return ``{"metrics": {name: float}, "extracted": Any, "detail": str}``."""

    def score_loglik(self, item: BenchmarkItem, lls: List[float]) -> Dict[str, Any]:
        raise NotImplementedError(f"{self.meta.name} has no log-likelihood protocol")

    def aggregate(self, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Default: mean of every per-item metric (items already averaged over their samples) with CI, plus
        per-subset means of the primary metric, plus unbiased pass@k when the primary metric is binary."""
        out: Dict[str, Any] = {}
        names = sorted({k for r in rows for k in r["metrics"]})
        for n in names:
            vals = [r["metrics"][n] for r in rows if r["metrics"].get(n) is not None]
            if vals:
                out[n] = M.aggregate_mean(vals)
        p = self.meta.primary_metric
        subsets = sorted({r["subset"] for r in rows if r["subset"]})
        if subsets:
            per = {s: M.mean_ci([r["metrics"][p] for r in rows if r["subset"] == s and r["metrics"].get(p) is not None])[0]
                   for s in subsets}
            out["by_subset"] = per
            out[f"{p}_macro_over_subsets"] = sum(per.values()) / len(per)
        if self.binary_primary:
            counts = [(len(r["sample_primary"]), int(sum(v >= 1.0 for v in r["sample_primary"]))) for r in rows
                      if r.get("sample_primary")]
            if counts:
                n_min = min(n for n, _ in counts)
                out["pass@k"] = {f"pass@{k}": M.mean_pass_at_k(counts, k) for k in (1, 2, 4, 8, 16, 32, 64) if k <= n_min}
        return out

    # ---- oracle / capability
    @abstractmethod
    def reference_response(self, item: BenchmarkItem) -> str:
        """A response that should score as correct (built from the gold answer). Used ONLY to prove that the
        load->prompt->extract->score pipeline is wired correctly; it is not a model."""

    def reference_continuation(self, item: BenchmarkItem) -> Optional[str]:
        """For log-likelihood mode: the gold continuation (oracle assigns it the highest likelihood)."""
        return None

    def capability(self) -> Capability:
        return Capability(True, ["none (pure-python scoring)"])
