r"""Procedural memory: verified, reusable procedures (code snippets / solution templates) with track records.

Ranking combines lexical relevance with reliability. Reliability is the Wilson lower bound (z = 1.96) of the
success rate p_hat = s / n with n = s + f (Laplace-free, penalises procedures with little evidence):

    LB = (p_hat + z^2/2n - z sqrt(p_hat (1 - p_hat)/n + z^2/4n^2)) / (1 + z^2/n),   LB = 0 when n = 0,

and the rank score is relevance_norm * (prior + LB), prior = 0.5 if the procedure passed its verifier else 0.1.
Procedures whose verifier fails are stored but marked unverified (never silently dropped, never preferred).
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Callable, Dict, List, Optional, Tuple

from .records import Procedure, Provenance
from .retrieval import BM25Index
from .security import WriteGuard


def wilson_lower(s: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return 0.0
    p = s / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


class ProceduralMemory:
    def __init__(self, guard: Optional[WriteGuard] = None):
        self.procs: Dict[str, Procedure] = {}
        self.index = BM25Index()
        self.idx2id: List[str] = []
        self.guard = guard or WriteGuard()

    def add(self, name: str, description: str, body: str, prov: Provenance, kind: str = "template",
            tags: Optional[List[str]] = None, verifier: Optional[Callable[[str], bool]] = None) -> Procedure:
        d = self.guard.check(name + " " + description + " " + body, prov)
        if not d.allowed:
            raise PermissionError(f"procedure rejected: {d.reason}")
        pid = hashlib.sha1((name + "\0" + body).encode()).hexdigest()[:16]
        if pid in self.procs:
            return self.procs[pid]
        verified = bool(verifier(body)) if verifier is not None else False
        p = Procedure(pid, name, description, body, kind, prov, list(tags or []), verified=verified, created=float(prov.ts))
        self.procs[pid] = p
        self.index.add(f"{name} {description} {' '.join(p.tags)}")
        self.idx2id.append(pid)
        return p

    def record(self, pid: str, success: bool, ts: float = 0.0) -> None:
        p = self.procs[pid]
        if success:
            p.successes += 1
        else:
            p.failures += 1
        p.last_used = max(p.last_used, ts)

    def reliability(self, p: Procedure) -> float:
        return (0.5 if p.verified else 0.1) + wilson_lower(p.successes, p.successes + p.failures)

    def retrieve(self, query: str, k: int = 3) -> List[Tuple[Procedure, float]]:
        s = self.index.scores(query)
        if not len(s) or s.max() <= 0:
            return []
        top = float(s.max())
        cand = [(self.procs[self.idx2id[i]], float(v) / top) for i, v in enumerate(s) if v > 0]
        return sorted(((p, rel * self.reliability(p)) for p, rel in cand), key=lambda x: -x[1])[:k]

    @staticmethod
    def instantiate(p: Procedure, **slots: str) -> str:
        """Fill ``{slot}`` placeholders; raises KeyError if a slot is missing (no silent partial templates)."""
        missing = set(re.findall(r"\{(\w+)\}", p.body)) - set(slots)
        if missing:
            raise KeyError(f"missing slots: {sorted(missing)}")
        return p.body.format(**slots)
