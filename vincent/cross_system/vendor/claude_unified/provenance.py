# Vendored actual implementation. Source: vincent/unified/provenance.py @ research/vincent-unified-intelligence-20261219 (a9b35c24dec679c173beb16079258aed43ee855c).
# Original SHA-256: 3a2ed1867585eac5d71152c1b00cba4d5cf40f2955c5af2875135766c3988671. Import rewrites: none.
"""Provenance-aware experience repository with a quarantine that can never feed training.

Every record is content addressed and chained (`chain`) so a silent edit is detected on load. Verified and
rejected experiences go to different files; the only export path for training reads the verified file and
re-checks each record's own invariants, so a rejected correction cannot contaminate a training set even if
it is mislabeled by a buggy producer.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional

ORIGINS = ("model_greedy", "model_sample", "model_backtrack", "model_repair", "programmatic_gold")
VERDICTS = ("verified", "rejected", "uncertain")
KINDS = ("answer", "code")
# Model-origin: produced by the model under training, then independently verified. programmatic_gold is the
# internal solver's canonical output (no external AI), allowed in autonomous operation.
MODEL_ORIGINS = ("model_greedy", "model_sample", "model_backtrack", "model_repair")


def canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha(obj) -> str:
    return hashlib.sha256((obj if isinstance(obj, str) else canon(obj)).encode()).hexdigest()


@dataclass(frozen=True)
class Experience:
    kind: str
    task: dict                      # reconstructible task spec (answers) or {path, task_sha} (code)
    candidate: str                  # model output / replacement source / gold rendering
    origin: str
    verdict: str
    verifiers: tuple                # identifiers of the independent checks that agreed
    strict: bool                    # process-level verification (full scratchpad / hidden tests)
    model_lineage: str              # checkpoint sha256 of the generating model, or "none"
    parent: Optional[str] = None    # id of the experience this one corrects
    note: str = ""

    def validate(self) -> None:
        if self.kind not in KINDS or self.origin not in ORIGINS or self.verdict not in VERDICTS:
            raise ValueError("unknown kind, origin or verdict")
        if self.verdict == "verified" and (not self.strict or len(self.verifiers) < 2):
            raise ValueError("verified experiences need a strict process check and at least two independent verifiers")
        if not isinstance(self.candidate, str) or not self.candidate:
            raise ValueError("empty candidate")

    @property
    def id(self) -> str:
        d = asdict(self)
        d.pop("note")
        d["verifiers"] = list(d["verifiers"])
        return sha(d)[:24]


def _chain(prev: str, rec: dict) -> str:
    return sha(prev + canon(rec))


class ExperienceStore:
    VERIFIED, QUARANTINE = "verified.jsonl", "quarantine.jsonl"

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _append(self, fname: str, exp: Experience) -> str:
        exp.validate()
        prev, seen = "0" * 64, set()
        for r in self._read(fname):
            prev, seen = r["chain"], seen | {r["id"]}
        if exp.id in seen:
            return exp.id                                   # idempotent: no duplicate experience
        d = asdict(exp)
        d["verifiers"] = list(d["verifiers"])
        body = {"id": exp.id, "exp": d}
        rec = dict(body, chain=_chain(prev, body))
        with open(self.root / fname, "a") as f:
            f.write(canon(rec) + "\n")
        return exp.id

    def add(self, exp: Experience) -> str:
        """Route by verdict. Only verified+strict records reach the trainable file."""
        return self._append(self.VERIFIED if exp.verdict == "verified" else self.QUARANTINE, exp)

    def _read(self, fname: str) -> Iterator[dict]:
        path = self.root / fname
        if not path.exists():
            return
        prev = "0" * 64
        for line in path.read_text().splitlines():
            rec = json.loads(line)
            body = {"id": rec["id"], "exp": rec["exp"]}
            if rec["chain"] != _chain(prev, body):
                raise RuntimeError(f"Experience store tampered or corrupted in {fname}")
            prev = rec["chain"]
            yield rec

    def _load(self, fname: str) -> List[Experience]:
        out = []
        for rec in self._read(fname):
            d = dict(rec["exp"])
            d["verifiers"] = tuple(d["verifiers"])
            e = Experience(**d)
            if e.id != rec["id"]:
                raise RuntimeError("Experience id does not match content")
            out.append(e)
        return out

    def verified(self) -> List[Experience]:
        return self._load(self.VERIFIED)

    def quarantined(self) -> List[Experience]:
        return self._load(self.QUARANTINE)

    def trainable(self, kind: Optional[str] = None) -> List[Experience]:
        """The single export path for training. Re-checks every invariant and drops anything also quarantined."""
        bad = {e.id for e in self.quarantined()}
        out = []
        for e in self.verified():
            e.validate()
            if e.verdict == "verified" and e.strict and e.id not in bad and (kind is None or e.kind == kind):
                out.append(e)
        return out

    def stats(self) -> Dict[str, int]:
        v, q = self.verified(), self.quarantined()
        return {"verified": len(v), "quarantined": len(q),
                "verified_model_origin": sum(e.origin in MODEL_ORIGINS for e in v),
                "verified_programmatic": sum(e.origin == "programmatic_gold" for e in v)}
