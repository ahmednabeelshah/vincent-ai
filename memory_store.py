"""Vincent verified-experience memory.

Backends (chosen automatically on every call):
  * Upstash Redis REST   - when UPSTASH_REDIS_REST_URL + UPSTASH_REDIS_REST_TOKEN are set
                           (persistent across Vercel serverless invocations)
  * In-memory + JSONL    - otherwise; data/verified_experiences.jsonl (override: VINCENT_MEMORY_PATH).
                           If the filesystem is read-only (Vercel) it silently stays in memory.

Pure standard library. Never raises into callers' hot path unless noted.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

COSINE_MIN = 0.80      # similarity needed when both sides have embeddings
KEYWORD_MIN = 0.50     # Jaccard needed in the keyword-overlap fallback
SCAN_LIMIT = 300       # newest records scanned per search (bounds Upstash payload)
MAX_RECORDS = 2000     # Upstash list is trimmed to this many newest records
REDIS_KEY = "vincent:experiences"
DEFAULT_PATH = Path(__file__).resolve().parent / "data" / "verified_experiences.jsonl"

_STOP = set("a an the and or of to in on for with is are be this that it as at by from i you we my your me do does "
            "can please write make build create using use code script program need want how what".split())


# ---------------------------------------------------------------- similarity
def tokens(text: str) -> set:
    return {t for t in re.findall(r"[a-z0-9_+#.]{2,}", (text or "").lower()) if t not in _STOP}


def cosine(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def keyword_overlap(a: str, b: str) -> float:
    ta, tb = tokens(a), tokens(b)
    return len(ta & tb) / len(ta | tb) if ta and tb else 0.0


def similarity(query_vec: Optional[List[float]], query_text: str, rec: Dict[str, Any]) -> Tuple[float, str, float]:
    """Returns (score, method, threshold). Falls back to keyword overlap when a vector is missing."""
    rv = rec.get("embedding")
    if query_vec and rv and len(rv) == len(query_vec):
        return cosine(query_vec, rv), "cosine", COSINE_MIN
    return keyword_overlap(query_text, rec.get("instruction", "")), "keyword", KEYWORD_MIN


def has_execution_proof(record: Dict[str, Any]) -> bool:
    source = record.get("source")
    return isinstance(source, str) and re.fullmatch(r"execution:[a-f0-9]{64}", source) is not None


def make_record(instruction: str, output: str, intent: str, models_used: List[str],
                embedding: Optional[List[float]] = None, source: str = "auto") -> Dict[str, Any]:
    rid = hashlib.sha1((instruction.strip() + "\x00" + output.strip()).encode("utf-8")).hexdigest()[:16]
    if source.startswith("execution:"):
        rid = hashlib.sha256((rid + source).encode()).hexdigest()[:32]
    return {
        "id": rid, "ts": int(time.time()), "instruction": instruction.strip(), "output": output.strip(),
        "intent": intent, "models_used": list(models_used), "source": source,
        "embedding": [round(float(x), 5) for x in embedding] if embedding else None,
    }


# ---------------------------------------------------------------- base class
class _Base:
    name = "base"

    def _load(self) -> List[Dict[str, Any]]:  # newest last
        raise NotImplementedError

    def _append(self, rec: Dict[str, Any]) -> None:
        raise NotImplementedError

    def add(self, rec: Dict[str, Any]) -> bool:
        """Store a record. Returns False if an identical record already exists."""
        if any(r.get("id") == rec["id"] for r in self._load()):
            return False
        self._append(rec)
        return True

    def all(self) -> List[Dict[str, Any]]:
        return self._load()

    def count(self) -> int:
        return len(self._load())

    def search(self, query_vec: Optional[List[float]], query_text: str, k: int = 2, execution_suite: Optional[str] = None) -> List[Dict[str, Any]]:
        scored = []
        for rec in self._load()[-SCAN_LIMIT:]:
            if execution_suite and rec.get("source") != "execution:" + execution_suite:
                continue
            score, method, thr = similarity(query_vec, query_text, rec)
            if score >= thr:
                scored.append((score, method, rec))
        scored.sort(key=lambda t: t[0], reverse=True)
        return [{**{kk: v for kk, v in rec.items() if kk != "embedding"}, "score": round(score, 4), "method": method}
                for score, method, rec in scored[:k]]


# ---------------------------------------------------------------- local backend
class LocalStore(_Base):
    name = "local"

    def __init__(self, path: Path):
        self.path = Path(path)
        self._records: Optional[List[Dict[str, Any]]] = None
        self._lock = threading.Lock()

    def _load(self) -> List[Dict[str, Any]]:
        with self._lock:
            if self._records is None:
                self._records = []
                try:
                    for line in self.path.read_text(encoding="utf-8").splitlines():
                        line = line.strip()
                        if line:
                            try:
                                self._records.append(json.loads(line))
                            except ValueError:
                                continue
                except OSError:
                    pass
            return self._records

    def _append(self, rec: Dict[str, Any]) -> None:
        recs = self._load()
        with self._lock:
            recs.append(rec)
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except OSError:
                pass  # read-only filesystem (e.g. Vercel): stay in memory


# ---------------------------------------------------------------- Upstash backend
class UpstashStore(_Base):
    name = "upstash"

    def __init__(self, url: str, token: str):
        self.url, self.token = url.rstrip("/"), token
        self._cache: Optional[Tuple[float, List[Dict[str, Any]]]] = None
        self._fail_until = 0.0

    def _cmd(self, cmds: List[List[Any]], timeout: float = 4.0) -> List[Any]:
        req = urllib.request.Request(
            self.url + "/pipeline", data=json.dumps(cmds).encode("utf-8"), method="POST",
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                out = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError) as e:
            self._fail_until = time.monotonic() + 60
            raise RuntimeError(f"upstash: {type(e).__name__}") from None
        return [o.get("result") for o in out]

    def _load(self) -> List[Dict[str, Any]]:
        if self._cache and time.monotonic() - self._cache[0] < 30:
            return self._cache[1]
        if time.monotonic() < self._fail_until:
            return self._cache[1] if self._cache else []
        try:
            raw = self._cmd([["LRANGE", REDIS_KEY, -MAX_RECORDS, -1]], timeout=6.0)[0] or []
        except RuntimeError:
            return self._cache[1] if self._cache else []
        recs = []
        for s in raw:
            try:
                recs.append(json.loads(s))
            except (TypeError, ValueError):
                continue
        self._cache = (time.monotonic(), recs)
        return recs

    def _append(self, rec: Dict[str, Any]) -> None:
        self._cmd([["RPUSH", REDIS_KEY, json.dumps(rec, ensure_ascii=False)],
                   ["LTRIM", REDIS_KEY, -MAX_RECORDS, -1]])
        self._cache = None


# ---------------------------------------------------------------- factory
_local: Dict[str, LocalStore] = {}
_upstash: Dict[Tuple[str, str], UpstashStore] = {}


def get_store() -> _Base:
    url, token = os.environ.get("UPSTASH_REDIS_REST_URL"), os.environ.get("UPSTASH_REDIS_REST_TOKEN")
    if url and token:
        return _upstash.setdefault((url, token), UpstashStore(url, token))
    path = os.environ.get("VINCENT_MEMORY_PATH") or str(DEFAULT_PATH)
    return _local.setdefault(path, LocalStore(Path(path)))


# ---------------------------------------------------------------- export
def to_alpaca(rec: Dict[str, Any]) -> Dict[str, Any]:
    return {"instruction": rec["instruction"], "input": "", "output": rec["output"], "metadata": _meta(rec)}


def to_sharegpt(rec: Dict[str, Any], system: str = "") -> Dict[str, Any]:
    conv = ([{"from": "system", "value": system}] if system else []) + [
        {"from": "human", "value": rec["instruction"]}, {"from": "gpt", "value": rec["output"]}]
    return {"conversations": conv, "metadata": _meta(rec)}


def _meta(rec: Dict[str, Any]) -> Dict[str, Any]:
    return {k: rec.get(k) for k in ("id", "ts", "intent", "models_used", "source")}
