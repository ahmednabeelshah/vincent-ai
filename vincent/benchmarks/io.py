"""Local-file loaders for benchmark data in the official / Hugging Face export schemas.

This module NEVER downloads anything. It reads files the operator has placed on disk (e.g. a Databricks Unity
Catalog Volume) in one of the formats the benchmarks are distributed in:

* ``.jsonl`` / ``.jsonl.gz``  – one JSON object per line (``datasets.Dataset.to_json`` default),
* ``.json``                   – a list of objects, ``{"examples": [...]}`` (BIG-Bench-Hard) or ``{"data": [...]}``,
* ``.csv``                    – GPQA's official distribution format (``gpqa_diamond.csv``),
* ``.parquet``                – the HF hub's native format; ONLY if ``pyarrow`` is importable. Otherwise a clear
  ``ImportError`` tells the operator to export to jsonl instead (we do not add a heavy dependency for this).

A directory is loaded by concatenating every supported file in it (sorted by name), and each record gets a
``_source_file`` key so per-file subtasks (BBH tasks, LongBench datasets) can be recovered.
"""
from __future__ import annotations

import csv
import gzip
import io
import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union

PathLike = Union[str, Path]
SUPPORTED_SUFFIXES = (".jsonl", ".jsonl.gz", ".json", ".csv", ".parquet")


def has_pyarrow() -> bool:
    """True iff parquet loading is possible without installing anything."""
    try:
        import pyarrow.parquet  # noqa: F401
        return True
    except ImportError:
        return False


def _suffix(p: Path) -> str:
    name = p.name.lower()
    for s in SUPPORTED_SUFFIXES:
        if name.endswith(s):
            return s
    return p.suffix.lower()


def _open_text(p: Path) -> io.TextIOBase:
    if p.name.lower().endswith(".gz"):
        return io.TextIOWrapper(gzip.open(p, "rb"), encoding="utf-8")
    return open(p, "r", encoding="utf-8", newline="")


def iter_jsonl(p: Path) -> Iterator[Dict[str, Any]]:
    with _open_text(p) as f:
        for ln, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"{p}:{ln}: invalid JSON line: {e.msg}") from e


def read_json(p: Path) -> List[Dict[str, Any]]:
    with _open_text(p) as f:
        obj = json.load(f)
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for key in ("examples", "data", "rows", "instances"):
            if isinstance(obj.get(key), list):
                extra = {k: v for k, v in obj.items() if k != key and isinstance(v, (str, int, float))}
                # file-level scalar fields (e.g. BBH "canary") are attached to every record under "_file_meta"
                return [dict(r, _file_meta=extra) if extra else r for r in obj[key]]
        return [obj]
    raise ValueError(f"{p}: unsupported JSON top-level type {type(obj).__name__}")


def read_csv(p: Path) -> List[Dict[str, Any]]:
    with _open_text(p) as f:
        return [dict(r) for r in csv.DictReader(f)]


def read_parquet(p: Path) -> List[Dict[str, Any]]:
    if not has_pyarrow():
        raise ImportError(f"{p}: reading parquet requires pyarrow, which is not installed in this environment. "
                          "Export the split to jsonl instead, e.g. `datasets.load_dataset(...)['test'].to_json('x.jsonl')`.")
    import pyarrow.parquet as pq
    return pq.read_table(p).to_pylist()


_READERS = {".jsonl": lambda p: list(iter_jsonl(p)), ".jsonl.gz": lambda p: list(iter_jsonl(p)),
            ".json": read_json, ".csv": read_csv, ".parquet": read_parquet}


def load_records(path: PathLike, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load records from a file or a directory of files. Adds ``_source_file`` (stem) to every record."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"benchmark data not found at {p} (this repo never downloads benchmark data; "
                                "see docs/research/ws_bench.md for how to stage it)")
    files = sorted(f for f in p.iterdir() if _suffix(f) in _READERS) if p.is_dir() else [p]
    if not files:
        raise FileNotFoundError(f"{p}: directory contains no {SUPPORTED_SUFFIXES} files")
    out: List[Dict[str, Any]] = []
    for f in files:
        reader = _READERS.get(_suffix(f))
        if reader is None:
            raise ValueError(f"{f}: unsupported file type (supported: {SUPPORTED_SUFFIXES})")
        stem = f.name[: -len(_suffix(f))]
        for r in reader(f):
            r.setdefault("_source_file", stem)
            out.append(r)
            if limit is not None and len(out) >= limit:
                return out
    return out


def maybe_json(v: Any) -> Any:
    """HF exports sometimes store nested lists as JSON strings (SWE-bench FAIL_TO_PASS, LiveCodeBench tests)."""
    if isinstance(v, str):
        s = v.strip()
        if s[:1] in "[{":
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                return v
    return v
