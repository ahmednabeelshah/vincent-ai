"""Dataset versioning: content-addressed shards, manifest with semantic version, and version diffs.

* Shard files are named by their content: ``shard-<sha256[:16]>.jsonl``; the manifest stores the full sha256, record
  count and bytes, so any tampering or partial write is detected by :func:`verify_manifest`.
* ``dataset_hash`` = sha256 over the ordered shard hashes -- two builds with identical content have identical hashes,
  independent of wall-clock time or machine (the build is deterministic given config + seed).
* ``records.idx`` lists every record's provenance content hash (sorted) so :func:`diff` is a sorted-set difference.
* Semantic versioning rule (:func:`next_version`): MAJOR when the record schema version changes, MINOR when records
  are added, PATCH when records are only removed (e.g. a new contamination benchmark) or nothing changed in content
  but metadata did.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

SCHEMA_VERSION = 1


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Manifest:
    name: str
    version: str
    schema_version: int
    config: Dict[str, Any]
    shards: List[Dict[str, Any]]
    stats: Dict[str, Any]
    dataset_hash: str
    parent: Optional[str] = None
    records_index: str = "records.idx"
    extra: Dict[str, Any] = field(default_factory=dict)

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=1, sort_keys=True))

    @classmethod
    def load(cls, path: Path) -> "Manifest":
        return cls(**json.loads(Path(path).read_text()))


def dataset_hash(shard_hashes: List[str]) -> str:
    return hashlib.sha256("\n".join(shard_hashes).encode()).hexdigest()


def verify_manifest(out_dir: Path, m: Manifest) -> List[str]:
    errs = []
    for s in m.shards:
        p = Path(out_dir) / s["file"]
        if not p.exists():
            errs.append(f"missing {s['file']}")
        elif sha256_file(p) != s["sha256"]:
            errs.append(f"hash mismatch {s['file']}")
    if dataset_hash([s["sha256"] for s in m.shards]) != m.dataset_hash:
        errs.append("dataset_hash mismatch")
    return errs


def read_index(out_dir: Path, m: Manifest) -> List[str]:
    p = Path(out_dir) / m.records_index
    return p.read_text().split() if p.exists() else []


def diff(old_dir: Path, old: Manifest, new_dir: Path, new: Manifest) -> Dict[str, Any]:
    a, b = set(read_index(old_dir, old)), set(read_index(new_dir, new))
    sa, sb = {s["sha256"] for s in old.shards}, {s["sha256"] for s in new.shards}
    return {"from": old.version, "to": new.version, "records_added": len(b - a), "records_removed": len(a - b),
            "records_kept": len(a & b), "shards_added": len(sb - sa), "shards_removed": len(sa - sb),
            "schema_changed": old.schema_version != new.schema_version,
            "config_changed": sorted(k for k in set(old.config) | set(new.config) if old.config.get(k) != new.config.get(k))}


def next_version(prev: str, d: Dict[str, Any]) -> str:
    ma, mi, pa = (int(x) for x in prev.split("."))
    if d["schema_changed"]:
        return f"{ma + 1}.0.0"
    if d["records_added"]:
        return f"{ma}.{mi + 1}.0"
    return f"{ma}.{mi}.{pa + 1}"
