"""Per-record provenance.

Every record carries a ``provenance`` dict:

* ``generator`` / ``generator_version`` / ``seed`` -- the record is regenerable bit-identically from these;
* ``source`` / ``source_license`` -- checked against the allow-list in :mod:`.sources` (fail-closed);
* ``parent_ids`` -- ids of records this one was derived from (empty for fresh synthetic records);
* ``transforms`` -- ordered chain ``["<stage>@<version>", ...]`` of every stage the record passed;
* ``verifier`` / ``verifier_version`` / ``verdict`` / ``verdict_detail`` -- the independent check outcome;
* ``content_hash`` -- sha256 of the canonical JSON of ``(prompt, response, spec)``; used for exact dedupe,
  content-addressed shard hashes and dataset diffs.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def content_hash(rec: Dict[str, Any]) -> str:
    return hashlib.sha256(canonical([rec["prompt"], rec["response"], rec.get("spec", {})]).encode()).hexdigest()


def new_provenance(generator: str, version: str, seed: str, source: str, source_license: str,
                   parent_ids: Optional[List[str]] = None) -> Dict[str, Any]:
    return {"generator": generator, "generator_version": version, "seed": seed, "source": source,
            "source_license": source_license, "parent_ids": list(parent_ids or []), "transforms": [f"generate@{version}"],
            "verifier": None, "verifier_version": None, "verdict": None, "verdict_detail": "", "content_hash": None}


def add_transform(rec: Dict[str, Any], stage: str, version: str) -> None:
    rec["provenance"]["transforms"].append(f"{stage}@{version}")


REQUIRED = ("generator", "generator_version", "seed", "source", "source_license", "parent_ids", "transforms",
            "verifier", "verifier_version", "verdict", "content_hash")


def validate(rec: Dict[str, Any]) -> List[str]:
    """Return a list of problems (empty == complete provenance consistent with content)."""
    p = rec.get("provenance") or {}
    errs = [f"missing {k}" for k in REQUIRED if p.get(k) is None]
    if p.get("content_hash") and p["content_hash"] != content_hash(rec):
        errs.append("content_hash mismatch")
    if p.get("verdict") is not True:
        errs.append("not verified")
    return errs
