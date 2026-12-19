"""Independently verify every vendored source against its source lock.

For each entry: the vendored file hash must match the lock, the header
must record the original SHA-256, and reversing the documented import
rewrites (and stripping the 2-line provenance header) must reproduce a
file whose SHA-256 equals the original immutable-commit hash.  Any
undocumented transformation fails verification with a nonzero exit.

Run: python3 experiments/verify_vendored_sources.py [--root .]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def verify(root: Path) -> list:
    lock = json.loads(
        (root / "configs/cross_system_source_lock.json").read_text(
            encoding="utf-8"
        )
    )
    problems = []
    for entry in lock["files"]:
        path = root / entry["vendored_path"]
        if not path.exists():
            problems.append(f"missing {entry['vendored_path']}")
            continue
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["vendored_sha256"]:
            problems.append(f"vendored hash mismatch {entry['vendored_path']}")
            continue
        text = data.decode("utf-8")
        lines = text.splitlines(keepends=True)
        if len(lines) < 2 or entry["original_sha256"] not in lines[1]:
            problems.append(f"provenance header mismatch {entry['vendored_path']}")
            continue
        reconstructed = "".join(lines[2:])
        for rewrite in entry["import_rewrites"]:
            old, new = rewrite.split(" -> ", 1)
            if new not in reconstructed:
                problems.append(
                    f"documented rewrite not found in {entry['vendored_path']}: {new}"
                )
            reconstructed = reconstructed.replace(new, old)
        digest = hashlib.sha256(reconstructed.encode("utf-8")).hexdigest()
        if digest != entry["original_sha256"]:
            problems.append(
                f"reconstruction hash mismatch {entry['vendored_path']}: "
                f"{digest} != original {entry['original_sha256']} "
                f"({entry['source_path']} @ {entry['source_head']})"
            )
    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    problems = verify(Path(args.root))
    if problems:
        print("VENDORED SOURCE VERIFICATION FAILED")
        for problem in problems:
            print(" -", problem)
        return 1
    print("vendored sources verified against source lock")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
