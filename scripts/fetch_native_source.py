#!/usr/bin/env python3
"""Fetch the pinned native model source and verify it by git object hash before writing a single file.

    python3 scripts/fetch_native_source.py [--dest DIR] [--tarball PATH | --source-dir DIR] [--check-only]

The native Vincent model (vincent/neural_fusion) exists only on the lab lineage of this repository, which shares no history with
main. The learning-core and unified code import it, so a clean checkout of main cannot run them. This script downloads the
immutable commit named in scripts/native_source.lock.json from the public codeload endpoint (no credentials), checks that every
required tree and blob hashes to the value in the lock, and only then copies the files into DEST. A mismatch writes nothing.
Existing files are never overwritten with different bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import Dict, Tuple

ROOT = Path(__file__).resolve().parent.parent
LOCK = Path(__file__).resolve().parent / "native_source.lock.json"
MAX_BYTES = 256 * 1024 * 1024
MAX_FILE = 16 * 1024 * 1024

Files = Dict[str, Tuple[str, bytes]]  # repo-relative path -> (git mode, content)


def blob_sha(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def tree_sha(files: Files, prefix: str) -> str:
    """Git tree object hash of the directory `prefix`, computed from regular files only."""
    entries: Dict[str, object] = {}
    plen = len(prefix) + 1
    for path, (mode, data) in files.items():
        if not path.startswith(prefix + "/"):
            continue
        parts = path[plen:].split("/")
        node = entries
        for d in parts[:-1]:
            node = node.setdefault(d, {})  # type: ignore[assignment]
        node[parts[-1]] = (mode, data)

    def encode(node: Dict[str, object]) -> str:
        items = []
        for name, val in node.items():
            if isinstance(val, dict):
                items.append((name + "/", b"40000", bytes.fromhex(encode(val))))
            else:
                mode, data = val  # type: ignore[misc]
                items.append((name, mode.encode(), bytes.fromhex(blob_sha(data))))
        body = b"".join(m + b" " + n.rstrip("/").encode() + b"\0" + h for n, m, h in sorted(items, key=lambda t: t[0].encode()))
        return hashlib.sha1(b"tree %d\0" % len(body) + body).hexdigest()

    return encode(entries)  # type: ignore[arg-type]


def load_lock(path: Path = LOCK) -> dict:
    lock = json.loads(path.read_text())
    if len(lock["commit"]) != 40 or any(len(v) != 40 for v in [*lock["trees"].values(), *lock["blobs"].values()]):
        raise ValueError("lock must hold full 40 hex object ids")
    return lock


def wanted(path: str, lock: dict) -> bool:
    return path in lock["blobs"] or any(path.startswith(t + "/") for t in lock["trees"])


def read_archive(fileobj, lock: dict) -> Files:
    """Collect only the wanted regular files from a codeload tarball. Links, absolute and parent paths are refused."""
    out: Files = {}
    total = 0
    with tarfile.open(fileobj=fileobj, mode="r|gz") as tf:
        for m in tf:
            parts = m.name.split("/", 1)
            if len(parts) < 2 or not parts[1]:
                continue
            rel = parts[1]
            if rel.startswith("/") or ".." in rel.split("/"):
                raise ValueError(f"unsafe path in archive: {m.name!r}")
            if not wanted(rel, lock):
                continue
            if m.issym() or m.islnk() or m.isdev():
                raise ValueError(f"link or device in pinned source: {rel}")
            if not m.isreg():
                continue
            if m.size > MAX_FILE:
                raise ValueError(f"file too large: {rel}")
            total += m.size
            if total > MAX_BYTES:
                raise ValueError("pinned source exceeds size cap")
            data = tf.extractfile(m).read()  # type: ignore[union-attr]
            out[rel] = ("100755" if m.mode & 0o111 else "100644", data)
    return out


def read_dir(root: Path, lock: dict) -> Files:
    """Collect the wanted regular files from a directory, for example a checkout of the pinned commit."""
    out: Files = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if not wanted(rel, lock):
            continue
        if path.is_symlink():
            raise ValueError(f"link in pinned source: {rel}")
        if path.is_file():
            out[rel] = ("100755" if os.access(path, os.X_OK) else "100644", path.read_bytes())
    return out


def verify(files: Files, lock: dict) -> None:
    for path, want in lock["blobs"].items():
        if path not in files:
            raise ValueError(f"missing required file: {path}")
        got = blob_sha(files[path][1])
        if got != want:
            raise ValueError(f"blob hash mismatch for {path}: {got} != {want}")
    for prefix, want in lock["trees"].items():
        got = tree_sha(files, prefix)
        if got != want:
            raise ValueError(f"tree hash mismatch for {prefix}: {got} != {want}")


def write_files(files: Files, lock: dict, dest: Path) -> int:
    n = 0
    for path, (mode, data) in sorted(files.items()):
        target = dest / path
        if target.exists():
            if target.read_bytes() != data:
                raise FileExistsError(f"refusing to overwrite differing file: {target}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".part")
        tmp.write_bytes(data)
        os.replace(tmp, target)
        n += 1
    return n


def download(lock: dict) -> Path:
    url = f"https://codeload.github.com/{lock['repository']}/tar.gz/{lock['commit']}"
    fd, name = tempfile.mkstemp(suffix=".tar.gz")
    with os.fdopen(fd, "wb") as fh, urllib.request.urlopen(url, timeout=120) as resp:  # noqa: S310 (fixed https host)
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    return Path(name)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=str(ROOT))
    ap.add_argument("--tarball", help="use a local codeload tarball instead of downloading (still verified)")
    ap.add_argument("--source-dir", help="read from a checkout of the pinned commit instead of downloading (still verified)")
    ap.add_argument("--check-only", action="store_true", help="verify the download but write nothing")
    ap.add_argument("--lock", default=str(LOCK))
    a = ap.parse_args(argv)
    lock = load_lock(Path(a.lock))
    if a.source_dir:
        files = read_dir(Path(a.source_dir), lock)
    else:
        tar = Path(a.tarball) if a.tarball else download(lock)
        try:
            with open(tar, "rb") as fh:
                files = read_archive(fh, lock)
        finally:
            if not a.tarball:
                tar.unlink(missing_ok=True)
    verify(files, lock)
    written = 0 if a.check_only else write_files(files, lock, Path(a.dest))
    print(json.dumps({"commit": lock["commit"], "verified_files": len(files), "written": written,
                      "trees": lock["trees"], "blobs": lock["blobs"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
