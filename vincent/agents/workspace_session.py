"""Exact pre-session snapshots and rollback for workspace editor sessions.

A snapshot records, before the editor can touch anything:

* ``head``: the checked-out commit;
* ``index_tree``: ``git write-tree`` of the real index (the staged state);
* ``worktree_tree``: the tree hash of the whole working tree (tracked + untracked, not ignored),
  computed through a throwaway index so the real index is never modified;
* ``files``: bytes (base64), mode and sha256 of every approved path (``None`` when absent).

``rollback`` restores the index (``git read-tree``) and every approved path, then re-hashes and
refuses to report success unless index tree, working tree and file hashes equal the snapshot.
Only approved paths are written; a path whose parent directory became a symlink is refused rather
than followed. Git runs through ``safe_git`` (no hooks, filters or fsmonitor).
"""
from __future__ import annotations

import base64
import hashlib
import os
import stat
import tempfile
from pathlib import Path, PurePosixPath

from ..safe_git import git

MAX_SNAPSHOT_FILE = 256 * 1024


def _tree_of_worktree(root: Path) -> str:
    with tempfile.TemporaryDirectory(prefix="vincent-idx-") as scratch:
        index = os.path.join(scratch, "index")
        git(root, "read-tree", "HEAD", index_file=index)
        git(root, "add", "-A", "--", ".", index_file=index, timeout=30)
        return git(root, "write-tree", index_file=index).decode().strip()


def _parents_safe(root: Path, path: str) -> bool:
    current = root
    for part in PurePosixPath(path).parts[:-1]:
        current = current / part
        if current.is_symlink() or (current.exists() and not current.is_dir()):
            return False
    return True


def _read_entry(root: Path, path: str) -> dict | None:
    target = root / path
    if not _parents_safe(root, path):
        raise ValueError(f"Approved path has a symlinked parent: {path}")
    try:
        info = os.lstat(target)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_SNAPSHOT_FILE:
        raise ValueError(f"Approved path must be a regular file within limits: {path}")
    fd = os.open(target, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        data = stream.read(MAX_SNAPSHOT_FILE + 1)
    return {"data": base64.b64encode(data).decode(), "sha256": hashlib.sha256(data).hexdigest(),
            "mode": 0o755 if info.st_mode & 0o111 else 0o644}


def state_hashes(root: Path) -> dict:
    """Current (head, index tree, working tree) hashes."""
    return {"head": git(root, "rev-parse", "--verify", "HEAD^{commit}").decode().strip(),
            "index_tree": git(root, "write-tree").decode().strip(),
            "worktree_tree": _tree_of_worktree(root)}


def snapshot(root: Path, paths) -> dict:
    snap = state_hashes(root)
    snap["files"] = {path: _read_entry(root, path) for path in sorted(paths)}
    return snap


def _write(root: Path, path: str, entry: dict) -> None:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    if not _parents_safe(root, path):
        raise ValueError(f"Refusing to restore through a symlinked parent: {path}")
    if target.is_dir() and not target.is_symlink():
        raise ValueError(f"Refusing to replace a directory: {path}")
    fd, temp = tempfile.mkstemp(prefix=".vincent-restore-", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(base64.b64decode(entry["data"]))
        os.chmod(temp, entry["mode"])
        os.replace(temp, target)  # replaces a swapped-in symlink itself, never its target
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def rollback(root: Path, snap: dict) -> dict:
    """Restore index and approved paths to ``snap``; verify by hashes. Raises on mismatch."""
    if git(root, "rev-parse", "--verify", "HEAD^{commit}").decode().strip() != snap["head"]:
        raise ValueError("HEAD moved since the session started; refusing to roll back")
    for path, entry in snap["files"].items():
        if entry is None:
            if not _parents_safe(root, path):
                raise ValueError(f"Refusing to remove through a symlinked parent: {path}")
            target = root / path
            if target.is_symlink() or target.is_file():
                target.unlink()
            elif target.exists():
                raise ValueError(f"Refusing to remove a directory: {path}")
        else:
            _write(root, path, entry)
    git(root, "read-tree", snap["index_tree"])
    now = state_hashes(root)
    files = {path: _read_entry(root, path) for path in snap["files"]}
    same_files = all((files[p] or {}).get("sha256") == (e or {}).get("sha256") for p, e in snap["files"].items())
    if now != {k: snap[k] for k in ("head", "index_tree", "worktree_tree")} or not same_files:
        raise ValueError("Rollback verification failed: repository does not match the snapshot")
    return dict(now, status="restored")
