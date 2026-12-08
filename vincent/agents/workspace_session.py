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
import subprocess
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


class UnsafePath(ValueError):
    pass


def _open_parent(root: Path, path: str, create: bool) -> int:
    """fd of ``path``'s parent directory, walked component by component with O_NOFOLLOW from the
    repository root: a symlinked (or swapped-in) directory component is refused, never followed."""
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in PurePosixPath(path).parts[:-1]:
            try:
                nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            except FileNotFoundError:
                if not create:
                    raise
                os.mkdir(part, 0o755, dir_fd=fd)
                nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            except OSError as error:  # ELOOP / ENOTDIR: a symlink or file where a directory belongs
                raise UnsafePath(f"Refusing a symlinked parent: {path}") from error
            os.close(fd)
            fd = nxt
        return fd
    except BaseException:
        os.close(fd)
        raise


def _entry_bytes(dir_fd: int, name: str) -> bytes | None:
    """Current regular-file bytes of ``name`` (None if absent); refuses symlinks and non-files."""
    try:
        info = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise UnsafePath(f"Not a regular file: {name}")
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dir_fd)
    with os.fdopen(fd, "rb") as stream:
        return stream.read(MAX_SNAPSHOT_FILE + 1)


def _put(root: Path, path: str, data: bytes | None, mode: int = 0o644, expect=False) -> None:
    """Write (or remove, ``data=None``) ``path`` relative to an fd-walked parent. The final
    rename replaces a swapped-in symlink itself, never its target. ``expect`` (bytes or None),
    when given, must equal the current content, so a swapped or modified file is refused."""
    name = PurePosixPath(path).name
    dir_fd = _open_parent(root, path, create=data is not None)
    try:
        if expect is not False:
            try:
                current = _entry_bytes(dir_fd, name)
            except UnsafePath:
                raise UnsafePath(f"Approved path was replaced by a non-regular file: {path}") from None
            if current != expect:
                raise UnsafePath(f"Approved path changed before it was written: {path}")
        if data is None:
            try:
                info = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
            except FileNotFoundError:
                return
            if stat.S_ISDIR(info.st_mode):
                raise UnsafePath(f"Refusing to remove a directory: {path}")
            os.unlink(name, dir_fd=dir_fd)
            return
        temp = f".vincent-{os.getpid()}-{hashlib.sha256(os.urandom(8)).hexdigest()[:12]}"
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode, dir_fd=dir_fd)
        try:
            with os.fdopen(fd, "wb") as stream:
                os.fchmod(stream.fileno(), mode)
                stream.write(data)
            os.replace(temp, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        except BaseException:
            try:
                os.unlink(temp, dir_fd=dir_fd)
            except FileNotFoundError:
                pass
            raise
    finally:
        os.close(dir_fd)


def rollback(root: Path, snap: dict) -> dict:
    """Restore index and approved paths to ``snap``; verify by hashes. Raises on mismatch."""
    if git(root, "rev-parse", "--verify", "HEAD^{commit}").decode().strip() != snap["head"]:
        raise ValueError("HEAD moved since the session started; refusing to roll back")
    git(root, "read-tree", snap["index_tree"])  # index first: a git-only operation, always safe
    for path, entry in snap["files"].items():
        if entry is None:
            _put(root, path, None)
        else:
            _put(root, path, base64.b64decode(entry["data"]), entry["mode"])
    try:  # read-tree drops cached stat data; refresh it (content-only, the tree is unchanged)
        git(root, "update-index", "-q", "--refresh")
    except subprocess.CalledProcessError:
        pass  # exit 1 when work-tree files differ from the index; verified below
    now = state_hashes(root)
    files = {path: _read_entry(root, path) for path in snap["files"]}
    same_files = all((files[p] or {}).get("sha256") == (e or {}).get("sha256") for p, e in snap["files"].items())
    if now != {k: snap[k] for k in ("head", "index_tree", "worktree_tree")} or not same_files:
        raise ValueError("Rollback verification failed: repository does not match the snapshot")
    return dict(now, status="restored")


def stage(root: Path, commit: str, original: dict, candidate: dict, patch: str) -> None:
    """Stage a verified patch: git updates the INDEX only (``apply --cached``); the working tree
    is written here with fd-walked, O_NOFOLLOW writes, each guarded by the expected baseline
    bytes. git never writes through a path an attacker can swap between check and apply."""
    if git(root, "rev-parse", "HEAD").decode().strip() != commit:
        raise ValueError("Repository revision changed before application")
    if git(root, "diff", "--cached", "--name-only", "-z"):
        raise ValueError("Existing staged changes must be reviewed first")
    for path, before in original.items():
        dir_fd = _open_parent(root, path, create=True) if before is None else _open_parent(root, path, False)
        try:
            current = _entry_bytes(dir_fd, PurePosixPath(path).name)
        finally:
            os.close(dir_fd)
        if current != (None if before is None else before.encode()):
            raise ValueError(f"Approved path changed since the pinned baseline: {path}")
        if before is not None and git(root, "status", "--porcelain=v1", "-z", "--", ":(literal)" + path):
            raise ValueError(f"Approved path is not clean: {path}")
    git(root, "apply", "--cached", "--check", "-", data=patch.encode())
    git(root, "apply", "--cached", "-", data=patch.encode())
    for path in sorted(original):
        before, after = original[path], candidate[path]
        if before == after:
            continue
        _put(root, path, None if after is None else after.encode(),
             expect=None if before is None else before.encode())
    for path, after in candidate.items():
        dir_fd = _open_parent(root, path, create=False) if after is not None else None
        if dir_fd is None:
            continue
        try:
            if _entry_bytes(dir_fd, PurePosixPath(path).name) != after.encode():
                raise ValueError(f"Staged file verification failed: {path}")
        finally:
            os.close(dir_fd)
