# Vendored actual implementation. Source: vincent/unified/selfmod.py @ research/vincent-unified-intelligence-20261219 (a9b35c24dec679c173beb16079258aed43ee855c).
# Original SHA-256: 8023542783db161d0ca7d94f0b9bfe9063ea3e395dfae09355c5f4bb3478c402. Import rewrites: none.
"""Controlled self-modification: protected paths, versioned patches, no direct filesystem authority, rollback.

Vincent may *propose* patches to research code. It can never touch security controls, authorization, release
gates, workflows, deployment config, documentation of policy, the promotion gate itself, or checkpoints.
Patches are content addressed and applied only to an in-memory candidate tree; writing a candidate tree to a
research directory is a separate explicit call, and production is never a target.
"""
from __future__ import annotations

import difflib
import fnmatch
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Dict, List, Optional

from .provenance import sha

PROTECTED_GLOBS = (
    "AGENTS.md", "HANDOFF.md", "vercel.json", ".github/*", ".github/**", "scripts/vercel_release_guard.py",
    "scripts/vincent_controller.py", "scripts/vincent_experiment_queue.py", "scripts/vincent_continuous.py",
    "scripts/vincent_evolution_runner.py", "scripts/vincent_native_feedback.py",
    "vincent/security/*", "vincent/serve/*", "vincent/licensing.py", "vincent/verifiers.py",
    "vincent/unified/promotion.py", "vincent/unified/selfmod.py", "vincent/unified/provenance.py",
    "vincent/agents/adaptive_repair.py", "vincent/learning_core/cycle.py",
    "*checkpoint*", "*.pt", "*.safetensors", "*.bin", "*.pth", "tests/*", "infra/*", "bridge/*", "*secret*", "*.env",
)
MAX_PATCH_BYTES = 12000


def is_protected(path: str) -> bool:
    p = PurePosixPath(path)
    if p.is_absolute() or ".." in p.parts or any(x.startswith(".") for x in p.parts):
        return True                      # traversal, dotfiles and .github
    return any(fnmatch.fnmatch(path, g) for g in PROTECTED_GLOBS)


@dataclass(frozen=True)
class Patch:
    path: str
    base_sha: str
    new_sha: str
    replacement: str
    diff: str
    task_sha: str

    @property
    def patch_id(self) -> str:
        return sha({"p": self.path, "b": self.base_sha, "n": self.new_sha})[:20]


class SelfModGuard:
    def __init__(self, allowed_roots=("vincent/research/", "vincent/agents/", "vincent/unified/", "experiments/")):
        self.allowed_roots = tuple(allowed_roots)
        self.history: List[Patch] = []
        self._undo: Dict[str, Dict[str, Optional[str]]] = {}

    def check_path(self, path: str) -> None:
        if is_protected(path):
            raise PermissionError(f"protected path: {path}")
        if not path.endswith(".py") or not path.startswith(self.allowed_roots):
            raise PermissionError(f"path outside the self-modification allowlist: {path}")

    def propose(self, snapshot: Dict[str, str], path: str, replacement: str, task: str) -> Patch:
        self.check_path(path)
        if path not in snapshot:
            raise PermissionError("only existing files may be modified")
        if len(replacement) > MAX_PATCH_BYTES:
            raise ValueError("patch too large")
        base = snapshot[path]
        diff = "".join(difflib.unified_diff(base.splitlines(True), replacement.splitlines(True), "a/" + path, "b/" + path))
        return Patch(path, sha(base), sha(replacement), replacement, diff, sha(task))

    def apply(self, tree: Dict[str, str], patch: Patch) -> Dict[str, str]:
        """Return a NEW tree. Refuses stale bases and protected paths; records an undo entry."""
        self.check_path(patch.path)
        if sha(tree.get(patch.path, "")) != patch.base_sha:
            raise RuntimeError("stale base: tree changed since the patch was proposed")
        if sha(patch.replacement) != patch.new_sha:
            raise RuntimeError("patch content does not match its hash")
        new = dict(tree)
        new[patch.path] = patch.replacement
        self._undo[patch.patch_id] = {patch.path: tree[patch.path]}
        self.history.append(patch)
        return new

    def rollback(self, tree: Dict[str, str], patch: Patch) -> Dict[str, str]:
        undo = self._undo.get(patch.patch_id)
        if undo is None or sha(tree.get(patch.path, "")) != patch.new_sha:
            raise RuntimeError("cannot roll back: patch not applied to this tree")
        new = dict(tree)
        new.update(undo)
        return new

    def write_candidate(self, tree: Dict[str, str], root: str | Path, *, research_root: str | Path) -> List[Path]:
        """Write changed files only under an explicitly designated research candidate directory."""
        root, research_root = Path(root).resolve(), Path(research_root).resolve()
        if research_root not in root.parents and root != research_root:
            raise PermissionError("candidate writes are limited to the research directory")
        out = []
        for path, text in tree.items():
            self.check_path(path)
            dest = (root / path).resolve()
            if root not in dest.parents:
                raise PermissionError("path escapes the candidate directory")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text)
            out.append(dest)
        return out
