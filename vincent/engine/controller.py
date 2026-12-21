"""Thin composition layer for Vincent's existing intelligence components.

It does not choose or create a model backend. A caller supplies the existing
IntelligenceEngine and may supply the repository's optional CodingEngine.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Protocol

from .engine import EngineResult, IntelligenceEngine
from .memory import HierarchicalMemory
from .router import NeuralRouter

DOMAINS = frozenset({"general", "coding", "trading"})


class CodingRunner(Protocol):
    """Structural interface implemented by vincent.autonomous_coding.CodingEngine."""

    def run(self, repo: str | Path, task: str) -> Any: ...


@dataclass(frozen=True)
class LoopReceipt:
    receipt_id: str
    kind: str
    domain: str
    prompt_sha256: str
    answer_sha256: str | None
    verified: bool | None
    calls: int
    tokens: int
    latency_s: float
    observed_at: float


@dataclass(frozen=True)
class LoopOutcome:
    domain: str
    result: object
    receipt: LoopReceipt
    memory_written: bool


class UnifiedIntelligenceController:
    """Compose route, solve, independent verification, safe memory and explicit feedback."""

    def __init__(
        self,
        engine: IntelligenceEngine,
        *,
        coding_runner: CodingRunner | None = None,
        state_dir: str | Path | None = None,
    ):
        self.engine = engine
        if engine.memory is None:
            engine.memory = HierarchicalMemory()
        self.memory = engine.memory
        self.router = engine.router
        self.coding_runner = coding_runner
        self.state_dir = self._prepare_state_dir(state_dir)
        self._write_lock = threading.Lock()
        if self.state_dir is not None:
            self._load_state()

    @staticmethod
    def _prepare_state_dir(path: str | Path | None) -> Path | None:
        if path is None:
            return None
        raw = Path(path).expanduser()
        if not raw.is_absolute():
            raise ValueError("private state_dir must be an absolute path")
        if raw.is_symlink():
            raise ValueError("private state_dir cannot be a symlink")
        resolved = raw.resolve()
        repo_root = Path.cwd().resolve()
        if resolved == repo_root or repo_root in resolved.parents:
            raise ValueError("private state_dir must be outside the repository")
        resolved.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(resolved, 0o700)
        return resolved

    @staticmethod
    def _sha(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    @staticmethod
    def _reject_unsafe_state_file(path: Path) -> None:
        if path.is_symlink():
            raise ValueError(f"private state file cannot be a symlink: {path.name}")
        if path.exists() and not path.is_file():
            raise ValueError(f"private state path is not a regular file: {path.name}")

    def _load_state(self) -> None:
        assert self.state_dir is not None
        manifest_path = self.state_dir / "manifest.json"
        memory_path = self.state_dir / "memory.jsonl"
        router_path = self.state_dir / "router.npz"
        for path in (manifest_path, memory_path, router_path, self.state_dir / "events.jsonl"):
            self._reject_unsafe_state_file(path)
        if not manifest_path.exists():
            if memory_path.exists() or router_path.exists():
                raise ValueError("private state files exist without an integrity manifest")
            return
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema") != 1:
            raise ValueError("unsupported intelligence state schema")
        if manifest.get("memory_sha256") != self._sha(memory_path):
            raise ValueError("memory state integrity check failed")
        self.memory = HierarchicalMemory.load(memory_path)
        self.engine.memory = self.memory
        expected_router = manifest.get("router_sha256")
        if expected_router is None:
            if router_path.exists():
                raise ValueError("unexpected router state without manifest digest")
        else:
            if self.router is None or not router_path.exists() or self._sha(router_path) != expected_router:
                raise ValueError("router state integrity or configuration check failed")
            loaded = NeuralRouter.load(router_path)
            if loaded.classes != self.router.classes:
                raise ValueError("router classes do not match configured controller")
            self.router = loaded
            self.engine.router = loaded

    def _persist_state(self) -> None:
        if self.state_dir is None:
            return
        with self._write_lock:
            memory_path = self.state_dir / "memory.jsonl"
            router_path = self.state_dir / "router.npz"
            manifest_path = self.state_dir / "manifest.json"
            for path in (memory_path, router_path, manifest_path, self.state_dir / "events.jsonl"):
                self._reject_unsafe_state_file(path)
            fd, tmp_name = tempfile.mkstemp(prefix=".memory-", suffix=".jsonl", dir=self.state_dir)
            os.close(fd)
            tmp_memory = Path(tmp_name)
            try:
                self.memory.save(tmp_memory)
                os.chmod(tmp_memory, 0o600)
                os.replace(tmp_memory, memory_path)
            finally:
                tmp_memory.unlink(missing_ok=True)

            router_digest = None
            router_path = self.state_dir / "router.npz"
            if self.router is not None:
                fd, tmp_name = tempfile.mkstemp(prefix=".router-", suffix=".npz", dir=self.state_dir)
                os.close(fd)
                tmp_router = Path(tmp_name)
                try:
                    self.router.save(tmp_router)
                    os.chmod(tmp_router, 0o600)
                    os.replace(tmp_router, router_path)
                finally:
                    tmp_router.unlink(missing_ok=True)
                router_digest = self._sha(router_path)

            manifest = {
                "schema": 1,
                "memory_sha256": self._sha(memory_path),
                "router_sha256": router_digest,
            }
            fd, tmp_name = tempfile.mkstemp(prefix=".manifest-", suffix=".json", dir=self.state_dir)
            try:
                os.fchmod(fd, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(manifest, handle, sort_keys=True)
                    handle.write("\n")
                os.replace(tmp_name, self.state_dir / "manifest.json")
            finally:
                Path(tmp_name).unlink(missing_ok=True)

    def _write_receipt(self, receipt: LoopReceipt) -> None:
        if self.state_dir is None:
            return
        path = self.state_dir / "events.jsonl"
        with self._write_lock:
            self._reject_unsafe_state_file(path)
            flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(path, flags, 0o600)
            try:
                remaining = memoryview((json.dumps(asdict(receipt), sort_keys=True) + "\n").encode("utf-8"))
                while remaining:
                    written = os.write(fd, remaining)
                    if written <= 0:
                        raise OSError("short receipt write")
                    remaining = remaining[written:]
                os.fsync(fd)
            finally:
                os.close(fd)

    @staticmethod
    def _answer_text(result: object) -> str | None:
        if isinstance(result, EngineResult):
            return result.answer or result.text
        if getattr(result, "ok", False):
            files = ", ".join(getattr(result, "changed_files", []) or [])
            commit = getattr(result, "commit", None)
            return "Verified coding change: " + (files or "files changed") + (f"; commit {commit}" if commit else "")
        return None

    def _receipt(self, kind: str, domain: str, prompt: str, result: object, verified: bool | None, started: float) -> LoopReceipt:
        answer = self._answer_text(result)
        receipt = LoopReceipt(
            receipt_id=uuid.uuid4().hex,
            kind=kind,
            domain=domain,
            prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            answer_sha256=hashlib.sha256(answer.encode("utf-8")).hexdigest() if answer else None,
            verified=verified,
            calls=int(getattr(result, "calls", 0)),
            tokens=int(getattr(result, "tokens", 0)),
            latency_s=max(0.0, time.perf_counter() - started),
            observed_at=time.time(),
        )
        self._write_receipt(receipt)
        return receipt

    def _route(self, prompt: str, domain: str | None) -> tuple[str, float]:
        if domain is not None:
            if domain not in DOMAINS:
                raise ValueError(f"unsupported domain: {domain}")
            return domain, 1.0
        if self.router is None:
            return "general", 0.5
        label, confidence = self.router.route(prompt)
        return (label if label in DOMAINS else "general"), float(confidence)

    def solve(
        self,
        prompt: str,
        *,
        domain: str | None = None,
        repo: str | Path | None = None,
        effort: str = "auto",
        system: str = "",
        verify_fn: Callable[[str], bool] | None = None,
    ) -> LoopOutcome:
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        started = time.perf_counter()
        route, confidence = self._route(prompt, domain)
        if route == "coding" and self.coding_runner is not None:
            if repo is None:
                raise ValueError("coding route requires an isolated repository path")
            result = self.coding_runner.run(repo, prompt)
            verified = bool(
                getattr(result, "ok", False)
                and int(getattr(result, "test_runs", 0)) >= 1
                and str(getattr(result, "verification", "")).startswith("independent test command passed")
            )
            memory_written = False
            if verified:
                summary = self._answer_text(result)
                memory_written = bool(summary and self.memory.add(
                    prompt, summary, {"domain": route, "source": "independent_coding_tests", "verified": True}
                ))
                self._persist_state()
            receipt = self._receipt("coding", route, prompt, result, verified, started)
            return LoopOutcome(route, result, receipt, memory_written)

        result = self.engine.solve(
            prompt, effort=effort, system=system, verify_fn=verify_fn,
            route_hint=route, route_confidence=confidence,
        )
        verified = result.verified
        memory_written = False
        if verified is True and result.answer:
            memory_written = self.memory.add(
                prompt, result.answer, {"domain": route, "source": "independent_verification", "verified": True}
            )
            self._persist_state()
        receipt = self._receipt("reasoning", route, prompt, result, verified, started)
        return LoopOutcome(route, result, receipt, memory_written)

    def feedback(
        self,
        prompt: str,
        *,
        correct_domain: str | None = None,
        verified_answer: str | None = None,
    ) -> LoopReceipt:
        """Accept explicit routing labels and verified answers; never infer either from a thumbs-up."""
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        if correct_domain is None and verified_answer is None:
            raise ValueError("explicit domain label or verified answer is required")
        started = time.perf_counter()
        if correct_domain is not None:
            if correct_domain not in DOMAINS:
                raise ValueError(f"unsupported domain: {correct_domain}")
            if self.router is None or correct_domain not in self.router.classes:
                raise ValueError("configured router cannot learn the supplied domain")
            self.router.update(prompt, correct_domain)
        if verified_answer is not None:
            if not verified_answer.strip():
                raise ValueError("verified_answer must not be empty")
            self.memory.add(
                prompt, verified_answer,
                {"domain": correct_domain or "general", "source": "explicit_verified_feedback", "verified": True},
            )
        self._persist_state()
        receipt = LoopReceipt(
            receipt_id=uuid.uuid4().hex,
            kind="feedback",
            domain=correct_domain or "general",
            prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            answer_sha256=hashlib.sha256(verified_answer.encode("utf-8")).hexdigest() if verified_answer else None,
            verified=True if verified_answer else None,
            calls=0,
            tokens=0,
            latency_s=max(0.0, time.perf_counter() - started),
            observed_at=time.time(),
        )
        self._write_receipt(receipt)
        return receipt
