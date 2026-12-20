"""Bounded offline agent-workflow primitives; no LLM or repository mutation is performed."""
import json
import os
import tempfile
from pathlib import Path, PurePosixPath


def decompose_task(task):
    if not isinstance(task, str) or not task.strip():
        raise ValueError("task must be non-empty text")
    return {
        "task": task.strip(),
        "steps": [
            "retrieve_allowlisted_repository_context",
            "produce_candidate_change",
            "run_targeted_tests",
            "run_independent_verification",
            "commit_only_after_review_or_rollback",
        ],
    }


def retrieve_repository_context(root, paths, *, max_files=20, max_bytes=65536):
    """Read bounded UTF-8 files while preventing traversal and symlink escape."""
    root = Path(root).resolve(strict=True)
    if not isinstance(paths, (list, tuple)) or len(paths) > max_files:
        raise ValueError("invalid context file list")
    result, total = {}, 0
    for raw in paths:
        if not isinstance(raw, str) or not raw or "\\" in raw:
            raise ValueError("invalid repository-relative path")
        rel = PurePosixPath(raw)
        if rel.is_absolute() or any(part in ("", ".", "..") for part in rel.parts):
            raise ValueError("path traversal rejected")
        path = (root / Path(*rel.parts)).resolve(strict=True)
        try:
            path.relative_to(root)
        except ValueError:
            raise ValueError("context path escapes repository root") from None
        if not path.is_file():
            raise ValueError("context path is not a regular file")
        data = path.read_bytes()
        total += len(data)
        if total > max_bytes:
            raise ValueError("repository context byte budget exceeded")
        result[raw] = data.decode("utf-8")
    return {"files": result, "file_count": len(result), "bytes": total}


def test_driven_repair(initial_candidate, test_runner, repair, independent_verifier,
                       *, max_attempts=3, rollback=None):
    """Run bounded repair attempts; only independently verified candidates survive."""
    if type(max_attempts) is not int or not 1 <= max_attempts <= 10:
        raise ValueError("max_attempts must be between 1 and 10")
    if not all(callable(x) for x in (test_runner, repair, independent_verifier)):
        raise TypeError("test and repair callbacks must be callable")
    original = initial_candidate
    candidate = initial_candidate
    history = []
    for attempt in range(max_attempts):
        test_result = test_runner(candidate)
        tests_ok = bool(test_result.get("passed")) if isinstance(test_result, dict) else bool(test_result)
        verified = bool(independent_verifier(candidate)) if tests_ok else False
        history.append({"attempt": attempt + 1, "tests_passed": tests_ok,
                        "independent_verification_passed": verified})
        if tests_ok and verified:
            return {"status": "verified", "candidate": candidate,
                    "attempts": history, "rolled_back": False}
        if attempt + 1 < max_attempts:
            candidate = repair(candidate, test_result)
    if rollback is not None:
        rollback(original)
    return {"status": "rejected", "candidate": original,
            "attempts": history, "rolled_back": True}


class ResearchMemory:
    """Small atomic JSON memory for sanitized research notes, isolated to caller path."""
    def __init__(self, path, *, max_bytes=1 << 20):
        self.path = Path(path)
        self.max_bytes = max_bytes
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self):
        if not self.path.exists():
            return {"schema": 1, "items": {}}
        data = json.loads(self.path.read_text("utf-8"))
        if data.get("schema") != 1 or not isinstance(data.get("items"), dict):
            raise ValueError("unsupported research memory file")
        return data

    def put(self, key, value):
        if not isinstance(key, str) or not key or len(key) > 128:
            raise ValueError("invalid memory key")
        encoded = json.dumps(value, ensure_ascii=False, sort_keys=True)
        if len(encoded.encode("utf-8")) > 8192:
            raise ValueError("memory entry too large")
        data = self._load()
        data["items"][key] = value
        raw = json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8")
        if len(raw) > self.max_bytes:
            raise ValueError("research memory budget exceeded")
        fd, temp = tempfile.mkstemp(prefix=self.path.name + ".", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp, self.path)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)

    def get(self, key, default=None):
        return self._load()["items"].get(key, default)

    def snapshot(self):
        return self._load()
