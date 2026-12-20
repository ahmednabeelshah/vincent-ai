"""Small durable project memory. Stores outcomes and provenance, never prompts or secrets."""
from __future__ import annotations

import os
import re
import sqlite3
from pathlib import Path
from typing import Iterable

_SECRET_VALUE = re.compile(
    r"(?i)\\b(api[_-]?key|access[_-]?token|refresh[_-]?token|password|secret|authorization)\\b\\s*[:=]\\s*([^\\s,;]+)"
)
_BEARER_TOKEN = re.compile(r"(?i)\\b(gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9-]{20,}|AKIA[0-9A-Z]{16})\\b")


def _redact(value: str) -> str:
    value = _SECRET_VALUE.sub(r"\\1=[REDACTED]", str(value))
    return _BEARER_TOKEN.sub("[REDACTED]", value)


def default_memory_path() -> Path:
    root = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return root / "vincent-ai" / "coding-memory.sqlite3"


class ProjectMemory:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else default_memory_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    task_summary TEXT NOT NULL,
                    branch TEXT NOT NULL,
                    commit_sha TEXT,
                    changed_files TEXT NOT NULL,
                    tests_passed INTEGER NOT NULL,
                    verification TEXT NOT NULL
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_at DESC)")

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def recent_context(self, limit: int = 5) -> str:
        with self._connect() as db:
            rows = db.execute(
                "SELECT task_summary, branch, commit_sha, changed_files, tests_passed, verification "
                "FROM runs ORDER BY id DESC LIMIT ?", (max(0, min(limit, 20)),)
            ).fetchall()
        if not rows:
            return "No previous Vincent coding runs are recorded."
        lines = ["Prior verified coding outcomes (historical context; re-check current source):"]
        for task, branch, sha, files, passed, verdict in rows:
            lines.append(f"- {task[:180]} | branch={branch} | commit={sha or 'none'} | "
                         f"tests={'passed' if passed else 'not passed'} | {verdict[:100]} | files={files[:300]}")
        return "\n".join(lines)

    def record(self, task_summary: str, branch: str, commit_sha: str | None,
               changed_files: Iterable[str], tests_passed: bool, verification: str) -> None:
        # Deliberately persist only a short task label and outcome metadata, not raw prompts,
        # model transcripts, environment variables, credentials, or source contents.
        summary = _redact(" ".join(str(task_summary).split()))[:240]
        files = ", ".join(sorted(set(_redact(str(x)) for x in changed_files)))[:2000]
        verification = _redact(str(verification))[:500]
        with self._connect() as db:
            db.execute(
                "INSERT INTO runs(task_summary,branch,commit_sha,changed_files,tests_passed,verification) "
                "VALUES(?,?,?,?,?,?)",
                (summary, branch, commit_sha, files, int(tests_passed), str(verification)[:500])
            )
            db.execute("DELETE FROM runs WHERE id NOT IN (SELECT id FROM runs ORDER BY id DESC LIMIT 500)")
