"""Open a SQLite database in WAL mode safely when many processes open it at once.

``PRAGMA journal_mode=WAL`` needs an exclusive lock and SQLite's busy handler does not
always cover it, so concurrent first opens can fail with "database is locked" even with a
busy timeout. Retry that step (bounded by the same timeout) instead of failing.
"""
from __future__ import annotations

import random
import sqlite3
import time


def connect_wal(path: str, timeout_s: float = 30.0) -> sqlite3.Connection:
    db = sqlite3.connect(path, timeout=timeout_s, isolation_level=None)
    try:
        db.execute(f"PRAGMA busy_timeout={int(timeout_s * 1000)}")
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                mode = db.execute("PRAGMA journal_mode=WAL").fetchone()[0]
                if str(mode).lower() == "wal":
                    break
            except sqlite3.OperationalError as error:
                if "locked" not in str(error) and "busy" not in str(error):
                    raise
            if time.monotonic() > deadline:
                raise sqlite3.OperationalError("could not enable WAL mode: database is locked")
            time.sleep(0.005 + random.random() * 0.02)
        db.execute("PRAGMA synchronous=FULL")
        return db
    except BaseException:
        db.close()
        raise
