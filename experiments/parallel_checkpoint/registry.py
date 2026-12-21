"""Public-fixture parallel checkpoint reference; never connects to native custody.

A shared local SQLite WAL database is the transaction boundary, not a training
lock. Each job owns a candidate lease. Only short writes serialize. No cloud
credentials, native loader, scheduler activation or automatic promotion.
"""
import hashlib
import json
import re
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass

MAX_FIXTURE_BYTES = 128 * 1024
MAX_CANDIDATE_BYTES = 2 * 1024 * 1024
IDENT = re.compile(r"[a-zA-Z0-9_-]{1,128}\Z")
DIGEST = re.compile(r"[0-9a-f]{64}\Z")


class Conflict(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise Conflict(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


@dataclass(frozen=True)
class Head:
    generation: int
    root: str


@dataclass(frozen=True)
class Lease:
    candidate: str
    run: str
    fence: int


SCHEMA = """
CREATE TABLE IF NOT EXISTS parent (
  id INTEGER PRIMARY KEY CHECK(id=1), digest TEXT NOT NULL, payload BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS head (
  id INTEGER PRIMARY KEY CHECK(id=1), generation INTEGER NOT NULL, root TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS history (
  generation INTEGER PRIMARY KEY, root TEXT NOT NULL, previous TEXT,
  operation TEXT NOT NULL, receipt TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS candidate (
  id TEXT PRIMARY KEY, plan TEXT NOT NULL, base_generation INTEGER NOT NULL,
  base_root TEXT NOT NULL, parent TEXT NOT NULL, run TEXT NOT NULL,
  fence INTEGER NOT NULL, expires REAL NOT NULL, seq INTEGER NOT NULL DEFAULT 0,
  root TEXT, used INTEGER NOT NULL DEFAULT 0, UNIQUE(base_generation, plan));
CREATE TABLE IF NOT EXISTS snapshot (
  root TEXT PRIMARY KEY, candidate TEXT NOT NULL REFERENCES candidate(id),
  seq INTEGER NOT NULL, previous TEXT, manifest BLOB NOT NULL,
  payload BLOB NOT NULL, UNIQUE(candidate, seq));
CREATE TRIGGER IF NOT EXISTS parent_no_update BEFORE UPDATE ON parent
  BEGIN SELECT RAISE(ABORT,'IMMUTABLE_PARENT'); END;
CREATE TRIGGER IF NOT EXISTS parent_no_delete BEFORE DELETE ON parent
  BEGIN SELECT RAISE(ABORT,'IMMUTABLE_PARENT'); END;
CREATE TRIGGER IF NOT EXISTS snapshot_no_update BEFORE UPDATE ON snapshot
  BEGIN SELECT RAISE(ABORT,'IMMUTABLE_SNAPSHOT'); END;
CREATE TRIGGER IF NOT EXISTS snapshot_no_delete BEFORE DELETE ON snapshot
  BEGIN SELECT RAISE(ABORT,'IMMUTABLE_SNAPSHOT'); END;
CREATE TRIGGER IF NOT EXISTS history_no_update BEFORE UPDATE ON history
  BEGIN SELECT RAISE(ABORT,'IMMUTABLE_HISTORY'); END;
CREATE TRIGGER IF NOT EXISTS history_no_delete BEFORE DELETE ON history
  BEGIN SELECT RAISE(ABORT,'IMMUTABLE_HISTORY'); END;
"""


class FixtureRegistry:
    """One registry per fixture parent. Do not use on NFS/UC/network filesystems.

    The caller must keep the DB private and invoke this only for public tests.
    Run labels and receipt callbacks are simulated identities, NOT auth.
    """
    def __init__(self, path, parent=None):
        self.path = str(path)
        if parent is not None:
            require(type(parent) is bytes and 0 < len(parent) <= MAX_FIXTURE_BYTES,
                    "INVALID_FIXTURE")
            with self._connection() as db:
                require(db.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal",
                        "WAL_REQUIRED")
                db.executescript(SCHEMA)
            with self._transaction() as db:
                row = db.execute("SELECT digest,payload FROM parent WHERE id=1").fetchone()
                if row is None:
                    key = sha(parent)
                    db.execute("INSERT INTO parent VALUES(1,?,?)", (key, parent))
                    db.execute("INSERT INTO head VALUES(1,0,?)", (key,))
                    db.execute("INSERT INTO history VALUES(0,?,NULL,'parent','fixture')", (key,))
                else:
                    require(bytes(row["payload"]) == parent and row["digest"] == sha(parent),
                            "PARENT_MISMATCH")
        self.parent()

    @contextmanager
    def _connection(self):
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA synchronous=FULL")
            yield db
        finally:
            db.close()

    @contextmanager
    def _transaction(self):
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
                db.commit()
            except BaseException:
                db.rollback()
                raise

    def _parent(self, db):
        row = db.execute("SELECT digest,payload FROM parent WHERE id=1").fetchone()
        require(row is not None and sha(row["payload"]) == row["digest"], "PARENT_CORRUPT")
        return row["digest"], bytes(row["payload"])

    def parent(self):
        with self._connection() as db:
            return self._parent(db)

    @staticmethod
    def _head(db):
        row = db.execute("SELECT generation,root FROM head WHERE id=1").fetchone()
        require(row is not None, "HEAD_MISSING")
        return Head(row["generation"], row["root"])

    def head(self):
        with self._connection() as db:
            return self._head(db)

    @staticmethod
    def _candidate(db, candidate):
        row = db.execute("SELECT * FROM candidate WHERE id=?", (candidate,)).fetchone()
        require(row is not None, "UNKNOWN_CANDIDATE")
        return row

    @staticmethod
    def _ttl(ttl):
        require(type(ttl) in (int, float) and 0 < ttl <= 3600, "INVALID_TTL")

    def start(self, candidate, plan, run, base, *, ttl=60):
        require(all(isinstance(x, str) and IDENT.fullmatch(x) for x in (candidate, run))
                and isinstance(plan, str) and DIGEST.fullmatch(plan)
                and isinstance(base, Head), "INVALID_IDENTITY")
        self._ttl(ttl)
        with self._transaction() as db:
            require(self._head(db) == base, "STALE_BASE")
            self._resolve(db, base.root)
            parent, _ = self._parent(db)
            try:
                db.execute("""INSERT INTO candidate
                    (id,plan,base_generation,base_root,parent,run,fence,expires)
                    VALUES(?,?,?,?,?,?,1,?)""",
                    (candidate, plan, base.generation, base.root, parent, run, time.time()+ttl))
            except sqlite3.IntegrityError as exc:
                raise Conflict("DUPLICATE_CANDIDATE_OR_PLAN") from exc
            return Lease(candidate, run, 1)

    def reclaim(self, candidate, run, *, ttl=60):
        require(isinstance(run, str) and IDENT.fullmatch(run), "INVALID_RUN")
        self._ttl(ttl)
        with self._transaction() as db:
            row = self._candidate(db, candidate)
            now = time.time()
            require(row["expires"] <= now, "CANDIDATE_ALREADY_LEASED")
            fence = row["fence"] + 1
            db.execute("UPDATE candidate SET run=?,fence=?,expires=? WHERE id=?",
                       (run, fence, now+ttl, candidate))
            return Lease(candidate, run, fence)

    def _owned(self, db, lease):
        require(isinstance(lease, Lease), "INVALID_LEASE")
        row = self._candidate(db, lease.candidate)
        require(row["run"] == lease.run and row["fence"] == lease.fence
                and row["expires"] > time.time(), "STALE_CANDIDATE_LEASE")
        return row

    def renew(self, lease, *, ttl=60):
        self._ttl(ttl)
        with self._transaction() as db:
            self._owned(db, lease)
            db.execute("UPDATE candidate SET expires=? WHERE id=?",
                       (time.time()+ttl, lease.candidate))

    def release(self, lease):
        with self._transaction() as db:
            self._owned(db, lease)
            db.execute("UPDATE candidate SET expires=0 WHERE id=?", (lease.candidate,))

    def publish(self, lease, expected_root, payload):
        """Commit payload, immutable manifest and candidate pointer together."""
        require(type(payload) is bytes and 0 < len(payload) <= MAX_FIXTURE_BYTES,
                "INVALID_FIXTURE")
        payload_digest = sha(payload)
        with self._transaction() as db:
            row = self._owned(db, lease)
            require(row["root"] == expected_root, "STALE_CANDIDATE_ROOT")
            require(row["used"] + len(payload) <= MAX_CANDIDATE_BYTES, "FIXTURE_BUDGET")
            doc = dict(schema="fixture-checkpoint-v1", candidate=row["id"],
                       plan=row["plan"], parent=row["parent"], base=row["base_root"],
                       base_generation=row["base_generation"], previous=expected_root,
                       sequence=row["seq"]+1, payload_sha=payload_digest, size=len(payload))
            manifest = canonical(doc)
            root = sha(manifest)
            db.execute("INSERT INTO snapshot VALUES(?,?,?,?,?,?)",
                       (root, row["id"], doc["sequence"], expected_root, manifest, payload))
            db.execute("UPDATE candidate SET root=?,seq=?,used=used+? WHERE id=?",
                       (root, doc["sequence"], len(payload), row["id"]))
            return root

    def _snapshot(self, db, root):
        row = db.execute("SELECT * FROM snapshot WHERE root=?", (root,)).fetchone()
        require(row is not None and sha(row["manifest"]) == root, "SNAPSHOT_CORRUPT_OR_MISSING")
        doc = json.loads(row["manifest"])
        candidate = self._candidate(db, row["candidate"])
        expected = dict(schema="fixture-checkpoint-v1", candidate=candidate["id"],
                        plan=candidate["plan"], parent=candidate["parent"],
                        base=candidate["base_root"], base_generation=candidate["base_generation"],
                        sequence=row["seq"], previous=row["previous"],
                        payload_sha=sha(row["payload"]), size=len(row["payload"]))
        require(doc == expected and canonical(doc) == row["manifest"]
                and doc["parent"] == self._parent(db)[0], "SNAPSHOT_INTEGRITY")
        if doc["sequence"] == 1:
            require(doc["previous"] is None, "LINEAGE_INVALID")
        else:
            prior = db.execute("SELECT candidate,seq FROM snapshot WHERE root=?",
                               (doc["previous"],)).fetchone()
            require(prior is not None and prior["candidate"] == candidate["id"]
                    and prior["seq"] == doc["sequence"]-1, "LINEAGE_INVALID")
        return doc, bytes(row["payload"])

    def _resolve(self, db, root):
        key, payload = self._parent(db)
        if root == key:
            return payload
        return self._snapshot(db, root)[1]

    def restore(self, root):
        with self._connection() as db:
            return self._resolve(db, root)

    def recover(self, candidate):
        """Read committed cursor only; safe after process death or lost reply."""
        with self._connection() as db:
            db.execute("BEGIN")
            row = self._candidate(db, candidate)
            root = row["root"]
            if root is None:
                require(row["seq"] == 0, "CURSOR_INVALID")
                return None, self._resolve(db, row["base_root"])
            doc, payload = self._snapshot(db, root)
            require(doc["candidate"] == candidate and doc["sequence"] == row["seq"],
                    "CURSOR_INVALID")
            return root, payload

    @staticmethod
    def _approve(authorize, operation, expected, target, receipt):
        require(isinstance(receipt, str) and DIGEST.fullmatch(receipt)
                and callable(authorize) and authorize(operation, expected, target, receipt) is True,
                "FIXTURE_APPROVAL_REQUIRED")

    def _move(self, db, expected, root, operation, receipt):
        cursor = db.execute("""UPDATE head SET generation=generation+1, root=?
                          WHERE id=1 AND generation=? AND root=?""",
                            (root, expected.generation, expected.root))
        require(cursor.rowcount == 1, "STALE_PROMOTION_HEAD")
        gen = expected.generation+1
        db.execute("INSERT INTO history VALUES(?,?,?,?,?)",
                   (gen, root, expected.root, operation, receipt))
        return Head(gen, root)

    def promote(self, candidate, root, expected, *, receipt, authorize):
        """An explicit fixture evaluator/owner callback must bind exact CAS inputs."""
        require(isinstance(expected, Head), "INVALID_HEAD")
        self._approve(authorize, "promote", expected, root, receipt)
        with self._transaction() as db:
            require(self._head(db) == expected, "STALE_PROMOTION_HEAD")
            row = self._candidate(db, candidate)
            require(row["root"] == root and root is not None, "STALE_CANDIDATE_ROOT")
            require(Head(row["base_generation"], row["base_root"]) == expected,
                    "CANDIDATE_REQUIRES_REBASE")
            doc, _ = self._snapshot(db, root)
            require(doc["candidate"] == candidate and doc["sequence"] == row["seq"],
                    "CURSOR_INVALID")
            return self._move(db, expected, root, "promote", receipt)

    def rollback(self, expected, target_generation, *, receipt, authorize):
        """Restore an earlier promoted root; generation never decreases (no ABA)."""
        require(isinstance(expected, Head) and type(target_generation) is int
                and 0 <= target_generation < expected.generation, "INVALID_ROLLBACK")
        with self._connection() as db:
            row = db.execute("SELECT root FROM history WHERE generation=?",
                             (target_generation,)).fetchone()
            require(row is not None, "UNKNOWN_HISTORY")
            root = row["root"]
        self._approve(authorize, "rollback", expected, root, receipt)
        with self._transaction() as db:
            require(self._head(db) == expected, "STALE_PROMOTION_HEAD")
            self._resolve(db, root)
            return self._move(db, expected, root, "rollback", receipt)
