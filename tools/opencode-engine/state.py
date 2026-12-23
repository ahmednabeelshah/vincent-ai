"""Persistent task, attempt and evidence journal for a repository checkout."""
import hashlib
import json
import re
import sqlite3
import time
import uuid
from contextlib import contextmanager

from vincent_profile import ROLES

ID = re.compile(r"[a-zA-Z0-9_-]{1,64}\Z")
PATH = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*(/[A-Za-z0-9_][A-Za-z0-9_.-]*)*\Z")
PRIVATE = {"data", "checkpoints", "secrets", "credentials", "models"}
FILE_TYPES = {".py", ".js", ".mjs", ".ts", ".tsx", ".md", ".txt", ".toml", ".json"}


def canonical(doc):
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def safe_path(path):
    parts = path.split("/") if isinstance(path, str) else []
    return (bool(parts) and PATH.fullmatch(path) and len(path) <= 180
            and not any(part.lower() in PRIVATE for part in parts)
            and "." + parts[-1].rsplit(".", 1)[-1] in FILE_TYPES)


def validate_plan(spec):
    tasks = spec["tasks"]
    if not isinstance(tasks, list) or not 1 <= len(tasks) <= 24:
        raise ValueError("Provide 1–24 tasks")
    seen = set()
    for task in tasks:
        name = task["id"]
        deps = task.get("needs", [])
        paths = task.get("paths", [])
        if (not ID.fullmatch(name) or name in seen or task["role"] not in ROLES
                or not isinstance(deps, list) or not set(deps) <= seen
                or not isinstance(paths, list) or len(paths) > 12 or not all(map(safe_path, paths))
                or type(task.get("priority", 0)) is not int or not -100 <= task.get("priority", 0) <= 100
                or not isinstance(task["prompt"], str) or not 1 <= len(task["prompt"]) <= 6000):
            raise ValueError("Invalid task or dependency order")
        if "expand" in task and (type(task["expand"]) is not bool or task["role"] != "plan"):
            raise ValueError("Only a planning task may request graph expansion")
        if task["role"] == "verify" and not deps:
            raise ValueError("Verification needs an independent input task")
        seen.add(name)


class State:
    def __init__(self, path):
        self.db = sqlite3.connect(path, timeout=10, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS plans (
                id TEXT PRIMARY KEY, commit_sha TEXT NOT NULL, spec TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS tasks (
                plan TEXT NOT NULL REFERENCES plans(id), id TEXT NOT NULL, spec TEXT NOT NULL,
                role TEXT NOT NULL, priority INTEGER NOT NULL, status TEXT NOT NULL DEFAULT 'queued',
                available INTEGER NOT NULL DEFAULT 0, deadline INTEGER, token TEXT,
                attempts INTEGER NOT NULL DEFAULT 0, result TEXT, PRIMARY KEY(plan,id));
            CREATE TABLE IF NOT EXISTS dependencies (
                plan TEXT NOT NULL, task TEXT NOT NULL, need TEXT NOT NULL,
                PRIMARY KEY(plan,task,need), FOREIGN KEY(plan,task) REFERENCES tasks(plan,id),
                FOREIGN KEY(plan,need) REFERENCES tasks(plan,id));
            CREATE TABLE IF NOT EXISTS attempts (
                plan TEXT NOT NULL, task TEXT NOT NULL, number INTEGER NOT NULL, token TEXT NOT NULL,
                status TEXT NOT NULL, model TEXT, session TEXT, result TEXT,
                PRIMARY KEY(plan,task,number), FOREIGN KEY(plan,task) REFERENCES tasks(plan,id));
            CREATE TABLE IF NOT EXISTS evidence (
                id TEXT PRIMARY KEY, commit_sha TEXT NOT NULL, topic TEXT NOT NULL, receipt TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS experiments (
                id TEXT PRIMARY KEY, spec TEXT NOT NULL, result TEXT);
            CREATE TABLE IF NOT EXISTS provider_backoff (
                model TEXT PRIMARY KEY, available INTEGER NOT NULL);
        """)

    @contextmanager
    def transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    def add(self, commit, spec):
        validate_plan(spec)
        plan = digest(canonical([commit, spec]).encode())[:24]
        with self.transaction():
            if self.db.execute("INSERT OR IGNORE INTO plans VALUES (?,?,?)",
                               (plan, commit, canonical(spec))).rowcount:
                self.insert_tasks(plan, spec["tasks"])
        return plan

    def insert_tasks(self, plan, tasks):
        for task in tasks:
            self.db.execute("""INSERT INTO tasks(plan,id,spec,role,priority)
                            VALUES (?,?,?,?,?)""",
                            (plan, task["id"], canonical(task), task["role"], task.get("priority", 0)))
            self.db.executemany("INSERT INTO dependencies VALUES (?,?,?)",
                                [(plan, task["id"], dep) for dep in task.get("needs", [])])

    def expansion(self, task, children):
        validate_plan({"tasks": children})
        spec = json.loads(task["spec"])
        if (spec.get("expand") is not True or len(children) > 8
                or any("expand" in child or not set(child.get("paths", [])) <= set(spec.get("paths", []))
                       for child in children)):
            raise ValueError("Generated work exceeds the authorized planning scope")
        prefix = task["id"] + "-"
        if len(prefix) + max(len(c["id"]) for c in children) > 64:
            raise ValueError("Expanded task identifiers exceed budget")
        return [child | {"id": prefix + child["id"],
                        "needs": [task["id"], *(prefix + dep for dep in child.get("needs", []))]}
                for child in children]

    def claim(self, now=None):
        now = int(time.time()) if now is None else now
        with self.transaction():
            self.db.execute("""UPDATE attempts SET status='interrupted'
                WHERE status='running' AND token IN
                (SELECT token FROM tasks WHERE status='running' AND deadline<=?)""", (now,))
            self.db.execute("""UPDATE tasks SET status=CASE WHEN attempts<3 THEN 'queued' ELSE 'failed' END,
                token=NULL, deadline=NULL WHERE status='running' AND deadline<=?""", (now,))
            # Propagate failures through the DAG, leaving independent work eligible.
            self.db.execute("""WITH RECURSIVE blocked(plan,id) AS (
                SELECT plan,id FROM tasks WHERE status IN ('failed','blocked')
                UNION SELECT d.plan,d.task FROM dependencies d JOIN blocked b
                    ON d.plan=b.plan AND d.need=b.id)
                UPDATE tasks SET status='blocked' WHERE status='queued'
                    AND (plan,id) IN (SELECT plan,id FROM blocked)""")
            if not self.available("*", now):
                return None
            task = self.db.execute("""SELECT t.*,p.commit_sha FROM tasks t JOIN plans p ON p.id=t.plan
                WHERE t.status='queued' AND t.available<=?
                AND (SELECT count(*) FROM tasks WHERE status='running')<2
                AND NOT EXISTS (SELECT 1 FROM dependencies d JOIN tasks parent
                    ON parent.plan=d.plan AND parent.id=d.need WHERE d.plan=t.plan AND d.task=t.id
                    AND parent.status<>'done') ORDER BY t.priority DESC,
                (SELECT count(*) FROM dependencies d WHERE d.plan=t.plan AND d.need=t.id) DESC,t.rowid LIMIT 1""", (now,)).fetchone()
            if task is None:
                return None
            task = dict(task)
            task["token"] = uuid.uuid4().hex
            task["attempts"] += 1
            self.db.execute("""UPDATE tasks SET status='running',attempts=?,token=?,deadline=?
                            WHERE plan=? AND id=?""",
                            (task["attempts"], task["token"], now + 350, task["plan"], task["id"]))
            self.db.execute("""INSERT INTO attempts(plan,task,number,token,status)
                              VALUES (?,?,?,?,'running')""",
                            (task["plan"], task["id"], task["attempts"], task["token"]))
            return task

    def route(self, task, model):
        with self.transaction():
            if not self.available("*") or not self.available(model):
                return False
            return self.db.execute("UPDATE attempts SET model=? WHERE token=? AND status='running'",
                                   (model, task["token"])).rowcount == 1

    def defer_unrouted(self, task, delay):
        with self.transaction():
            if self.db.execute("""DELETE FROM attempts WHERE token=? AND status='running' AND model IS NULL""",
                               (task["token"],)).rowcount:
                self.db.execute("""UPDATE tasks SET status='queued',attempts=attempts-1,
                    available=?,token=NULL,deadline=NULL WHERE token=? AND status='running'""",
                                (int(time.time()) + delay, task["token"]))

    def finish(self, task, status, result, session=None, delay=0, children=None, cooldowns=()):
        now = int(time.time())
        next_status = "queued" if status == "retry" and task["attempts"] < 3 else status
        if next_status == "retry":
            next_status = "failed"
        expanded = self.expansion(task, children) if children is not None else []
        with self.transaction():
            for model, seconds in cooldowns:
                self.cooldown(model, seconds, now)
            changed = self.db.execute("""UPDATE tasks SET status=?,result=?,available=?,deadline=NULL,token=NULL
                WHERE plan=? AND id=? AND token=? AND status='running' AND deadline>?""",
                (next_status, canonical(result), now + delay, task["plan"], task["id"], task["token"], now))
            if changed.rowcount != 1:
                return False
            if expanded:
                count = self.db.execute("SELECT count(*) FROM tasks WHERE plan=?", (task["plan"],)).fetchone()[0]
                if count + len(expanded) > 24:
                    raise ValueError("Plan expansion exceeds total task budget")
                existing = {row[0] for row in self.db.execute("SELECT id FROM tasks WHERE plan=?", (task["plan"],))}
                if any(child["id"] in existing for child in expanded):
                    raise ValueError("Generated task identifier already exists")
                self.insert_tasks(task["plan"], expanded)
            self.db.execute("UPDATE attempts SET status=?,result=?,session=? WHERE token=?",
                            (status, canonical(result), session, task["token"]))
            return True

    def history(self, task):
        return self.db.execute("""SELECT status,model,session,result FROM attempts
            WHERE plan=? AND task=? AND number<? ORDER BY number""",
                               (task["plan"], task["id"], task["attempts"])).fetchall()

    def dependencies(self, task):
        return self.db.execute("""SELECT t.id,t.role,t.result FROM dependencies d JOIN tasks t
            ON t.plan=d.plan AND t.id=d.need WHERE d.plan=? AND d.task=? ORDER BY t.id""",
                               (task["plan"], task["id"])).fetchall()

    def cooldown(self, model, seconds, now=None):
        self.db.execute("""INSERT INTO provider_backoff VALUES (?,?) ON CONFLICT(model)
            DO UPDATE SET available=max(available,excluded.available)""", (model, (int(time.time()) if now is None else now) + seconds))

    def available(self, model, now=None):
        row = self.db.execute("SELECT available FROM provider_backoff WHERE model=?", (model,)).fetchone()
        return not row or row[0] <= (time.time() if now is None else now)

    def remember(self, commit, topic, receipt):
        if not 1 <= len(topic) <= 200 or set(receipt) != {"source", "outcome", "finding"}:
            raise ValueError("Memory requires a topic, source, outcome and finding")
        if (receipt["outcome"] not in {"supported", "rejected", "inconclusive"}
                or not isinstance(receipt["source"], str)
                or not receipt["source"].startswith("https://github.com/")
                or not isinstance(receipt["finding"], str) or not 1 <= len(receipt["finding"]) <= 2000):
            raise ValueError("Memory requires a GitHub evidence reference and bounded finding")
        raw = canonical(receipt)
        self.db.execute("INSERT OR IGNORE INTO evidence VALUES (?,?,?,?)",
                        (digest(canonical([commit, topic, receipt]).encode()), commit, topic, raw))

    def recall(self, commit, text):
        words = set(re.findall(r"[a-z]{4,}", text.lower()))
        rows = self.db.execute("""SELECT commit_sha,topic,receipt FROM evidence
            ORDER BY (commit_sha=?) DESC,rowid DESC LIMIT 128""", (commit,)).fetchall()
        ranked = [(len(words & set(re.findall(r"[a-z]{4,}", row["topic"].lower()))), dict(row))
                  for row in rows]
        return [row for score, row in sorted(ranked, key=lambda x: -x[0]) if score][:3]

    def handoff(self):
        return [dict(row) for row in self.db.execute("""SELECT t.plan,t.id,t.role,p.commit_sha,
            t.status,t.attempts,t.available,t.result,
            (SELECT session FROM attempts a WHERE a.plan=t.plan AND a.task=t.id ORDER BY number DESC LIMIT 1) AS session
            FROM tasks t JOIN plans p ON p.id=t.plan
            ORDER BY t.plan,t.rowid""")]
