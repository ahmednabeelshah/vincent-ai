"""SQLite results database for the R&D lab (default ``runs/results.db``, path configurable).

Schema
  experiments(id, workstream, name, hypothesis, config JSON, git_commit, seed, metrics JSON, raw JSON, status,
              source, content_hash, created_at, finished_at)
  metrics(experiment_id, key, value)   -- one row per flattened numeric metric, for SQL-side querying

The importer ingests every ``docs/results/*.json`` regardless of shape: the raw JSON is stored verbatim and every
numeric leaf (bools as 0/1, non-finite values dropped) is flattened into ``a.b[3].c``-style keys. Re-importing a file
replaces its previous rows (keyed by source path), so the importer is idempotent; unparseable files are recorded with
status ``parse_error`` instead of aborting the import.

CLI:  python -m vincent.improve.resultsdb import [--db runs/results.db] [--dir docs/results]
      python -m vincent.improve.resultsdb summary [--db ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from . import stats

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = ROOT / "runs" / "results.db"
MAX_METRICS = 20_000

_SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  workstream TEXT NOT NULL,
  name TEXT,
  hypothesis TEXT,
  config TEXT,
  git_commit TEXT,
  seed INTEGER,
  metrics TEXT,
  raw TEXT,
  status TEXT,
  source TEXT,
  content_hash TEXT,
  created_at TEXT,
  finished_at TEXT
);
CREATE TABLE IF NOT EXISTS metrics(
  experiment_id INTEGER NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
  key TEXT NOT NULL,
  value REAL,
  PRIMARY KEY(experiment_id, key)
);
CREATE INDEX IF NOT EXISTS ix_exp_ws ON experiments(workstream);
CREATE INDEX IF NOT EXISTS ix_exp_src ON experiments(source);
CREATE INDEX IF NOT EXISTS ix_metric_key ON metrics(key);
"""


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def git_commit(cwd: Path = ROOT) -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=5)
        return r.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001 - git missing / not a repo
        return "unknown"


def flatten(obj: Any, prefix: str = "", out: Optional[Dict[str, float]] = None, limit: int = MAX_METRICS) -> Dict[str, float]:
    """Numeric leaves of an arbitrary JSON value -> {'a.b[0].c': float}. Strings/None are skipped."""
    out = {} if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(obj, bool):
        out[prefix or "value"] = float(obj)
    elif isinstance(obj, (int, float)):
        v = float(obj)
        if math.isfinite(v):
            out[prefix or "value"] = v
    elif isinstance(obj, dict):
        for k, v in obj.items():
            flatten(v, f"{prefix}.{k}" if prefix else str(k), out, limit)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            flatten(v, f"{prefix}[{i}]", out, limit)
    return out


class ResultsDB:
    def __init__(self, path: Path | str = DEFAULT_DB):
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(str(path))
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA foreign_keys=ON")
        self.con.executescript(_SCHEMA)

    def close(self) -> None:
        self.con.close()

    def __enter__(self) -> "ResultsDB":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---------------------------------------------------------------- write
    def insert(self, workstream: str, metrics: Dict[str, Any], *, name: Optional[str] = None, hypothesis: Optional[str] = None,
               config: Optional[Dict[str, Any]] = None, seed: Optional[int] = None, status: str = "ok", raw: Any = None,
               source: Optional[str] = None, commit: Optional[str] = None, created_at: Optional[str] = None,
               finished_at: Optional[str] = None) -> int:
        flat = flatten(metrics)
        raw_s = None if raw is None else (raw if isinstance(raw, str) else json.dumps(raw, default=str))
        h = hashlib.sha1((raw_s or json.dumps(metrics, sort_keys=True, default=str)).encode()).hexdigest()
        cur = self.con.execute(
            "INSERT INTO experiments(workstream,name,hypothesis,config,git_commit,seed,metrics,raw,status,source,content_hash,"
            "created_at,finished_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (workstream, name, hypothesis, json.dumps(config or {}, default=str), commit or git_commit(), seed,
             json.dumps(flat), raw_s, status, source, h, created_at or _now(), finished_at or _now()))
        eid = int(cur.lastrowid)
        self.con.executemany("INSERT OR REPLACE INTO metrics(experiment_id,key,value) VALUES(?,?,?)", [(eid, k, v) for k, v in flat.items()])
        self.con.commit()
        return eid

    def delete_source(self, source: str) -> int:
        n = self.con.execute("DELETE FROM experiments WHERE source=?", (source,)).rowcount
        self.con.commit()
        return n

    # ---------------------------------------------------------------- import
    def import_file(self, path: Path, workstream: Optional[str] = None, replace: bool = True) -> int:
        path = Path(path)
        src = str(path.resolve().relative_to(ROOT)) if path.resolve().is_relative_to(ROOT) else str(path.resolve())
        text = path.read_text(errors="replace")
        ws = workstream or path.stem
        if replace:
            self.delete_source(src)
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            return self.insert(ws, {}, name=path.name, status="parse_error", raw=text, source=src, config={"error": str(e)})
        seed = data.get("seed") if isinstance(data, dict) and isinstance(data.get("seed"), int) else None
        commit = None
        if isinstance(data, dict):
            c = data.get("git_commit") or data.get("commit")
            commit = c if isinstance(c, str) else None
        cfg = data.get("config") if isinstance(data, dict) and isinstance(data.get("config"), dict) else None
        hyp = data.get("hypothesis") if isinstance(data, dict) and isinstance(data.get("hypothesis"), str) else None
        return self.insert(ws, data if isinstance(data, (dict, list)) else {"value": data}, name=path.name, hypothesis=hyp,
                           config=cfg, seed=seed, status="imported", raw=text, source=src, commit=commit)

    def import_dir(self, directory: Path | str = ROOT / "docs" / "results", pattern: str = "*.json") -> Dict[str, int]:
        return {p.name: self.import_file(p) for p in sorted(Path(directory).glob(pattern))}

    # ---------------------------------------------------------------- read
    def query(self, workstream: Optional[str] = None, status: Optional[str] = None, name: Optional[str] = None,
              hypothesis: Optional[str] = None, limit: int = 1000) -> List[Dict[str, Any]]:
        conds, args = [], []
        for col, v in (("workstream", workstream), ("status", status), ("hypothesis", hypothesis)):
            if v is not None:
                conds.append(f"{col}=?")
                args.append(v)
        if name is not None:
            conds.append("name LIKE ?")
            args.append(name)
        sql = "SELECT * FROM experiments" + (" WHERE " + " AND ".join(conds) if conds else "") + " ORDER BY id LIMIT ?"
        rows = self.con.execute(sql, (*args, limit)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["config"] = json.loads(d["config"] or "{}")
            d["metrics"] = json.loads(d["metrics"] or "{}")
            d.pop("raw", None)
            out.append(d)
        return out

    def raw(self, experiment_id: int) -> Any:
        r = self.con.execute("SELECT raw FROM experiments WHERE id=?", (experiment_id,)).fetchone()
        return None if r is None or r[0] is None else json.loads(r[0])

    def metric_keys(self, workstream: Optional[str] = None, like: str = "%") -> List[str]:
        sql = "SELECT DISTINCT m.key FROM metrics m JOIN experiments e ON e.id=m.experiment_id WHERE m.key LIKE ?"
        args: List[Any] = [like]
        if workstream:
            sql += " AND e.workstream=?"
            args.append(workstream)
        return [r[0] for r in self.con.execute(sql + " ORDER BY m.key", args)]

    def metric_values(self, key: str, **filters: Any) -> List[float]:
        sql = "SELECT m.value FROM metrics m JOIN experiments e ON e.id=m.experiment_id WHERE m.key=?"
        args: List[Any] = [key]
        for col in ("workstream", "status", "hypothesis", "name"):
            if filters.get(col) is not None:
                sql += f" AND e.{col}" + (" LIKE ?" if col == "name" else "=?")
                args.append(filters[col])
        return [r[0] for r in self.con.execute(sql + " ORDER BY e.id", args)]

    def compare(self, key: str, a: Dict[str, Any], b: Dict[str, Any], alternative: str = "greater") -> Dict[str, Any]:
        """Welch t-test + bootstrap CI of mean(b) - mean(a) for metric ``key`` across two filtered groups of runs."""
        xa, xb = self.metric_values(key, **a), self.metric_values(key, **b)
        if len(xa) < 2 or len(xb) < 2:
            return {"key": key, "n_a": len(xa), "n_b": len(xb), "error": "need >= 2 runs per group"}
        return {"key": key, "a": stats.mean_std(xa), "b": stats.mean_std(xb), "welch": stats.welch(xa, xb, alternative),
                "bootstrap": stats.bootstrap_diff(xa, xb), "hedges_g": stats.hedges_g(xa, xb)}

    def leaderboard(self, key: str, workstream: Optional[str] = None, top: int = 10, maximize: bool = True) -> List[Dict[str, Any]]:
        sql = ("SELECT e.id, e.workstream, e.name, e.config, e.seed, m.value FROM metrics m JOIN experiments e ON e.id=m.experiment_id "
               "WHERE m.key=?" + (" AND e.workstream=?" if workstream else "") + f" ORDER BY m.value {'DESC' if maximize else 'ASC'} LIMIT ?")
        args = [key] + ([workstream] if workstream else []) + [top]
        return [{**dict(r), "config": json.loads(r["config"] or "{}")} for r in self.con.execute(sql, args)]

    def summary(self) -> List[Dict[str, Any]]:
        sql = ("SELECT e.workstream, e.status, COUNT(DISTINCT e.id) AS runs, COUNT(m.key) AS metrics FROM experiments e "
               "LEFT JOIN metrics m ON m.experiment_id=e.id GROUP BY e.workstream, e.status ORDER BY e.workstream")
        return [dict(r) for r in self.con.execute(sql)]


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m vincent.improve.resultsdb")
    ap.add_argument("cmd", choices=["import", "summary"])
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--dir", default=str(ROOT / "docs" / "results"))
    a = ap.parse_args(argv)
    with ResultsDB(a.db) as db:
        if a.cmd == "import":
            res = db.import_dir(a.dir)
            print(json.dumps({"imported": res, "db": a.db}, indent=1))
        print(json.dumps(db.summary(), indent=1))


if __name__ == "__main__":
    main()
