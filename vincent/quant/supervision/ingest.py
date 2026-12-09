"""Ingestion of read-only Rupaiyya Supabase exports into supervision snapshots.

Vincent holds no Supabase credentials. An authorised operator (or an agent session with the read-only Supabase
connector) runs :data:`EXPORT_SQL_V1`, a single SELECT that

* joins plans, positions, events and outcomes into one ``|``-separated line per position (ordered by signal_id),
* replaces ``firebase_uid`` *inside the database* by ``left(sha256('vincent-anon|' || uid), 12)``, so no account
  identifier ever leaves Supabase,
* returns ``n`` (row count), ``md5`` of the joined text and the text itself.

:func:`load_export` checks the manifest (count + md5: provenance and transcription integrity), parses every line
against the fixed v1 field list (schema validation), rejects duplicate signal ids (deduplication) and builds the
snapshot dict consumed by :func:`vincent.quant.supervision.load_snapshot`. Exports are append-only by
``(md5, exported_at)``; :func:`incremental` reports which positions are new or changed between two exports
(changed terminal rows are a reconciliation finding: the database should never rewrite a closed position).
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional

FIELDS_V1 = (
    "signal_id", "symbol", "side", "entry", "sl", "tp1", "tp2", "created_ms", "expires_ms", "state", "user",
    "armed_ms",
    "entry_ms", "entry_px", "entry_quote_at", "entry_venues", "fill_assumption",
    "tp1_ms", "tp1_px", "tp1_fraction", "tp1_quote_at",
    "term_key", "term_ms", "term_px", "term_quote_at", "exit_cost_rate", "entry_cost_rate", "remaining_fraction",
    "expired_ms",
    "close_reason", "closed_ms", "realized_r", "net_return_pct",
)

EXPORT_SQL_V1 = """with e as (select signal_id, firebase_uid, event_key k, (extract(epoch from event_at)*1000)::bigint ms, details d from rupaiyya_paper_events),
rows as (
select p.signal_id sid, concat_ws('|', p.signal_id, pl.symbol, pl.side, pl.entry::text, pl.sl::text, pl.tp1::text, pl.tp2::text,
 (extract(epoch from pl.created_at)*1000)::bigint, (extract(epoch from pl.expires_at)*1000)::bigint, p.state,
 left(encode(sha256(convert_to('vincent-anon|'||p.firebase_uid,'UTF8')),'hex'),12),
 coalesce(a.ms::text,''),
 coalesce(en.ms::text,''), coalesce(en.d->>'price',''), coalesce(en.d->>'quote_at',''), coalesce(jsonb_array_length(en.d->'venues')::text,''), coalesce(en.d->>'fill_assumption',''),
 coalesce(t1.ms::text,''), coalesce(t1.d->>'price',''), coalesce(t1.d->>'fraction_closed',''), coalesce(t1.d->>'quote_at',''),
 coalesce(tm.k,''), coalesce(tm.ms::text,''), coalesce(tm.d->>'price',''), coalesce(tm.d->>'quote_at',''), coalesce(tm.d->>'exit_cost_rate',''), coalesce(tm.d->>'entry_cost_rate',''), coalesce(tm.d->>'remaining_fraction_closed',''),
 coalesce(ex.ms::text,''),
 coalesce(o.close_reason,''), coalesce((extract(epoch from o.closed_at)*1000)::bigint::text,''), coalesce(o.realized_r::text,''), coalesce(o.net_return_pct::text,'')) line
from rupaiyya_paper_positions p join rupaiyya_paper_plans pl using (signal_id)
left join e a on a.signal_id=p.signal_id and a.firebase_uid=p.firebase_uid and a.k='armed'
left join e en on en.signal_id=p.signal_id and en.firebase_uid=p.firebase_uid and en.k='entry'
left join e t1 on t1.signal_id=p.signal_id and t1.firebase_uid=p.firebase_uid and t1.k='tp1'
left join e tm on tm.signal_id=p.signal_id and tm.firebase_uid=p.firebase_uid and tm.k in ('sl','tp2','close')
left join e ex on ex.signal_id=p.signal_id and ex.firebase_uid=p.firebase_uid and ex.k='expired'
left join rupaiyya_paper_outcomes o on o.signal_id=p.signal_id and o.firebase_uid=p.firebase_uid)
select count(*) n, md5(string_agg(line, E'\\n' order by sid)) md5, string_agg(line, E'\\n' order by sid) blob from rows"""


class ExportError(ValueError):
    pass


def _num(s: str) -> Any:
    """Keep decimals as exact strings (the snapshot loader parses them to Fractions)."""
    return s if s != "" else None


def _int(s: str) -> Optional[int]:
    return int(s) if s != "" else None


def parse_lines(blob: str) -> List[Dict[str, str]]:
    out, seen = [], set()
    for i, line in enumerate(blob.split("\n")):
        parts = line.split("|")
        if len(parts) != len(FIELDS_V1):
            raise ExportError(f"line {i + 1}: {len(parts)} fields, expected {len(FIELDS_V1)}")
        row = dict(zip(FIELDS_V1, parts))
        key = (row["signal_id"], row["user"])
        if key in seen:
            raise ExportError(f"line {i + 1}: duplicate position {key}")
        seen.add(key)
        out.append(row)
    return out


def verify_manifest(blob: str, n: int, md5: str) -> None:
    got = hashlib.md5(blob.encode("utf-8")).hexdigest()
    if got != md5:
        raise ExportError(f"md5 mismatch: export {md5}, local {got}")
    if n != (blob.count("\n") + 1 if blob else 0):
        raise ExportError(f"row count mismatch: manifest {n}, lines {blob.count(chr(10)) + 1}")


def to_snapshot(rows: List[Dict[str, str]], as_of_ms: int, provenance: Dict[str, Any]) -> Dict[str, Any]:
    snap: Dict[str, Any] = {"as_of": as_of_ms, "plans": [], "decisions": [], "positions": [], "events": [], "outcomes": [],
                            "provenance": provenance}
    plans = {}
    for r in rows:
        uid = "anon-" + r["user"]
        sid = r["signal_id"]
        if sid not in plans:
            plans[sid] = {"signal_id": sid, "symbol": r["symbol"], "side": r["side"], "entry": r["entry"], "sl": r["sl"],
                          "tp1": r["tp1"], "tp2": r["tp2"], "source_mode": provenance.get("source_mode", ""),
                          "source_status": "", "created_at": int(r["created_ms"]), "expires_at": int(r["expires_ms"])}
        snap["positions"].append({"signal_id": sid, "firebase_uid": uid, "state": r["state"]})

        def ev(key, ms, details):
            snap["events"].append({"signal_id": sid, "firebase_uid": uid, "event_key": key, "event_at": ms, "details": details})

        if r["armed_ms"]:
            ev("armed", int(r["armed_ms"]), {})
        if r["entry_ms"]:
            ev("entry", int(r["entry_ms"]), {"price": _num(r["entry_px"]), "quote_at": _int(r["entry_quote_at"]),
                                             "venues": [f"v{i}" for i in range(int(r["entry_venues"] or 0))],
                                             "fill_assumption": r["fill_assumption"]})
        if r["tp1_ms"]:
            ev("tp1", int(r["tp1_ms"]), {"price": _num(r["tp1_px"]), "quote_at": _int(r["tp1_quote_at"]),
                                         "fraction_closed": float(r["tp1_fraction"]) if r["tp1_fraction"] else None})
        if r["term_key"]:
            ev(r["term_key"], int(r["term_ms"]), {"price": _num(r["term_px"]), "quote_at": _int(r["term_quote_at"]),
                                                  "exit_cost_rate": _num(r["exit_cost_rate"]),
                                                  "entry_cost_rate": _num(r["entry_cost_rate"]),
                                                  "remaining_fraction_closed": _num(r["remaining_fraction"])})
        if r["expired_ms"]:
            ev("expired", int(r["expired_ms"]), {"reason": "plan_expired_without_entry"})
        if r["close_reason"]:
            snap["outcomes"].append({"signal_id": sid, "firebase_uid": uid, "closed_at": int(r["closed_ms"]),
                                     "close_reason": r["close_reason"], "realized_r": r["realized_r"],
                                     "net_return_pct": r["net_return_pct"]})
    snap["plans"] = list(plans.values())
    return snap


def load_export(blob: str, n: int, md5: str, as_of_ms: int, exported_at: str, source: str = "supabase:rupaiyya") -> Dict[str, Any]:
    verify_manifest(blob, n, md5)
    rows = parse_lines(blob)
    prov = {"source": source, "export_format": "paper_v1", "exported_at": exported_at, "rows": n, "md5": md5,
            "anonymisation": "sha256('vincent-anon|'||firebase_uid)[:12] computed in-database; re-pseudonymised on load",
            "query_sha256": hashlib.sha256(EXPORT_SQL_V1.encode()).hexdigest()}
    return to_snapshot(rows, as_of_ms, prov)


def incremental(old_blob: str, new_blob: str) -> Dict[str, Any]:
    """Positions added, changed or removed between two exports (closed rows must never change)."""
    a = {(r["signal_id"], r["user"]): r for r in parse_lines(old_blob)} if old_blob else {}
    b = {(r["signal_id"], r["user"]): r for r in parse_lines(new_blob)}
    changed = [k for k in a.keys() & b.keys() if a[k] != b[k]]
    rewritten = [k for k in changed if a[k]["state"] in ("closed", "expired")]
    return {"added": sorted(b.keys() - a.keys()), "removed": sorted(a.keys() - b.keys()), "changed": sorted(changed),
            "terminal_rewritten": sorted(rewritten)}


def load_export_file(blob_path: str, manifest_path: str) -> Dict[str, Any]:
    with open(blob_path, "r", encoding="utf-8") as fh:
        blob = fh.read()
    with open(manifest_path, "r", encoding="utf-8") as fh:
        m = json.load(fh)
    return load_export(blob, m["n"], m["md5"], m["as_of_ms"], m["exported_at"], m.get("source", "supabase:rupaiyya"))
