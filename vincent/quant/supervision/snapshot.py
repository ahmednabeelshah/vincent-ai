"""Read-only adapters for Rupaiyya's paper-trading state (schema at the pinned commit, see ``rupaiyya_ref``).

A *snapshot* is plain JSON that an authorised person exported from Rupaiyya (or a test fixture)::

    {"as_of": "2026-12-09T10:00:00Z",                  # ISO-8601 with offset, or epoch ms
     "plans":     [rupaiyya_paper_plans rows],
     "decisions": [rupaiyya_paper_decisions rows],      # optional
     "positions": [rupaiyya_paper_positions rows],
     "events":    [rupaiyya_paper_events rows],
     "outcomes":  [rupaiyya_paper_outcomes rows],
     "signals":   [scanner_5m signal payloads],         # optional
     "quotes":    {"mode": "REFERENCE_ONLY", "prices": [common price rows]},   # optional
     "returns_history": {"BTCUSDT": ["0.12", "-0.40", ...]}}                   # optional, % per period

This module never contacts Rupaiyya. It copies the input (the caller's object is never mutated), validates every
row against the table constraints of the pinned migrations, excludes invalid or conflicting rows, and records
each problem as an :class:`Issue` instead of raising, because a supervisor must report bad data rather than stop.
``firebase_uid`` is replaced on load by a salted SHA-256 pseudonym (``user_ref``), so reports carry no account ids.
Numbers become exact :class:`~fractions.Fraction` (floats via their shortest decimal repr, which is what the
``numeric`` column held); timestamps become epoch milliseconds.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from fractions import Fraction
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ..evaluation.protocol import canonical
from ..tasks import rupaiyya_ref

SIDES = {"LONG": 1, "SHORT": -1}
POSITION_STATES = ("armed", "open", "closed", "expired")
LIVE_STATES = ("armed", "open")
EVENT_KEYS = ("armed", "entry", "sl", "tp1", "tp2", "close", "expired")
TERMINAL_EVENTS = ("sl", "tp2", "close")
DECISIONS = ("approve", "reject")
SLOT_CAP = 30
ENTRY_COST = Fraction("0.00045")
EXIT_COST = Fraction("0.00165")
MAX_QUOTE_AGE_MS = 120_000
TP1_FRACTION = Fraction(1, 2)
MIN_VENUES = 3
FILL_ASSUMPTION = "FIRST_FRESH_OBSERVED_QUOTE"

_LIFE = "supabase/migrations/20261204213000_rupaiyya_paper_lifecycle.sql"
_OUT = "supabase/migrations/20261204214000_rupaiyya_paper_outcomes.sql"
_CAP = "supabase/migrations/20261205200000_rupaiyya_paper_slot_cap.sql"
_SIM = "paper_trade_simulator.py"

# Every schema rule this module enforces, with the regex that must match the pinned Rupaiyya blob.
SCHEMA_PINS = {
    "sides": ("LONG, SHORT", _LIFE, r"side in \('LONG', 'SHORT'\)"),
    "level_order": ("LONG sl<entry<tp1<tp2; SHORT tp2<tp1<entry<sl", _LIFE,
                    r"side = 'LONG' and sl < entry and entry < tp1 and tp1 < tp2"),
    "plan_window": ("expires_at > created_at", _LIFE, r"check \(expires_at > created_at\)"),
    "decisions": ("approve, reject", _LIFE, r"decision in \('approve', 'reject'\)"),
    "position_states": ("armed, open, closed, expired", _LIFE, r"state in \('armed', 'open', 'closed', 'expired'\)"),
    "event_keys": ("armed, entry, sl, tp1, tp2, close, expired", _LIFE,
                   r"event_key in \('armed', 'entry', 'sl', 'tp1', 'tp2', 'close', 'expired'\)"),
    "close_reasons": ("sl, tp2, close", _OUT, r"close_reason in \('sl', 'tp2', 'close'\)"),
    "monotone_events": ("event_at never before an earlier event", _OUT, r"if p_at < prior_at"),
    "terminal_has_outcome": ("terminal events carry realized_r and net_return_pct", _OUT,
                             r"terminal and \(p_realized_r is null or p_net_return_pct is null\)"),
    "slot_cap": ("30 armed/open positions per user", _CAP, r"state in \('armed', 'open'\)\) >= 30"),
    "entry_cost": ("0.00045", _SIM, r"ENTRY_COST\s*=\s*0\.00045\b"),
    "exit_cost": ("0.00165", _SIM, r"EXIT_COST\s*=\s*0\.00165\b"),
    "quote_age": ("120000 ms", _SIM, r"MAX_QUOTE_AGE_MS\s*=\s*120_000"),
    "min_venues": ("3 distinct venues", _SIM, r"len\(set\(venues\)\) < 3"),
    "fill_assumption": (FILL_ASSUMPTION, _SIM, r'"fill_assumption": "FIRST_FRESH_OBSERVED_QUOTE"'),
    "tp1_fraction": ("0.5", _SIM, r'details\["fraction_closed"\] = 0\.5'),
    "exit_at_observed_quote": ("exits fill at the observed quote, not the level", _SIM,
                               r"event = exit_event\(plan, price, \"tp1\" in events\)"),
}


def verify_schema() -> Dict[str, Any]:
    """Every rule above must still appear in the pinned Rupaiyya blobs (offline: ``available: False``)."""
    out: Dict[str, Any] = {"available": rupaiyya_ref.available(), "commit": rupaiyya_ref.COMMIT, "rules": {}}
    if not out["available"]:
        return out
    cache: Dict[str, str] = {}
    for name, (value, path, pattern) in SCHEMA_PINS.items():
        text = cache.setdefault(path, rupaiyya_ref.blob_text(path))
        out["rules"][name] = {"value": value, "file": path, "found": bool(re.search(pattern, text))}
    out["all_found"] = all(r["found"] for r in out["rules"].values())
    return out


# ---------------------------------------------------------------------------------------------------- parsing
def num(x: Any) -> Fraction:
    if x is None or isinstance(x, bool):
        raise ValueError("missing number")
    if isinstance(x, int):
        return Fraction(x)
    if isinstance(x, float):
        if not math.isfinite(x):
            raise ValueError("non-finite number")
        return Fraction(repr(x))
    if isinstance(x, str):
        return Fraction(x.strip())
    raise ValueError(f"not a number: {type(x).__name__}")


def opt_num(x: Any) -> Optional[Fraction]:
    return None if x is None else num(x)


def ts_ms(x: Any) -> int:
    if isinstance(x, bool) or x is None:
        raise ValueError("missing timestamp")
    if isinstance(x, int):
        return x
    if isinstance(x, str):
        d = datetime.fromisoformat(x.strip().replace("Z", "+00:00"))
        if d.tzinfo is None:
            raise ValueError("timestamp without UTC offset")
        return int(d.timestamp() * 1000)
    raise ValueError(f"not a timestamp: {type(x).__name__}")


def user_ref(uid: Any) -> str:
    if not isinstance(uid, str) or not 1 <= len(uid) <= 128:
        raise ValueError("invalid firebase_uid")
    return "u_" + hashlib.sha256(("rupaiyya-paper-user\0" + uid).encode()).hexdigest()[:16]


def _sid(x: Any) -> str:
    if not isinstance(x, str) or not 1 <= len(x) <= 256:
        raise ValueError("invalid signal_id")
    return x


def _freeze(x: Any) -> Any:
    if isinstance(x, dict):
        return MappingProxyType({k: _freeze(v) for k, v in x.items()})
    if isinstance(x, list):
        return tuple(_freeze(v) for v in x)
    return x


# ---------------------------------------------------------------------------------------------------- records
@dataclass(frozen=True)
class Issue:
    code: str
    severity: str          # "error" (row excluded / inconsistent) | "warning" | "info"
    table: str
    ref: str
    detail: str

    def to_dict(self) -> Dict[str, str]:
        return {"code": self.code, "severity": self.severity, "table": self.table, "ref": self.ref, "detail": self.detail}


@dataclass(frozen=True)
class Plan:
    signal_id: str
    symbol: str
    side: int              # +1 LONG, -1 SHORT
    entry: Fraction
    sl: Fraction
    tp1: Fraction
    tp2: Fraction
    source_mode: str
    source_status: str
    created_ms: int
    expires_ms: int

    @property
    def side_name(self) -> str:
        return "LONG" if self.side == 1 else "SHORT"

    @property
    def risk_fraction(self) -> Fraction:
        """1R as a fraction of entry notional: |entry - sl| / entry (the simulator's R denominator)."""
        return abs(self.entry - self.sl) / self.entry


@dataclass(frozen=True)
class Decision:
    signal_id: str
    user: str
    decision: str
    decided_ms: int


@dataclass(frozen=True)
class Position:
    signal_id: str
    user: str
    state: str


@dataclass(frozen=True)
class Event:
    signal_id: str
    user: str
    key: str
    at_ms: int
    details: Mapping[str, Any]


@dataclass(frozen=True)
class Outcome:
    signal_id: str
    user: str
    closed_ms: int
    reason: str
    realized_r: Fraction
    net_return_pct: Fraction


@dataclass(frozen=True)
class Signal:
    signal_id: str
    symbol: str
    side: int
    entry: Optional[Fraction]
    sl: Optional[Fraction]
    tp1: Optional[Fraction]
    tp2: Optional[Fraction]
    tbr: Optional[Fraction]
    vol_z: Optional[Fraction]
    timeframe: str
    global_status: str
    created_ms: Optional[int]


@dataclass(frozen=True)
class Quote:
    symbol: str
    price: Fraction
    received_ms: int
    venues: Tuple[str, ...]
    market_type: str

    def fresh(self, now_ms: int) -> bool:
        """Mirror of ``paper_trade_simulator.quote_for``: futures, > 0, 0 <= age <= 120 s, >= 3 distinct venues."""
        return (self.market_type == "FUTURES" and self.price > 0 and 0 <= now_ms - self.received_ms <= MAX_QUOTE_AGE_MS
                and len(set(self.venues)) >= MIN_VENUES)


Key = Tuple[str, str]   # (signal_id, user_ref)


@dataclass(frozen=True)
class Snapshot:
    as_of_ms: int
    input_sha256: str
    plans: Mapping[str, Plan]
    decisions: Mapping[Key, Decision]
    positions: Mapping[Key, Position]
    events: Mapping[Key, Mapping[str, Event]]
    outcomes: Mapping[Key, Outcome]
    signals: Mapping[str, Signal]
    quotes: Mapping[str, Quote]
    returns_history: Mapping[str, Tuple[Fraction, ...]]
    issues: Tuple[Issue, ...]
    counts: Mapping[str, int] = field(default_factory=dict)

    def errors(self) -> List[Issue]:
        return [i for i in self.issues if i.severity == "error"]


# ---------------------------------------------------------------------------------------------------- loaders
def _plan(r: Mapping[str, Any]) -> Plan:
    side = SIDES[r["side"]]
    p = Plan(_sid(r["signal_id"]), str(r["symbol"]), side, num(r["entry"]), num(r["sl"]), num(r["tp1"]), num(r["tp2"]),
             str(r.get("source_mode") or ""), str(r.get("source_status") or ""), ts_ms(r["created_at"]), ts_ms(r["expires_at"]))
    if not p.symbol:
        raise ValueError("empty symbol")
    if min(p.entry, p.sl, p.tp1, p.tp2) <= 0:
        raise ValueError("non-positive level")
    ordered = (p.sl < p.entry < p.tp1 < p.tp2) if side == 1 else (p.tp2 < p.tp1 < p.entry < p.sl)
    if not ordered:
        raise ValueError(f"{p.side_name} level order violated")
    if p.expires_ms <= p.created_ms:
        raise ValueError("expires_at <= created_at")
    return p


def _decision(r):
    if r["decision"] not in DECISIONS:
        raise ValueError("invalid decision")
    return Decision(_sid(r["signal_id"]), user_ref(r["firebase_uid"]), r["decision"], ts_ms(r["decided_at"]))


def _position(r):
    if r["state"] not in POSITION_STATES:
        raise ValueError("invalid state")
    return Position(_sid(r["signal_id"]), user_ref(r["firebase_uid"]), r["state"])


def _event(r):
    if r["event_key"] not in EVENT_KEYS:
        raise ValueError("invalid event_key")
    d = r.get("details", {})
    if not isinstance(d, dict):
        raise ValueError("details is not an object")
    return Event(_sid(r["signal_id"]), user_ref(r["firebase_uid"]), r["event_key"], ts_ms(r["event_at"]), _freeze(d))


def _outcome(r):
    if r["close_reason"] not in TERMINAL_EVENTS:
        raise ValueError("invalid close_reason")
    return Outcome(_sid(r["signal_id"]), user_ref(r["firebase_uid"]), ts_ms(r["closed_at"]), r["close_reason"],
                   num(r["realized_r"]), num(r["net_return_pct"]))


def _signal(r):
    side = SIDES[str(r["side"]).upper()]
    g = lambda *ks: next((r[k] for k in ks if r.get(k) is not None), None)  # noqa: E731
    created = g("created_at")
    return Signal(_sid(r["signal_id"]), str(r["symbol"]), side, opt_num(g("entry", "entry_price")),
                  opt_num(g("active_sl", "sl", "stop_loss")), opt_num(g("tp1", "tp1_price")), opt_num(g("tp2", "tp2_price")),
                  opt_num(g("tbr")), opt_num(g("vol_z")), str(r.get("timeframe") or ""), str(r.get("global_status") or ""),
                  ts_ms(created) if created is not None else None)


def _quote(r):
    venues = r.get("venues")
    if not isinstance(venues, list) or not all(isinstance(v, str) for v in venues):
        raise ValueError("invalid venues")
    q = Quote(str(r["symbol"]), num(r["price"]), ts_ms(r["received_at"]), tuple(sorted(set(venues))), str(r.get("market_type") or ""))
    if q.price <= 0:
        raise ValueError("non-positive price")
    return q


def _rows(data, name, issues) -> List[Any]:
    rows = data.get(name, [])
    if rows is None:
        return []
    if not isinstance(rows, list):
        issues.append(Issue("invalid_table", "error", name, "*", "expected a list of rows"))
        return []
    return rows


def _load_table(rows, table, parse, key, issues, counts) -> Dict[Any, Any]:
    seen: Dict[Any, Any] = {}
    conflicts = set()
    for i, row in enumerate(rows):
        try:
            if not isinstance(row, dict):
                raise ValueError("row is not an object")
            rec = parse(row)
        except (KeyError, TypeError, ValueError, ZeroDivisionError, OverflowError) as exc:
            ref = row.get("signal_id", f"#{i}") if isinstance(row, dict) else f"#{i}"
            issues.append(Issue("invalid_row", "error", table, str(ref), f"{type(exc).__name__}: {exc}"))
            counts[f"{table}_invalid"] = counts.get(f"{table}_invalid", 0) + 1
            continue
        k = key(rec)
        if k in seen:
            if seen[k] != rec:
                conflicts.add(k)
            issues.append(Issue("duplicate_row", "error" if seen[k] != rec else "warning", table, _ref(k),
                                "conflicting duplicate rows excluded" if seen[k] != rec else "identical duplicate ignored"))
            continue
        seen[k] = rec
    for k in conflicts:
        del seen[k]
    counts[table] = len(seen)
    return seen


def _ref(k: Any) -> str:
    return "/".join(map(str, k)) if isinstance(k, tuple) else str(k)


def load_snapshot(data: Mapping[str, Any]) -> Snapshot:
    """Validate and freeze a snapshot. ``data`` is deep-copied and never modified."""
    if not isinstance(data, Mapping):
        raise TypeError("snapshot must be a JSON object")
    data = copy.deepcopy(dict(data))
    sha = hashlib.sha256(canonical(data).encode()).hexdigest()
    issues: List[Issue] = []
    counts: Dict[str, int] = {}

    plans = _load_table(_rows(data, "plans", issues), "plans", _plan, lambda p: p.signal_id, issues, counts)
    decisions = _load_table(_rows(data, "decisions", issues), "decisions", _decision, lambda d: (d.signal_id, d.user), issues, counts)
    positions = _load_table(_rows(data, "positions", issues), "positions", _position, lambda p: (p.signal_id, p.user), issues, counts)
    flat_events = _load_table(_rows(data, "events", issues), "events", _event, lambda e: (e.signal_id, e.user, e.key), issues, counts)
    outcomes = _load_table(_rows(data, "outcomes", issues), "outcomes", _outcome, lambda o: (o.signal_id, o.user), issues, counts)
    signals = _load_table(_rows(data, "signals", issues), "signals", _signal, lambda s: s.signal_id, issues, counts)

    quotes: Dict[str, Quote] = {}
    q = data.get("quotes")
    if q is not None:
        rows = q
        if isinstance(q, dict) and "prices" in q:
            rows = q.get("prices") or []
            if q.get("mode") != "REFERENCE_ONLY":
                issues.append(Issue("quotes_not_reference_only", "warning", "quotes", "*",
                                    f"mode={q.get('mode')!r}: the simulator ignores these quotes, so they are not used"))
                rows = []
        elif isinstance(q, dict):
            rows = [dict(v, symbol=k) for k, v in q.items() if isinstance(v, dict)]
        quotes = _load_table(rows if isinstance(rows, list) else [], "quotes", _quote, lambda x: x.symbol, issues, counts)

    history: Dict[str, Tuple[Fraction, ...]] = {}
    for sym, series in (data.get("returns_history") or {}).items():
        try:
            history[str(sym)] = tuple(num(v) for v in series)
        except (TypeError, ValueError) as exc:
            issues.append(Issue("invalid_row", "error", "returns_history", str(sym), str(exc)))

    events: Dict[Key, Dict[str, Event]] = {}
    for (sid, user, k), e in flat_events.items():
        events.setdefault((sid, user), {})[k] = e

    # Referential integrity (the database enforces these with foreign keys; a broken export must not pass silently).
    for k in positions:
        if k[0] not in plans:
            issues.append(Issue("orphan_position", "error", "positions", _ref(k), "no plan row for this signal"))
    for k in events:
        if k not in positions:
            issues.append(Issue("orphan_events", "error", "events", _ref(k), "events without a position row"))
    for k in outcomes:
        if k not in positions:
            issues.append(Issue("orphan_outcome", "error", "outcomes", _ref(k), "outcome without a position row"))

    as_of = data.get("as_of")
    try:
        as_of_ms = ts_ms(as_of)
    except (TypeError, ValueError):
        observed = [e.at_ms for ev in events.values() for e in ev.values()] + [x.received_ms for x in quotes.values()]
        as_of_ms = max(observed, default=0)
        issues.append(Issue("missing_as_of", "warning", "snapshot", "as_of",
                            "no valid as_of; using the latest observed timestamp"))

    return Snapshot(as_of_ms, sha, MappingProxyType(plans), MappingProxyType(decisions), MappingProxyType(positions),
                    MappingProxyType({k: MappingProxyType(v) for k, v in events.items()}), MappingProxyType(outcomes),
                    MappingProxyType(signals), MappingProxyType(quotes), MappingProxyType(history), tuple(issues),
                    MappingProxyType(counts))


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite JSON constant {name}")


def load_snapshot_file(path: str) -> Snapshot:
    """Read a snapshot file (read-only open; decimals kept exact as strings; NaN/Infinity rejected)."""
    with open(path, "rb") as fh:
        raw = fh.read()
    return load_snapshot(json.loads(raw, parse_float=str, parse_constant=_reject_constant))
