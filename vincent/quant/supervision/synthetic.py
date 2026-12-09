"""Deterministic synthetic Rupaiyya snapshots for tests and demos (no real data, no network).

Stored outcomes are produced with the same float arithmetic as the pinned ``paper_trade_simulator.returns``
(restated here as :func:`sim_returns`), so they look exactly like Rupaiyya's stored values; the supervision layer
must then reproduce them independently. ``firebase_uid`` values are obviously fake ("demo-user-N").
"""
from __future__ import annotations

import random
from datetime import datetime, timezone
from typing import Any, Dict, Optional

ENTRY_COST = 0.00045
EXIT_COST = 0.00165
T0 = 1_796_000_000_000   # 2026-11-30 UTC, epoch ms


def iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat()


def sim_returns(plan: Dict[str, Any], entry: float, exit_price: float, tp1_price: Optional[float] = None):
    """Float restatement of the pinned simulator's ``returns`` (fixture generation only)."""
    side = 1 if plan["side"] == "LONG" else -1
    remaining = 0.5 if tp1_price is not None else 1.0
    gross = side * ((1 - remaining) * (tp1_price / entry - 1) if tp1_price is not None else 0)
    gross += side * (remaining * (exit_price / entry - 1))
    cost = ENTRY_COST + EXIT_COST * (((1 - remaining) * tp1_price / entry if tp1_price is not None else 0)
                                     + remaining * exit_price / entry)
    net = gross - cost
    risk = abs(float(plan["entry"]) - float(plan["sl"])) / float(plan["entry"])
    return round(net / risk, 8), round(net * 100, 8)


def _plan(sid, symbol, side, px, created, ttl=900):
    d = 1 if side == "LONG" else -1
    return {"signal_id": sid, "symbol": symbol, "side": side, "entry": px,
            "sl": round(px * (1 - d * 0.006), 6), "tp1": round(px * (1 + d * 0.006), 6), "tp2": round(px * (1 + d * 0.012), 6),
            "source_mode": "SCALP_5M", "source_status": "OPEN", "created_at": iso(created), "expires_at": iso(created + ttl * 1000)}


def build(seed: int = 7, n_closed: int = 40, n_open: int = 6, n_armed: int = 2, n_expired: int = 3,
          users: int = 2, symbols=("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"), blind: int = 1) -> Dict[str, Any]:
    rng = random.Random(seed)
    base_px = {"BTCUSDT": 91000.0, "ETHUSDT": 3100.0, "SOLUSDT": 140.0, "XRPUSDT": 2.1}
    snap: Dict[str, Any] = {"plans": [], "decisions": [], "positions": [], "events": [], "outcomes": [], "signals": [],
                            "quotes": {"mode": "REFERENCE_ONLY", "prices": []}, "returns_history": {}}
    venues = ["BINANCE", "BYBIT", "OKX"]
    t = T0
    as_of = T0 + (n_closed + 10) * 1_200_000

    def ev(sid, uid, key, at, details):
        snap["events"].append({"signal_id": sid, "firebase_uid": uid, "event_key": key, "event_at": iso(at), "details": details})

    def approve(sid, uid, created, state):
        snap["decisions"].append({"signal_id": sid, "firebase_uid": uid, "decision": "approve", "decided_at": iso(created + 5_000)})
        snap["positions"].append({"signal_id": sid, "firebase_uid": uid, "state": state})
        ev(sid, uid, "armed", created + 5_000, {})

    def signal(plan, tbr, vz):
        snap["signals"].append({"signal_id": plan["signal_id"], "symbol": plan["symbol"], "side": plan["side"],
                                "entry": plan["entry"], "sl": plan["sl"], "tp1": plan["tp1"], "tp2": plan["tp2"],
                                "tbr": tbr, "vol_z": vz, "timeframe": "5m", "global_status": "OPEN",
                                "created_at": plan["created_at"], "market_type": "FUTURES", "exchange": "BINANCE"})

    k = 0
    for i in range(n_closed):
        sym = symbols[i % len(symbols)]
        side = "LONG" if rng.random() < 0.55 else "SHORT"
        d = 1 if side == "LONG" else -1
        px = round(base_px[sym] * (1 + rng.uniform(-0.02, 0.02)), 4)
        created = t
        sid = f"{sym}_{created // 300_000}"
        uid = f"demo-user-{i % users}"
        plan = _plan(sid, sym, side, px, created)
        snap["plans"].append(plan)
        signal(plan, round(0.6 + rng.random() * 0.2, 4) if d == 1 else round(0.2 + rng.random() * 0.2, 4), round(1.6 + rng.random() * 2, 3))
        approve(sid, uid, created, "closed")
        fill = round(px * (1 + d * rng.uniform(-0.0004, 0.0008)), 6)
        e_at = created + 5_000 + rng.randint(10_000, 60_000)
        ev(sid, uid, "entry", e_at, {"price": fill, "venues": venues, "quote_at": e_at, "fill_assumption": "FIRST_FRESH_OBSERVED_QUOTE"})
        path = rng.choices(["sl", "tp2", "tp1_sl", "tp1_tp2", "close"], weights=[40, 20, 15, 15, 10])[0]
        tp1_px = None
        at = e_at
        if path.startswith("tp1"):
            at += rng.randint(60_000, 200_000)
            tp1_px = round(plan["tp1"] * (1 + d * rng.uniform(0, 0.0005)), 6)
            ev(sid, uid, "tp1", at, {"price": tp1_px, "venues": venues, "quote_at": at, "fraction_closed": 0.5})
        at += rng.randint(60_000, 300_000)
        if path in ("sl", "tp1_sl"):
            key, ex = "sl", round(plan["sl"] * (1 - d * rng.uniform(0, 0.0015)), 6)
        elif path in ("tp2", "tp1_tp2"):
            key, ex = "tp2", round(plan["tp2"] * (1 + d * rng.uniform(0, 0.0005)), 6)
        else:
            key, ex = "close", round(px * (1 + d * rng.uniform(-0.003, 0.003)), 6)
            at = max(at, created + 900_000)
        r, pct = sim_returns(plan, fill, ex, tp1_px)
        ev(sid, uid, key, at, {"price": ex, "venues": venues, "quote_at": at, "exit_cost_rate": EXIT_COST,
                                 "entry_cost_rate": ENTRY_COST, "remaining_fraction_closed": 0.5 if tp1_px else 1.0})
        snap["outcomes"].append({"signal_id": sid, "firebase_uid": uid, "closed_at": iso(at), "close_reason": key,
                                 "realized_r": r, "net_return_pct": pct})
        t += 1_200_000
        k += 1

    for i in range(n_expired):
        sym = symbols[i % len(symbols)]
        created = t
        sid = f"{sym}_{created // 300_000}"
        uid = f"demo-user-{i % users}"
        plan = _plan(sid, sym, "LONG", base_px[sym], created)
        snap["plans"].append(plan)
        approve(sid, uid, created, "expired")
        ev(sid, uid, "expired", created + 900_000, {"reason": "plan_expired_without_entry"})
        t += 600_000

    live_t = as_of - 400_000
    for i in range(n_open + n_armed):
        sym = symbols[i % len(symbols)] if i < n_open else symbols[(i + 1) % len(symbols)]
        side = "LONG" if i % 3 else "SHORT"
        d = 1 if side == "LONG" else -1
        created = live_t + i * 1000
        sid = f"{sym}_{created // 300_000}_{i}"
        uid = f"demo-user-{i % users}"
        plan = _plan(sid, sym, side, base_px[sym], created)
        snap["plans"].append(plan)
        if i < n_open:
            approve(sid, uid, created, "open")
            e_at = created + 20_000
            ev(sid, uid, "entry", e_at, {"price": plan["entry"], "venues": venues, "quote_at": e_at,
                                         "fill_assumption": "FIRST_FRESH_OBSERVED_QUOTE"})
        else:
            approve(sid, uid, created, "armed")
    for j, sym in enumerate(symbols):
        stale = j < blind
        snap["quotes"]["prices"].append({"symbol": sym, "market_type": "FUTURES", "price": round(base_px[sym] * 1.001, 6),
                                         "received_at": as_of - (300_000 if stale else 30_000), "venues": venues})
    common = [rng.gauss(0, 1) for _ in range(60)]
    for j, sym in enumerate(symbols):
        w = 0.9 if j < 2 else 0.1
        snap["returns_history"][sym] = [f"{(w * c + (1 - w) * rng.gauss(0, 1)) * 0.5:.4f}" for c in common]
    snap["as_of"] = iso(as_of)
    return snap
