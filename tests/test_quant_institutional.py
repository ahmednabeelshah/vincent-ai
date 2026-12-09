"""Institutional paper book supervision on the live rows read 2026-12-09 (genesis + one tick, no positions)."""
from __future__ import annotations

import copy

from vincent.quant.supervision.institutional import check

SNAP = {"cash": 100000.0, "fees": 0.0, "mode": "PAPER_ONLY", "wins": 0, "as_of": 1796790526882, "closed": 0, "equity": 100000.0,
        "halted": False, "net_pnl": 0.0, "daily_pnl": 0.0, "positions": 0, "daily_halt": False, "return_pct": 0.0, "funding_pnl": 0.0,
        "drawdown_pct": 0, "profit_factor": None, "gross_exposure": 0, "unrealized_pnl": 0.0, "free_collateral": 100000.0,
        "initial_capital": 100000.0, "positions_detail": [], "gross_realized_pnl": 0.0, "execution_cost_vs_mid": 0.0}
GEN = dict(SNAP, as_of=1796790523103)
BOOK = {"revision": 1, "snapshot": SNAP}
TICKS = [{"revision": 0, "snapshot": GEN, "events": [{"at": 1796790523103, "kind": "GENESIS", "capital": 100000.0}]},
         {"revision": 1, "snapshot": SNAP, "events": []}]


def test_live_book_consistent_but_stale():
    fresh = check(BOOK, TICKS, now_ms=SNAP["as_of"] + 60_000)
    assert fresh["issues"] == [] and all(f["agree"] for f in fresh["figures"])
    live = check(BOOK, TICKS, now_ms=1796792459000)          # the read time of the Supabase export
    assert [i["code"] for i in live["issues"]] == ["stale_book"]


def test_tampering_detected():
    b = copy.deepcopy(BOOK)
    b["snapshot"]["equity"] = 100100.0
    codes = {i["code"] for i in check(b, TICKS, SNAP["as_of"])["issues"]}
    assert {"book_snapshot_mismatch", "equity_identity"} <= codes
    t = copy.deepcopy(TICKS)
    t[1]["revision"] = 2
    assert "ledger_gap" in {i["code"] for i in check(dict(BOOK, revision=2), t, SNAP["as_of"])["issues"]}
    b = copy.deepcopy(BOOK)
    b["snapshot"]["drawdown_pct"] = 12
    b["snapshot"]["mode"] = "LIVE"
    codes = {i["code"] for i in check(b, TICKS, SNAP["as_of"])["issues"]}
    assert {"halt_not_set", "not_paper_only"} <= codes
    b = copy.deepcopy(BOOK)
    b["snapshot"]["positions_detail"] = [{"symbol": "BTCUSDT"}, {"symbol": "BTCUSDT"}]
    codes = {i["code"] for i in check(b, TICKS, SNAP["as_of"])["issues"]}
    assert {"position_count", "symbol_duplicate"} <= codes


def test_identities_with_open_position_follow_pinned_definitions():
    # Pinned institutional_paper.py: cash += pnl - fee (+ funding); equity = cash + unrealized; net = equity - initial.
    initial, gross, fees, funding, unreal = 100000.0, 250.0, 12.5, -3.25, 40.0
    cash = initial + gross - fees + funding
    equity = cash + unreal
    snap = dict(SNAP, cash=cash, equity=equity, unrealized_pnl=unreal, gross_realized_pnl=gross, fees=fees, funding_pnl=funding,
                net_pnl=equity - initial, return_pct=100 * (equity / initial - 1), positions=1,
                positions_detail=[{"symbol": "BTCUSDT"}], gross_exposure=5000.0, free_collateral=equity - 5000.0)
    book = {"revision": 1, "snapshot": snap}
    ticks = [TICKS[0], {"revision": 1, "snapshot": snap, "events": []}]
    out = check(book, ticks, snap["as_of"])
    assert out["issues"] == [] and all(f["agree"] for f in out["figures"])
    bad = dict(snap, net_pnl=gross - fees + funding)          # realized-only net would be a reporting error
    out = check({"revision": 1, "snapshot": bad}, [TICKS[0], {"revision": 1, "snapshot": bad, "events": []}], snap["as_of"])
    assert "pnl_identity" in {i["code"] for i in out["issues"]}
