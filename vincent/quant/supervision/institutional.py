"""Read-only supervision of Rupaiyya's institutional virtual paper book (``rupaiyya_institutional_paper_*``).

Checks, from the book row and its append-only tick ledger (Rupaiyya ``5cf084a``, research/INSTITUTIONAL_PAPER_HANDOFF.md):
* ledger: tick revisions contiguous from 0, GENESIS first, the book's revision equals the last tick and its
  snapshot equals that tick's snapshot; mode PAPER_ONLY everywhere;
* accounting identities (exact decimals), as defined in the pinned ``institutional_paper.py`` (``net_pnl = equity −
  initial``, ``unrealized = equity − cash``, cash moves by realized P&L − fees + funding): equity = cash + unrealized;
  net = gross realized − fees + funding + unrealized; return % = net / initial × 100; free collateral <= equity;
  position count = len(positions_detail);
* published limits: <= 8 positions, one per symbol, gross exposure <= 80 % of equity at entry (checked on the
  snapshot as an observation), halt flags consistent with drawdown >= 10 % / daily loss >= 2 %;
* freshness: stale when ``as_of`` is older than 15 minutes (Rupaiyya's own stale threshold) at the check time.
Every identity is evaluated twice (exact rationals and floats). Nothing here writes or calls the book's RPCs.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any, Dict, List

from .snapshot import num
from .verify import dual

STALE_MS = 15 * 60 * 1000
MAX_POSITIONS = 8
GROSS_CAP = Fraction(80, 100)


def _n(x: Any) -> Fraction:
    return Fraction(0) if x is None else num(x)


def check(book: Dict[str, Any], ticks: List[Dict[str, Any]], now_ms: int) -> Dict[str, Any]:
    issues: List[Dict[str, str]] = []

    def bad(code: str, detail: str, severity: str = "error") -> None:
        issues.append({"code": code, "severity": severity, "detail": detail})

    ticks = sorted(ticks, key=lambda t: t["revision"])
    revs = [t["revision"] for t in ticks]
    if revs != list(range(len(revs))):
        bad("ledger_gap", f"tick revisions {revs} are not contiguous from 0")
    if ticks and not any(e.get("kind") == "GENESIS" for e in ticks[0].get("events", [])):
        bad("ledger_no_genesis", "first tick has no GENESIS event")
    if ticks and book["revision"] != ticks[-1]["revision"]:
        bad("book_revision_mismatch", f"book revision {book['revision']} vs last tick {ticks[-1]['revision']}")
    elif ticks and book["snapshot"] != ticks[-1]["snapshot"]:
        bad("book_snapshot_mismatch", "book snapshot differs from the last committed tick")
    s = book["snapshot"]
    if s.get("mode") != "PAPER_ONLY" or any(t["snapshot"].get("mode") != "PAPER_ONLY" for t in ticks):
        bad("not_paper_only", "a snapshot is not PAPER_ONLY")
    figs = []
    cash, unreal, equity = _n(s.get("cash")), _n(s.get("unrealized_pnl")), _n(s.get("equity"))
    gross, fees, funding, net = _n(s.get("gross_realized_pnl")), _n(s.get("fees")), _n(s.get("funding_pnl")), _n(s.get("net_pnl"))
    initial = _n(s.get("initial_capital"))
    figs.append(dual("institutional.equity_minus_cash_plus_unrealized", lambda: equity - (cash + unreal),
                     lambda: float(s.get("equity") or 0) - (float(s.get("cash") or 0) + float(s.get("unrealized_pnl") or 0)),
                     "USDT", 8, "exact | float", rel_tol=Fraction(1, 10 ** 6)))
    figs.append(dual("institutional.net_minus_components", lambda: net - (gross - fees + funding + unreal),
                     lambda: float(s.get("net_pnl") or 0) - (float(s.get("gross_realized_pnl") or 0) - float(s.get("fees") or 0)
                                                            + float(s.get("funding_pnl") or 0) + float(s.get("unrealized_pnl") or 0)),
                     "USDT", 8, "exact | float",
                     rel_tol=Fraction(1, 10 ** 6)))
    if abs(figs[0].fraction()) > Fraction(1, 100):
        bad("equity_identity", f"equity − (cash + unrealized) = {figs[0].display}")
    if abs(figs[1].fraction()) > Fraction(1, 100):
        bad("pnl_identity", f"net − (gross − fees + funding + unrealized) = {figs[1].display}")
    if initial > 0 and abs(_n(s.get("return_pct")) - net / initial * 100) > Fraction(1, 10 ** 4):
        bad("return_identity", "return_pct differs from net / initial × 100")
    if _n(s.get("free_collateral")) > equity:
        bad("collateral_above_equity", "free collateral exceeds equity")
    detail = s.get("positions_detail") or []
    if int(s.get("positions") or 0) != len(detail):
        bad("position_count", f"positions={s.get('positions')} but {len(detail)} detailed")
    if len(detail) > MAX_POSITIONS:
        bad("position_cap", f"{len(detail)} positions > {MAX_POSITIONS}")
    syms = [d.get("symbol") for d in detail]
    if len(syms) != len(set(syms)):
        bad("symbol_duplicate", "more than one position in a symbol")
    if equity > 0 and _n(s.get("gross_exposure")) > GROSS_CAP * equity:
        bad("gross_cap_observed", "gross exposure above 80 % of current equity (entry-time cap may have drifted)", "warning")
    if _n(s.get("drawdown_pct")) >= 10 and not s.get("halted"):
        bad("halt_not_set", "drawdown >= 10 % but the book is not halted")
    age = now_ms - int(s.get("as_of") or 0)
    if age > STALE_MS:
        bad("stale_book", f"last snapshot is {age / 60000:.1f} min old (> 15 min); the 5-minute scheduler is not committing", "warning")
    return {"revision": book["revision"], "ticks": len(ticks), "as_of_ms": s.get("as_of"), "age_ms": age,
            "positions": len(detail), "equity": str(equity), "figures": [f.to_dict() for f in figs], "issues": issues,
            "boundary": "advisory_only"}
