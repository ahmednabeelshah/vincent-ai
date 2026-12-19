"""Read-only reference to the pinned Rupaiyya source (``ahmednabeelshah/Rupaiyya`` at commit c896a58).

Nothing here modifies Rupaiyya, runs its jobs or touches the network:

* :data:`PINNED` lists the git blob SHA of every Rupaiyya file the task library depends on. :func:`blob_text`
  reads that exact blob from a local clone with ``git cat-file`` (never the working tree), so an edited checkout
  cannot silently change a constant.
* :data:`CONSTANTS` are the rule constants this library re-implements, each with the regex that must match the
  pinned blob (:func:`verify_constants`).
* :func:`cross_check` imports the *actual* pure functions (``scanner_5m.closed_window`` / ``scan_5m_signals`` in
  diagnostic mode, ``paper_trade_simulator.returns`` / ``exit_event``) in a subprocess: blobs are written to a
  temporary directory, the interpreter runs with ``-I -S`` (no site-packages, no user env), the environment is
  emptied (no credentials), ``requests`` / ``sbdocs`` / ``signal_store`` are replaced by in-memory stubs and every
  socket connect / DNS lookup raises. ``scan_5m_signals(..., publish=False)`` then performs no writes or pushes.

Locate the clone with ``VINCENT_RUPAIYYA_DIR`` (default ``/home/user/ahmednabeelshah/rupaiyya``). Without a clone
the cross-check reports ``available: False`` and callers fall back to the re-implementation + constant pins.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

REPOSITORY = "ahmednabeelshah/Rupaiyya"
COMMIT = "c896a58"
DEFAULT_DIR = "/home/user/ahmednabeelshah/rupaiyya"

PINNED = {
    "scanner_5m.py": "1e0e924755390dac46624062eda9d1f5e6e9fe31",
    "scanner_1h.py": "0128c0df49d9869a278a776c60781dd181a4d681",
    "signal_store.py": "5ec3bd60eccd3985b37ef6bd484545b0b46c97bd",
    "paper_trade_simulator.py": "7b04dd44df923fb509123b9545847f85ee9feb52",
    "common_price_backend.py": "a6a94b65f86b6d0d4c66929275ea877f23fbfd3e",
    "sbdocs.py": "d811540c9701e7ea38da9af50046c0241f577bd3",
    ".github/workflows/scalp_5m.yml": "0e6514b651fd1b9d992cb8eef2220b4a58346295",
    ".github/workflows/scanner_1h.yml": "514c087d2c43bb98122286970daae2bfac5dddf1",
    "research/SCALP_5M_HANDOFF.md": "f79f29002004446e519074ea7ee917b82350e0f6",
    # Paper-trading lifecycle schema (read by vincent.quant.supervision; never applied by Vincent).
    "supabase/migrations/20261204213000_rupaiyya_paper_lifecycle.sql": "9e0334c50c1c125a33174e684bfdac173268c2ba",
    "supabase/migrations/20261204214000_rupaiyya_paper_outcomes.sql": "193cb16eb98c757301af0c6a3ea2504dc8594b23",
    "supabase/migrations/20261205200000_rupaiyya_paper_slot_cap.sql": "ce293dff4aa4e21f5302187476e1de40348027a5",
}

# name -> (value as written in source, file, regex that must match the pinned blob)
CONSTANTS = {
    "tbr_long_min": ("0.56", "scanner_5m.py", r'"tbr_long_min":\s*0\.56\b'),
    "tbr_short_max": ("0.44", "scanner_5m.py", r'"tbr_short_max":\s*0\.44\b'),
    "vol_z_min": ("1.5", "scanner_5m.py", r'"vol_z_min":\s*1\.5\b'),
    "sl_pct": ("0.006", "scanner_5m.py", r'"sl_pct":\s*0\.006\b'),
    "tp1_pct": ("0.006", "scanner_5m.py", r'"tp1_pct":\s*0\.006\b'),
    "tp2_pct": ("0.012", "scanner_5m.py", r'"tp2_pct":\s*0\.012\b'),
    "ttl_seconds": ("900", "scanner_5m.py", r'"ttl_seconds":\s*900\b'),
    "STEP_MS": ("300000", "scanner_5m.py", r"STEP_MS\s*=\s*300_000"),
    "window_bars": ("24", "scanner_5m.py", r"len\(rows\)\s*!=\s*24"),
    "volume_rule": ("vol_z < vol_z_min -> REJECT_VOLUME", "scanner_5m.py", r'if vol_z < params\["vol_z_min"\]:'),
    "long_rule": ("tbr >= tbr_long_min -> LONG", "scanner_5m.py", r'if tbr >= params\["tbr_long_min"\]:'),
    "short_rule": ("tbr <= tbr_short_max -> SHORT", "scanner_5m.py", r'elif tbr <= params\["tbr_short_max"\]:'),
    "population_sd": ("population SD of the 23 prior volumes, 1.0 if zero", "scanner_5m.py",
                      r"std_v = math\.sqrt\(sum\(\(v-mean_v\)\*\*2 for v in vols\)/len\(vols\)\) or 1\.0"),
    "prior_window": ("vols = closed[:-1]", "scanner_5m.py", r"vols = \[float\(k\[5\]\) for k in closed\[:-1\]\]"),
    "zero_volume_ratio": ("0.5 when last volume is 0", "scanner_5m.py", r"tbr = taker_buy_vol / last_vol if last_vol > 0 else 0\.5"),
    "level_rounding": ("round(x, 6)", "scanner_5m.py", r'sl = round\(last_close\*\(1-direction\*params\["sl_pct"\]\), 6\)'),
    "level_order": ("0 < sl < close < tp1 <= tp2 (long)", "scanner_5m.py", r"0 < sl < last_close < tp1 <= tp2"),
    "ENTRY_COST": ("0.00045", "paper_trade_simulator.py", r"ENTRY_COST\s*=\s*0\.00045\b"),
    "EXIT_COST": ("0.00165", "paper_trade_simulator.py", r"EXIT_COST\s*=\s*0\.00165\b"),
    "MAX_QUOTE_AGE_MS": ("120000", "paper_trade_simulator.py", r"MAX_QUOTE_AGE_MS\s*=\s*120_000"),
    "tp1_half": ("TP1 closes half", "paper_trade_simulator.py", r"remaining = 0\.5 if tp1_price is not None else 1\.0"),
    "calibration_fees": ("20/40 bps per side", "research/SCALP_5M_HANDOFF.md", r"20/40 bps each side"),
}


def clone_dir() -> Path:
    return Path(os.environ.get("VINCENT_RUPAIYYA_DIR", DEFAULT_DIR))


def available() -> bool:
    d = clone_dir()
    if not (d / ".git").exists():
        return False
    try:
        return all(_has_blob(sha) for sha in PINNED.values())
    except (OSError, subprocess.SubprocessError):
        return False


def _has_blob(sha: str) -> bool:
    r = subprocess.run(["git", "-C", str(clone_dir()), "cat-file", "-t", sha], capture_output=True, text=True, timeout=30)
    return r.returncode == 0 and r.stdout.strip() == "blob"


def blob_text(path: str) -> str:
    """Exact pinned content of a Rupaiyya file (by blob SHA, not the working tree)."""
    sha = PINNED[path]
    r = subprocess.run(["git", "-C", str(clone_dir()), "cat-file", "-p", sha], capture_output=True, timeout=30)
    if r.returncode != 0:
        raise FileNotFoundError(f"blob {sha} ({path}) not in {clone_dir()}")
    return r.stdout.decode("utf-8")


def verify_constants() -> Dict[str, Any]:
    """Every re-implemented constant must appear in its pinned blob."""
    out: Dict[str, Any] = {"available": available(), "commit": COMMIT, "constants": {}}
    if not out["available"]:
        return out
    cache: Dict[str, str] = {}
    for name, (value, path, pattern) in CONSTANTS.items():
        text = cache.setdefault(path, blob_text(path))
        out["constants"][name] = {"value": value, "file": path, "blob_sha": PINNED[path], "found": bool(re.search(pattern, text))}
    out["all_found"] = all(c["found"] for c in out["constants"].values())
    return out


HARNESS = r'''
import io, json, socket, sys, types, contextlib
def _deny(*a, **k):
    raise OSError("network disabled in the Rupaiyya cross-check sandbox")
socket.socket.connect = _deny
socket.socket.connect_ex = _deny
socket.create_connection = _deny
socket.getaddrinfo = _deny
sys.path.insert(0, sys.argv[1])
CASES = json.loads(sys.stdin.read())

class _Resp:
    def __init__(self, rows):
        self.status_code, self._rows = 200, rows
    def json(self):
        return self._rows
class _ReqExc(Exception):
    pass
KLINES = {}
def _get(url, params=None, headers=None, timeout=None):
    return _Resp(KLINES[params["symbol"]])
req = types.ModuleType("requests"); req.get = _get; req.post = _deny; req.RequestException = _ReqExc
sb = types.ModuleType("sbdocs")
ss = types.ModuleType("signal_store")
class SignalStore:
    def __init__(self, *a, **k): pass
ss.SignalStore = SignalStore
sys.modules.update({"requests": req, "sbdocs": sb, "signal_store": ss})
import scanner_5m, paper_trade_simulator
class _Store:
    def exists(self, sig_id): return False
    def write_signal(self, *a, **k): raise RuntimeError("write attempted in diagnostic cross-check")
scanner_5m.store = _Store()
out = []
for c in CASES:
    k = c["kind"]
    if k == "scan":
        KLINES.clear(); KLINES.update(c["klines"])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            stats = scanner_5m.scan_5m_signals(c["params"], publish=False, now_ms=c["now_ms"])
        ev = [json.loads(l.split(" ", 1)[1]) for l in buf.getvalue().splitlines() if l.startswith("SCANNER_5M_EVIDENCE ")]
        rows = {m["symbol"]: m for m in ev[0]["markets"]}
        out.append({"decisions": {s: rows.get(s, {}).get("decision") for s in c["klines"]},
                    "signal_writes": stats["signal_writes"], "invalid_or_stale": stats["invalid_or_stale"]})
    elif k == "closed_window":
        out.append({"valid": scanner_5m.closed_window(c["raw"], c["now_ms"]) is not None})
    elif k == "levels":
        p, close, d = c["params"], float(c["close"]), 1 if c["side"] == "LONG" else -1
        out.append({"sl": round(close*(1-d*p["sl_pct"]), 6), "tp1": round(close*(1+d*p["tp1_pct"]), 6),
                    "tp2": round(close*(1+d*p["tp2_pct"]), 6)})
    elif k == "returns":
        tp1 = None if c["tp1"] is None else float(c["tp1"])
        r = paper_trade_simulator.returns(c["plan"], float(c["entry"]), float(c["exit"]), tp1)
        out.append({"r": r[0], "net_pct": r[1]})
    elif k == "exit_event":
        out.append({"event": paper_trade_simulator.exit_event(c["plan"], float(c["price"]), c["has_tp1"])})
    else:
        raise ValueError(k)
print(json.dumps(out))
'''


def cross_check(cases: List[Dict[str, Any]], timeout: float = 600.0) -> Optional[List[Dict[str, Any]]]:
    """Run cases through the actual pinned Rupaiyya functions; None if no clone is available."""
    if not available():
        return None
    with tempfile.TemporaryDirectory(prefix="rupaiyya_xcheck_") as td:
        for name in ("scanner_5m.py", "paper_trade_simulator.py"):
            Path(td, name).write_text(blob_text(name), encoding="utf-8")
        Path(td, "harness.py").write_text(HARNESS, encoding="utf-8")
        env = {"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1"}
        r = subprocess.run([sys.executable, "-I", "-S", str(Path(td, "harness.py")), td], input=json.dumps(cases),
                           capture_output=True, text=True, timeout=timeout, env=env, cwd=td)
        if r.returncode != 0:
            raise RuntimeError(f"Rupaiyya cross-check harness failed: {r.stderr[-2000:]}")
        return json.loads(r.stdout)
