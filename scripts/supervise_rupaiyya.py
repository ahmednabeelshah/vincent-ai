"""Supervise a Rupaiyya paper-trading snapshot (read-only, advisory only).

    python scripts/supervise_rupaiyya.py SNAPSHOT.json [--cross-check] [--text]
    python scripts/supervise_rupaiyya.py --demo [--text]        # deterministic synthetic snapshot

Prints the JSON report (or a text summary) to stdout. Reads the snapshot file read-only; writes nothing,
opens no network connection, places no orders and changes no strategy. ``--cross-check`` additionally replays
closed trades through the pinned Rupaiyya simulator code in an offline sandbox (needs the local clone).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vincent.quant.supervision import load_snapshot, load_snapshot_file, supervise  # noqa: E402
from vincent.quant.supervision.report import render_text  # noqa: E402
from vincent.quant.supervision.synthetic import build  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("snapshot", nargs="?", help="snapshot JSON exported from Rupaiyya")
    ap.add_argument("--demo", action="store_true", help="use the deterministic synthetic snapshot")
    ap.add_argument("--cross-check", action="store_true", help="replay closed trades through the pinned simulator")
    ap.add_argument("--text", action="store_true", help="print a text summary instead of JSON")
    a = ap.parse_args(argv)
    if bool(a.snapshot) == a.demo:
        ap.error("give exactly one of SNAPSHOT or --demo")
    snap = load_snapshot(build()) if a.demo else load_snapshot_file(a.snapshot)
    report = supervise(snap, cross_check=a.cross_check)
    print(render_text(report) if a.text else json.dumps(report, indent=1, sort_keys=True))
    critical = any(r["severity"] == "critical" for r in report["recommendations"])
    return 2 if critical else 0


if __name__ == "__main__":
    sys.exit(main())
