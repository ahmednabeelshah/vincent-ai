"""Regenerate the advisory v1 contract docs: the JSON Schema and the golden example from the real 2026-12-09 export.

    python scripts/build_advisory_contract.py          # write both files
    python scripts/build_advisory_contract.py --check  # exit 1 if either checked-in file is out of date

Deterministic (fixed generated_at / served_at clock); reads the export read-only; no network.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vincent.quant.supervision.contract_schema import GOLDEN_PATH, SCHEMA_PATH, render, render_golden  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="only verify the checked-in files")
    a = ap.parse_args(argv)
    stale = []
    for path, text in ((SCHEMA_PATH, render()), (GOLDEN_PATH, render_golden())):
        current = path.read_text(encoding="utf-8") if path.exists() else None
        if current == text:
            continue
        stale.append(str(path))
        if not a.check:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    print(("out of date: " if a.check else "written: ") + ", ".join(stale) if stale else "up to date")
    return 1 if (a.check and stale) else 0


if __name__ == "__main__":
    raise SystemExit(main())
