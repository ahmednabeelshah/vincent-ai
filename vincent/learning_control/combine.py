"""Merge several slim result tables (for example the 77 jobs of stage 1 plus the one re-run job) into one table, verify completeness
against the full manifest, and run the pre-registered aggregate and the independent evaluation on the merged table.

python -m vincent.learning_control.combine OUT.json --manifest RUN_FULL.json TABLE1.json TABLE2.json ...
Writes OUT.json, OUT.independent.json, OUT.aggregate.md and prints the same text. A job present in two tables is an error (no duplicates)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from . import aggregate as A
from . import independent_eval as I
from . import slim as S


def merge(tables: List[List[Dict]]) -> List[Dict]:
    seen: Dict[tuple, Dict] = {}
    for rows in tables:
        for r in rows:
            key = (r["enc"], r["resp"], r["arm"], r["seed"])
            if key in seen:
                raise ValueError(f"duplicate job {key}")
            seen[key] = r
    return [seen[k] for k in sorted(seen)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("tables", nargs="+")
    ap.add_argument("--manifest", default=None)
    a = ap.parse_args(argv)
    rows = merge([json.loads(Path(p).read_text()) for p in a.tables])
    out = Path(a.out)
    out.write_text(json.dumps(rows, sort_keys=True, separators=(",", ":")))
    lines = [f"{len(rows)} results"]
    if a.manifest:
        lines.append("missing: " + json.dumps(S.missing(rows, json.loads(Path(a.manifest).read_text()))))
    agg = A.render(A.summarize(rows))
    rep = I.evaluate(rows)
    out.with_suffix(".independent.json").write_text(json.dumps(rep, indent=1, sort_keys=True))
    out.with_suffix(".aggregate.md").write_text(agg)
    text = chr(10).join(lines + ["", "## pre-registered aggregate", agg, "", "## independent evaluation", I.render(rep)])
    print(text)


if __name__ == "__main__":
    main()
