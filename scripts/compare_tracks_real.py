"""Build Vincent's historical / shadow / paper comparison for Rupaiyya's composite_shadow_v1 family from the md5-pinned,
read-only exports in data/rupaiyya_real/. Writes data/rupaiyya_real/track_comparison_<date>.json. CPU only."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vincent.quant.supervision import comparison as C  # noqa: E402
from vincent.quant.supervision.ingest import parse_lines  # noqa: E402

DATA = ROOT / "data" / "rupaiyya_real"


def load_shadow():
    blob = (DATA / "composite_shadow_h1_20261209.txt").read_text()
    m = json.loads((DATA / "composite_shadow_h1_20261209.manifest.json").read_text())
    if hashlib.md5(blob.encode()).hexdigest() != m["md5"] or len(blob.split("\n")) != m["n"]:
        raise SystemExit("shadow export does not match its manifest")
    rows = []
    for line in blob.split("\n"):
        did, side, venues, net, paper = line.split("|")
        rows.append({"id": did, "bar": int(did.split("_")[3]), "side": side, "venues": int(venues),
                     "net": float(net), "paper_pct": float(paper) if paper else None})
    rows.sort(key=lambda r: (r["bar"], r["id"]))
    return rows


def load_paper():
    blob = (DATA / "paper_export_20261209.txt").read_text()
    m = json.loads((DATA / "paper_export_20261209.manifest.json").read_text())
    if hashlib.md5(blob.encode()).hexdigest() != m["md5"]:
        raise SystemExit("paper export does not match its manifest")
    rows = [r for r in parse_lines(blob) if r.get("net_return_pct") not in (None, "")]
    rows.sort(key=lambda r: (int(r["closed_ms"]), r["signal_id"]))
    return rows


def build():
    shadow = load_shadow()
    paper = load_paper()
    sh = C.Track("composite_shadow_h1", "shadow", values=[r["net"] for r in shadow], clusters=[r["bar"] for r in shadow],
                 window=(shadow[0]["bar"], shadow[-1]["bar"]), funding_included=False,
                 source="paper_composite_outcome_batches: candidate side, 1h, venue-averaged, Rupaiyya cost model",
                 notes=["counterfactual next-open to 1h close; not a tradeable fill",
                        "decisions sharing a bar are clustered (market-wide moves)"])
    sh_traded = [r for r in shadow if r["paper_pct"] is not None]
    sht = C.Track("composite_shadow_h1_traded_subset", "shadow", values=[r["net"] for r in sh_traded],
                  clusters=[r["bar"] for r in sh_traded], funding_included=False,
                  source="same, restricted to decisions that became filled paper trades")
    pp = C.Track("paper_ledger", "paper", values=[float(r["net_return_pct"]) / 100 for r in paper],
                 clusters=[int(r["signal_id"].split("_")[3]) if r["signal_id"].startswith("composite_shadow_v1_") else r["signal_id"]
                           for r in paper],
                 window=(int(paper[0]["closed_ms"]) // 1000, int(paper[-1]["closed_ms"]) // 1000),
                 cost_round_trip=0.0021, funding_included=False,
                 source="rupaiyya_paper_outcomes via md5-pinned export (232 closed)",
                 notes=["simulated fills (first fresh quote), TP/SL/expiry exits; see RUPAIYYA_FIX_HANDOFF D1/D2"])
    pair = C.paired("paper_minus_shadow_same_decision", [r["net"] for r in sh_traded],
                    [r["paper_pct"] / 100 for r in sh_traded], clusters=[r["bar"] for r in sh_traded])
    pair["n_pairs"] = len(sh_traded)
    pair["interpretation"] = ("execution gap for identical decisions: paper realised return minus the 1h counterfactual "
                              "of the same decision (different exit rules, so a gap is expected; its sign and size are the finding)")
    evidence = {("composite_shadow_h1", "paper_ledger"): {
        "out_of_plan": {"share": 111 / 232, "mean_outside": -0.43, "mean_inside": -0.20, "unit": "R"},
        "publication_delay_s": 1946.0,
        "funding": {"from": False, "to": False},
        "windows": {"from": [shadow[0]["bar"], shadow[-1]["bar"]],
                    "to": [int(paper[0]["closed_ms"]) // 1000, int(paper[-1]["closed_ms"]) // 1000]},
    }}
    rep = C.run([sh, sht, pp], pairs=[pair], evidence=evidence, as_of="2026-12-09T06:10:00Z")
    rep["historical_stage"] = ("ABSENT: no historical backtest artifact for composite_shadow_v1 exists in Rupaiyya at 5cf084a "
                               "(searched research/ and databricks/); the family went to shadow and paper without one")
    rep["drift"] = {t.name: C.drift(t) for t in (sh, pp)}
    return rep


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", help="append one JSON line per run to this file (continuous comparison)")
    args = ap.parse_args()
    rep = build()
    if args.history:
        with open(args.history, "a", encoding="utf-8") as fh:
            fh.write(C.history_line(rep))
    out = DATA / "track_comparison_20261209.json"
    out.write_text(json.dumps(rep, indent=1, default=float) + "\n")
    for k, s in rep["tracks"].items():
        print(f"{k:38s} n={s['n']:5d} mean={s['mean']*1e4:+8.2f}bps ci=[{s['ci'][0]*1e4:+.2f},{s['ci'][1]*1e4:+.2f}] "
              f"n_eff={s['n_eff']:.1f} {s['verdict']}")
    p = rep["paired"][0]
    print(f"paired n={p['n']} mean={p['mean']*1e4:+.2f}bps ci=[{p['ci'][0]*1e4:+.2f},{p['ci'][1]*1e4:+.2f}] {p['status']}")
    for c in rep["comparisons"]:
        print(c["from"], "->", c["to"], c["status"], None if c["diff_mean"] is None else round(c["diff_mean"] * 1e4, 2))
    print({k: (v["status"], v.get("deteriorating")) for k, v in rep["drift"].items()})


if __name__ == "__main__":
    main()
