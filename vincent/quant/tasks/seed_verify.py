"""Re-verify the 30 Rupaiyya seed draft rows against the pinned source (read-only, offline).

    python -m vincent.quant.tasks.seed_verify --out data/quant/rupaiyya_seed_v1/verification_v1.json

For each GitHub-sourced row: the row's ``blob_sha`` must be the pinned blob, the blob must exist in the local
clone, and every listed claim (a regex over the blob text, or an ordering of two regexes) must hold. Databricks
rows cite mutable export paths that this workstream may not fetch (no Databricks calls): they are recorded as
``not_checkable_offline``. The verifier never edits the draft rows, never sets ``trainable`` and never approves
anything: source consistency is necessary, not sufficient (rights review and human answer review remain).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List

from . import rupaiyya_ref

ROOT = Path(__file__).resolve().parents[3]
SEED_DIR = ROOT / "data" / "quant" / "rupaiyya_seed_v1"
SEED_FILES = ("draft.jsonl", "databricks_extension.jsonl")

# row id -> [(claim, pattern)] or [(claim, (pattern_before, pattern_after))]
CLAIMS: Dict[str, List[Any]] = {
    "rupaiyya-seed-001": [
        ("exactly 24 rows required", r"len\(rows\) != 24"),
        ("only finalized bars (open + 5m <= now)", r"int\(k\[0\]\) \+ STEP_MS <= now_ms"),
        ("window ends at the immediately preceding closed bucket", r"expected = \(now_ms // STEP_MS - 1\) \* STEP_MS"),
        ("contiguous bucket sequence", r"expected - \(23-i\)\*STEP_MS"),
        ("finite close/volume/taker, close > 0, 0 <= taker <= volume",
         r"not all\(map\(math\.isfinite, \(close, volume, taker\)\)\) or close <= 0 or not 0 <= taker <= volume"),
        ("close timestamp = open + 5m - 1", r"int\(k\[6\]\) != int\(k\[0\]\) \+ STEP_MS - 1"),
    ],
    "rupaiyya-seed-002": [
        ("default vol_z_min 1.5", r'"vol_z_min":\s*1\.5\b'),
        ("default tbr_long_min 0.56", r'"tbr_long_min":\s*0\.56\b'),
        ("default tbr_short_max 0.44", r'"tbr_short_max":\s*0\.44\b'),
        ("z below minimum rejects volume", r'if vol_z < params\["vol_z_min"\]:\s*\n\s*row\["decision"\] = "REJECT_VOLUME"'),
        ("ratio >= long min is LONG", r'if tbr >= params\["tbr_long_min"\]:\s*\n\s*side = "LONG"'),
        ("ratio <= short max is SHORT", r'elif tbr <= params\["tbr_short_max"\]:\s*\n\s*side = "SHORT"'),
        ("otherwise taker ratio rejected", r'row\["decision"\] = "REJECT_TAKER_RATIO"'),
        ("valid levels required", r'row\["decision"\] = "INVALID_LEVELS"'),
        ("volume checked before ratio", (r"if vol_z < params", r"if tbr >= params")),
    ],
    "rupaiyya-seed-003": [
        ("publish defaults to False", r"def scan_5m_signals\(params: dict, publish=False"),
        ("diagnostic mode continues after recording the side", r'row\["decision"\] = side\s*\n\s*stats\["qualified"\] \+= 1\s*\n\s*if not publish:\s*\n\s*continue'),
        ("live gate from SCALP_5M_LIVE", r'live = os\.environ\.get\("SCALP_5M_LIVE", ""\)\.strip\(\)\.lower\(\) == "true"'),
        ("publish follows the live gate", r"scan_5m_signals\(params, publish=live\)"),
    ],
    "rupaiyya-seed-004": [
        ("bucket re-checked before publishing", r"if int\(time\.time\(\)\*1000\)//STEP_MS != bucket:"),
        ("delayed publication refused", r'raise RuntimeError\("5m scan exceeded closed-bar publication window"\)'),
        ("check precedes the write", (r"if int\(time\.time\(\)\*1000\)//STEP_MS != bucket:", r"store\.write_signal\(sig_id, payload, merge=True\)")),
    ],
    "rupaiyya-seed-005": [
        ("Supabase readback", r'stored = store\.sb\.read\("signals", sig_id\)'),
        ("ID and OPEN status must match", r'stored\.get\("signal_id"\) != sig_id or stored\.get\("global_status"\) != "OPEN"'),
        ("readback precedes notifications", (r'stored = store\.sb\.read\("signals", sig_id\)', r"push_fcm_signal\(sig_id,sym,side")),
        ("readback precedes Telegram", (r'stored = store\.sb\.read\("signals", sig_id\)', r'send_telegram\(f"')),
    ],
    "rupaiyya-seed-006": [
        ("bars closing at/after now are skipped", r"if int\(k\[6\]\) >= now:\s*\n\s*continue"),
        ("finite OHLCV required", r"if not all\(math\.isfinite\(x\) for x in \(o,h,l,c,v\)\)"),
        ("positive low, open/close within range, volume >= 0", r"0<l<=min\(o,c\)<=max\(o,c\)<=h and v>=0"),
    ],
    "rupaiyya-seed-007": [
        ("720 BTC bars and 721 symbol bars", r"len\(btc_bars\)<720 or len\(bars\)<721"),
        ("BTC close above 168h and 720h means",
         r"btc_c<=statistics\.mean\(x\['c'\] for x in btc_bars\[-168:\]\) or btc_c<=statistics\.mean\(x\['c'\] for x in btc_bars\[-720:\]\)"),
        ("close above previous 720-bar max high", r"h720=max\(x\['h'\] for x in bars\[-721:-1\]\)"),
        ("entry at close, 15% risk", r"entry=b\['c'\]; risk=entry\*0\.15"),
    ],
    "rupaiyya-seed-008": [
        ("fewer than 528 bars returns (0, False)", r"if n < 528:\s*\n\s*return 0\.0, False"),
        ("168 one-hour returns", r"w_r1 = r1\[-168:\]"),
        ("168 24-hour returns", r"for k in range\(n - 168, n\)"),
        ("VR = var24 / (24 var1)", r"vr24 = var24 / \(24\.0 \* \(var1 \+ 1e-12\)\)"),
        ("24h Amihud vs twice the rolling 336h median",
         r"med_amihud24 = statistics\.median\(amihud24_series\[-336:\]\)\s*\n\s*liq_healthy = curr_amihud24 < \(med_amihud24 \* 2\.0"),
    ],
    "rupaiyya-seed-009": [
        ("Supabase write first", r'self\.sb\.write\("signals", signal_id, payload, merge\)'),
        ("returns without Firestore when absent", r"if self\.fs is None:\s*\n\s*return\n"),
        ("write precedes the early return", (r'self\.sb\.write\("signals", signal_id, payload, merge\)', r"if self\.fs is None:\s*\n\s*return\n")),
    ],
    "rupaiyya-seed-010": [
        ("fs_pending set when mirroring is configured", r'if self\.fs is not None:\s*\n\s*payload\["fs_pending"\] = True'),
        ("successful mirror clears the flag", r'if ok:\s*\n\s*self\.sb\.write\("signals", signal_id, \{"fs_pending": False\}, True\)'),
    ],
    "rupaiyya-seed-011": [
        ("quote for the plan symbol with FUTURES type", r'quote = quotes\.get\(plan\["symbol"\]\)\s*\n\s*if not quote or quote\.get\("market_type"\) != "FUTURES"'),
        ("positive finite price", r"not math\.isfinite\(price\) or price <= 0"),
        ("non-future and fresh timestamp", r"not 0 <= now_ms - at <= MAX_QUOTE_AGE_MS"),
        ("at least three distinct venues", r"len\(set\(venues\)\) < 3"),
    ],
    "rupaiyya-seed-012": [
        ("expiry checked before entry", (r'if now_ms >= expiry_ms:\s*\n\s*store\.record\(position, "expired"', r'store\.record\(position, "entry"')),
        ("first quote after the arm event", r'quote\["received_at"\] > int\(datetime\.fromisoformat\(events\["armed"\]\["event_at"\]'),
        ("paper fill assumption recorded", r'"fill_assumption": "FIRST_FRESH_OBSERVED_QUOTE"'),
    ],
    "rupaiyya-seed-013": [
        ("TP1 closes half", r"remaining = 0\.5 if tp1_price is not None else 1\.0"),
        ("entry and weighted exit costs subtracted", r"cost = ENTRY_COST \+ EXIT_COST \* \("),
        ("R uses planned entry-to-stop risk", r'risk = abs\(float\(plan\["entry"\]\) - float\(plan\["sl"\]\)\) / float\(plan\["entry"\]\)'),
    ],
    "rupaiyya-seed-014": [
        ("open position requires a quote", r'if not quote:\s*\n\s*return "waiting_for_quote"'),
        ("quote must be newer than previous events", r'if at <= previous:\s*\n\s*return "waiting_for_new_quote"'),
        ("expiry close only if no price exit", r'if event is None and now_ms >= expiry_ms:\s*\n\s*event = "close"'),
        ("freshness checks precede expiry close", (r'if at <= previous:', r"if event is None and now_ms >= expiry_ms:")),
    ],
    "rupaiyya-seed-015": [
        ("cron minutes 2,7,...,57", r'cron: "2,7,12,17,22,27,32,37,42,47,52,57 \* \* \* \*"'),
        ("runs scanner_5m.py", r"run: python scanner_5m\.py"),
        ("SCALP_5M_LIVE from repository variable", r"SCALP_5M_LIVE: \$\{\{ vars\.SCALP_5M_LIVE \}\}"),
    ],
    "rupaiyya-seed-016": [
        ("cron minute 2 hourly", r"cron: '2 \* \* \* \*'"),
        ("push or dispatch dry_run selects DRY_RUN",
         r"DRY_RUN: \$\{\{ github\.event_name == 'push' \|\| \(github\.event_name == 'workflow_dispatch' && inputs\.dry_run\) \}\}"),
        ("compiles the scanner", r"python -m py_compile scanner_1h\.py"),
        ("dry-run vs normal execution", r"python scanner_1h\.py --dry-run"),
    ],
}

RESIDUAL = ("Rights/licence review, human answer review and wording of interpretive caveats are not mechanically "
            "verified; source consistency at the pinned blob does not prove current production behaviour.")


def _check(text: str, claim: Any) -> bool:
    if isinstance(claim, tuple):
        a = re.search(claim[0], text)
        b = re.search(claim[1], text[a.end():]) if a else None
        return bool(a and b)
    return bool(re.search(claim, text))


def verify_rows(seed_dir: Path = SEED_DIR) -> Dict[str, Any]:
    avail = rupaiyya_ref.available()
    rows_out, counts = [], {}
    blobs: Dict[str, str] = {}
    for fname in SEED_FILES:
        for line in (seed_dir / fname).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            prov = row.get("provenance", {})
            rec: Dict[str, Any] = {"id": row["id"], "file": fname, "row_sha256": hashlib.sha256(line.encode()).hexdigest(),
                                   "provenance": prov, "trainable": row.get("trainable"), "review_status": row.get("review_status"),
                                   "human_review_required": True, "approved": False}
            if prov.get("kind") != "github":
                rec["status"] = "not_checkable_offline"
                rec["reason"] = "cites a mutable Databricks export path; no Databricks access in this workstream"
            else:
                path = prov["path"]
                pinned = rupaiyya_ref.PINNED.get(path)
                rec["pinned_blob_sha"] = pinned
                rec["blob_matches_pin"] = pinned == prov.get("blob_sha")
                claims = CLAIMS.get(row["id"], [])
                if not avail or pinned is None:
                    rec["status"] = "not_checkable_offline"
                    rec["reason"] = "pinned Rupaiyya clone unavailable" if not avail else "file not pinned"
                elif not claims:
                    rec["status"] = "no_claims_defined"
                else:
                    text = blobs.setdefault(path, rupaiyya_ref.blob_text(path))
                    rec["claims"] = [{"claim": c, "holds": _check(text, pat)} for c, pat in claims]
                    ok = rec["blob_matches_pin"] and all(c["holds"] for c in rec["claims"])
                    rec["status"] = "source_consistent" if ok else "contradicted_or_changed"
                rec["residual_unverified"] = RESIDUAL
            counts[rec["status"]] = counts.get(rec["status"], 0) + 1
            if row.get("trainable") is not False:
                raise ValueError(f"{row['id']}: seed rows must stay trainable:false")
            rows_out.append(rec)
    return {"seed": "rupaiyya_seed_v1", "verifier": "vincent.quant.tasks.seed_verify", "repository": rupaiyya_ref.REPOSITORY,
            "commit": rupaiyya_ref.COMMIT, "clone_available": avail, "rows": rows_out, "counts": counts,
            "approved_rows": 0, "trainable_rows": 0,
            "policy": "Verification status is evidence for a human reviewer, not approval. No row is approved or trainable."}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(SEED_DIR / "verification_v1.json"))
    a = ap.parse_args(argv)
    rep = verify_rows()
    Path(a.out).write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(rep["counts"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
