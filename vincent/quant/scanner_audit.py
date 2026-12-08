"""Read-only audit of Rupaiyya's SCANNER_5M_EVIDENCE payloads."""
import hashlib
import json
import math
from collections import Counter

STEP_MS = 300_000
PARAMS = frozenset(("tbr_long_min", "tbr_short_max", "vol_z_min", "sl_pct",
                    "tp1_pct", "tp2_pct", "ttl_seconds"))
DECISIONS = frozenset(("LONG", "SHORT", "REJECT_VOLUME", "REJECT_TAKER_RATIO", "INVALID_LEVELS"))


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def config_id(params):
    if not isinstance(params, dict) or params.keys() != PARAMS or not all(map(number, params.values())):
        raise ValueError("invalid effective parameters")
    p = params
    if not (0 <= p["tbr_short_max"] < p["tbr_long_min"] <= 1
            and p["vol_z_min"] >= 0 and 0 < p["sl_pct"] < 1
            and 0 < p["tp1_pct"] <= p["tp2_pct"] < 1
            and 0 < p["ttl_seconds"] <= 86400):
        raise ValueError("invalid parameter ranges")
    encoded = json.dumps({k: float(v) for k, v in p.items()}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def audit(records, *, expected_symbols, start_bucket, end_bucket, expected_params):
    """Audit an explicit, inclusive scan-bucket window and a frozen configuration.

    A bucket is the scan's UTC epoch time divided by 300000, not the bar-open bucket.
    Missing evidence is unknown, not a rejection. No results imply execution or P&L.
    """
    symbols = set(expected_symbols)
    if not symbols or not all(isinstance(s, str) and s and s == s.upper() for s in symbols):
        raise ValueError("expected symbols must be explicit uppercase IDs")
    if type(start_bucket) is not int or type(end_bucket) is not int or not 1 <= start_bucket <= end_bucket:
        raise ValueError("invalid inclusive bucket window")
    expected = len(symbols) * (end_bucket - start_bucket + 1)
    if expected > 100_000:
        raise ValueError("window too large")
    target = config_id(expected_params)
    unique, conflicts = {}, set()
    counts = Counter()
    for record in records:
        try:
            bucket = record["bucket"]
            if type(bucket) is not int:
                raise ValueError("invalid bucket")
            if not start_bucket <= bucket <= end_bucket:
                counts["outside_window_records"] += 1
                continue
            if config_id(record["params"]) != target:
                counts["other_config_records"] += 1
                continue
            rows = record["markets"]
            if not isinstance(rows, list):
                raise ValueError("invalid markets")
        except (KeyError, TypeError, ValueError, OverflowError):
            counts["invalid_records"] += 1
            continue
        for row in rows:
            try:
                symbol, bar = row["symbol"], row["bar_open_ms"]
                z, ratio, close, decision = (row[k] for k in ("volume_z", "taker_buy_ratio", "close", "decision"))
                if not isinstance(symbol, str) or type(bar) is not int or bar != (bucket - 1) * STEP_MS:
                    raise ValueError("invalid closed bar")
                if not all(map(number, (z, ratio, close))) or not 0 <= ratio <= 1 or close <= 0 or decision not in DECISIONS:
                    raise ValueError("invalid observation")
                if symbol not in symbols:
                    counts["unexpected_symbol_rows"] += 1
                    continue
            except (KeyError, TypeError, ValueError, OverflowError):
                counts["invalid_rows"] += 1
                continue
            key = (symbol, bar)
            value = (z, ratio, close, decision)
            if key in unique:
                counts["duplicate_rows"] += 1
                if unique[key] != value:
                    conflicts.add(key)
            else:
                unique[key] = value
    accepted = {key: val for key, val in unique.items() if key not in conflicts}
    decisions = Counter(val[-1] for val in accepted.values())
    n = len(accepted)
    qualified = decisions["LONG"] + decisions["SHORT"]
    return {"source": "BINANCE perpetual 5m scanner diagnostics", "config_sha256": target,
            "expected_observations": expected, "accepted_observations": n,
            "missing_or_conflicting": expected - n, "conflicting_observations": len(conflicts),
            "coverage": n / expected, "qualified": qualified,
            "qualification_rate_observed": qualified / n if n else None,
            "decisions": dict(sorted(decisions.items())), "diagnostics": dict(sorted(counts.items())),
            "complete": n == expected and not any(counts[k] for k in
                        ("invalid_rows", "invalid_records", "unexpected_symbol_rows", "other_config_records")),
            "promotion_allowed": False}
