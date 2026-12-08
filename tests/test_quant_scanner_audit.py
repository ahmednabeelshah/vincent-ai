import unittest
from vincent.quant.scanner_audit import audit, config_id, STEP_MS

P = dict(tbr_long_min=.56, tbr_short_max=.44, vol_z_min=1.5,
         sl_pct=.006, tp1_pct=.006, tp2_pct=.012, ttl_seconds=900)


def record(bucket=10, symbol="BTCUSDT", decision="LONG", params=None, **changes):
    row = dict(symbol=symbol, bar_open_ms=(bucket-1)*STEP_MS, volume_z=2.0,
               taker_buy_ratio=.60, close=100., decision=decision)
    row.update(changes)
    return dict(bucket=bucket, params=P if params is None else params, markets=[row])


def run(*rows, **kw):
    args = dict(expected_symbols=["BTCUSDT"], start_bucket=10, end_bucket=10, expected_params=P)
    args.update(kw)
    return audit(rows, **args)


class ScannerAuditTests(unittest.TestCase):
    def test_duplicate_not_double_counted(self):
        out = run(record(), record())
        self.assertEqual(out["qualified"], 1)
        self.assertEqual(out["diagnostics"]["duplicate_rows"], 1)
        self.assertTrue(out["complete"])
        self.assertFalse(out["promotion_allowed"])

    def test_conflict_quarantined(self):
        out = run(record(), record(decision="SHORT"), record())
        self.assertEqual(out["accepted_observations"], 0)
        self.assertEqual(out["conflicting_observations"], 1)
        self.assertIsNone(out["qualification_rate_observed"])

    def test_missing_is_not_rejection(self):
        out = run(record(), end_bucket=11)
        self.assertEqual(out["coverage"], .5)
        self.assertEqual(out["decisions"], {"LONG": 1})
        self.assertFalse(out["complete"])

    def test_wrong_config_and_stale_bar(self):
        out = run(record(params=dict(P, vol_z_min=2)), record(bar_open_ms=0))
        self.assertEqual(out["accepted_observations"], 0)
        self.assertEqual(out["diagnostics"], {"invalid_rows": 1, "other_config_records": 1})

    def test_invalid_numeric_inputs(self):
        for changes in ({"close": float("nan")}, {"volume_z": True}, {"taker_buy_ratio": 1.1}, {"decision": []}):
            with self.subTest(changes=changes):
                self.assertEqual(run(record(**changes))["diagnostics"]["invalid_rows"], 1)

    def test_config_canonical(self):
        self.assertEqual(config_id(P), config_id(dict(P, ttl_seconds=900.0)))
        with self.assertRaises(ValueError):
            config_id(dict(P, ttl_seconds=True))

    def test_unknown_market_and_outside_window(self):
        out = run(record(symbol="ETHUSDT"), record(bucket=11))
        self.assertEqual(out["accepted_observations"], 0)
        self.assertEqual(out["diagnostics"], {"outside_window_records": 1, "unexpected_symbol_rows": 1})
