"""Convert a fresh Vincent supervision report to a private Cloudflare advisory payload.

No network, credentials or writes to Rupaiyya. The output is a new mode-0600 file.
Run on the trusted machine that produced the report; do not commit output.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vincent.quant.supervision.contract import build_payload, respond
from vincent.quant.supervision.contract_schema import REPORT_SCHEMA, validate
from vincent.quant.supervision.app_api import _check_body, JSON_TYPE, MAX_REPORT_BYTES, MAX_PAYLOAD_BYTES

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        with args.report.open("rb") as handle:
            raw = handle.read(MAX_REPORT_BYTES + 1)
        if len(raw) > MAX_REPORT_BYTES:
            raise ValueError("input exceeds report size limit")
        report = json.loads(raw)
        if validate(report, REPORT_SCHEMA, limit=1):
            raise ValueError("report schema invalid")
        now = int(time.time() * 1000)
        payload = build_payload(report, generated_at_ms=now)
        age = now - payload["meta"]["as_of_ms"]
        if not 0 <= age <= 900_000:
            raise ValueError("a fresh, non-future snapshot is required")
        result = respond(payload, now)
        if result["status"] != 200:
            raise ValueError("report not publishable")
        data = _check_body(result["body"], JSON_TYPE)
        if len(data) > MAX_PAYLOAD_BYTES:
            raise ValueError("payload too large")
        # Exclusive creation: no overwrite, no symlink following, private mode.
        fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        print("Validated advisory payload written; no network operation performed.")
        return 0
    except Exception:
        print("Advisory preparation failed; check report freshness, schema and output path.", file=sys.stderr)
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
