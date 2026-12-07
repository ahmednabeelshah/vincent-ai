"""OPERATOR-ONLY: mint a human approval token for one signed PromotionEvidence file.

Run by a human who has read the evidence. Needs VINCENT_PROMOTION_APPROVAL_KEY in the operator's own shell (never in the
agent's environment or a repo file) and the explicit --i-have-reviewed-this-evidence flag. Vincent's agent, improvement
engine and rollout controller never call this; they only verify tokens.

  python scripts/approve_promotion.py --evidence ev.json --approver "Jane Doe" --i-have-reviewed-this-evidence > approval.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vincent.improve.promotion import APPROVAL_ENV, PromotionEvidence, mint_approval_token  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--evidence", type=Path, required=True)
    ap.add_argument("--approver", required=True)
    ap.add_argument("--ttl-hours", type=float, default=4.0)
    ap.add_argument("--i-have-reviewed-this-evidence", action="store_true", dest="reviewed")
    a = ap.parse_args()
    if not a.reviewed:
        ap.error("refusing: pass --i-have-reviewed-this-evidence after reading the evidence")
    if not sys.stdin.isatty() and os.environ.get("VINCENT_APPROVE_NONINTERACTIVE") != "1":
        ap.error("refusing: run interactively (or set VINCENT_APPROVE_NONINTERACTIVE=1 yourself)")
    ev = PromotionEvidence.from_json(json.loads(a.evidence.read_text()))
    print(f"candidate={ev.candidate} base={ev.base} seeds={sorted(ev.per_seed.get('candidate', {}))} digest={ev.digest()}", file=sys.stderr)
    tok = mint_approval_token(ev.digest(), a.approver, os.environ.get(APPROVAL_ENV, "").encode(), a.ttl_hours * 3600)
    print(json.dumps(asdict(tok), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
