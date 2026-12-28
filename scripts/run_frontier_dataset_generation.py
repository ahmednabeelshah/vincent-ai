"""CLI runner for resumable frontier dataset generation, auditing, and verification."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vincent.datafactory.frontier_pipeline import (
    BATCH_SIZE,
    DEFAULT_AUTONOMOUS_CODING_5H_ALLOC,
    DEFAULT_AUTONOMOUS_CODING_DAILY_ALLOC,
    DEFAULT_START_BATCH,
    FRONTIER_DOMAINS,
    TARGET_TOTAL_EXAMPLES,
    FrontierDatasetPipeline,
    audit_frontier_directory,
    generate_deepseek_frontier_examples,
)
from vincent.external_coding.quota import DailyTokenLedger


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit-dir", type=Path, default=None, help="Audit existing batch_*.jsonl directory")
    p.add_argument("--out-dir", type=Path, default=Path("data/frontier"))
    p.add_argument("--seed-from", type=Path, default=None, help="Optional existing batch dir to seed dedupe index")
    p.add_argument("--start-batch", type=int, default=DEFAULT_START_BATCH)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--count", type=int, default=500, help="Target examples to generate this run")
    p.add_argument("--target-total", type=int, default=TARGET_TOTAL_EXAMPLES)
    p.add_argument("--quota-state-dir", type=Path, default=None)
    p.add_argument("--autonomous-coding-daily-alloc", type=int, default=DEFAULT_AUTONOMOUS_CODING_DAILY_ALLOC)
    p.add_argument("--autonomous-coding-5h-alloc", type=int, default=DEFAULT_AUTONOMOUS_CODING_5H_ALLOC)
    p.add_argument("--require-confirmed-surplus", action="store_true", default=False)
    p.add_argument("--allow-unconfirmed-surplus", dest="require_confirmed_surplus", action="store_false")
    p.add_argument("--use-deepseek", action="store_true", default=False)
    p.add_argument("--allow-local-fallback", action="store_true", default=False)
    p.add_argument("--receipt-out", type=Path, default=None)
    a = p.parse_args()
    if getattr(a,"use_deepseek",False) and getattr(a,"allow_local_fallback",False):
        print(json.dumps({"status":"FAIL_CLOSED","reason":"local fallback forbidden with --use-deepseek"})); return 2

    if a.audit_dir is not None:
        report = audit_frontier_directory(a.audit_dir)
        text = json.dumps(report, indent=2, sort_keys=True)
        if a.receipt_out:
            a.receipt_out.parent.mkdir(parents=True, exist_ok=True)
            a.receipt_out.write_text(text + "\n", encoding="utf-8")
        print(text)
        return

    pipeline = FrontierDatasetPipeline(
        a.out_dir,
        start_batch=a.start_batch,
        batch_size=a.batch_size,
        target_total=a.target_total,
    )
    try:
        seeded = 0
        if a.seed_from is not None and a.seed_from.exists():
            seeded = pipeline.dedupe.seed_from_jsonl_dir(a.seed_from)

        ledger = DailyTokenLedger(a.quota_state_dir) if a.quota_state_dir else None
        deepseek_receipts: List[Dict[str, Any]] = []
        accepted_total = 0
        rejected_total = 0
        batches_finalized: List[str] = []

        if a.use_deepseek and os.environ.get("INFERAFT_API_KEY"):
            per_domain = max(1, min(16, a.count // len(FRONTIER_DOMAINS) or 1))
            for dom in FRONTIER_DOMAINS:
                examples, ds_meta = generate_deepseek_frontier_examples(
                    domain=dom,
                    count=per_domain,
                    quota_ledger=ledger,
                    autonomous_coding_daily_alloc=a.autonomous_coding_daily_alloc,
                    autonomous_coding_5h_alloc=a.autonomous_coding_5h_alloc,
                    require_provider_telemetry=a.require_confirmed_surplus,
                )
                deepseek_receipts.append({"domain": dom, **ds_meta})
                if examples:
                    res = pipeline.ingest_candidates(examples)
                    accepted_total += res["accepted"]
                    rejected_total += res["rejected"]
                    batches_finalized.extend(res["batches_finalized"])
                if ds_meta.get("status") in ("skipped_quota_reserve", "skipped_unconfirmed_surplus", "skipped_billing_blocked"):
                    break

        remaining_needed = max(0, int(a.count) - accepted_total)
        local_res = None
        if remaining_needed > 0 and a.allow_local_fallback:
            local_res = pipeline.generate_local_batch(remaining_needed)
            accepted_total += local_res["accepted"]
            rejected_total += local_res["rejected"]
            batches_finalized.extend(local_res["batches_finalized"])

        receipt = {
            "schema": "vincent-frontier-dataset-run-v2",
            "out_dir": str(a.out_dir),
            "seeded_existing_prompts": seeded,
            "accepted_this_run": accepted_total,
            "rejected_this_run": rejected_total,
            "batches_finalized": batches_finalized,
            "state": pipeline.state,
            "deepseek_receipts": deepseek_receipts,
            "quota_snapshot": ledger.snapshot() if ledger is not None else None,
        }
        text = json.dumps(receipt, indent=2, sort_keys=True)
        if a.receipt_out:
            a.receipt_out.parent.mkdir(parents=True, exist_ok=True)
            a.receipt_out.write_text(text + "\n", encoding="utf-8")
        print(text)
    finally:
        pipeline.close()


if __name__ == "__main__":
    raise SystemExit(main())
