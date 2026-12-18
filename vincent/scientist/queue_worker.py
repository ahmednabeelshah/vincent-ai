"""Importable OS-process worker entrypoint for DurableExperimentQueue concurrency & fencing.

Can be executed directly as an isolated OS process (`python -m vincent.scientist.queue_worker`)
so multiprocessing/concurrency tests never rely on `<stdin>` spawn entrypoints.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

from .orchestrator import DurableExperimentQueue


def run_worker_drain(
    *,
    queue_path: Path,
    worker_id: str,
    max_concurrent_leases: int = 2,
    lease_timeout_s: float = 30.0,
    max_attempts: int = 24,
    work_sleep_s: float = 0.005,
) -> List[Dict[str, Any]]:
    """Claim and complete dependency-ready jobs using fenced tokens until queue is drained."""
    q = DurableExperimentQueue(
        queue_path,
        max_concurrent_leases=max_concurrent_leases,
        lease_timeout_s=lease_timeout_s,
    )
    claimed: List[Dict[str, Any]] = []
    idle_polls = 0
    for _ in range(max_attempts):
        item = q.acquire_next_lease(worker_id)
        if item is None:
            idle_polls += 1
            if idle_polls >= 4:
                break
            time.sleep(0.01)
            continue
        idle_polls = 0
        if work_sleep_s > 0.0:
            time.sleep(work_sleep_s)
        q.mark_completed(
            item.job_id,
            lease_token=item.lease_token,
            worker_id=worker_id,
            fence_epoch=item.fence_epoch,
        )
        claimed.append(
            {
                "job_id": item.job_id,
                "worker_id": worker_id,
                "lease_token": item.lease_token,
                "fence_epoch": item.fence_epoch,
            }
        )
    return claimed


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="vincent-queue-worker", description="Fenced DurableExperimentQueue worker")
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--worker", type=str, required=True)
    parser.add_argument("--max-leases", type=int, default=2)
    parser.add_argument("--lease-timeout", type=float, default=30.0)
    parser.add_argument("--max-attempts", type=int, default=24)
    parser.add_argument("--sleep", type=float, default=0.005)
    args = parser.parse_args(argv)

    records = run_worker_drain(
        queue_path=args.queue,
        worker_id=args.worker,
        max_concurrent_leases=args.max_leases,
        lease_timeout_s=args.lease_timeout,
        max_attempts=args.max_attempts,
        work_sleep_s=args.sleep,
    )
    print(json.dumps({"worker_id": args.worker, "claimed": records}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
