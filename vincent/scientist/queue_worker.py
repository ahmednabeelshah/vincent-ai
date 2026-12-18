"""Importable multiprocessing worker & spawn concurrency harness for DurableExperimentQueue.

Provides a real importable module entrypoint (`python -m vincent.scientist.queue_worker`)
so Python's `multiprocessing.get_context("spawn")` never attempts to reload `<stdin>`
when invoked from heredoc CI steps. Preserves full three-process concurrency and
stale-worker fencing verification.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

from .orchestrator import DurableExperimentQueue


def worker_claim_and_complete(queue_path_str: str, worker_id: str, out_q: Any) -> None:
    """Separate OS process worker exercising fcntl queue locking and fenced lease tokens."""
    q = DurableExperimentQueue(Path(queue_path_str), max_concurrent_leases=2, lease_timeout_s=30.0)
    claimed: List[Tuple[str, str, int]] = []
    idle_polls = 0
    for _ in range(40):
        item = q.acquire_next_lease(worker_id)
        if item is None:
            idle_polls += 1
            if idle_polls >= 6:
                break
            time.sleep(0.01)
            continue
        idle_polls = 0
        claimed.append((item.job_id, str(item.lease_token), int(item.fence_epoch)))
        time.sleep(0.005)
        q.mark_completed(
            item.job_id,
            lease_token=item.lease_token,
            worker_id=worker_id,
            fence_epoch=item.fence_epoch,
        )
    out_q.put(claimed)


def run_spawn_concurrency_harness(queue_path: Path, n_workers: int = 3) -> Dict[str, Any]:
    """Launch n_workers OS processes via multiprocessing 'spawn' using this importable module."""
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    procs = [
        ctx.Process(target=worker_claim_and_complete, args=(str(queue_path), f"proc_{w}", out_q))
        for w in range(n_workers)
    ]
    for p in procs:
        p.start()
    exit_codes: List[int] = []
    for p in procs:
        p.join(timeout=30)
        exit_codes.append(-1 if p.exitcode is None else int(p.exitcode))
    all_claimed: List[List[Any]] = []
    for _ in range(n_workers):
        try:
            rows = out_q.get(timeout=5)
            all_claimed.extend([list(r) for r in rows])
        except Exception:
            pass
    q = DurableExperimentQueue(queue_path, max_concurrent_leases=2, lease_timeout_s=30.0)
    return {
        "n_workers": n_workers,
        "exit_codes": exit_codes,
        "claimed": all_claimed,
        "summary": q.summary(),
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vincent-scientist-queue-worker")
    parser.add_argument("--queue-path", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args(argv)
    res = run_spawn_concurrency_harness(args.queue_path, n_workers=args.workers)
    args.out_json.write_text(json.dumps(res, sort_keys=True), encoding="utf-8")
    return 0 if all(c == 0 for c in res["exit_codes"]) else 1


if __name__ == "__main__":
    sys.exit(main())
