"""Plumbing smoke for the stage-2 pipeline at toy sizes (base, mine, arms, backtrack, summary).

    python -m vincent.unified.stage2_smoke <workdir> [seed]

The model is a few dozen steps old, so the numbers are meaningless and the summary says so. Its only purpose is to prove that a
clean checkout with the pinned native source reproduces the full code path that the real stage-2 results came from.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from . import stage2 as S

ARMS = ("control", "frontier", "fail_cell_fresh")


def shrink() -> None:
    S.BASE_CFG = dict(S.BASE_CFG, steps=30, n_train=200)
    S.STAGE_STEPS, S.POOL_N, S.CELL_POOL, S.DEV_N, S.TEST_N = 10, 40, 20, 16, 24


def run(workdir: str, seed: int = 0) -> dict:
    shrink()
    d = Path(workdir)
    d.mkdir(parents=True, exist_ok=True)
    S.cmd_base(seed, str(d))
    S.cmd_mine(seed, str(d))
    arms = {}
    for arm in ARMS:
        out = d / f"arm_{arm}_s{seed}.json"
        S.cmd_arm(seed, arm, str(d), str(out))
        res = json.loads(out.read_text())
        arms[arm] = {"test_em": res["test"]["em"], "verified_pass_at_4": res["verified_pass_at_4"]}
    bt = d / f"backtrack_s{seed}.json"
    S.cmd_backtrack(seed, str(d), str(bt))
    summary = {"smoke": True, "evidence": False, "seed": seed, "arms": arms, "backtrack_keys": sorted(json.loads(bt.read_text()))}
    (d / "smoke_summary.json").write_text(json.dumps(summary, sort_keys=True) + "\n")
    return summary


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0), sort_keys=True))
