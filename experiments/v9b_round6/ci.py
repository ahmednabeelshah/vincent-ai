"""Hosted fixture entry. No private flags, weights, artifact, cache or network calls."""
import json
import os
import sys
import time
import unittest
from pathlib import Path

from experiments.v9b_round5.hardware import start
from experiments.v9b_engine.resources import require, memory


def main(mode):
    require(os.getenv("VINCENT_CPU_PROFILE") == "github-public" and
            os.getenv("GITHUB_REF") == "refs/heads/research/round6-adaptive-intelligence",
            "isolated GitHub fixture only")
    begin = time.monotonic()
    host = start()
    print("R6_HOST", json.dumps(host), flush=True)
    if mode == "comparison":
        from .screen import compare
        def guard():
            if time.monotonic()-begin > 360:
                raise TimeoutError("screen budget")
        report = compare(guard)
        print("R6_SCREEN", json.dumps(report, allow_nan=False), flush=True)
    else:
        loader = unittest.defaultTestLoader
        if mode == "contract":
            require(os.environ.get("VINCENT_CPU_KERNEL_TESTS") == "1", "mandatory kernels")
            suite = loader.loadTestsFromNames(["experiments.v9b_programs.test_cpu_tokenizer_contract"])
        elif mode == "regression":
            suite = loader.loadTestsFromNames(["experiments.v9b_r3.private_cpu_parity_test",
                "bridge.checkpoint_custody_test","experiments.v9b_r3.round45_data_boundary_test"] + ["experiments.v9b_round6." + p.stem
                for p in sorted(Path(__file__).parent.glob("test_*.py"))])
        else:
            raise ValueError("invalid suite")
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        require(result.wasSuccessful() and not result.skipped and result.testsRun >= 3, "failed contract")
    print("R6_COST", json.dumps(dict(suite=mode, seconds=time.monotonic()-begin, **memory())))


if __name__ == "__main__":
    main(*sys.argv[1:])
