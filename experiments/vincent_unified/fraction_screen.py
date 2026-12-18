"""Check the full inventory's resident fraction with synthetic native layers."""
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time


def run(partial):
    from experiments.v9b_engine.resources import enter, memory
    admission = enter(threads=2)
    from experiments.v9b_engine.workload import digest, fixture, stress
    from .engine import Unified
    from .test_engine import state

    model, inventory = fixture(.10, 181243)
    rows = []
    with tempfile.TemporaryDirectory() as d:
        engine = Unified(model, d, chunk=262144)
        try:
            engine.switch("full")
            size = sum(p.nbytes for p in engine.active.values())
            cap = ((size * (512 << 20) // 2469705772) // 4)*4 if partial else 0
            for i in range(4):
                x, y = stress(2, 32, 181251+i)
                cpu, start = time.process_time(), time.perf_counter()
                r = engine.update(lambda m: m(x, labels=y)["loss"],
                                  gradient_ram_bytes=cap, partial=partial)
                wall, cpu = time.perf_counter()-start, time.process_time()-cpu
                assert r["storage"] == ("TieredSpool" if partial else "GradientSpool")
                assert r["gradient_bytes"] == size
                proof = digest([r["loss"], r["raw"], r["update"], state(engine.opt)])
                rows.append(dict(wall=wall, cpu=cpu, capture=r["backward_including_forward_s"],
                                 optimizer=r["optimizer_s"], proof=proof))
            return dict(partial=partial, admission=admission, rows=rows, memory=memory(),
                        peers=inventory["peers"], blocks=inventory["blocks"],
                        tensors=len(engine.active), gradient=size, prefix=cap,
                        expected_gradient_file=size-cap, moment_file=os.fstat(engine.opt.file.fileno()).st_size)
        finally:
            engine.close()


def paired():
    arms = []
    for flag in ("0", "1", "1", "0"):
        start = time.perf_counter()
        data = subprocess.check_output([sys.executable, "-m", __spec__.name, flag], timeout=90)
        arm = json.loads(data)
        arm["process_wall"] = time.perf_counter()-start
        arms.append(arm)
        print("FRACTION_ARM", json.dumps(arm), flush=True)
    assert len({tuple(row["proof"] for row in arm["rows"]) for arm in arms}) == 1
    times = [statistics.median(row["wall"] for row in arm["rows"]) for arm in arms]
    savings = [1-times[1]/times[0], 1-times[2]/times[3]]
    print("FRACTION_RESULT", json.dumps(dict(sha=os.environ["GITHUB_SHA"], exact=True,
          medians=times, savings=savings, timing_gate=min(savings) >= .10)))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        paired()
    else:
        assert sys.argv[1] in ("0", "1")
        print(json.dumps(run(sys.argv[1] == "1")))
