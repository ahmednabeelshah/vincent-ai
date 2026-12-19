"""Public, bounded matched optimizer pressure test. Independent process per arm."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time


def run(arm):
    from experiments.v9b_engine.resources import enter, memory
    admission = enter(threads=4)
    import torch
    from experiments.v9b_engine.workload import tensors, digest
    from experiments.vincent_b.stream import GradientSpool
    from experiments.vincent_b.block_adam import BlockAdam
    from .engine import StreamAdam, Resident
    sizes = [8*1024**2+13, 2*1024**2+7, 65539] + [4097]*32
    rng = torch.Generator().manual_seed(11235)
    model = torch.nn.ParameterList([torch.nn.Parameter(torch.randn(n, generator=rng)) for n in sizes])
    records = []
    with tempfile.TemporaryDirectory() as d:
        spool = None
        opt = (BlockAdam(model, scratch=d) if arm == "block" else
               StreamAdam(model, d, chunk=1048576))
        try:
            for i in range(4):
                t0 = time.perf_counter()
                if arm == "resident":
                    spool = Resident(dict(model.named_parameters()), 64 << 20)
                elif spool is None:
                    spool = GradientSpool(model, d)
                with spool.capture():
                    loss = sum(p.square().mean() + (i+1)*p[::5].mean() for p in model)
                    loss.backward()
                t1 = time.perf_counter()
                r = opt.step_spooled(spool) if arm == "block" else opt.apply(spool)
                if arm == "resident":
                    spool.close()
                t2 = time.perf_counter()
                proof = digest([float(loss.detach()), spool.hashes, r, tensors(opt.params.items()),
                                tensors(opt.items()), opt.count])
                records.append(dict(capture=t1-t0, optimizer=t2-t1, proof=proof))
        finally:
            spool.close()
            opt.close()
    return dict(arm=arm, records=records, memory=memory(), admission=admission,
                elements=sum(sizes), scratch_bytes=(8 if arm=="resident" else 12)*sum(sizes))


if __name__ == "__main__":
    import subprocess
    import statistics
    if len(sys.argv) > 1:
        arm = sys.argv[1]
        assert arm in ("block", "stream", "resident")
        print(json.dumps(run(arm)))
    else:
        order = ["block", "stream", "resident"]
        results = []
        for arm in order+order[::-1]:
            data = subprocess.check_output([sys.executable, "-m", __spec__.name, arm], timeout=90)
            row = json.loads(data)
            results.append(row)
            print("U_ARM", json.dumps(row), flush=True)
        assert len({tuple(r["proof"] for r in a["records"]) for a in results}) == 1
        summary = {}
        for arm in order:
            rows = [a for a in results if a["arm"] == arm]
            summary[arm] = dict(
                median_optimizer_s=statistics.median(r["optimizer"] for a in rows for r in a["records"]),
                median_step_s=statistics.median(r["optimizer"]+r["capture"] for a in rows for r in a["records"]),
                max_peak_rss=max(a["memory"]["peak_rss"] for a in rows))
        print("U_RESULT", json.dumps(dict(exact=True, arms=summary, sha=os.environ["GITHUB_SHA"])))
