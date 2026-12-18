"""Matched budget sweep with fresh processes and reversed order."""
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

BUDGETS = (0, (12 << 20)+4, (36 << 20)+4)


def run(budget):
    from experiments.v9b_engine.resources import enter, memory
    admission = enter(threads=4)
    import torch
    from experiments.v9b_engine.workload import digest
    from experiments.vincent_b.stream import GradientSpool
    from .engine import StreamAdam
    from .tiered import TieredSpool
    from .test_engine import state

    sizes = [10*1024**2+11, 2*1024**2+19] + [4103]*16
    rng = torch.Generator().manual_seed(181221)
    model = torch.nn.ParameterList([torch.nn.Parameter(torch.randn(n, generator=rng)) for n in sizes])
    records = []
    with tempfile.TemporaryDirectory() as d:
        opt = StreamAdam(model, d, chunk=1048576)
        try:
            for i in range(4):
                cpu = time.process_time()
                start = time.perf_counter()
                spool = TieredSpool(model, d, budget) if budget else GradientSpool(model, d)
                try:
                    with spool.capture():
                        loss = sum(p.square().mean() + (i+1)*p[::7].mean() for p in model)
                        loss.backward()
                    capture = time.perf_counter()-start
                    result = opt.apply(spool)
                    disk = os.fstat(spool.file.fileno()).st_size
                    assert disk == 4*sum(sizes)-budget
                finally:
                    spool.close()
                elapsed = time.perf_counter()-start
                cpu = time.process_time()-cpu
                proof = digest([float(loss.detach()), spool.hashes, result, state(opt)])
                records.append(dict(capture=capture, wall=elapsed, cpu=cpu, proof=proof))
        finally:
            opt.close()
    return dict(budget=budget, gradient_scratch=disk, moment_scratch=opt.max_state,
                elements=sum(sizes), records=records, memory=memory(), admission=admission)


def compare():
    rows = []
    for b in BUDGETS+BUDGETS[::-1]:
        start = time.perf_counter()
        data = subprocess.check_output([sys.executable, "-m", __spec__.name, str(b)], timeout=90)
        row = json.loads(data)
        row["process_wall"] = time.perf_counter()-start
        rows.append(row)
        print("TIER_ARM", json.dumps(row), flush=True)
    assert len({tuple(r["proof"] for r in row["records"]) for row in rows}) == 1
    summary = {}
    for b in BUDGETS:
        pair = [r for r in rows if r["budget"] == b]
        summary[b] = dict(median_step=[statistics.median(q["wall"] for q in r["records"])
                                       for r in pair],
                          peak_rss=max(r["memory"]["peak_rss"] for r in pair),
                          gradient_scratch=pair[0]["gradient_scratch"])
    print("TIER_RESULT", json.dumps(dict(sha=os.environ["GITHUB_SHA"], exact=True, arms=summary)))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        compare()
    else:
        budget = int(sys.argv[1])
        assert budget in BUDGETS
        print(json.dumps(run(budget)))
