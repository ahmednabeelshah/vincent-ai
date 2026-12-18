"""Matched factorial ablation. Each process gets the same CPU set size."""
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

POLICIES = ("reference", "hash", "sync", "both", "write")


def run(policy):
    from experiments.v9b_engine.resources import enter, memory
    admission = enter(threads=2)
    import torch
    from experiments.v9b_engine.workload import digest
    from experiments.vincent_b.stream import GradientSpool
    from .engine import StreamAdam
    from .test_engine import state
    rng = torch.Generator().manual_seed(181257)
    sizes = [4194321, 1572867, 262144, 262145] + [4111]*12
    model = torch.nn.ParameterList([torch.nn.Parameter(torch.randn(n, generator=rng)) for n in sizes])
    records = []
    with tempfile.TemporaryDirectory() as d:
        opt = StreamAdam(model, d, chunk=262144, moment_policy=policy)
        spool = GradientSpool(model, d)
        try:
            for i in range(5):
                cpu, start = time.process_time(), time.perf_counter()
                with spool.capture():
                    loss = sum(p.square().mean() + (i+1)*p[::3].mean() for p in model)
                    loss.backward()
                mid = time.perf_counter()
                result = opt.apply(spool)
                end = time.perf_counter()
                elapsed_cpu = time.process_time()-cpu
                proof = digest([float(loss.detach()), spool.hashes, result, state(opt)])
                records.append(dict(wall=end-start, optimizer=end-mid, cpu=elapsed_cpu, proof=proof))
            scratch = sum(os.fstat(f.fileno()).st_size for f in (spool.file, opt.file))
            assert scratch == 12*sum(sizes)
            assert opt.submitted_pairs == (130 if policy in ("hash", "write", "both") else 0)
            return dict(policy=policy, admission=admission, elements=sum(sizes), scratch=scratch,
                        pairs=opt.submitted_pairs, records=records, memory=memory())
        finally:
            spool.close()
            opt.close()


def compare(order, module, label):
    arms = []
    for policy in order+order[::-1]:
        start = time.perf_counter()
        data = subprocess.check_output([sys.executable, "-m", module, policy], timeout=90)
        arm = json.loads(data)
        arm["process_s"] = time.perf_counter()-start
        arms.append(arm)
        print(label+"_ARM", json.dumps(arm), flush=True)
    assert len({tuple(q["proof"] for q in a["records"]) for a in arms}) == 1
    stats = {}
    for key in order:
        pair = [a for a in arms if a["policy"] == key]
        stats[key] = {k: [statistics.median(q[k] for q in a["records"]) for a in pair]
                      for k in ("wall", "optimizer", "cpu")}
        stats[key]["peak"] = max(a["memory"]["peak_rss"] for a in pair)
    print(label+"_SUMMARY", json.dumps(dict(sha=os.environ["GITHUB_SHA"], exact=True, stats=stats)))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        compare(POLICIES, __spec__.name, "M")
    else:
        assert sys.argv[1] in POLICIES
        print(json.dumps(run(sys.argv[1])))
