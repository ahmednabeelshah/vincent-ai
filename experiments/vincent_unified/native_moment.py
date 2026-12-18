"""Independent native-shaped synthetic replication with fixed CPU affinity."""
import json
import sys
import tempfile
import time
from .moment_screen import compare

ORDER = ("reference", "both", "deferred")


def run(policy):
    from experiments.v9b_engine.resources import enter, memory
    admission = enter(threads=2)
    from experiments.v9b_engine.workload import fixture, stress, digest
    from .engine import Unified
    from .test_engine import state
    model, inventory = fixture(.105, 181298)
    records = []
    with tempfile.TemporaryDirectory() as d:
        e = Unified(model, d, chunk=65536, moment_policy=policy)
        try:
            e.switch("full")
            sizes = [p.numel() for p in e.active.values()]
            for i in range(5):
                x, y = stress(1, 24, 182011+i)
                cpu, start = time.process_time(), time.perf_counter()
                r = e.update(lambda m: m(x, labels=y)["loss"])
                wall, cpu_s = time.perf_counter()-start, time.process_time()-cpu
                proof = digest([r["loss"], r["raw"], r["update"], state(e.opt)])
                records.append(dict(wall=wall, optimizer=r["optimizer_s"], cpu=cpu_s, proof=proof))
            assert bool(e.opt.submitted_pairs) == (policy != "reference")
            return dict(policy=policy, admission=admission, memory=memory(), records=records,
                        peers=inventory["peers"], blocks=inventory["blocks"], tensors=len(sizes),
                        elements=sum(sizes), scratch=e.opt.max_state+r["gradient_bytes"],
                        multichunk=sum(n>65536 for n in sizes),
                        eligible_single=sum(16384<=n<=65536 for n in sizes),
                        pairs=e.opt.submitted_pairs)
        finally:
            e.close()


if __name__ == "__main__":
    if len(sys.argv) == 1:
        compare(ORDER, __spec__.name, "N")
    else:
        assert sys.argv[1] in ORDER
        print(json.dumps(run(sys.argv[1])))
