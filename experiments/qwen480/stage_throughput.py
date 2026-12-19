#!/usr/bin/env python3
"""Network scaling probe: expert-sized byte-range reads with N parallel streams (public weights only)."""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q480 import MODEL_REPO, PINNED_REVISION  # noqa: E402
from q480.rangeio import TensorStore  # noqa: E402
from run_stage import Meter, log, setup, write_receipt  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="throughput")
    p.add_argument("--base", default="https://huggingface.co")
    p.add_argument("--repo", default=MODEL_REPO)
    p.add_argument("--revision", default=PINNED_REVISION)
    p.add_argument("--work", default="work_q480")
    p.add_argument("--out", default="receipts/throughput.json")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cache-gb", type=float, default=4.0)
    p.add_argument("--verify-double", action="store_true")
    p.add_argument("--small-files", nargs="*", default=["config.json", "model.safetensors.index.json"])
    p.add_argument("--stream-list", default="4,8,16")
    p.add_argument("--groups", type=int, default=16)
    a = p.parse_args()
    acct, client, store, cfgd, idx, files, _ = setup(a)
    m = Meter(acct, a.work)
    rows = []
    start_layer = 5
    for n in [int(x) for x in a.stream_list.split(",")]:
        st = TensorStore(client, idx["weight_map"], cache_bytes=a.groups * (100 << 20), workers=n,
                         header_dir=os.path.join(a.work, "headers"))
        groups = [[f"model.layers.{(start_layer + i) % cfgd['num_hidden_layers']}.mlp.experts.{(3 * n + i) % cfgd['num_experts']}.{k}_proj.weight"
                   for k in ("gate", "up", "down")] for i in range(a.groups)]
        start_layer += a.groups // 2
        b0 = acct.snapshot()["bytes"]
        t0 = time.time()
        for g in groups:
            st.prefetch(g)
        for g in groups:
            for name in g:
                st.get(name)
        dt = time.time() - t0
        nb = acct.snapshot()["bytes"] - b0
        rows.append({"streams": n, "groups": a.groups, "bytes": nb, "seconds": round(dt, 2), "mb_per_s": round(nb / 1e6 / dt, 1)})
        log(rows[-1])
        st.pool.shutdown(wait=True)
    return write_receipt(a, "throughput", {"rows": rows, "small_files": files, "meter": m.report()})


if __name__ == "__main__":
    main()
