"""CPU time and memory calibration of training steps on the full-size V9B-shaped native model (random weights, same classes and shapes).

python -m experiments.learning_control.calibrate --scope wrappers|fp32 --bs 8 --seq 128 --reps 3 [--threads N]

The full-size model is built by experiments/v9b_r3/cpu_inference_bench.build_bench_model(scale=1.0): the real VincentNativeLM plus the 56
expansion blocks in the real shapes. No private checkpoint is read or written. Each call is one fresh process so peak RSS is clean.
Also verifies that every mechanism is a bitwise no-op on the full-size model."""
from __future__ import annotations

import argparse
import json
import resource
import time

import torch


def rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)      # Linux: kilobytes


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["wrappers", "fp32", "forward"], default="wrappers")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--noop-check", action="store_true")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    from experiments.v9b_r3.cpu_inference_bench import build_bench_model, inventory
    from vincent.learning_control import mechanisms as M
    t0 = time.time()
    model, _ = build_bench_model(scale=1.0, max_seq_len=max(512, a.seq))
    out = {"scope": a.scope, "bs": a.bs, "seq": a.seq, "threads": a.threads, "build_seconds": round(time.time() - t0, 1),
           "rss_after_build_gib": round(rss_gib(), 3), "inventory": inventory(model)}
    g = torch.Generator().manual_seed(3)
    x = torch.randint(0, 700, (a.bs, a.seq), generator=g)
    y = x.clone()
    y[:, : a.seq // 2] = -100
    if a.noop_check:
        with torch.no_grad():
            ref = model(x[:2, :40])["logits"]
            for combo in [(m,) for m in M.MECHANISMS] + [tuple(M.MECHANISMS)]:
                got = M.ControlLM(model, combo).eval()(x[:2, :40])["logits"]
                out.setdefault("noop_bitwise", {})["+".join(combo)] = bool(torch.equal(got, ref))
    if a.scope == "forward":
        with torch.no_grad():
            model(x)
            ts = []
            for _ in range(a.reps):
                s = time.time()
                model(x)
                ts.append(time.time() - s)
        out["forward_seconds"] = [round(t, 3) for t in ts]
    else:
        ctl = M.ControlLM(model, M.MECHANISMS)
        if a.scope == "fp32":
            for p in model.parameters():
                p.requires_grad_(True)
        params = [p for p in ctl.parameters() if p.requires_grad]
        out["trainable_params"] = int(sum(p.numel() for p in params))
        opt = torch.optim.AdamW(params, lr=1e-4)
        ctl.train()
        ts = []
        for _ in range(a.reps + 1):
            s = time.time()
            opt.zero_grad(set_to_none=True)
            ctl(x, labels=y)["loss"].backward()
            opt.step()
            ts.append(time.time() - s)
        out["step_seconds"] = [round(t, 3) for t in ts]          # first one includes allocator warm-up
        out["step_seconds_median_after_first"] = round(sorted(ts[1:])[len(ts[1:]) // 2], 3)
    out["peak_rss_gib"] = round(rss_gib(), 3)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
