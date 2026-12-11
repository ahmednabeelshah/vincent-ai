"""Diagnostic: peak RSS of one full-width GPT-OSS layer training step at 1024 tokens, by dtype and profiler mode.

Each variant runs in its own subprocess and reports VmHWM (peak resident set). A variant whose RSS passes
``--cap-mb`` is stopped and reported as exceeding it. Used to find what makes the real-size estimator tests use
far more memory on CI runners than locally. It trains nothing persistent and writes nothing.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _status(key):
    with open("/proc/self/status") as f:
        for ln in f:
            if ln.startswith(key + ":"):
                return int(ln.split()[1]) // 1024
    return -1


def child(dtype_name, mode, cap_mb):
    def guard():
        while True:
            if _status("VmRSS") > cap_mb:
                print(f"EXCEEDED cap={cap_mb}MiB", flush=True)
                os._exit(9)
            time.sleep(0.2)
    threading.Thread(target=guard, daemon=True).start()
    sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]
    import torch
    import test_gptoss_a10g as T
    from torch.profiler import ProfilerActivity, profile
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[dtype_name]
    m, cfg = T._real_layer_model(dtype=dtype)
    T.NR._set_checkpointing(m, True)
    m.train()
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(3, cfg.vocab_size, (1, 1024), generator=g)
    lab = ids.clone()
    lab[:, :256] = -100
    T.MS.set_attention(m, "eager", 1 << 22)
    built = _status("VmRSS")
    t = time.time()

    def step():
        T.batch_loss(m, {"input_ids": ids, "labels": lab})["loss"].backward()
    if mode == "none":
        step()
    elif mode == "light":
        with profile(activities=[ProfilerActivity.CPU], profile_memory=True):
            step()
    else:
        with profile(activities=[ProfilerActivity.CPU], profile_memory=True, record_shapes=True,
                     with_stack=True) as prof:
            step()
        prof._memory_profile()
    print(f"ok built={built}MiB hwm={_status('VmHWM')}MiB secs={time.time() - t:.1f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", nargs=2)
    ap.add_argument("--cap-mb", type=int, default=5000)
    a = ap.parse_args()
    if a.child:
        return child(a.child[0], a.child[1], a.cap_mb)
    import torch
    print(f"torch {torch.__version__} threads={torch.get_num_threads()} "
          f"bf16_gemm={torch.ops.mkldnn._is_mkldnn_bf16_supported()}", flush=True)
    for dt in ("bf16", "fp32"):
        for mode in ("none", "light", "full"):
            r = subprocess.run([sys.executable, __file__, "--child", dt, mode, "--cap-mb", str(a.cap_mb)],
                               capture_output=True, text=True)
            last = (r.stdout.strip().splitlines() or ["(no output) " + r.stderr.strip()[-300:]])[-1]
            print(f"{dt:4s} {mode:5s} rc={r.returncode} {last}", flush=True)


if __name__ == "__main__":
    main()
