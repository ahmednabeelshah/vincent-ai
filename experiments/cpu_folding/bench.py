"""Measured cost of bridge folding on the full size random weight fixture (real VincentNativeLM classes: 27 banks, 56 blocks, 518.6M int8 and
72.2M trainable fp32). Random weights: speed, memory and numerical agreement only, never quality. Each variant runs in its own process.

    python -m experiments.cpu_folding.bench all --out result.json"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

SEQ, MICRO = 192, 4                                  # 4 rows x 192 tokens per micro batch: the repository's 768 token benchmark batch
VARIANTS = ("off", "recompute", "fold", "fold_checkpoint", "off_bf16", "fold_bf16")


def cpu_facts() -> dict:
    info = Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""
    flags = set(next((l.split(":", 1)[1] for l in info.splitlines() if l.startswith("flags")), "").split())
    model = next((l.split(":", 1)[1].strip() for l in info.splitlines() if l.startswith("model name")), platform.processor())
    return {"model": model, "cpus": os.cpu_count(), "flags": sorted(f for f in flags if f.startswith(("avx", "amx"))),
            "torch": torch.__version__}


def child(variant: str, rows: int, steps: int, grad_path: str, scale: float) -> dict:
    from experiments.v9b_r3.cpu_inference_bench import build_bench_model
    from vincent.learning_control import lowmem as LM
    from vincent.neural_fusion import bridge_fold as BF
    torch.set_num_threads(os.cpu_count() or 1)
    model, _ = build_bench_model(scale=scale)
    model.train().requires_grad_(True)
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=0.01)
    g = torch.Generator().manual_seed(7)
    x = torch.randint(1, model.vocab_size, (rows, SEQ), generator=g)
    chunks = [x[i:i + MICRO] for i in range(0, rows, MICRO)]
    folder = None
    if variant.startswith("fold"):
        folder = BF.BridgeFolder(model, compute_dtype=torch.bfloat16 if variant == "fold_bf16" else None,
                                 activation_checkpoint=variant == "fold_checkpoint")
    elif variant == "recompute":
        LM.enable(model, "recompute")
    amp = lambda: torch.autocast("cpu", dtype=torch.bfloat16, enabled=variant == "off_bf16")

    def forward_once():
        with torch.no_grad(), amp():
            return model(chunks[0])["logits"]

    def timed(fn):
        t = time.perf_counter()
        fn()
        return time.perf_counter() - t

    out: dict = {"variant": variant, "rows": rows, "tokens_per_step": rows * SEQ}
    forward_once()                                   # warm up (allocator, and the fold cache for folded variants)
    out["forward_seconds_768_tokens"] = statistics.median(timed(forward_once) for _ in range(3))
    losses, seconds = [], []

    def step():
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for c in chunks:
            with amp():
                loss = model(c, labels=c)["loss"] * (len(c) / rows)
            loss.backward()
            total += float(loss.detach())
        if folder is not None:
            folder.unfold()
        losses.append(total)

    step()                                           # untimed first step: warm up, and the gradient used for the parity check
    torch.save(torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params]).float(), grad_path)
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    for _ in range(steps):
        t = time.perf_counter()
        step()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        seconds.append(time.perf_counter() - t)
    out.update(step_seconds=[round(s, 3) for s in seconds], step_seconds_median=statistics.median(seconds),
               train_tokens_per_second=rows * SEQ / statistics.median(seconds), first_loss=losses[0],
               peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576)
    if folder is not None:
        with torch.no_grad():
            folder.unfold()
            t = time.perf_counter()
            for e in folder.entries:
                folder._current(e)
            out["fold_seconds"] = time.perf_counter() - t
    return out


def run_all(out: str, *, scale: float, steps: int, rows_list, variants=VARIANTS) -> dict:
    from experiments.v9b_r3.cpu_inference_bench import build_bench_model
    from vincent.neural_fusion import bridge_fold as BF
    meta, _ = build_bench_model(scale=scale)
    report = {"protocol": "bridge-folding-bench-v1", "actual_model": False, "weights": "random", "scale": scale, "cpu": cpu_facts(),
              "arithmetic": {str(n): BF.arithmetic(meta, n) for n in (r * SEQ for r in rows_list)}, "runs": []}
    del meta
    with tempfile.TemporaryDirectory() as tmp:
        for rows in rows_list:
            ref = None
            for v in variants:
                grad = os.path.join(tmp, f"{rows}-{v}.pt")
                res = subprocess.run([sys.executable, "-m", "experiments.cpu_folding.bench", "child", "--variant", v, "--rows", str(rows),
                                      "--steps", str(steps), "--grad", grad, "--scale", str(scale)], capture_output=True, text=True)
                if res.returncode:
                    report["runs"].append({"variant": v, "rows": rows, "error": res.stderr[-600:]})
                    continue
                r = json.loads(res.stdout.strip().splitlines()[-1])
                g = torch.load(grad, weights_only=True).double()
                os.unlink(grad)
                if v == "off":
                    ref = (g, r)
                if ref is not None:
                    r["grad_rel_l2_vs_off"] = float((g - ref[0]).norm() / ref[0].norm())
                    r["grad_cosine_vs_off"] = float(torch.dot(g, ref[0]) / (g.norm() * ref[0].norm()))
                    r["loss_abs_diff_vs_off"] = abs(r["first_loss"] - ref[1]["first_loss"])
                    r["step_speedup_vs_off"] = ref[1]["step_seconds_median"] / r["step_seconds_median"]
                    r["forward_speedup_vs_off"] = ref[1]["forward_seconds_768_tokens"] / r["forward_seconds_768_tokens"]
                report["runs"].append(r)
                print(json.dumps(r), file=sys.stderr, flush=True)
                Path(out).write_text(json.dumps(report, indent=1) + "\n")
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    return report


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("all", "child"))
    ap.add_argument("--variant", choices=VARIANTS)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--rows-list", type=int, nargs="+", default=[4, 16])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--grad")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", default="result.json")
    a = ap.parse_args(argv)
    if a.command == "child":
        print(json.dumps(child(a.variant, a.rows, a.steps, a.grad, a.scale)))
    else:
        run_all(a.out, scale=a.scale, steps=a.steps, rows_list=a.rows_list, variants=a.variants)


if __name__ == "__main__":
    main()
