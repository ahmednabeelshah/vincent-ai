"""Bounded local CPU benchmark of exact runtime accelerations against the unchanged reference.

Usage (repo root, CPU only):
    python -m experiments.v9b_r3.cpu_runtime_benchmark STAGE --threads N [--out FILE] [--ref FILE]
Stages run in fresh processes so peak RSS is per stage. Synthetic V9B-shaped
weights (cpu_inference_bench); never loads private checkpoints or uses a GPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import statistics
import sys
import time
from pathlib import Path


def _rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _setup(threads):
    import torch
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    from experiments.v9b_r3.cpu_inference_bench import bench_prompts, bench_tokenizer, build_bench_model
    tok = bench_tokenizer()
    hist, dev = bench_prompts()
    t0 = time.perf_counter()
    model, _ = build_bench_model()
    return torch, tok, hist, dev, model, time.perf_counter() - t0


def _subset(tok, rows, groups=(0, 21, 43), batch=4):
    """Whole reference groups spread over the length-sorted panel (short, median, long)."""
    enc = [len(tok.encode(tok.render_chat([{"role": "user", "content": r["prompt"]}], add_generation_prompt=True))) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: (enc[i], i))
    picked = []
    for g in groups:
        picked.extend(order[g * batch:(g + 1) * batch])
    return [rows[i]["prompt"] for i in picked], [enc[i] for i in picked]


def _median(f, repeats):
    times = []
    out = None
    for _ in range(repeats):
        t = time.perf_counter()
        out = f()
        times.append(time.perf_counter() - t)
    return statistics.median(times), times, out


def stage_env(a):
    import torch
    import numpy
    info = dict(python=platform.python_version(), torch=torch.__version__, numpy=numpy.__version__,
                cpu_capability=torch.backends.cpu.get_cpu_capability(), mkldnn=torch.backends.mkldnn.is_available(),
                cpus=os.cpu_count(), affinity=len(os.sched_getaffinity(0)), machine=platform.machine())
    try:
        import numba
        info["numba"] = numba.__version__
    except ImportError:
        info["numba"] = None
    try:
        info["mem_total_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 2)
    except (ValueError, OSError):
        pass
    from experiments.v9b_r3.cpu_runtime import available_threads, cache_budget
    info.update(available_threads=available_threads(), frozen_cache_budget_bytes=cache_budget())
    return info


def stage_generation_subset(a):
    """Clean thread-matched timing on 3 whole groups (12 prompts, 64 new tokens)."""
    torch, tok, hist, dev, model, build_s = _setup(a.threads)
    from vincent.neural_fusion.paired_checkpoint_eval import batch_greedy
    from experiments.v9b_r3.cpu_inference_acceleration import exact_batch_greedy
    from experiments.v9b_r3.cpu_inference_bench import inventory
    prompts, lens = _subset(tok, hist)
    with torch.inference_mode():
        t = time.perf_counter()
        ref = batch_greedy(model, tok, prompts, max_new_tokens=64)
        ref_s = time.perf_counter() - t
        rep = {}
        t = time.perf_counter()
        out = exact_batch_greedy(model, tok, prompts, max_new_tokens=64, report=rep)
        exact_s = time.perf_counter() - t
        audit = {}
        exact_batch_greedy(model, tok, prompts, max_new_tokens=64, audit="all", report=audit)
        from experiments.v9b_r3.cpu_inference_acceleration import fused_dequant
        with fused_dequant(model) as fused_report:
            exact_batch_greedy(model, tok, prompts[:4], max_new_tokens=2)  # warm the kernel
            t = time.perf_counter()
            fused = exact_batch_greedy(model, tok, prompts, max_new_tokens=64)
            fused_s = time.perf_counter() - t
            t = time.perf_counter()
            ref_fused = batch_greedy(model, tok, prompts, max_new_tokens=64)
            ref_fused_s = time.perf_counter() - t
    want = [r["generated_ids"] for r in ref]
    same = want == [r["generated_ids"] for r in out]
    return dict(threads=a.threads, build_seconds=build_s, inventory=inventory(model), prompts=len(prompts),
                prompt_tokens=lens, new_tokens=sum(len(r["generated_ids"]) for r in ref),
                reference_seconds=ref_s, exact_seconds=exact_s, speedup=ref_s / exact_s, tokens_equal=same,
                fused_dequant=dict(report=fused_report, exact_seconds=fused_s, speedup_vs_reference=ref_s / fused_s,
                                   tokens_equal=want == [r["generated_ids"] for r in fused],
                                   reference_path_seconds=ref_fused_s,
                                   reference_path_tokens_equal=want == [r["generated_ids"] for r in ref_fused]),
                exact_report={k: v for k, v in rep.items() if k != "fallbacks"},
                audit={k: audit[k] for k in ("audited_steps", "audited_rows", "max_abs_deviation", "max_rel_deviation",
                                             "min_margin", "fallback_count", "atol", "rtol")},
                peak_rss_mb=_rss_mb())


def stage_generation_full(a):
    """Exact path on the complete historical (176) + development (36) workload."""
    torch, tok, hist, dev, model, build_s = _setup(a.threads)
    from experiments.v9b_r3.cpu_inference_acceleration import exact_batch_greedy
    result = dict(threads=a.threads, build_seconds=build_s, runs={})
    ref = json.loads(Path(a.ref).read_text()) if a.ref and Path(a.ref).exists() else None
    total = 0.0
    panels = (a.panels or "historical,development").split(",")
    for name, rows in (("historical", hist), ("development", dev)):
        if name not in panels:
            continue
        rep = {}
        t = time.perf_counter()
        with torch.inference_mode():
            out = exact_batch_greedy(model, tok, [r["prompt"] for r in rows], max_new_tokens=64, report=rep)
        secs = time.perf_counter() - t
        total += secs
        got = [r["generated_ids"] for r in out]
        entry = dict(seconds=secs, prompts=len(rows), new_tokens=sum(map(len, got)),
                     ids_sha256=hashlib.sha256(json.dumps(got).encode()).hexdigest(),
                     report={k: v for k, v in rep.items() if k != "fallbacks"}, fallbacks=rep["fallbacks"])
        if ref is not None and name in ref:
            entry["reference_seconds"] = ref[name]["seconds"]
            entry["tokens_equal_reference"] = got == ref[name]["generated_ids"]
            entry["reference_ids_sha256"] = hashlib.sha256(json.dumps(ref[name]["generated_ids"]).encode()).hexdigest()
        result["runs"][name] = entry
    result.update(total_seconds=total, peak_rss_mb=_rss_mb())
    return result


def _measure_values(torch, logits, encoded):
    """Same reductions as frozen_parent_diagnostic.measure (torch rank path)."""
    z = [logits[i, p - 1:len(ids) - 3] for i, (ids, p) in enumerate(encoded)]
    values = []
    for (ids, p), l in zip(encoded, z):
        l = l.float()
        target = torch.tensor(ids[p:-2])
        rank = (l > l.gather(1, target[:, None])).sum(1) + 1
        lp = l.log_softmax(-1).gather(1, target[:, None]).squeeze(1)
        values.append({"mean_logp": float(lp.mean()), "first_token_rank": int(rank[0]), "all_top1": bool((rank == 1).all())})
    return values


def stage_ablation(a):
    """Reference measure() loop (1 + 27 + 56 + restoration forwards) vs AblationCache."""
    torch, tok, hist, dev, model, build_s = _setup(a.threads)
    from experiments.v9b_r3.cpu_inference_acceleration import AblationCache
    from experiments.v9b_r3.cpu_inference_bench import probe_batch
    from vincent.neural_fusion.expanded_fusion import PeerBlockBank
    x, encoded, _ = probe_batch(tok, dev)
    banks = [p for _, p in model.iter_peers() if isinstance(p, PeerBlockBank)]
    with torch.inference_mode():
        t = time.perf_counter()
        ref = {"baseline": _measure_values(torch, model(x)["logits"], encoded)}
        ref["swap_forward"] = _measure_values(torch, model(x)["logits"], encoded)
        for p in model.peer_ids:
            ref["omit:" + p] = _measure_values(torch, model(x, omit_peer=p)["logits"], encoded)
        for bank in banks:
            for i in range(len(bank.blocks)):
                original = bank.gains.detach().clone()
                bank.gains[i] = 0
                ref[f"mute:{bank.repo}:{i}"] = _measure_values(torch, model(x)["logits"], encoded)
                bank.gains.copy_(original)
        ref_restore = _measure_values(torch, model(x)["logits"], encoded) == ref["baseline"]
        ref_s = time.perf_counter() - t
        import contextlib
        from experiments.v9b_r3.cpu_inference_acceleration import fused_dequant
        from experiments.v9b_r3.cpu_inference_acceleration import weight_cache
        stack = contextlib.ExitStack()
        fused_report = stack.enter_context(fused_dequant(model)) if a.fused else None
        cache_report = stack.enter_context(weight_cache(model)) if a.cache else None
        t = time.perf_counter()
        cache = AblationCache(model, x)
        got = {"baseline": _measure_values(torch, cache.run()["logits"], encoded)}
        got["swap_forward"] = got["baseline"]
        for p in model.peer_ids:
            got["omit:" + p] = _measure_values(torch, cache.run(omit_peer=p)["logits"], encoded)
        for bank in banks:
            for i in range(len(bank.blocks)):
                got[f"mute:{bank.repo}:{i}"] = _measure_values(torch, cache.run(mute=(bank.repo, i))["logits"], encoded)
        got_restore = _measure_values(torch, model(x)["logits"], encoded) == got["baseline"]
        fast_s = time.perf_counter() - t
        stack.close()
    return dict(threads=a.threads, probe_shape=list(x.shape), interventions=len(ref) - 2,
                reference_seconds=ref_s, cached_seconds=fast_s, speedup=ref_s / fast_s,
                values_equal=ref == got, restoration_reference=ref_restore, restoration_cached=got_restore,
                fused_dequant=fused_report, weight_cache=cache_report, peak_rss_mb=_rss_mb())


def stage_training_step(a):
    """Forward + backward of every trainable parameter on the probe, with and without fused dequant.

    Peer int8 weights are frozen buffers, so a training forward still dequantizes
    them every step. Loss and every gradient must be bitwise equal.
    """
    torch, tok, hist, dev, model, _ = _setup(a.threads)
    from torch.nn import functional as F
    from experiments.v9b_r3.cpu_inference_acceleration import fused_dequant
    from experiments.v9b_r3.cpu_inference_bench import probe_batch
    x, _, _ = probe_batch(tok, dev)
    model.train().requires_grad_(True)  # every nn.Parameter; int8 peer weights remain frozen buffers
    params = [p for p in model.parameters() if p.requires_grad]

    def step():
        model.zero_grad(set_to_none=True)
        logits = model(x)["logits"]
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(), x[:, 1:].reshape(-1))
        loss.backward()
        return loss.detach().clone(), [None if p.grad is None else p.grad.clone() for p in params]
    step()
    ref_s, ref_times, (ref_loss, ref_grads) = _median(step, a.repeats)
    with fused_dequant(model) as rep:
        step()
        f_s, f_times, (f_loss, f_grads) = _median(step, a.repeats)
    equal = bool(torch.equal(ref_loss, f_loss)) and all(
        (g is None and h is None) or (g is not None and h is not None and torch.equal(g, h)) for g, h in zip(ref_grads, f_grads))
    return dict(threads=a.threads, probe_shape=list(x.shape), trainable_parameters=sum(p.numel() for p in params),
                reference_step_seconds=ref_s, fused_step_seconds=f_s, speedup=ref_s / f_s, reference_times=ref_times,
                fused_times=f_times, loss_and_gradients_bitwise_equal=equal, fused_report=rep, peak_rss_mb=_rss_mb())


def stage_weight_cache(a):
    """weight_cache on top of the exact paths; token parity against the saved unchanged reference ids."""
    torch, tok, hist, dev, model, build_s = _setup(a.threads)
    from vincent.neural_fusion.paired_checkpoint_eval import batch_greedy
    from experiments.v9b_r3.cpu_inference_acceleration import exact_batch_greedy, weight_cache
    from experiments.v9b_r3.cpu_inference_bench import probe_batch
    ref = json.loads(Path(a.ref).read_text())
    want = {}
    for name, rows in (("historical", hist), ("development", dev)):
        for r, ids in zip(rows, ref[name]["generated_ids"]):
            want[r["prompt"]] = ids
    prompts, _ = _subset(tok, hist)
    x, _, _ = probe_batch(tok, dev)
    out = dict(threads=a.threads)
    with torch.inference_mode():
        t = time.perf_counter()
        with weight_cache(model, probe=x) as rep:
            out["cache_fill_and_probe_seconds"] = time.perf_counter() - t
            t = time.perf_counter()
            got = exact_batch_greedy(model, tok, prompts, max_new_tokens=64)
            out["subset_exact_seconds"] = time.perf_counter() - t
            out["subset_exact_tokens_equal"] = [r["generated_ids"] for r in got] == [want[p] for p in prompts]
            t = time.perf_counter()
            got = batch_greedy(model, tok, prompts, max_new_tokens=64)
            out["subset_reference_algorithm_seconds"] = time.perf_counter() - t
            out["subset_reference_algorithm_tokens_equal"] = [r["generated_ids"] for r in got] == [want[p] for p in prompts]
            full = {}
            for name, rows in (("historical", hist), ("development", dev)):
                stats = {}
                t = time.perf_counter()
                got = exact_batch_greedy(model, tok, [r["prompt"] for r in rows], max_new_tokens=64, report=stats)
                full[name] = dict(seconds=time.perf_counter() - t,
                                  tokens_equal_reference=[r["generated_ids"] for r in got] == ref[name]["generated_ids"],
                                  fallback_count=stats["fallback_count"], prefill_seconds=stats["prefill_seconds"],
                                  decode_seconds=stats["decode_seconds"], reference_seconds=stats["reference_seconds"])
            out["full"] = full
            out["full_seconds"] = sum(v["seconds"] for v in full.values())
            out["cache"] = dict(rep)
    out["peak_rss_mb"] = _rss_mb()
    return out


def stage_threads(a):
    """Forward and decode-step wall time by thread count; bitwise output stability across counts."""
    torch, tok, hist, dev, model, _ = _setup(1)
    from experiments.v9b_r3.cpu_inference_bench import probe_batch
    x, _, _ = probe_batch(tok, dev)
    out = {}
    base = None
    for n in (1, 2, 4):
        if n > os.cpu_count():
            continue
        torch.set_num_threads(n)
        with torch.inference_mode():
            model(x[:4, :1])
            med, times, logits = _median(lambda: model(x)["logits"], 3)
            med1, _, _ = _median(lambda: model(x[:, :1])["logits"], 3)
        base = logits if base is None else base
        out[str(n)] = dict(probe_forward_s=med, single_token_9rows_s=med1, equal_to_1_thread=bool(torch.equal(base, logits)))
    return out


def stage_backends(a):
    """Exact-parity screen of compile/JIT/vectorization backends on one V9B Kimi block and one layer."""
    torch, tok, hist, dev, model, _ = _setup(a.threads)
    import numpy as np
    from torch.nn import functional as F
    from vincent.neural_fusion.expanded_fusion import PeerBlockBank
    from vincent.neural_fusion.vincent_native.alignment_and_compression import dequantize_int8_per_channel
    bank = next(p for _, p in model.iter_peers() if isinstance(p, PeerBlockBank) and "Kimi" in p.repo)
    block = bank.blocks[0]
    g = torch.Generator().manual_seed(5)
    xs = {"decode_4x1": torch.randn(4, 1, 128, generator=g), "prefill_4x96": torch.randn(4, 96, 128, generator=g)}
    res = {}

    def record(name, fn, ref_fn, inputs, cold=None, repeats=5):
        row = {}
        for key, inp in inputs.items():
            with torch.inference_mode():
                want = ref_fn(inp)
                fn(inp)
                med, _, got = _median(lambda: fn(inp), repeats)
            row[key] = dict(seconds=med, bitwise_equal=bool(torch.equal(got, want)),
                            max_abs_diff=float((got - want).abs().max()))
        if cold is not None:
            row["cold_seconds"] = cold
        res[name] = row

    eager = lambda inp: block(inp)
    record("eager_reference", eager, eager, xs)
    # Dequantization alternatives (exact elementwise math), on the block's gate weight.
    q, s = block.gate_q, block.gate_scale
    dq_ref = lambda _: dequantize_int8_per_channel(q, s, dtype=torch.float32)
    buf = torch.empty(q.shape, dtype=torch.float32)
    record("dequant_torch_reference", dq_ref, dq_ref, {"gate": None})
    record("dequant_torch_mixed_dtype", lambda _: q * s.unsqueeze(1), dq_ref, {"gate": None})
    record("dequant_torch_out_buffer", lambda _: torch.mul(q, s.unsqueeze(1), out=buf), dq_ref, {"gate": None})
    qn, sn = q.numpy(), s.numpy()
    record("dequant_numpy", lambda _: torch.from_numpy(qn.astype(np.float32) * sn[:, None]), dq_ref, {"gate": None})
    try:
        import numba

        @numba.njit(parallel=True, cache=False)
        def _dq(qq, ss, out):
            for i in numba.prange(qq.shape[0]):
                si = ss[i]
                for j in range(qq.shape[1]):
                    out[i, j] = np.float32(qq[i, j]) * si
        nb_out = np.empty(qn.shape, dtype=np.float32)
        t = time.perf_counter()
        _dq(qn, sn, nb_out)
        cold = time.perf_counter() - t
        record("dequant_numba_parallel", lambda _: (_dq(qn, sn, nb_out), torch.from_numpy(nb_out))[1], dq_ref, {"gate": None}, cold)
    except Exception as exc:  # pragma: no cover - reported, not hidden
        res["dequant_numba_parallel"] = {"error": repr(exc)}
    # GEMM alternatives on the dequantized gate weight.
    w = dq_ref(None)
    v = torch.randn(96 * 4, w.shape[1], generator=g)
    gemm_ref = lambda inp: F.linear(inp, w)
    record("gemm_torch_mkl_reference", gemm_ref, gemm_ref, {"384rows": v})
    wn = w.numpy()
    record("gemm_numpy_matmul", lambda inp: torch.from_numpy(inp.numpy() @ wn.T), gemm_ref, {"384rows": v})
    with torch.backends.mkldnn.flags(enabled=False):
        record("gemm_mkldnn_disabled", gemm_ref, gemm_ref, {"384rows": v})
    if hasattr(torch, "_weight_int8pack_mm"):
        try:
            record("int8_weight_mm_native", lambda inp: torch._weight_int8pack_mm(inp, q, s), gemm_ref, {"384rows": v})
        except Exception as exc:
            res["int8_weight_mm_native"] = {"error": repr(exc)}
    # TorchScript.
    try:
        t = time.perf_counter()
        with torch.inference_mode():
            traced = torch.jit.trace(block, xs["prefill_4x96"], check_trace=False)
            traced = torch.jit.freeze(traced.eval())
            traced(xs["decode_4x1"])
        record("torchscript_trace_freeze", lambda inp: traced(inp), eager, xs, time.perf_counter() - t)
    except Exception as exc:
        res["torchscript_trace_freeze"] = {"error": repr(exc)}
    # Inductor.
    try:
        import torch._dynamo
        torch._dynamo.reset()
        compiled = torch.compile(block, mode="default", dynamic=False)
        t = time.perf_counter()
        with torch.inference_mode():
            compiled(xs["decode_4x1"])
        cold = time.perf_counter() - t
        record("inductor_compile", lambda inp: compiled(inp), eager, xs, cold)
    except Exception as exc:
        res["inductor_compile"] = {"error": repr(exc)[:500]}
    # Whole layer under Inductor (attention + 9 peers), prefill shape only.
    try:
        import torch._dynamo
        torch._dynamo.reset()
        layer = model.layers[2]
        h = torch.randn(4, 96, 128, generator=g)
        layer_ref = lambda inp: layer(inp)[0]
        clayer = torch.compile(lambda inp: layer(inp)[0], dynamic=False)
        t = time.perf_counter()
        with torch.inference_mode():
            clayer(h)
        record("inductor_layer", clayer, layer_ref, {"prefill_4x96": h}, time.perf_counter() - t, repeats=3)
    except Exception as exc:
        res["inductor_layer"] = {"error": repr(exc)[:500]}
    return res


def stage_checkpoint(a):
    """One restore mode per process: reference, fast (accepted) or single_read (rejected)."""
    import torch
    torch.set_num_threads(a.threads)
    mode, root = a.mode, Path(a.ckpt)
    t = time.perf_counter()
    if mode == "reference":
        from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint
        model, tok, manifest = restore_expanded_checkpoint(root)
    elif mode == "fast":
        from experiments.v9b_r3.cpu_inference_acceleration import fast_restore
        model, tok, manifest, extra = fast_restore(root, threads=a.threads)
    else:
        from experiments.v9b_r3.cpu_inference_acceleration import single_read_restore
        model, tok, manifest = single_read_restore(root)
    secs = time.perf_counter() - t
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(str(v.dtype).encode())
        h.update(v.contiguous().numpy().tobytes() if v.dtype != torch.bfloat16 else v.float().numpy().tobytes())
    rope = hashlib.sha256(b"".join(l.attn.rope_cos.numpy().tobytes() + l.attn.rope_sin.numpy().tobytes() for l in model.layers)).hexdigest()
    types = hashlib.sha256("|".join(f"{n}:{type(m).__qualname__}" for n, m in model.named_modules()).encode()).hexdigest()
    return dict(mode=mode, seconds=secs, peak_rss_mb=_rss_mb(), state_sha256=h.hexdigest(), rope_sha256=rope,
                module_types_sha256=types, tokenizer_sha256=tok.sha256())


_COLD_CHILD = r"""
import os, sys, time, resource, json
t0 = time.perf_counter()
mode, root, threads = sys.argv[1], sys.argv[2], int(sys.argv[3])
import torch
torch.set_num_threads(threads)
torch.set_num_interop_threads(1)
from experiments.v9b_r3.cpu_inference_bench import bench_prompts
t_import = time.perf_counter() - t0
prompts = [r["prompt"] for r in bench_prompts()[0][:4]]
t = time.perf_counter()
if mode == "reference":
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint
    from vincent.neural_fusion.paired_checkpoint_eval import batch_greedy
    model, tok, _ = restore_expanded_checkpoint(root)
    t_restore = time.perf_counter() - t
    t = time.perf_counter()
    with torch.inference_mode():
        out = batch_greedy(model, tok, prompts, max_new_tokens=1)
else:
    from experiments.v9b_r3.cpu_inference_acceleration import exact_batch_greedy, fast_restore
    model, tok, _, _ = fast_restore(root, threads=threads)
    t_restore = time.perf_counter() - t
    t = time.perf_counter()
    out = exact_batch_greedy(model, tok, prompts, max_new_tokens=1)
t_first = time.perf_counter() - t
print(json.dumps(dict(import_seconds=t_import, restore_seconds=t_restore, first_token_seconds=t_first,
                      in_process_seconds=time.perf_counter() - t0, first_tokens=[r["generated_ids"] for r in out],
                      peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)))
"""


def stage_cold_start(a):
    """Process start to first generated token: reference restore + batch_greedy vs fast_restore + exact path.

    Each run is a fresh interpreter; checkpoint files are read once beforehand so
    both modes start from the same warm page cache. Modes alternate.
    """
    import subprocess
    root = Path(a.ckpt)
    for f in sorted(root.iterdir()):
        if f.is_file():
            with f.open("rb") as fh:
                while fh.read(1 << 24):
                    pass
    repo = Path(__file__).resolve().parents[2]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(repo))
    runs = {"reference": [], "optimized": []}
    for _ in range(a.repeats):
        for mode in ("reference", "optimized"):
            t = time.perf_counter()
            proc = subprocess.run([sys.executable, "-c", _COLD_CHILD, mode, str(root), str(a.threads)],
                                  cwd=str(repo), env=env, capture_output=True, text=True, check=True)
            row = json.loads(proc.stdout.strip().splitlines()[-1])
            row["process_wall_seconds"] = time.perf_counter() - t
            runs[mode].append(row)
    med = {m: statistics.median(r["process_wall_seconds"] for r in rows) for m, rows in runs.items()}
    return dict(threads=a.threads, repeats=a.repeats, runs=runs, median_process_wall_seconds=med,
                speedup=med["reference"] / med["optimized"],
                first_tokens_equal=all(r["first_tokens"] == runs["reference"][0]["first_tokens"]
                                       for rows in runs.values() for r in rows))


def stage_summarize(a):
    """Consolidate stage JSON files from --results DIR into one comparison table."""
    d = Path(a.results)
    load = lambda n: json.loads((d / n).read_text())["result"] if (d / n).exists() else None
    out = {"environment": load("env.json"), "rows": []}

    def row(name, ref_s, new_s, exact, note, **extra):
        out["rows"].append(dict(name=name, reference_seconds=ref_s, optimized_seconds=new_s,
                                speedup=(ref_s / new_s) if ref_s and new_s else None, exact=exact, note=note, **extra))
    for t in (2, 4):
        g = load(f"generation_subset_t{t}.json")
        if g:
            row(f"generation 12 prompts x 64 tokens, {t} threads", g["reference_seconds"], g["exact_seconds"],
                g["tokens_equal"], "exact_batch_greedy vs batch_greedy; full audit", peak_rss_mb=g["peak_rss_mb"],
                audit=g["audit"])
            f = g["fused_dequant"]
            row(f"generation + fused Numba dequant, {t} threads", g["reference_seconds"], f["exact_seconds"],
                f["tokens_equal"], "exact_batch_greedy inside fused_dequant")
            row(f"reference batch_greedy + fused Numba dequant, {t} threads", g["reference_seconds"],
                f["reference_path_seconds"], f["reference_path_tokens_equal"], "unchanged algorithm, fused dequant only")
    for t in (2, 4):
        g = load(f"generation_full_t{t}.json")
        if g:
            ref_s = sum(r.get("reference_seconds") or 0 for r in g["runs"].values()) or None
            row(f"full workload 212 prompts x 64 tokens, exact path {t} threads", ref_s, g["total_seconds"],
                all(r.get("tokens_equal_reference") for r in g["runs"].values()),
                "reference measured once at 2 threads (shared machine)", peak_rss_mb=g["peak_rss_mb"],
                fallbacks=sum(r["report"].get("fallback_count", 0) for r in g["runs"].values()))
    par = load("parallel_processes.json")
    if par:
        row("full workload, 2 independent processes x 2 threads vs 1 process x 4 threads", par["single_process_seconds"],
            par["parallel_wall_seconds"], par["tokens_equal_reference"], "historical and development panels in parallel")
    for name, label in (("ablation_t4.json", "AblationCache vs full forwards"),
                        ("ablation_fused_t4.json", "AblationCache inside fused_dequant vs full forwards")):
        ab = load(name)
        if ab:
            row(f"ablation sweep (baseline, 27 omissions, 56 mutes, restoration), 4 threads: {label}",
                ab["reference_seconds"], ab["cached_seconds"], ab["values_equal"] and ab["restoration_cached"], label,
                peak_rss_mb=ab["peak_rss_mb"])
    ck = {}
    for m in ("reference", "fast", "single_read"):
        rounds = [json.loads(f.read_text())["result"] for f in sorted(d.glob(f"checkpoint_{m}_r*.json"))]
        if rounds:
            ck[m] = dict(rounds[0], seconds=statistics.median(r["seconds"] for r in rounds),
                         peak_rss_mb=max(r["peak_rss_mb"] for r in rounds), rounds=len(rounds),
                         consistent=all(r["state_sha256"] == rounds[0]["state_sha256"] for r in rounds))
        else:
            ck[m] = None
    if ck["reference"]:
        for m in ("fast", "single_read"):
            if ck[m]:
                same = all(ck[m][k] == ck["reference"][k] for k in ("state_sha256", "rope_sha256", "module_types_sha256",
                                                                    "tokenizer_sha256"))
                row(f"checkpoint restore ({m})", ck["reference"]["seconds"], ck[m]["seconds"], same,
                    f"fresh process, warm page cache, median of {ck[m]['rounds']}", peak_rss_mb=ck[m]["peak_rss_mb"],
                    reference_peak_rss_mb=ck["reference"]["peak_rss_mb"])
    cs = load("cold_start_t4.json")
    if cs:
        row("cold start: process launch to first token, 4 threads", cs["median_process_wall_seconds"]["reference"],
            cs["median_process_wall_seconds"]["optimized"], cs["first_tokens_equal"],
            "fast_restore + exact_batch_greedy vs reference", runs=cs["runs"])
    wc = load("weight_cache_t4.json")
    g4 = load("generation_subset_t4.json")
    gf = load("generation_full_t4.json")
    if wc and g4:
        row("generation 12 prompts x 64 tokens, exact path + weight cache, 4 threads", g4["reference_seconds"],
            wc["subset_exact_seconds"], wc["subset_exact_tokens_equal"], "tokens vs saved reference ids",
            peak_rss_mb=wc["peak_rss_mb"])
        row("generation 12 prompts x 64 tokens, reference algorithm + weight cache, 4 threads", g4["reference_seconds"],
            wc["subset_reference_algorithm_seconds"], wc["subset_reference_algorithm_tokens_equal"],
            "unchanged batch_greedy, cached dequantized weights")
    if wc and gf:
        ref_s = sum(r.get("reference_seconds") or 0 for r in gf["runs"].values()) or None
        row("full workload 212 prompts x 64 tokens, exact path + weight cache, 4 threads", ref_s, wc["full_seconds"],
            all(v["tokens_equal_reference"] for v in wc["full"].values()),
            "reference measured once at 2 threads (shared machine)", peak_rss_mb=wc["peak_rss_mb"])
    for name, label in (("ablation_cache_t4.json", "AblationCache inside weight_cache vs full forwards"),):
        ab = load(name)
        if ab:
            row(f"ablation sweep (baseline, 27 omissions, 56 mutes, restoration), 4 threads: {label}",
                ab["reference_seconds"], ab["cached_seconds"], ab["values_equal"] and ab["restoration_cached"], label,
                peak_rss_mb=ab["peak_rss_mb"])
    tr = load("training_step_t4.json")
    if tr:
        row("training step (forward + backward, 9x117 probe), 4 threads", tr["reference_step_seconds"],
            tr["fused_step_seconds"], tr["loss_and_gradients_bitwise_equal"], "fused Numba dequant inside training forward",
            peak_rss_mb=tr["peak_rss_mb"])
    out["threads"] = load("threads.json")
    out["backends"] = load("backends_t2.json")
    return out


def stage_save_checkpoint(a):
    torch, tok, hist, dev, model, _ = _setup(a.threads)
    from vincent.neural_fusion.vincent_native.architecture import save_vincent_checkpoint
    t = time.perf_counter()
    manifest = save_vincent_checkpoint(model, tok, Path(a.ckpt), extra_provenance={"synthetic_benchmark": True})
    return dict(seconds=time.perf_counter() - t, payload_bytes=manifest["payload_bytes"], shards=len(manifest["shard_sha256"]))


STAGES = {f.__name__[6:]: f for f in (stage_env, stage_generation_subset, stage_generation_full, stage_ablation,
                                       stage_threads, stage_backends, stage_checkpoint, stage_save_checkpoint,
                                       stage_cold_start, stage_summarize, stage_training_step,
                                       stage_weight_cache)}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=sorted(STAGES))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out")
    p.add_argument("--ref")
    p.add_argument("--ckpt")
    p.add_argument("--mode", default="reference")
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--results")
    p.add_argument("--panels")
    p.add_argument("--fused", action="store_true")
    p.add_argument("--cache", action="store_true")
    a = p.parse_args(argv)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    # Numba's default OpenMP layer was measured to slow PyTorch 2.6-97x in the same process.
    os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
    t = time.perf_counter()
    result = STAGES[a.stage](a)
    result = {"stage": a.stage, "wall_seconds": time.perf_counter() - t, "result": result}
    text = json.dumps(result, indent=2, sort_keys=True, default=str)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
