#!/usr/bin/env python3
"""Staged real-weight experiments for Qwen3-Coder-480B-A35B-Instruct streaming inference.

Stages: retrieval | router | expert | layer | full.  Each writes a sanitized JSON receipt.
No credentials are used; only public Hugging Face files at a pinned revision are read.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q480 import EXPECTED_SHARDS, EXPECTED_TENSORS, EXPECTED_TOTAL_SIZE, MODEL_REPO, PINNED_REVISION  # noqa: E402
from q480.engine import Cfg, Checkpoint, StreamingModel, expert_forward, peak_rss_mb, rmsnorm, route  # noqa: E402
from q480.rangeio import Accounting, ByteBudgetExceeded, RangeClient, TensorStore, parse_header  # noqa: E402

from q480.range_cache import RangeCache, admit_shared_ram_mib  # noqa: E402
from progress_receipt import atomic_json  # noqa: E402

SMALL_FILES = ["config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json", "vocab.json",
               "merges.txt", "chat_template.jinja", "model.safetensors.index.json"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def du(path):
    tot = 0
    for r, _, fs in os.walk(path):
        for f in fs:
            try:
                tot += os.path.getsize(os.path.join(r, f))
            except OSError:
                pass
    return tot


class Meter:
    def __init__(self, acct, work_dir, client=None):
        self.acct, self.work_dir = acct, work_dir
        self.client = client
        self.t0, self.c0 = time.time(), time.process_time()
        self.n_cpu = os.cpu_count()

    def report(self):
        wall = time.time() - self.t0
        cpu = time.process_time() - self.c0
        snap = self.acct.snapshot()
        return {"wall_seconds": round(wall, 2), "process_cpu_seconds": round(cpu, 2),
                "avg_cpu_cores_used": round(cpu / wall, 3) if wall else None, "logical_cpus": self.n_cpu,
                "peak_rss_mb": round(peak_rss_mb(), 1), "network": snap,
                "network_mb_per_s_effective": round(snap["bytes"] / 1e6 / wall, 2) if wall else None,
                "work_dir_bytes": du(self.work_dir), "cost_usd": 0.0,
                "disk_cache": self.client.snapshot() if isinstance(self.client, RangeCache) else None}


def cpu_mem():
    model, mem = None, None
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                mem = int(line.split()[1]) * 1024
                break
    except OSError:
        pass
    return {"cpu_model": model, "mem_total_bytes": mem}


def env_info():
    import transformers
    return {**cpu_mem(), **{"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
            "platform": platform.platform(), "torch_threads": torch.get_num_threads(),
            "github_run_id": os.environ.get("GITHUB_RUN_ID"), "github_sha": os.environ.get("GITHUB_SHA"),
            "runner": os.environ.get("RUNNER_NAME"), "runner_os": os.environ.get("RUNNER_OS")}}


def fetch_small(client, name, dest):
    rec = client.resolve(name)
    buf = bytes(client.get_range(name, 0, rec["size"]))
    with open(os.path.join(dest, name), "wb") as f:
        f.write(buf)
    return {"file": name, "bytes": len(buf), "sha256": hashlib.sha256(buf).hexdigest(),
            "lfs_sha256": rec["meta"]["x_linked_etag"] or None}


def setup(args):
    os.makedirs(args.work, exist_ok=True)
    acct = Accounting(max_bytes=args.max_response_bytes)
    client = RangeClient(args.base, args.repo, args.revision, acct, timeout=300, max_retries=args.max_range_attempts)
    meta_dir = os.path.join(args.work, "meta")
    os.makedirs(meta_dir, exist_ok=True)
    files = []
    for n in (args.small_files or SMALL_FILES):
        files.append(fetch_small(client, n, meta_dir))
    cfgd = json.load(open(os.path.join(meta_dir, "config.json")))
    idx = json.load(open(os.path.join(meta_dir, "model.safetensors.index.json")))
    disk_gb = getattr(args, "disk_cache_gb", 0)
    if not math.isfinite(disk_gb) or disk_gb < 0:
        raise ValueError("invalid disk cache size")
    ram_budget = admit_shared_ram_mib(getattr(args, "shared_ram_cache_mib", 0))
    if disk_gb or ram_budget:
        if (args.repo, args.revision) != (MODEL_REPO, PINNED_REVISION):
            raise ValueError("shared cache restricted to pinned public model")
        client = RangeCache(client, args.work, int(disk_gb * (1 << 30)),
                            admission=getattr(args, "disk_cache_admission", "shared-only"), ram_budget=ram_budget)
        args._disk_cache = client
    store = TensorStore(client, idx["weight_map"], cache_bytes=int(args.cache_gb * (1 << 30)), workers=args.workers,
                        header_dir=os.path.join(args.work, "headers"), verify_double=args.verify_double,
                        prefetch_window=min(2, args.workers))
    args._store = store
    return acct, client, store, cfgd, idx, files, meta_dir


def write_receipt(args, name, body):
    body = {"stage": name, "repo": args.repo, "revision": args.revision, "env": env_info(), **body}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    atomic_json(args.out, body)
    log("receipt", args.out)
    return body


def stage_retrieval(args):
    acct, client, store, cfgd, idx, files, _ = setup(args)
    m = Meter(acct, args.work, client)
    real = args.repo == MODEL_REPO
    wm = idx["weight_map"]
    shards = sorted(set(wm.values()))
    checks = {"index_tensors": len(wm), "index_shards": len(shards), "index_total_size": idx["metadata"]["total_size"]}
    if real:
        assert len(wm) == EXPECTED_TENSORS and len(shards) == EXPECTED_SHARDS
        assert idx["metadata"]["total_size"] == EXPECTED_TOTAL_SIZE
    cfg = Cfg(cfgd)
    t0 = time.time()
    names, total = set(), 0
    shard_rows = []
    with ThreadPoolExecutor(args.workers * 2) as pool:
        heads = list(pool.map(store.header, shards))
    for s, h in zip(shards, heads):
        rec = client.resolve(s)
        for n, t in h["tensors"].items():
            names.add(n)
            total += t["data_offsets"][1] - t["data_offsets"][0]
        shard_rows.append({"shard": s, "file_size": h["file_size"], "header_len": h["header_len"],
                           "header_sha256": h["header_sha256"], "lfs_sha256": rec["meta"]["x_linked_etag"],
                           "repo_commit": rec["meta"]["x_repo_commit"]})
    checks.update({"header_names_equal_index": names == set(wm), "header_data_bytes": total,
                   "header_total_equals_index_total": total == idx["metadata"]["total_size"],
                   "all_shard_commits": sorted({r["repo_commit"] for r in shard_rows if r["repo_commit"]}),
                   "all_headers_validated_seconds": round(time.time() - t0, 1)})
    assert checks["header_names_equal_index"] and checks["header_total_equals_index_total"]
    # targeted tensors, each fetched twice independently with fresh CDN resolution
    store.verify_double = True
    pick = ["model.norm.weight", "lm_head.weight"] if args.fetch_big else ["model.norm.weight"]
    last = cfg.layers - 1
    for L in sorted({0, cfg.layers // 2, last}):
        pre = f"model.layers.{L}."
        pick += [pre + "input_layernorm.weight", pre + "post_attention_layernorm.weight", pre + "mlp.gate.weight",
                 pre + "self_attn.q_norm.weight", pre + "self_attn.k_norm.weight"]
        pick += [pre + f"mlp.experts.{args.probe_expert}.{n}_proj.weight" for n in ("gate", "up", "down")]
    t1 = time.time()
    b1 = acct.snapshot()["bytes"]
    store.get_many(pick)
    sel_secs = time.time() - t1
    sel_bytes = acct.snapshot()["bytes"] - b1
    rows = store.get_rows("model.embed_tokens.weight", [0, 1, cfg.vocab - 1])
    checks["embedding_rows_shape"] = list(rows.shape)
    checks["targeted_tensors"] = {n: store.ledger[n] for n in pick}
    checks["targeted_fetch_seconds_including_double_fetch"] = round(sel_secs, 2)
    checks["targeted_fetch_bytes_including_double_fetch"] = sel_bytes
    # throughput probes: sequential single stream vs parallel streams of expert-sized reads
    store.verify_double = False
    probe = [[f"model.layers.{L}.mlp.experts.{e}.{n}_proj.weight" for n in ("gate", "up", "down")]
             for L, e in [(l % cfg.layers, ee % cfg.experts) for l, ee in [(1, 11), (2, 12), (3, 13), (4, 14)]]]
    t2 = time.time()
    b2 = acct.snapshot()["bytes"]
    store.get_many(probe[0])
    seq_s = time.time() - t2
    seq_b = acct.snapshot()["bytes"] - b2
    t3 = time.time()
    b3 = acct.snapshot()["bytes"]
    for g in probe[1:]:
        store.prefetch(g)
    for g in probe[1:]:
        [store.get(n) for n in g]
    par_s = time.time() - t3
    par_b = acct.snapshot()["bytes"] - b3
    checks["throughput_single_stream_mb_s"] = round(seq_b / 1e6 / seq_s, 1)
    checks["throughput_parallel_mb_s"] = round(par_b / 1e6 / par_s, 1)
    checks["throughput_parallel_streams"] = len(probe) - 1
    # whole-shard stream hash vs LFS sha256 (validates the range chain end to end)
    if args.hash_shard:
        s = args.hash_shard
        rec = client.resolve(s)
        h = hashlib.sha256()
        got = 0
        t4 = time.time()
        step = 64 << 20
        while got < rec["size"]:
            n = min(step, rec["size"] - got)
            h.update(client.get_range(s, got, n))
            got += n
        checks["whole_shard_hash"] = {"shard": s, "bytes": got, "sha256": h.hexdigest(), "lfs_sha256": rec["meta"]["x_linked_etag"],
                                      "match": h.hexdigest() == rec["meta"]["x_linked_etag"],
                                      "seconds": round(time.time() - t4, 1)}
    return write_receipt(args, "retrieval", {"small_files": files, "checks": checks, "shards": shard_rows,
                                             "meter": m.report()})


def gen_ids(cfg, n, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, cfg.vocab, (n,), generator=g).tolist()


def stage_router(args):
    from q480.official_ref import official_rmsnorm, official_router
    acct, client, store, cfgd, idx, files, _ = setup(args)
    m = Meter(acct, args.work, client)
    cfg = Cfg(cfgd)
    ids = gen_ids(cfg, 16, 7)
    emb = store.get_rows("model.embed_tokens.weight", ids)
    g = torch.Generator().manual_seed(11)
    gauss = torch.randn(256, cfg.hidden, generator=g).to(torch.bfloat16)
    rows = []
    for L in range(cfg.layers):
        gate, pn = store.get_many([f"model.layers.{L}.mlp.gate.weight", f"model.layers.{L}.post_attention_layernorm.weight"])
        for tag, x in (("embedding_norm", official_rmsnorm(pn, cfg.eps, emb.unsqueeze(0)).squeeze(0)), ("gaussian", gauss)):
            logits, rw, sel = route(cfg, x, gate)
            o_logits, dense = official_router(cfgd, gate, x)
            mine = torch.zeros(x.shape[0], cfg.experts, dtype=torch.bfloat16).scatter_(1, sel, rw)
            o_sel = torch.topk(dense.float(), cfg.topk, dim=-1).indices.sort(-1).values
            same_sets = bool(torch.equal(sel.sort(-1).values, o_sel))
            rows.append({"layer": L, "input": tag, "tokens": int(x.shape[0]),
                         "logits_bit_identical": bool(torch.equal(logits, o_logits.reshape(logits.shape))),
                         "weights_bit_identical": bool(torch.equal(mine, dense)), "expert_sets_equal": same_sets,
                         "unique_experts": int(sel.unique().numel()),
                         "weight_sum_min": float(rw.float().sum(-1).min()), "weight_sum_max": float(rw.float().sum(-1).max())})
        store.drop([f"model.layers.{L}.mlp.gate.weight", f"model.layers.{L}.post_attention_layernorm.weight"])
    ok = all(r["logits_bit_identical"] and r["weights_bit_identical"] and r["expert_sets_equal"] for r in rows)
    return write_receipt(args, "router", {"all_bit_identical": ok, "rows": rows, "token_ids": ids, "small_files": files,
                                          "meter": m.report()})


def stage_expert(args):
    from q480.official_ref import diff_stats, official_expert
    acct, client, store, cfgd, idx, files, _ = setup(args)
    m = Meter(acct, args.work, client)
    cfg = Cfg(cfgd)
    g = torch.Generator().manual_seed(5)
    rows = []
    layers = [int(x) for x in args.layers.split(",")]
    for L in layers:
        gate = store.get(f"model.layers.{L}.mlp.gate.weight")
        x = (torch.randn(6, cfg.hidden, generator=g) * 1.5).to(torch.bfloat16)
        _, _, sel = route(cfg, x, gate)
        experts = sorted(sel.unique().tolist())[: args.experts_per_layer]
        for e in experts:
            names = [f"model.layers.{L}.mlp.experts.{e}.{n}_proj.weight" for n in ("gate", "up", "down")]
            t0 = time.time()
            wg, wu, wd = store.get_many(names)
            fetch_s = time.time() - t0
            t1 = time.time()
            mine = expert_forward(x, wg, wu, wd)
            comp_s = time.time() - t1
            off = official_expert(cfgd, wg, wu, wd, x)
            ref32 = expert_forward(x.float(), wg.float(), wu.float(), wd.float())
            ref64 = expert_forward(x.double(), wg.double(), wu.double(), wd.double())
            d = diff_stats(mine, off)
            d.update({"layer": L, "expert": e, "fetch_seconds": round(fetch_s, 2), "compute_seconds": round(comp_s, 4),
                      "bf16_vs_fp32_max_abs": float((mine.float() - ref32).abs().max()),
                      "bf16_vs_fp64_max_abs": float((mine.double() - ref64).abs().max()),
                      "bf16_vs_fp64_rel_rmse": float(((mine.double() - ref64).pow(2).mean().sqrt() / ref64.pow(2).mean().sqrt())),
                      "weights_sha256": [store.ledger[n]["sha256"] for n in names]})
            rows.append(d)
            store.drop(names)
    return write_receipt(args, "expert", {"all_bit_identical": all(r["bit_identical"] for r in rows), "rows": rows,
                                          "small_files": files, "meter": m.report()})


def stage_layer(args):
    from q480.official_ref import LayerComparator
    acct, client, store, cfgd, idx, files, _ = setup(args)
    m = Meter(acct, args.work, client)
    cfg = Cfg(cfgd)
    sm = StreamingModel(cfg, store, window=args.window, attn=args.attn)
    cmpr = LayerComparator(cfgd, sm, impls=("eager", "sdpa"))
    ids = gen_ids(cfg, args.tokens, 3)
    rows = []
    for L in [int(x) for x in args.layers.split(",")]:
        emb = store.get_rows("model.embed_tokens.weight", ids).unsqueeze(0)
        from q480.engine import rope_cos_sin
        cos, sin = rope_cos_sin(cfg, torch.arange(len(ids)), emb.dtype)
        cmpr.caches = {i: type(c)(config=cmpr.cfgs[i]) for i, c in cmpr.caches.items()}
        cmpr.set_step(0, len(ids))
        t0 = time.time()
        out, info = sm.layer_forward(L, emb, {}, cos, sin, hook=cmpr)
        info["layer_input"] = "embedding_rows" if L == 0 else "embedding_rows_as_synthetic_input"
        info["total_seconds"] = round(time.time() - t0, 2)
        rows.append(info)
        log("layer", L, info)
    ok = all(r["compare"][args.attn]["bit_identical"] for r in rows)
    return write_receipt(args, "layer", {"attn": args.attn, "primary_bit_identical": ok, "eager_bit_identical": ok, "token_ids": ids, "rows": rows, "small_files": files,
                                         "meter": m.report()})


def stage_full(args):
    from q480.official_ref import LayerComparator
    from transformers import AutoTokenizer
    stage_started = time.time()
    acct, client, store, cfgd, idx, files, meta_dir = setup(args)
    m = Meter(acct, args.work, client)
    cfg = Cfg(cfgd)
    tok = AutoTokenizer.from_pretrained(meta_dir)
    if args.chat:
        text = tok.apply_chat_template([{"role": "user", "content": args.prompt}], tokenize=False, add_generation_prompt=True)
    else:
        text = args.prompt
    ids = tok(text, add_special_tokens=False)["input_ids"]
    sm = StreamingModel(cfg, store, window=args.window, log=log, attn=args.attn)
    ck = Checkpoint(os.path.join(args.work, "ckpt")) if args.checkpoint else None
    state_path = os.path.join(args.work, "ckpt", "gen.json")
    if ck:
        ck.bind_identity({"repo": args.repo, "revision": args.revision, "attn": args.attn,
                          "prompt_ids": ids, "metadata": files})
    gen, pos, cur = [], 0, list(ids)
    resumed = bool(ck and os.path.exists(os.path.join(args.work, "ckpt", "state.json")))
    if ck and os.path.exists(state_path):
        st = json.load(open(state_path))
        if st["prompt_ids"] != ids:
            raise ValueError("generation checkpoint prompt mismatch")
        gen, pos, cur, resumed = st["generated"], st["pos"], st["cur"], True
        if not gen or pos != len(ids) + len(gen) - 1 or cur != [gen[-1]] or any(not isinstance(i, int) or not 0 <= i < cfg.vocab for i in gen):
            raise ValueError("generation checkpoint inconsistent")
        log("resuming", st)
    kvs = [{} for _ in range(cfg.layers)]
    cmpr = LayerComparator(cfgd, sm, impls=(args.attn,), paired=getattr(args, "compare_single_read", False)) if (args.compare and not resumed) else None
    deadline = stage_started + args.deadline_minutes * 60 if args.deadline_minutes else None
    token_rows = []
    abort_reason = None
    eos = cfg.eos if isinstance(cfg.eos, list) else ([] if cfg.eos is None else [cfg.eos])
    finished = bool(gen and gen[-1] in eos)
    def progress(next_layer):
        rows = [l["compare"][args.attn] for l in sm.stats["layers"] if "compare" in l]
        atomic_json(args.out + ".progress.json", {
            "status": "IN_PROGRESS", "scope": "last_completed_boundary",
            "comparison_mode": "paired_single_read" if getattr(args, "compare_single_read", False) else "legacy",
            "stage": "full", "repo": args.repo, "revision": args.revision,
            "github_run_id": os.environ.get("GITHUB_RUN_ID"),
            "github_sha": os.environ.get("GITHUB_SHA"),
            "generated_token_ids": list(gen), "prompt_token_count": len(ids),
            "next_layer": next_layer, "num_layers": cfg.layers,
            "layers_compared": len(rows),
            "layers_bit_identical": sum(c["bit_identical"] for c in rows),
            "layers_router_logits_identical": sum(c["router_logits_identical"] for c in rows),
            "layers_expert_order_identical": sum(c["expert_order_identical"] for c in rows),
            "max_abs_over_layers": max((c["max_abs"] for c in rows), default=None),
            "per_token": list(token_rows), "transport": store.transport_snapshot(),
            "meter": m.report(), "stage_elapsed_seconds": round(time.time()-stage_started,2),
        })
    progress(0)
    while len(gen) < args.new_tokens and not finished:
        if deadline is not None and time.time() >= deadline:
            abort_reason = "WALL_CLOCK_DEADLINE"
            break
        t0 = time.time()
        b0 = acct.snapshot()["bytes"]
        if cmpr:
            cmpr.set_step(pos, len(cur))
        try:
            logits, nxt_layer = sm.forward(cur, kvs, pos, ckpt=ck, deadline=deadline, hook=cmpr, progress=progress)
        except ByteBudgetExceeded:
            abort_reason = "RESPONSE_BODY_BYTE_BUDGET"
            log("hard response-body byte budget reached; aborting without retry")
            break
        if logits is None:
            abort_reason = "WALL_CLOCK_DEADLINE"
            log("deadline reached at layer", nxt_layer)
            break
        pos += len(cur)
        top = torch.topk(logits[0, -1].float(), 5)
        nxt = int(top.indices[0])
        gen.append(nxt)
        token_rows.append({"step": len(gen), "input_tokens": len(cur), "token_id": nxt,
                           "top5": [[int(i), round(float(v), 4)] for i, v in zip(top.indices, top.values)],
                           "seconds": round(time.time() - t0, 1), "network_bytes": acct.snapshot()["bytes"] - b0})
        cur = [nxt]
        progress(0)
        if ck:
            json.dump({"prompt_ids": ids, "generated": gen, "pos": pos, "cur": cur}, open(state_path + ".tmp", "w"))
            os.replace(state_path + ".tmp", state_path)
            for f in ("state.json",):
                p = os.path.join(args.work, "ckpt", f)
                if os.path.exists(p):
                    os.remove(p)
        if cfg.eos is not None and nxt in (cfg.eos if isinstance(cfg.eos, list) else [cfg.eos]):
            finished = True
            break
    layer_cmp = [l["compare"][args.attn] for l in sm.stats["layers"] if "compare" in l]
    summary = {"layers_compared": len(layer_cmp),
               "layers_bit_identical": sum(1 for c in layer_cmp if c["bit_identical"]),
               "layers_router_logits_identical": sum(1 for c in layer_cmp if c["router_logits_identical"]),
               "layers_expert_order_identical": sum(1 for c in layer_cmp if c["expert_order_identical"]),
               "max_abs_over_layers": max([c["max_abs"] for c in layer_cmp], default=None),
               "layer_comparison_rows_sha256": hashlib.sha256(
                   json.dumps(layer_cmp, sort_keys=True, separators=(",", ":")).encode("utf-8")
               ).hexdigest()}
    body = {"attn": args.attn, "comparison_mode": "paired_single_read" if getattr(args, "compare_single_read", False) else "legacy", "prompt": args.prompt, "chat_template": args.chat, "prompt_token_ids": ids, "generated_token_ids": gen,
            "generated_text": tok.decode(gen), "resumed": resumed, "finished_eos": finished,
            "complete": len(gen) >= args.new_tokens or finished,
            "status": "COMPLETE" if (len(gen) >= args.new_tokens or finished) else "INCOMPLETE",
            "abort_reason": abort_reason, "per_token": token_rows,
            "official_module_comparison": summary, "experts_loaded": sm.stats["experts_loaded"],
            "cache": {"hits": store.hits, "misses": store.misses},
            "transport": store.transport_snapshot(), "small_files": files, "meter": m.report()}
    if args.keep_layer_rows:
        body["layer_rows"] = sm.stats["layers"]
    return write_receipt(args, "full", body)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["retrieval", "router", "expert", "layer", "full"])
    p.add_argument("--base", default="https://huggingface.co")
    p.add_argument("--repo", default=MODEL_REPO)
    p.add_argument("--revision", default=PINNED_REVISION)
    p.add_argument("--work", default="work_q480")
    p.add_argument("--out", default="receipts/stage.json")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cache-gb", type=float, default=3.0)
    p.add_argument("--disk-cache-gb", type=float, default=0, help="optional exact-byte cache; capped by free disk")
    p.add_argument("--shared-ram-cache-mib", type=int, default=0,
                   help="opt-in shared-only RAM tier; 0-512 MiB reviewed CPU profile")
    p.add_argument("--disk-cache-admission", choices=["shared-only", "repeat", "all"], default="shared-only",
                   help="avoid one-use expert writes by default when disk cache is enabled")
    p.add_argument("--window", type=int, default=4)
    p.add_argument("--verify-double", action="store_true")
    p.add_argument("--small-files", nargs="*")
    p.add_argument("--probe-expert", type=int, default=7)
    p.add_argument("--fetch-big", action="store_true")
    p.add_argument("--hash-shard", default=None)
    p.add_argument("--layers", default="0,31,61")
    p.add_argument("--experts-per-layer", type=int, default=2)
    p.add_argument("--tokens", type=int, default=4)
    p.add_argument("--prompt", default="def")
    p.add_argument("--chat", action="store_true")
    p.add_argument("--new-tokens", type=int, default=1)
    p.add_argument("--compare", action="store_true")
    p.add_argument("--compare-single-read", action="store_true",
                   help="opt-in paired full-layer reference, shares immutable expert tensor reads")
    p.add_argument("--checkpoint", action="store_true")
    p.add_argument("--deadline-minutes", type=float, default=0)
    p.add_argument("--max-response-bytes", type=int, default=0,
                   help="hard cap on cumulative HTTP response-body bytes; 0 disables the cap")
    p.add_argument("--max-range-attempts", type=int, default=6,
                   help="total attempts per range request, including the first attempt")
    p.add_argument("--keep-layer-rows", action="store_true")
    p.add_argument("--attn", default="eager", choices=["eager", "sdpa"])
    a = p.parse_args()
    if a.compare_single_read and (not a.compare or a.stage != "full" or a.checkpoint):
        p.error("paired comparison requires --stage full --compare and no checkpoint/resume")
    if a.max_response_bytes < 0 or a.max_range_attempts < 1:
        p.error("invalid response byte budget or range attempt count")
    torch.set_grad_enabled(False)
    log("stage", a.stage, "repo", a.repo, "rev", a.revision)
    {"retrieval": stage_retrieval, "router": stage_router, "expert": stage_expert, "layer": stage_layer,
     "full": stage_full}[a.stage](a)


if __name__ == "__main__":
    main()
