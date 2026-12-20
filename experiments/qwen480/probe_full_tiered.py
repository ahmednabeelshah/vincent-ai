#!/usr/bin/env python3
"""Exact original Qwen480 two-token end-to-end, one bounded CPU job."""
import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer
from q480 import MODEL_REPO, PINNED_REVISION, EXPECTED_TENSORS, EXPECTED_SHARDS, EXPECTED_TOTAL_SIZE
from q480.engine import Cfg, StreamingModel, peak_rss_mb
from q480.official_ref import LayerComparator
from q480.rangeio import TensorStore
from q480.range_cache import admit_shared_ram_mib
from q480.tiered_cache import TieredRangeCache
from probe_real_layer import ReadBudget, BoundedClient
from run_stage import SMALL_FILES, fetch_small, Meter, env_info

GIB = 1 << 30
REQUEST = {
    "id": "003-two-token-full-cache", "repo": MODEL_REPO, "revision": PINNED_REVISION,
    "prompt": "def", "max_new_tokens": 2, "attn": "eager", "workers": 16,
    "window": 8, "tensor_cache_gib": 6, "shared_cache_gib": 4,
    "expert_cache_gib": 2, "shared_ram_mib": 512,
    "max_source_bytes": 150 * GIB, "deadline_seconds": 660,
    "controller_activation": False
}

def run(request, report):
    if request != REQUEST:
        raise ValueError("unreviewed full-model request")
    if os.environ.get("GITHUB_ACTIONS") != "true" or os.environ.get("RUNNER_OS") != "Linux":
        raise RuntimeError("GitHub Linux CPU runner required")
    if torch.cuda.is_available() or torch.version.cuda is not None:
        raise RuntimeError("CPU build required")
    torch.set_num_threads(4)
    budget = ReadBudget(request["max_source_bytes"])
    transport = BoundedClient(budget)
    report["request"] = request
    report["per_token"] = []
    report["env"] = env_info()
    deadline = time.time() + request["deadline_seconds"]
    try:
        with tempfile.TemporaryDirectory(prefix="q480-full-tiered-") as d:
            work = Path(d)
            cache = TieredRangeCache(transport, work, shared_bytes=4*GIB, expert_bytes=2*GIB,
                                     ram_bytes=admit_shared_ram_mib(512))
            store = None
            try:
                meter = Meter(transport.acct, work, cache)
                meta = work / "meta"
                meta.mkdir()
                files = [fetch_small(cache, n, meta) for n in SMALL_FILES]
                cfgd = json.loads((meta/"config.json").read_text())
                idx = json.loads((meta/"model.safetensors.index.json").read_text())
                wm = idx["weight_map"]
                if len(wm) != EXPECTED_TENSORS or len(set(wm.values())) != EXPECTED_SHARDS or idx["metadata"]["total_size"] != EXPECTED_TOTAL_SIZE:
                    raise ValueError("pinned weight index inventory changed")
                cfg = Cfg(cfgd)
                if (cfg.layers, cfg.experts, cfg.topk) != (62, 160, 8):
                    raise ValueError("architecture changed")
                store = TensorStore(cache, wm, cache_bytes=6*GIB, workers=16, header_dir=str(work/"headers"))
                tok = AutoTokenizer.from_pretrained(meta, local_files_only=True)
                ids = tok(request["prompt"], add_special_tokens=False)["input_ids"]
                if len(ids) != 1:
                    raise ValueError("prompt length differs from reviewed envelope")
                model = StreamingModel(cfg, store, window=8, attn="eager")
                reference = LayerComparator(cfgd, model, impls=("eager",))
                kvs = [{} for _ in range(cfg.layers)]
                pos, cur, generated = 0, ids, []
                with torch.inference_mode():
                    for step in range(2):
                        if time.time() >= deadline:
                            break
                        start = time.monotonic()
                        before = transport.acct.snapshot()
                        reference.set_step(pos, len(cur))
                        logits, next_layer = model.forward(cur, kvs, pos, deadline=deadline, hook=reference)
                        if logits is None:
                            report["partial_layer_count"] = next_layer
                            break
                        comparisons = [row["compare"]["eager"] for row in model.stats["layers"][-cfg.layers:]]
                        if len(comparisons) != cfg.layers or not all(c["bit_identical"] and c["router_logits_identical"] and c["expert_order_identical"] for c in comparisons):
                            raise ValueError("official layer or native routing parity failed")
                        if logits.dtype != torch.bfloat16 or not torch.isfinite(logits).all():
                            raise ValueError("invalid original precision logits")
                        token = int(torch.topk(logits[0,-1].float(), 1).indices[0])
                        generated.append(token)
                        after = transport.acct.snapshot()
                        report["per_token"].append({"step":step+1,"token_id":token,
                            "elapsed_seconds":time.monotonic()-start,
                            "source_bytes":after["bytes"]-before["bytes"],
                            "layers_bit_identical":len(comparisons),
                            "cache":cache.snapshot()})
                        pos += len(cur)
                        cur = [token]
                        eos = cfg.eos if isinstance(cfg.eos,list) else [cfg.eos]
                        if token in eos:
                            break
                report["generated_token_ids"] = generated
                report["generated_text"] = tok.decode(generated)
                report["prompt_ids"] = ids
                report["metadata"] = files
                report["complete_480b_forward"] = bool(generated)
                report["complete_two_token_benchmark"] = len(generated) == 2
                report["official_layer_steps_bit_identical"] = sum(x["layers_bit_identical"] for x in report["per_token"])
                report["meter"] = meter.report()
                report["status"] = "PASS" if len(generated) == 2 else "INCOMPLETE"
            finally:
                if store is not None:
                    store.pool.shutdown(wait=True, cancel_futures=True)
                report["cache_final"] = cache.snapshot()
                cache.close()
    finally:
        report["charged_source_bytes"] = budget.used
        report["network"] = transport.acct.snapshot()
        report["peak_rss_mb"] = peak_rss_mb()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--request", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = {"status":"HOLD", "cost_usd":0, "github_run_id":os.getenv("GITHUB_RUN_ID"),
              "head_sha":os.getenv("GITHUB_SHA"), "complete_480b_forward":False,
              "controller_activation":False, "quality_claim_allowed":False}
    try:
        request = json.loads(args.request.read_text())
        if args.request.stem != request.get("id"):
            raise ValueError("request identity")
        run(request, report)
    except Exception as exc:
        report["error_type"] = type(exc).__name__
    finally:
        args.out.write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False)+"\n")
    if report["status"] != "PASS":
        raise SystemExit(1)

if __name__ == "__main__":
    main()
