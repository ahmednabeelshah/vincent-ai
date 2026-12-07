"""ws_gpu: GPU memory/throughput estimates + CPU calibration -> docs/results/ws_gpu.json, configs/gpu/*.yaml, docs/research/ws_gpu.md (tables).
Run: PYTHONPATH=. nice python experiments/ws_gpu.py   (CPU only, ~1 min). All GPU numbers are ESTIMATES, none measured on a GPU."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
import sys
import time
from dataclasses import asdict, replace

import torch
import yaml

torch.set_num_threads(1)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from vincent.training.estimator import ModelSpec, TrainPlan, estimate_memory
from vincent.training.gpu import GPUS, ALL_SPECS, Plan, flash_attention_support, infer_estimate, recommend, train_memory, train_time
from vincent.training.gpu.calib import activation_scaling, meta_param_count

CFG = {"rtx_pro_6000_blackwell": {"seq": 4096, "host": 256.0}, "a10g": {"seq": 2048, "host": 64.0}}
GT = 262144
METHODS = ("full", "lora", "qlora")


def calibration():
    t0 = time.time()
    counts = {n: {"meta_params": meta_param_count(s), "formula_params": int(s.params()["total"])} for n, s in ALL_SPECS.items()}
    for v in counts.values():
        v["rel_err"] = abs(v["meta_params"] - v["formula_params"]) / v["meta_params"]
    tiny = [ModelSpec("t1", 2, 64, 4, 2, 16, 128, vocab=256, tie_embeddings=True), ModelSpec("t2", 2, 96, 6, 2, 16, 384, vocab=256),
            ModelSpec("t3", 2, 128, 8, 4, 32, 256, vocab=256, tie_embeddings=True), ModelSpec("t4", 2, 64, 4, 4, 16, 64, vocab=256)]
    act = {s.name: activation_scaling(s, seq=48, batch=1) for s in tiny}
    act["tiny_moe"] = activation_scaling(ModelSpec("tmoe", 2, 64, 4, 2, 16, 32, vocab=256, n_experts=4, top_k=2), seq=48, batch=1)
    return {"param_counts": counts, "activation": act, "seconds": round(time.time() - t0, 1)}


def main():
    out = {"note": "ESTIMATES. Nothing measured on GPU. See docs/research/ws_gpu.md", "calibration": calibration(), "flash": {a: flash_attention_support(a) for a in ("ampere_sm86", "blackwell_sm120")},
           "train": {}, "inference": {}, "fsdp": [], "offload_demo": []}
    os.makedirs(os.path.join(ROOT, "configs/gpu"), exist_ok=True)
    for gname, gpu in GPUS.items():
        c = CFG[gname]
        for mname, spec in ALL_SPECS.items():
            rec = {m: recommend(spec, gpu, m, 1, c["seq"], GT, c["host"]) for m in METHODS}
            out["train"][f"{gname}/{mname}"] = rec
            inf = {}
            for dt in ("bf16", "fp8", "int8", "nf4"):
                for kv in ("bf16", "fp8"):
                    inf[f"w_{dt}/kv_{kv}"] = infer_estimate(spec, gpu, dt, kv, 8192) if not (kv == "fp8" and gpu.fp8_tflops == 0) else {"error": "fp8 KV not planned on Ampere"}
            out["inference"][f"{gname}/{mname}"] = inf
            cfg = {"gpu": gname, "model": mname, "status": "ESTIMATE (not measured)", "seq_len": c["seq"], "global_batch_tokens": GT, "host_ram_gib_assumed": c["host"],
                   "attention_backends": flash_attention_support(gpu.arch), "train": {m: (r["plan"] or "no fitting plan") for m, r in rec.items()},
                   "inference_ctx8192": {k: {kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in inf.items()},
                   "confidence": {"weights/optimizer memory": "high", "activations": "medium (CPU-calibrated 2-12%, GPU fused kernels differ)", "throughput": "low (MFU assumed)",
                                  "offload": "low", "blackwell flash-attn": "low"}}
            with open(os.path.join(ROOT, f"configs/gpu/{gname}__{mname}.yaml"), "w") as f:
                yaml.safe_dump(cfg, f, sort_keys=False, width=140)
    for mname in ("Generic-70B", "Qwen3-235B-A22B"):
        for gname, ns in (("rtx_pro_6000_blackwell", (2, 4, 8)), ("a10g", (8,))):
            for n in ns:
                for m in ("lora", "qlora"):
                    r = recommend(ALL_SPECS[mname], GPUS[gname], m, n, CFG[gname]["seq"], GT, CFG[gname]["host"], top=1)
                    out["fsdp"].append({"model": mname, "gpu": gname, "n_gpus": n, "method": m, "plan": r["plan"]})
    out["inference_multi_gpu"] = {f"{g}/{m}/x{n}/{dt}": infer_estimate(ALL_SPECS[m], GPUS[g], dt, "bf16", 8192, n)
                                  for g in GPUS for m in ("Qwen3-235B-A22B", "Generic-70B") for n in (2, 4, 8) for dt in ("bf16", "fp8", "nf4")}
    spec, gpu = ALL_SPECS["Qwen3-32B"], GPUS["a10g"]
    for ow in (False, True):
        for oa in (False, True):
            p = Plan("qlora", "nf4", "full", "adamw8bit", 2048, 1, 128, offload_act=oa, offload_weights=ow)
            out["offload_demo"].append({"model": spec.name, "gpu": gpu.name, "offload_act": oa, "offload_weights": ow, "mem_gib": round(train_memory(spec, p, gpu, 64)["gib"]["total"], 1),
                                        "tokens_per_s": round(train_time(spec, p, gpu)["tokens_per_s"], 1), "bound": train_time(spec, p, gpu)["bound"]})
    # sanity vs legacy estimator (8B LoRA bf16, seq4096 mb1 full ckpt)
    old = estimate_memory(ALL_SPECS["Qwen3-8B"], TrainPlan("lora", "bf16", 4096, 1, True, 64, "all_linear", "adamw"), 96.0)["gb"]["total"]
    new = train_memory(ALL_SPECS["Qwen3-8B"], Plan("lora", "bf16", "full", "adamw", 4096, 1), GPUS["rtx_pro_6000_blackwell"])["gib"]["total"]
    out["legacy_check_8b_lora"] = {"estimator_py_gb": old, "ws_gpu_gib": round(new, 1)}
    json.dump(out, open(os.path.join(ROOT, "docs/results/ws_gpu.json"), "w"), indent=1, default=float)
    write_md(out)


def row(r):
    p = r["plan"]
    if not p:
        return "no fit"
    q = p["plan"]
    tags = [q["dtype"], "ck=" + q["ckpt"], q["optimizer"].replace("adamw", "adam"), f"mb{q['micro_batch']}x{q['accum']}"] + (["act-off"] if q["offload_act"] else []) + (["w-off"] if q["offload_weights"] else [])
    return f"{p['mem_gib']['total']:.0f} GiB, {p['tokens_per_s']:.0f} tok/s ({', '.join(tags)})"


def write_md(out):
    L = ["", "<!-- BEGIN GENERATED TABLES (experiments/ws_gpu.py) -->", ""]
    for gname in GPUS:
        L += [f"### Training: fastest fitting plan, {gname} (seq {CFG[gname]['seq']}, global batch {GT} tok, 1 GPU, host RAM {CFG[gname]['host']:.0f} GiB assumed)", "",
              "| Model | full FT | LoRA | QLoRA |", "|---|---|---|---|"]
        for m in ALL_SPECS:
            r = out["train"][f"{gname}/{m}"]
            L.append(f"| {m} | " + " | ".join(row(r[x]) for x in METHODS) + " |")
        L.append("")
    L += ["### Inference (ctx 8192, 1 GPU): max concurrent sequences / decode tok/s at that concurrency (bandwidth-bound upper-ish bound)", "",
          "| GPU | Model | bf16 w+bf16 KV | fp8 w+fp8 KV | int8 w+bf16 KV | nf4 w+bf16 KV |", "|---|---|---|---|---|---|"]
    for k, v in out["inference"].items():
        g, m = k.split("/")
        def f(e):
            return "n/a" if "error" in e else (f"{e['weights_gib']:.0f} GiB w, {e['max_concurrent']} seq" + (f", {e['decode_tokens_per_s_at_max']:.0f} t/s" if "decode_tokens_per_s_at_max" in e else ""))
        L.append(f"| {g} | {m} | " + " | ".join(f(v[x]) for x in ("w_bf16/kv_bf16", "w_fp8/kv_fp8", "w_int8/kv_bf16", "w_nf4/kv_bf16")) + " |")
    L += ["", "### Multi-GPU (FSDP/ZeRO-3 or DDP, PCIe link assumed)", "", "| Model | GPU x n | method | best plan |", "|---|---|---|---|"]
    for e in out["fsdp"]:
        L.append(f"| {e['model']} | {e['gpu']} x{e['n_gpus']} | {e['method']} | " + row({"plan": e["plan"]}) + " |")
    L += ["", "### Offload throughput demo (Qwen3-32B QLoRA, A10G, PCIe 22 GB/s)", "", "| act offload | weight offload | GiB | tok/s | bound |", "|---|---|---|---|---|"]
    for e in out["offload_demo"]:
        L.append(f"| {e['offload_act']} | {e['offload_weights']} | {e['mem_gib']} | {e['tokens_per_s']} | {e['bound']} |")
    L += ["", "<!-- END GENERATED TABLES -->", ""]
    path = os.path.join(ROOT, "docs/research/ws_gpu.md")
    cal = out["calibration"]
    c = ["", "### Calibration results (CPU, this run)", "", "Parameter counts, meta-device HF vs closed form (max rel. err %.2e):" % max(v["rel_err"] for v in cal["param_counts"].values()), "",
         "| Model | HF meta params | formula | rel err |", "|---|---|---|---|"]
    c += [f"| {n} | {v['meta_params']:,} | {v['formula_params']:,} | {v['rel_err']:.1e} |" for n, v in cal["param_counts"].items()]
    c += ["", "Activation bytes/token/layer, measured (autograd saved tensors, tiny HF Qwen3, bf16) / formula: ", "", "| config | SDPA ratio | eager ratio | S-doubling (expect 2.0) |", "|---|---|---|---|"]
    for n, v in cal["activation"].items():
        c.append(f"| {n} | {v['sdpa']['ratio']:.3f} | {v['eager']['ratio']:.3f} | {v['seq_doubling_ratio_sdpa']:.3f} |")
    c += [f"", f"Legacy cross-check, Qwen3-8B LoRA bf16 seq4096 mb1: estimator.py {out['legacy_check_8b_lora']['estimator_py_gb']} GB vs ws_gpu {out['legacy_check_8b_lora']['ws_gpu_gib']} GiB (differences: embeddings counted bf16 in body, HF activation extras, 4096-token logits identical)."]
    if os.path.exists(path):
        s = open(path).read()
        a, b = s.find("<!-- BEGIN GENERATED"), s.find("<!-- END GENERATED TABLES -->")
        if a >= 0 and b >= 0:
            s = s[:a] + "\n".join(c + L).lstrip("\n") + s[b + len("<!-- END GENERATED TABLES -->"):]
            open(path, "w").write(s)
            return
    open(path, "a").write("\n".join(c + L))


if __name__ == "__main__":
    main()
