"""Metadata-only, fail-closed admission for the seven-model campaign."""
import hashlib
import json
import os
import shutil
import time
import urllib.request
from pathlib import Path
from experiments.v9b_engine.resources import available_memory, budget, cpu_profile

GIB = 1024**3
ROOT = Path(os.environ["RUNNER_TEMP"]) / "vincent-campaign"
CANDIDATES = [
    ("qwen25-7b", "qwen2.5-coder:7b", "Q4_K_M", "dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364", None),
    ("qwen25-14b", "qwen2.5-coder:14b", "Q4_K_M", "9ec8897f747e", None),
    ("deepseek-v2-lite", "deepseek-coder-v2:16b-lite-instruct-q4_0", "Q4_0", "63fb193b3a9b", None),
    ("gpt-oss-20b", "gpt-oss:20b", "MXFP4", None, None),
    ("qwen3-30b", "qwen3-coder:30b", "Q4_K_M", None, "tensorblock/Qwen_Qwen3-Coder-30B-A3B-Instruct-GGUF"),
    ("davidau-27b", None, "GGUF", None, "DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF"),
    ("qwen3-next-80b", "qwen3-coder-next:q4_K_M", "Q4_K_M", None, "unsloth/Qwen3-Coder-Next-GGUF"),
]

def get(url):
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.docker.distribution.manifest.v2+json", "User-Agent": "Vincent-public-CPU-research"})
    with urllib.request.urlopen(req, timeout=25) as r:
        return r.read(8 * 1024 * 1024 + 1)

def manifest(tag):
    model, version = tag.split(":")
    data = get(f"https://registry.ollama.ai/v2/library/{model}/manifests/{version}")
    parsed = json.loads(data)
    layers = parsed["layers"]
    weight = sum(int(x["size"]) for x in layers if x["mediaType"] == "application/vnd.ollama.image.model")
    total = int(parsed["config"]["size"]) + sum(int(x["size"]) for x in layers)
    if not weight or total < weight:
        raise ValueError("manifest lacks model layer")
    return {"manifest_sha256": hashlib.sha256(data).hexdigest(), "weight_bytes": weight,
            "download_bytes": total, "model_layers": [x["digest"] for x in layers if x["mediaType"] == "application/vnd.ollama.image.model"]}

def hf_metadata(repo):
    data = json.loads(get("https://huggingface.co/api/models/" + repo + "?blobs=true"))
    ggufs = [{"filename": x["rfilename"], "bytes": x["size"]} for x in data.get("siblings", [])
             if x["rfilename"].lower().endswith(".gguf") and isinstance(x.get("size"), int)]
    return {"repository": repo, "revision": data.get("sha"), "license": data.get("cardData", {}).get("license"), "gguf_files": ggufs}

def capacity():
    available = available_memory()
    return {"available_bytes": available, "admission_ceiling_bytes": budget(cpu_profile(), available),
            "disk_free_bytes": shutil.disk_usage(ROOT).free, "cpu_affinity": len(os.sched_getaffinity(0)),
            "gpu_used": False, "context_tokens": 4096, "runtime_reserve_bytes": 2*GIB}

def admit(meta, hw):
    return (hw["cpu_affinity"] >= 4 and meta["weight_bytes"] + hw["runtime_reserve_bytes"] <= hw["admission_ceiling_bytes"]
            and meta["download_bytes"] + 8*GIB <= hw["disk_free_bytes"])

def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    hw = capacity()
    report = {"schema_version": 1, "run_id": os.environ["GITHUB_RUN_ID"], "head_sha": os.environ["GITHUB_SHA"],
              "capacity": hw, "candidates": [], "paid_compute_usd": 0, "runtime": "Ollama first controlled CPU wave; GGUF llama.cpp alternatives metadata only"}
    path = ROOT / "preflight.json"
    for ident, tag, quant, pin, hf in CANDIDATES:
        row = {"id": ident, "tag": tag, "quantization": quant, "status": "HOLD_METADATA"}
        if tag:
            try:
                row.update(manifest(tag))
                if pin and not row["manifest_sha256"].startswith(pin):
                    row["status"] = "HOLD_DIGEST_MISMATCH"
                else:
                    row["status"] = "ADMITTED_PRELIMINARY" if admit(row, hw) else "HOLD_CAPACITY"
            except Exception as e:
                row["metadata_error_type"] = type(e).__name__
        if hf:
            try:
                row["alternative_gguf"] = hf_metadata(hf)
                if not tag:
                    row["status"] = "HOLD_ALT_RUNTIME_AND_QUALITY"
            except Exception as e:
                row["alternative_error_type"] = type(e).__name__
        report["candidates"].append(row)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2)+"\n")
        tmp.replace(path)
    admitted = [r for r in report["candidates"] if r["status"] == "ADMITTED_PRELIMINARY"]
    # Separate standard CPU jobs, serialized; pass exact metadata digest to each.
    matrix = {"include": [{"id": r["id"], "model": r["tag"], "digest": r["manifest_sha256"]} for r in admitted]}
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        print("eligible=" + ("true" if admitted else "false"), file=out)
        print("matrix=" + json.dumps(matrix, separators=(",", ":")), file=out)
    print(json.dumps({"capacity": hw, "candidates": [{"id": r["id"], "status": r["status"], "weight_bytes": r.get("weight_bytes")} for r in report["candidates"]]}, indent=2))

if __name__ == "__main__":
    main()
