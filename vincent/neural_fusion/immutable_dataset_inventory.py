"""Public immutable metadata inventory only; no dataset rows or model weights."""
import concurrent.futures as cf
import hashlib
import json
import re
import time
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen, build_opener, HTTPRedirectHandler

ROOT = Path(__file__).resolve().parent
HEX40 = re.compile("[a-f0-9]{40}")
HEX64 = re.compile("[a-f0-9]{64}")
REPO = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
LIMIT = 2 * 1024 * 1024
DOC_LIMIT = 128 * 1024
DOCS = {"LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING", "NOTICE", "NOTICE.txt"}
# Independently discovered/publisher-declared possible upstreams, NOT generation-time pins.
UPSTREAMS = [
    ("models", "Qwen/QwQ-32B"),
    ("models", "deepseek-ai/DeepSeek-R1"),
    ("datasets", "AI-MO/NuminaMath-1.5"),
    ("datasets", "Spakie/DeepSeek-V4-Pro-distilled"),
    ("datasets", "trjxter/Kimi-K2.6-Reasoning-3300x-WandB"),
    ("datasets", "WithinUsAI/Qwen3.7_Max_Thinking_dataset_5K"),
    ("datasets", "Jackrong/GLM-5.1-Reasoning-1M-Cleaned"),
]
SHORTLIST = {
    "open-thoughts/OpenThoughts3-1.2M",
    "nvidia/OpenMathReasoning",
    "nvidia/Nemotron-Post-Training-Dataset-v1",
    "open-r1/OpenR1-Math-220k",
    "open-r1/OpenR1-Math-Raw",
    "GenueAI/Matrix2-Pretrain-25k",
    "PrimeIntellect/NuminaMath-QwQ-CoT-5M",
}

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None

def canonical(v):
    return json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

def digest(v):
    return hashlib.sha256(canonical(v)).hexdigest()

def get(path, limit):
    if not path.startswith(("/api/datasets/", "/api/models/", "/datasets/", "/Qwen/", "/deepseek-ai/")):
        raise ValueError("unexpected public metadata path")
    req = Request("https://huggingface.co" + path, headers={
        "User-Agent":"Vincent-immutable-inventory/1", "Accept-Encoding":"identity"})
    with build_opener(NoRedirect()).open(req, timeout=8) as response:
        raw = response.read(limit + 1)
        if len(raw) > limit:
            raise ValueError("metadata byte budget")
        return raw

def inventory(repo, pin, info):
    if info.get("id") != repo or not HEX40.fullmatch(str(info.get("sha", ""))):
        raise ValueError("identity mismatch")
    if pin is not None and info["sha"] != pin:
        raise ValueError("pinned revision mismatch")
    if info.get("private") is not False or info.get("gated") is not False:
        raise ValueError("not demonstrably public and ungated")
    siblings = info.get("siblings")
    if not isinstance(siblings, list) or not siblings:
        raise ValueError("inventory missing")
    names, files, incomplete = set(), [], 0
    for item in siblings:
        n, sz, blob = item["rfilename"], item.get("size"), item.get("blobId")
        if not isinstance(n, str) or not n or n in names:
            raise ValueError("duplicate/missing path")
        names.add(n)
        lfs = item.get("lfs")
        lfs_hash = (lfs or {}).get("sha256")
        if type(sz) is not int or sz < 0 or not HEX40.fullmatch(str(blob or "")) or (
                lfs is not None and (not HEX64.fullmatch(str(lfs_hash or "")) or lfs.get("size") != sz)):
            incomplete += 1
        files.append([n, sz, blob, lfs_hash])
    files.sort()
    return {
        "repo": repo, "revision": info["sha"], "historical_pin": pin,
        "status": "METADATA_INVENTORY_COMPLETE" if not incomplete else "HOLD_INCOMPLETE_INVENTORY",
        "file_count": len(files), "incomplete_file_count": incomplete,
        "total_bytes": None if incomplete else sum(x[1] for x in files),
        "metadata_inventory_sha256": digest(files),
        "license_declared": (info.get("cardData") or {}).get("license"),
        "license_files": [x[0] for x in files if x[0] in DOCS],
        "training_approved": False,
    }

def inspect(kind, repo, pin):
    try:
        if kind not in {"datasets","models"} or not REPO.fullmatch(repo) or (
                pin is not None and not HEX40.fullmatch(pin)):
            raise ValueError("untrusted target")
        endpoint = "/api/" + kind + "/" + quote(repo, safe="/")
        # A newly observed current revision is not authoritative proof of source lineage.
        if pin is None:
            current = json.loads(get(endpoint, LIMIT))
            pin_check = current["sha"]
            if not HEX40.fullmatch(pin_check):
                raise ValueError("bad current revision")
        else:
            pin_check = pin
        info = json.loads(get(endpoint + "/revision/" + pin_check + "?blobs=true", LIMIT))
        receipt = inventory(repo, pin_check, info)
        receipt["historical_pin"] = pin
        receipt["kind"] = kind
        receipt["observed_only"] = pin is None
        receipt["license_document_sha256"] = {}
        if repo in SHORTLIST or (kind, repo) in UPSTREAMS:
            for name in receipt["license_files"][:4]:
                try:
                    prefix = "/datasets/" if kind == "datasets" else "/"
                    raw = get(prefix + repo + "/raw/" + pin_check + "/" + name, DOC_LIMIT)
                    if raw.startswith(b"version https://git-lfs.github.com/spec/"):
                        raise ValueError("license is only an LFS pointer")
                    receipt["license_document_sha256"][name] = hashlib.sha256(raw).hexdigest()
                except Exception as exc:
                    receipt["license_document_sha256"][name] = "HOLD_" + type(exc).__name__
        return receipt
    except Exception as exc:
        return {"kind":kind,"repo":repo,"historical_pin":pin,"status":"HOLD_METADATA_UNAVAILABLE",
                "error":type(exc).__name__,"training_approved":False}

def targets():
    rows = json.loads((ROOT/"resolved_source_review_receipt_2026-12-13.json").read_text())["cards"]
    registered = json.loads((ROOT/"frontier_dataset_registry.json").read_text())["datasets"]
    if len(rows) != 29 or {x["repo"] for x in rows} != {x["repo"] for x in registered}:
        raise ValueError("registered dataset drift")
    rows.sort(key=lambda row:(row["repo"] not in SHORTLIST,row["repo"]))
    return [("datasets", x["repo"],x["revision"]) for x in rows] + [
        (kind,repo,None) for kind,repo in UPSTREAMS]

def main():
    tasks = targets()
    start = time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=4) as executor:
        for receipt in executor.map(lambda t: inspect(*t), tasks):
            print("VINCENT_METADATA_RECEIPT " + canonical(receipt).decode(), flush=True)
            if time.monotonic() - start > 150:
                raise TimeoutError("metadata stage deadline")
    print("VINCENT_METADATA_SUMMARY " + canonical({
        "targets":len(tasks),"dataset_payload_bytes":0,"model_weight_bytes":0,
        "admitted":0,"status":"PUBLIC_METADATA_ONLY"
    }).decode(), flush=True)

if __name__ == "__main__":
    main()
