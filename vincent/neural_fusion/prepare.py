"""Inventory and explicit, bounded local checkpoint acquisition (no AWS calls)."""
import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

CATALOG = Path(__file__).with_name("manifest.json")

def inventory():
    return json.loads(CATALOG.read_text(encoding="utf-8"))["models"]

def validate_plan(plan, entries):
    required = {"id", "repo", "revision", "license_review", "max_bytes"}
    if set(plan) != required:
        raise ValueError("Exact plan fields required: " + ", ".join(sorted(required)))
    item = next((x for x in entries if x["id"] == plan["id"]), None)
    if item is None:
        raise ValueError("Unknown model")
    if not isinstance(plan["repo"], str) or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", plan["repo"]):
        raise ValueError("Explicit publisher repository required")
    if not isinstance(plan["revision"], str) or not re.fullmatch(r"[a-f0-9]{40}", plan["revision"]):
        raise ValueError("Full immutable Hugging Face commit SHA required")
    if not isinstance(plan["license_review"], str) or not plan["license_review"].strip():
        raise ValueError("Documented license and identity review required")
    if type(plan["max_bytes"]) is not int or plan["max_bytes"] <= 0:
        raise ValueError("Positive storage limit required")
    return item

def allowed_file(name):
    # No executables, pickle checkpoints or remote model code.
    p = Path(name)
    return (not p.is_absolute() and ".." not in p.parts and "\\" not in name
            and (p.suffix in {".safetensors", ".json", ".txt", ".model", ".tiktoken", ".jinja"}
                 or p.name in {"LICENSE", "NOTICE", "README.md"}))

def acquire(plan, root):
    validate_plan(plan, inventory())
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    info = api.model_info(plan["repo"], revision=plan["revision"], files_metadata=True)
    if info.sha != plan["revision"]:
        raise ValueError("Revision mismatch")
    siblings = [s for s in info.siblings if allowed_file(s.rfilename)]
    if not any(s.rfilename.endswith(".safetensors") for s in siblings):
        raise ValueError("No safetensors weights in approved revision")
    if not any(s.rfilename == "config.json" for s in siblings):
        raise ValueError("Missing config.json")
    if any(type(s.size) is not int or s.size < 0 for s in siblings):
        raise ValueError("Unknown file size")
    size = sum(s.size for s in siblings)
    if size > plan["max_bytes"]:
        raise ValueError("Storage budget exceeded before downloading")
    root = Path(root).resolve()
    # Never download model binaries into a Git working tree.
    if any((p / ".git").exists() for p in [root, *root.parents]):
        raise ValueError("Choose an external checkpoint store, not a Git worktree")
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < size:
        raise ValueError("Insufficient free storage")
    dest = root / plan["id"] / plan["revision"]
    dest.mkdir(parents=True, exist_ok=False)
    receipts = []
    for s in siblings:
        p = Path(hf_hub_download(plan["repo"], filename=s.rfilename,
                                 revision=plan["revision"], local_dir=dest))
        if p.stat().st_size != s.size:
            raise ValueError("Downloaded file size mismatch")
        h = hashlib.sha256()
        with p.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                h.update(block)
        receipts.append({"path": s.rfilename, "bytes": s.size, "sha256": h.hexdigest()})
    (dest / "vincent_acquisition_receipt.json").write_text(
        json.dumps({"plan": plan, "files": receipts, "total_bytes": size,
                    "status": "downloaded_not_validated"}, indent=2), encoding="utf-8")
    return dest

def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inventory")
    p = sub.add_parser("acquire")
    p.add_argument("plan", type=Path)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--confirm-download", action="store_true")
    args = parser.parse_args()
    if args.cmd == "inventory":
        print(json.dumps(inventory(), indent=2))
    else:
        if not args.confirm_download:
            parser.error("Explicit download confirmation required")
        print(acquire(json.loads(args.plan.read_text(encoding="utf-8")), args.store))

if __name__ == "__main__":
    main()
