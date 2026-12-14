"""Build a deterministic, source-only recovery manifest for the tested V10 pin.

GitHub Actions runs this against a clean, immutable checkout. This is source
evidence, not storage entitlement, GPU admission, deployment approval or proof
of intelligence. No model weights, datasets, credentials or private artifacts
are read or published. The manifest records hashes, not file contents.
"""
import argparse
import ast
import hashlib
import json
import re
import subprocess
from pathlib import Path, PurePosixPath

PIN = "38efb3c7d8734a326a278387095f15e998ac73f2"
TESTED_CI = 49230221397
NOTEBOOK = "notebooks/51_vincent_v10_resumable.py"
RECEIPTS = (
    "V9B_RECOVERY_LIVE_RECEIPT.json",
    "V9_RETENTION_LIVE_RECEIPT.json",
    "V8_PROGRESSIVE_LIVE_RECEIPT.json",
    "ALL_PEER_CPU_LIVE_RECEIPT.json",
    "ALL_PEER_A10G_V7_LIVE_RECEIPT.json",
    "V7_PAIRED_QUALITY_LIVE_RECEIPT.json",
    "all_candidate_audit_receipt_2026-12-13.json",
    "V10_READONLY_RECOVERY_LIVE_RECEIPT.json",
)
FIXED_PATHS = (
    NOTEBOOK,
    "tests/test_v10_acceptance.py",
    "tests/test_v10_fusion.py",
    "tests/test_v10_joint.py",
    "tests/test_v10_resume.py",
    "tests/test_expanded_fusion.py",
    ".github/workflows/vincent-v10-acceptance.yml",
) + tuple("vincent/neural_fusion/" + p for p in RECEIPTS)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def safe_path(path):
    return (isinstance(path, str) and len(path) <= 240
            and re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", path)
            and all(p not in (".", "..") for p in path.split("/"))
            and not PurePosixPath(path).is_absolute())


def source_paths(notebook):
    tree = ast.parse(notebook.decode("utf-8"))
    nodes = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "source_paths" for t in node.targets)]
    if len(nodes) != 1:
        raise ValueError("Missing or ambiguous notebook source identity")
    paths = ast.literal_eval(nodes[0].value)
    if (not isinstance(paths, list) or not paths or len(paths) > 64
            or not all(safe_path(p) for p in paths) or len(set(paths)) != len(paths)
            or NOTEBOOK not in paths):
        raise ValueError("Invalid notebook source identity paths")
    return paths


def manifest_from_reader(paths, read):
    paths = sorted(paths)
    if (not paths or len(paths) > 1024 or len(set(paths)) != len(paths)
            or not all(safe_path(p) for p in paths)):
        raise ValueError("Invalid manifest path inventory")
    files = []
    total = 0
    for path in paths:
        raw = read(path)
        if not isinstance(raw, bytes) or len(raw) > 4 * 1024**2:
            raise ValueError("Source file exceeds manifest bound")
        total += len(raw)
        if total > 32 * 1024**2:
            raise ValueError("Source manifest exceeds byte bound")
        files.append(dict(path=path, sha256=sha(raw), bytes=len(raw)))
    lookup = {p["path"]: p["sha256"] for p in files}
    needed = source_paths(read(NOTEBOOK))
    if not set(needed) <= lookup.keys():
        raise ValueError("Source identity path missing from manifest")
    return dict(schema="vincent-v10-source-recovery-manifest-v1",
                repository="ahmednabeelshah/vincent-ai", commit=PIN,
                tested_ci_run_id=TESTED_CI, files=files,
                source_identity=sha(canonical({p: lookup[p] for p in needed})),
                bundle_digest=sha(canonical(files)), source_bytes=total,
                admission_verified=False, promotion_allowed=False)


def build(root):
    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], check=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout
    if git("rev-parse", "HEAD").decode().strip() != PIN:
        raise ValueError("Checkout is not the tested immutable source pin")
    raw = git("ls-tree", "-r", "-z", PIN, "--", "vincent")
    tracked = {}
    for entry in raw.split(b"\0"):
        if not entry:
            continue
        meta, name = entry.split(b"\t", 1)
        mode, kind, oid = meta.decode("ascii").split()
        name = name.decode("utf-8")
        tracked[name] = (mode, kind)
    code = {p for p in tracked if p.endswith(".py")}
    paths = code | set(FIXED_PATHS)
    for path in code | {p for p in FIXED_PATHS if p.startswith("vincent/")}:
        if tracked.get(path) not in (("100644", "blob"), ("100755", "blob")):
            raise ValueError("Missing or non-regular tracked source: " + path)
    def read(path):
        if path not in paths or not safe_path(path):
            raise ValueError("Out-of-scope source")
        meta = git("ls-tree", PIN, "--", path).split(b"\t", 1)[0].split()
        if len(meta) != 3 or meta[0] not in (b"100644", b"100755") or meta[1] != b"blob":
            raise ValueError("Source is not a regular Git blob")
        if int(git("cat-file", "-s", meta[2].decode("ascii"))) > 4 * 1024**2:
            raise ValueError("Oversize Git blob")
        return git("show", PIN + ":" + path)
    return manifest_from_reader(paths, read)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = build(args.root)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(manifest, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    print("V10_SOURCE_MANIFEST", json.dumps({k: v for k, v in manifest.items() if k != "files"}, sort_keys=True))


if __name__ == "__main__":
    main()
