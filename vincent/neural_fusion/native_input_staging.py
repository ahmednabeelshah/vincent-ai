"""Reproduce the exact previously repaired corpus and stage reviewed input bytes.
The frozen test is read only by isolated exclusion/reconstruction; no test content
is copied to the training volume or made available to the training notebook.
No weight transfer, arbitrary URLs, credentials, or paid services.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request
from .training_entry import reference_corpus
from .repair_training_split import run as repair
from .unified_trading import PINNED_COMMIT

REPO = "ahmednabeelshah/vincent-ai"
META_BRANCH = "dev/native-input-metadata"
EXPERT_SHA = "c93c282cbfc62ca9efea2b2173c45c8b1fb5b6b8336a516e5b99208edf94f646"
TERMS_SHA = "af712da8c472e0c477bb63ac91e1e07bbd5d7690bff00dd14d60a99de92cf7d6"
CORPUS_SHA = "de12fa2bb561a5d7d753b5167fe18cbaac0ce2ebd53b90fd96dbf40376245a3c"
VALIDATION = {
    "data/quant/corpus_v1/validation.jsonl": "0f17129a923f969effcd04adb64c0ca5f5807e609687fa97258a5da4217a7343",
    "data/quant/real_v2/validation.jsonl": "855ae23f282700bc0fa8316b5f005e3400ce451b593f71b094854d36d14ca3f0",
}
# Exact Git object size and hash from the immutable source tree, no arbitrary file input.
DATA = {
    "data/quant/corpus_v1/manifest.json": (3735, "9498654de3ae2810c4c27693a21771a6b9e8b526"),
    "data/quant/corpus_v1/test.jsonl": (2877521, "a57e58b65d0e6d0c6e7f7c797cbac820c6c170f0"),
    "data/quant/corpus_v1/train.jsonl.gz": (9121764, "f4642de9219629972cd433e18911985dee6457d9"),
    "data/quant/corpus_v1/train_chat.jsonl.gz": (4002660, "2ac7171186b2af486201aa13651fab1455368715"),
    "data/quant/corpus_v1/validation.jsonl": (2739746, "26f32436d93a907e9e2ef34e0f6445bf490a6806"),
    "data/quant/eval/frozen_test_v1/items.jsonl": (809496, "246a9e648b8d2bc0452a4135494e660e4a72df5a"),
    "data/quant/eval/frozen_validation_v1/items.jsonl": (398493, "bb41bfd8bc3cc3e862f85bdc2da7d0d9236b8bda"),
    "data/quant/real_v2/test.jsonl": (169559, "56dda34c42dfa22514369c3044954033927f5353"),
    "data/quant/real_v2/train.jsonl": (804761, "1752dde607c3edb5ea91860d8f11430a1ff99b4e"),
    "data/quant/real_v2/validation.jsonl": (106338, "c8bb515afa75f30d3156ab23b7f0784f0cd14f29"),
}
META = {"expert-chunks.json": (71793, EXPERT_SHA), "terms-receipt.json": (215217, TERMS_SHA)}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check_blob(path, size, git_sha):
    path = Path(path)
    if not path.is_file() or path.is_symlink() or path.stat().st_size != size:
        raise ValueError("Pinned source size mismatch: " + path.name)
    h = hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    if h.hexdigest() != git_sha:
        raise ValueError("Pinned Git blob mismatch: " + path.name)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("Unexpected input redirect")


def fetch_fixed(ref, rel, out, size):
    url = f"https://raw.githubusercontent.com/{REPO}/{ref}/{rel}"
    opener = urllib.request.build_opener(NoRedirect())
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with opener.open(urllib.request.Request(url, headers={"Accept-Encoding": "identity", "User-Agent": "Vincent-pinned-inputs-v2"}), timeout=60) as response:
        if response.status != 200:
            raise ValueError("Pinned input HTTP failure")
        n = 0
        with out.open("xb") as f:
            while True:
                block = response.read(min(1024 * 1024, size + 1 - n))
                if not block:
                    break
                n += len(block)
                if n > size:
                    raise ValueError("Pinned input exceeds byte bound")
                f.write(block)
        if n != size:
            raise ValueError("Pinned input truncated")


def download_source(root, metadata):
    from concurrent.futures import ThreadPoolExecutor
    root, metadata = Path(root), Path(metadata)
    def one(item):
        rel, (size, digest) = item
        dest = root / rel
        fetch_fixed(PINNED_COMMIT, rel, dest, size)
        check_blob(dest, size, digest)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(one, DATA.items()))
    for name, (size, digest) in META.items():
        dest = metadata / name
        fetch_fixed(META_BRANCH, "native-input-metadata/" + name, dest, size)
        if sha(dest) != digest:
            raise ValueError("Reviewed metadata SHA mismatch")


def verified_copy(source, dest, digest):
    source, dest = Path(source), Path(dest)
    if sha(source) != digest:
        raise ValueError("Staging source hash mismatch")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if dest.is_symlink() or not dest.is_file() or sha(dest) != digest:
            raise ValueError("Existing staged input differs; do not overwrite")
    else:
        with source.open("rb") as src, dest.open("xb") as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
            dst.flush()
        if sha(dest) != digest:
            raise ValueError("Staged readback hash mismatch")
    return {"sha256": digest, "bytes": dest.stat().st_size}


def stage(root, metadata, output):
    root, metadata, output = Path(root), Path(metadata), Path(output)
    for rel, (size, blob) in DATA.items():
        check_blob(root / rel, size, blob)
    for name, (size, digest) in META.items():
        p = metadata / name
        if p.stat().st_size != size or sha(p) != digest:
            raise ValueError("Reviewed metadata identity mismatch")
    output.mkdir(parents=True, exist_ok=True)
    if output.is_symlink():
        raise ValueError("Output must be a real directory")
    with tempfile.TemporaryDirectory(prefix="vincent-input-rebuild-") as work:
        work = Path(work)
        prior = work / "prior"
        prior.mkdir()
        original = reference_corpus(root, prior)
        (prior / "receipt.json").write_text(json.dumps(original, indent=2), encoding="utf-8")
        rebuilt = work / "repaired"
        repaired = repair(root, prior, rebuilt)
        if repaired["output_sha256"] != CORPUS_SHA or repaired["counts"]["retained"] != 30509:
            raise ValueError("Reconstructed corpus differs from prior verified corpus")
        receipt_hash = sha(rebuilt / "receipt.json")
        files = {
            "expert-chunks.json": (metadata / "expert-chunks.json", EXPERT_SHA),
            "terms/receipt.json": (metadata / "terms-receipt.json", TERMS_SHA),
            "corpus/reference-structured-clean.jsonl": (rebuilt / "reference-structured-clean.jsonl", CORPUS_SHA),
            "corpus/receipt.json": (rebuilt / "receipt.json", receipt_hash),
        }
        files.update({"validation/" + rel: (root / rel, digest) for rel, digest in VALIDATION.items()})
        verified = {rel: verified_copy(p, output / rel, digest) for rel, (p, digest) in files.items()}
    report = {"status": "NATIVE_INPUTS_STAGED_VERIFIED", "source_commit": PINNED_COMMIT,
              "training_rows": 30509, "validation_rows": 2069, "files": verified,
              "staged_bytes": sum(x["bytes"] for x in verified.values()),
              "frozen_test_copied": False, "weights_downloaded": False, "training_performed": False,
              "remote_quota_verified": False, "source_rights_cleared": False}
    receipt = output / "staging-receipt.json"
    raw = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if receipt.exists():
        if receipt.is_symlink() or receipt.read_text() != raw:
            raise ValueError("Existing staging receipt differs")
    else:
        with receipt.open("x", encoding="utf-8") as f:
            f.write(raw)
    return report


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--metadata", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    print(json.dumps(stage(a.root, a.metadata, a.out), indent=2))
