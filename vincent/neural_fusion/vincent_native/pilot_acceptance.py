"""Bounded private checkpoint persistence and independent numeric-output diagnostics.
No distribution of source weights, no production promotion, no claimed trading edge.
"""
import hashlib
import json
import re
import shutil
from decimal import Decimal, InvalidOperation
from pathlib import Path

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for b in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def preserve_private_checkpoint(source, dest, max_bytes=1024**3):
    source, dest = Path(source), Path(dest)
    manifest = json.loads((source / "provenance_manifest.json").read_text())
    expected = dict(manifest["shard_sha256"])
    expected.update({"config.json": manifest["config_sha256"],
                     "model.safetensors.index.json": manifest["index_sha256"],
                     "tokenizer.json": manifest["tokenizer_file_sha256"],
                     "provenance_manifest.json": sha(source / "provenance_manifest.json")})
    if any(Path(n).name != n for n in expected):
        raise ValueError("Invalid checkpoint path")
    sizes = {n: (source / n).stat().st_size for n in expected}
    if sum(sizes.values()) > max_bytes or any(sha(source / n) != h for n,h in expected.items()):
        raise ValueError("Checkpoint size or source hash mismatch")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Preserve existing checkpoint; never overwrite")
    dest.mkdir(parents=True, exist_ok=False)
    # Volume filesystems need not support atomic directory rename. A completion
    # marker is written only after full independent readback. Partial copies
    # remain explicitly incomplete and are never advertised as loadable.
    for n,h in expected.items():
        with (source / n).open("rb") as src, (dest / n).open("xb") as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
        if (dest / n).stat().st_size != sizes[n] or sha(dest / n) != h:
            raise ValueError("Private checkpoint readback mismatch")
    result = {"status":"PRIVATE_CHECKPOINT_READBACK_VERIFIED","path":str(dest),
              "bytes":sum(sizes.values()),"files":expected,
              "manifest_sha256":expected["provenance_manifest.json"],
              "public_distribution":False,"optimizer_state_saved":False}
    raw = json.dumps(result, sort_keys=True, indent=2)
    marker = dest / "VINCent_COMPLETE.json"
    with marker.open("x") as f:
        f.write(raw)
    if marker.read_text() != raw:
        raise ValueError("Checkpoint completion marker readback mismatch")
    return result

def numeric_answer(text):
    matches = re.findall(r"(?m)^ANSWER:\s*([+-]?\d+(?:\.\d+)?)\s*$", text)
    if len(matches) != 1:
        return None
    try:
        return Decimal(matches[0])
    except InvalidOperation:
        return None

def generated_arithmetic_probe(model, tokenizer, validation_rows):
    # Exactly one registered generated-validation prompt per family, no training
    # updates or sampling tricks. Strict exact numeric answer, not token loss.
    from .generated_references import FAMILIES
    results = []
    for family in FAMILIES:
        row = next((r for r in validation_rows if r["provenance"].get("source_kind")=="generated_reference" and r["provenance"].get("family")==family), None)
        if row is None:
            raise ValueError("Missing generated validation family")
        output = model.generate(tokenizer,row["messages"][0]["content"],max_new_tokens=64,temperature=0.0)
        parsed = numeric_answer(output["generated_text"])
        truth = Decimal(row["provenance"]["exact_answer"])
        results.append({"family":family,"row_id":row["id"],"parsed":parsed is not None,
                        "correct":parsed==truth,"generated_tokens":output["generated_tokens"]})
    return {"tested":len(results),"correct":sum(r["correct"] for r in results),
            "parsed":sum(r["parsed"] for r in results),"per_family":results,
            "fresh_external_acceptance":False}
