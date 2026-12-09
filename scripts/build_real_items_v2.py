"""Build data/quant/real_v2: more exact-answer items from verified repo sources only (CPU, offline, deterministic).

Sources (both pinned by hash in the manifest):
  * data/rupaiyya_real/paper_export_20261209.txt  -> cost drag in R, exit label vs net PnL, stop gap bps,
    approval-delay effect (every answer recomputed with exact fractions and cross-checked against
    vincent.quant.supervision.execution)
  * data/rupaiyya_real/research_audit_5cf084a.json -> multiple-testing / fold numbers quoted from the pinned files

Each trade keeps the split of its real_v1 items; research items are split by whole source file. Every item
passes a verifier round trip (gold accepted, a wrong answer rejected). real_v1 is not touched.

    python scripts/build_real_items_v2.py            # write data/quant/real_v2
    python scripts/build_real_items_v2.py --check    # exit 1 if the files on disk are stale
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vincent.quant.training import real_audit as A  # noqa: E402
from vincent.quant.training import real_items_v2 as R  # noqa: E402

OUT = ROOT / "data" / "quant" / "real_v2"


def render(sup: bool = True) -> Dict[str, str]:
    res = R.build(R.supervision_rows() if sup else None)
    files: Dict[str, str] = {}
    hashes = {}
    dicts: Dict[str, List[Dict]] = {}
    for split in A.SPLITS:
        dicts[split] = [it.to_dict() for it in res["items"][split]]
        text = "".join(json.dumps(d, sort_keys=True, ensure_ascii=False) + "\n" for d in dicts[split])
        files[f"{split}.jsonl"] = text
        hashes[split] = hashlib.sha256(text.encode()).hexdigest()
    plain = {s: json.loads(json.dumps(v)) for s, v in dicts.items()}
    nd = A.audit_near_duplicates(plain)
    con = A.contamination(plain)
    v1 = A.load_items(A.REAL_V1)
    v1_grams = {s: set().union(*(A.ngrams(A.tokens(A.strip_suffix(it["prompt"]))) for it in v1[s]))
                for s in A.SPLITS}

    def numeric(gs):  # an 8-gram that carries a number is data, not template phrasing
        return {g for g in gs if any(any(ch.isdigit() for ch in t) for t in g)}

    shared_v1, numeric_other = {}, {}
    for s in A.SPLITS:
        other = set().union(*(v1_grams[o] for o in A.SPLITS if o != s))
        gs = [A.ngrams(A.tokens(A.strip_suffix(d["prompt"]))) for d in plain[s]]
        shared_v1[s] = sum(1 for g in gs if g & other)
        numeric_other[s] = sum(1 for g in gs if numeric(g & other))
    man = dict(res["manifest"], sha256=hashes, real_v1_manifest_sha256=A.verify_manifest(A.REAL_V1)["sha256"],
               audit={"exact_duplicate_prompts": nd["exact_duplicate_count"], "duplicate_ids": nd["duplicate_ids"],
                      "cross_split_jaccard8_ge_0_8": nd["cross_split_pairs_jaccard8_ge"]["count"],
                      "sig3_groups_with_different_answers": nd["sig3_groups_with_different_answers"],
                      "contamination_corpus_eval": {s: v["items_with_shared_8gram"] for s, v in con["per_split"].items()},
                      "signal_ids_found_in_corpus_or_eval": con["signal_ids_found_in_corpus_or_eval"],
                      "items_sharing_any_8gram_with_other_split_real_v1": shared_v1,
                      "items_sharing_numeric_8gram_with_other_split_real_v1": numeric_other,
                      "note": "shared non-numeric 8-grams are definition phrasing (e.g. '1R = |plan entry - stop| "
                              "/ plan entry'); a numeric shared 8-gram would mean the same trade data in two splits"})
    files["manifest.json"] = json.dumps(man, indent=1, sort_keys=True, ensure_ascii=False) + "\n"
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--check", action="store_true", help="exit 1 if the files on disk differ from a fresh build")
    a = ap.parse_args(argv)
    out = Path(a.out)
    files = render()
    if a.check:
        stale = [n for n, t in files.items() if not (out / n).exists() or (out / n).read_text(encoding="utf-8") != t]
        print("stale: " + ", ".join(stale) if stale else "current")
        return 1 if stale else 0
    out.mkdir(parents=True, exist_ok=True)
    for n, t in files.items():
        (out / n).write_text(t, encoding="utf-8")
    m = json.loads(files["manifest.json"])
    print(json.dumps({"items": m["items"], "verifier": m["verifier"], "audit": m["audit"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
