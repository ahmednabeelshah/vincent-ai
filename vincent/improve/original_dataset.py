"""Deterministic, original arithmetic examples for an additional rights-cleared pathway.

No external corpora, model outputs, web text, or third-party annotations are used.
The existing 29-source registry is untouched; this source is additive.
"""
from __future__ import annotations
import argparse, hashlib, json, re
from decimal import Decimal
from pathlib import Path

DATASET_ID = "vincent-original-arithmetic-v1"
SPLITS = {"train": 0x13579BDF, "dev": 0x2468ACE0, "retention": 0x0F1E2D3C}
PER_SKILL = 20
SPECS = {
    "add_1d": (lambda r: (r % 10, (r >> 8) % 10), lambda a,b: a <= 9 and b <= 9),
    "add_2d_nocarry": (lambda r: (10 + r % 90, 10 + (r >> 8) % 90), lambda a,b: a % 10 + b % 10 < 10 and a // 10 + b // 10 < 10),
    "add_2d_carry": (lambda r: (10 + r % 90, 10 + (r >> 8) % 90), lambda a,b: a % 10 + b % 10 >= 10),
    "sub_2d_noborrow": (lambda r: (10 + r % 90, 10 + (r >> 8) % 90), lambda a,b: a >= b and a % 10 >= b % 10),
    "sub_2d_borrow": (lambda r: (10 + r % 90, 10 + (r >> 8) % 90), lambda a,b: a > b and a % 10 < b % 10),
    "mul_2x1": (lambda r: (10 + r % 90, 2 + (r >> 8) % 8), lambda a,b: True),
}
class LCG:
    def __init__(self, seed): self.state = seed & 0xFFFFFFFF
    def next(self):
        self.state = (1664525 * self.state + 1013904223) & 0xFFFFFFFF
        return self.state

def _answer(a, op, b):
    return {"+": a+b, "-": a-b, "*": a*b}[op]

def _verify(prompt, answer):
    m = re.fullmatch(r"(\d+) ([+*-]) (\d+) =", prompt)
    if not m: return False
    a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
    exact = _answer(a, op, b)
    decimal = {"+": Decimal(a)+Decimal(b), "-": Decimal(a)-Decimal(b), "*": Decimal(a)*Decimal(b)}[op]
    return str(exact) == answer and decimal == Decimal(answer)

def build_rows():
    rows, seen = [], set()
    for split, seed in SPLITS.items():
        for index, (skill, (make_pair, valid)) in enumerate(SPECS.items()):
            rng = LCG(seed ^ (index * 0x9E3779B9))
            accepted = 0
            attempts = 0
            while accepted < PER_SKILL:
                attempts += 1
                if attempts > 100000: raise RuntimeError(f"generator exhausted: {split}/{skill}")
                a,b = make_pair(rng.next())
                op = "*" if skill == "mul_2x1" else ("-" if skill.startswith("sub_") else "+")
                if not valid(a,b): continue
                prompt = f"{a} {op} {b} ="
                if prompt in seen: continue
                answer = str(_answer(a,op,b))
                if not _verify(prompt, answer): raise AssertionError(prompt)
                seen.add(prompt)
                row_id = hashlib.sha256(f"{DATASET_ID}|{split}|{skill}|{prompt}".encode()).hexdigest()[:20]
                rows.append({"id":row_id,"prompt":prompt,"answer":answer,"skill":skill,"split":split,
                    "source_id":DATASET_ID,"provenance":"original deterministic algorithmic generation; no external source",
                    "rights":"owner-controlled original content; no third-party text, annotations, or model outputs",
                    "verifier":"integer-operator + Decimal exact-arithmetic agreement"})
                accepted += 1
    return rows

def build_manifest(rows):
    payload = "".join(json.dumps(x,sort_keys=True,separators=(",",":"))+"\n" for x in rows).encode()
    return {"dataset_id":DATASET_ID,"version":"1.0.0","row_count":len(rows),
        "counts_by_split":{s:sum(x["split"]==s for x in rows) for s in SPLITS},
        "counts_by_skill":{k:sum(x["skill"]==k for x in rows) for k in SPECS},
        "examples_sha256":hashlib.sha256(payload).hexdigest(),
        "generation":"vincent/improve/original_dataset.py","seed_scheme":"fixed per-split 32-bit LCG; versioned in source",
        "rights_status":"ADDITIVE_ORIGINAL_SOURCE; no external dataset or model-generated content",
        "license_status":"owner-controlled internal research; no open-license grant is made",
        "admission_status":"candidate pending independent project-level review; not yet admitted for native training",
        "split_policy":"disjoint prompts across train/dev/retention; 20 rows per skill per split",
        "limitations":["elementary integer arithmetic only","synthetic algorithmic tasks do not establish broad language capability","must pass model-specific relevance and contamination review before training"]}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",default="data/original/vincent-arithmetic-v1")
    args=ap.parse_args()
    root=Path(args.out); root.mkdir(parents=True,exist_ok=True)
    rows=build_rows()
    content="".join(json.dumps(x,sort_keys=True,separators=(",",":"))+"\n" for x in rows)
    (root/"examples.jsonl").write_text(content,encoding="utf-8")
    (root/"manifest.json").write_text(json.dumps(build_manifest(rows),indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps({"dataset_id":DATASET_ID,"rows":len(rows),"sha256":build_manifest(rows)["examples_sha256"]},sort_keys=True))
if __name__=="__main__": main()
