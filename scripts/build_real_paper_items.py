"""Build evidence-grounded items from the verified real Rupaiyya paper export (CPU, offline, deterministic).

    python scripts/build_real_paper_items.py [--out data/quant/real_v1]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vincent.quant.supervision import load_snapshot  # noqa: E402
from vincent.quant.supervision.ingest import load_export_file  # noqa: E402
from vincent.quant.training.real_examples import build  # noqa: E402

EXPORT = ROOT / "data" / "rupaiyya_real" / "paper_export_20261209.txt"
MANIFEST = ROOT / "data" / "rupaiyya_real" / "paper_export_20261209.manifest.json"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "quant" / "real_v1"))
    a = ap.parse_args(argv)
    md5 = json.loads(MANIFEST.read_text())["md5"]
    res = build(load_snapshot(load_export_file(str(EXPORT), str(MANIFEST))), md5)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for split, items in res["items"].items():
        text = "".join(json.dumps(it.to_dict(), sort_keys=True, ensure_ascii=False) + "\n" for it in items)
        (out / f"{split}.jsonl").write_text(text, encoding="utf-8")
        hashes[split] = hashlib.sha256(text.encode()).hexdigest()
    (out / "manifest.json").write_text(json.dumps(dict(res["manifest"], sha256=hashes), indent=1, sort_keys=True))
    print(json.dumps(res["manifest"]["items"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
