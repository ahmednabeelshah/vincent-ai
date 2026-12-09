"""Evidence-grounded items from verified real Rupaiyya paper trades: provenance, leakage, verifier round-trip."""
from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import pytest

from vincent.quant.supervision import load_snapshot
from vincent.quant.supervision.ingest import load_export_file
from vincent.quant.tasks.core import Item, check
from vincent.quant.training.real_examples import build

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "data" / "rupaiyya_real"
OUT = ROOT / "data" / "quant" / "real_v1"
MD5 = "9e3e07260727ba9f9f2262a2d4b058f3"


@pytest.fixture(scope="module")
def built():
    snap = load_snapshot(load_export_file(str(REAL / "paper_export_20261209.txt"), str(REAL / "paper_export_20261209.manifest.json")))
    return snap, build(snap, MD5)


def test_committed_files_match_rebuild(built):
    _, res = built
    for split, items in res["items"].items():
        text = "".join(json.dumps(it.to_dict(), sort_keys=True, ensure_ascii=False) + "\n" for it in items)
        assert (OUT / f"{split}.jsonl").read_text(encoding="utf-8") == text
    assert json.loads((OUT / "manifest.json").read_text())["items"] == {"train": 322, "validation": 44, "test": 70}


def test_chronological_split_with_embargo(built):
    snap, res = built
    m = res["manifest"]
    items = res["items"]
    last_close = {s: max(Fraction(it.meta["provenance"]["closed_ms"]) for it in items[s]) for s in items}
    assert last_close["train"] < m["split_starts_ms"]["validation"]
    assert last_close["validation"] < m["split_starts_ms"]["test"]
    sids = {s: {it.meta["provenance"]["signal_id"] for it in v} for s, v in items.items()}
    assert not (sids["train"] & sids["validation"]) and not (sids["validation"] & sids["test"]) and not (sids["train"] & sids["test"])


def test_every_item_verified_and_grounded(built):
    snap, res = built
    for items in res["items"].values():
        for it in items:
            assert check(it, it.reference).correct, it.id
            p = it.meta["provenance"]
            assert p["export_md5"] == MD5 and p["signal_id"] in snap.plans
            if it.meta["variant"] == "real.paper_realized_r":
                assert abs(Fraction(it.meta["exact"]) - Fraction(p["stored_realized_r"])) <= Fraction(1, 10 ** 8)
            assert "anon-" not in it.prompt and "u_" not in it.prompt


def test_verifier_rejects_wrong_answers(built):
    _, res = built
    r_item = next(it for it in res["items"]["test"] if it.answer_kind == "decimal")
    wrong = str(-Fraction(r_item.answer)) if Fraction(r_item.answer) else "1"
    assert not check(r_item, f"ANSWER: {wrong}").correct
    lab = next(it for it in res["items"]["test"] if it.answer_kind == "label")
    other = next(x for x in ("INSIDE_PLAN", "BEYOND_STOP", "BEYOND_TP1") if x != lab.answer)
    assert not check(lab, f"ANSWER: {other}").correct
    assert not check(lab, "ANSWER: BUY").correct
    assert Item.from_dict(lab.to_dict()).answer == lab.answer
