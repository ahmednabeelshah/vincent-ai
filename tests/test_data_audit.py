"""Independent data re-audit: the validated quant corpus passes, and planted defects are caught (negative controls)."""
import gzip
import hashlib
import json
import shutil

import pytest

from vincent import data_audit as A


def test_validated_corpus_and_frozen_sets_pass_the_independent_audit():
    rep = A.audit(near_sample=1500)
    assert rep["verdict"] == "PASS", rep["problems"]
    assert all(v["items_sha256_ok"] for v in rep["frozen_integrity"].values())
    for k in ("train__frozen_test_v1", "validation__frozen_test_v1", "train__frozen_validation_v1", "train__validation"):
        assert rep["exact_prompt_overlap"][k] == 0
    assert rep["splits"]["train"]["rows"] == 29990 and rep["splits"]["validation"]["rows"] == 2000
    assert rep["splits"]["train"]["label_checked"] == 29990 and rep["splits"]["train"]["label_mismatch"] == 0
    assert rep["near_duplicates_train_vs_frozen_test"]["pairs_at_or_above"] == 0


def _write_gz(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


@pytest.fixture
def planted(tmp_path, monkeypatch):
    corpus, ev = tmp_path / "corpus", tmp_path / "eval"
    corpus.mkdir()
    for k, d in A.FROZEN.items():
        shutil.copytree(d, ev / k)
    test_item = json.loads((ev / "frozen_test_v1" / "items.jsonl").read_text().splitlines()[0])["item"]

    def chat(i, prompt, answer_line):
        return {"id": i, "prompt": prompt, "messages": [{"role": "user", "content": prompt},
                                                         {"role": "assistant", "content": f"work\nANSWER: {answer_line}"}]}
    train_chat = [chat("t1", "What is 2+3?", "5"), chat("t2", "What is 2+3?", "6"),          # contradiction
                  chat("t3", test_item["prompt"], test_item["answer"]),                    # test leak
                  chat("t4", "Compute 7*8.", "57")]                                         # label mismatch
    train = [{"id": "t1", "answer": "5"}, {"id": "t2", "answer": "6"},
             {"id": "t3", "answer": test_item["answer"]}, {"id": "t4", "answer": "56"}]
    _write_gz(corpus / "train_chat.jsonl.gz", train_chat)
    _write_gz(corpus / "validation_chat.jsonl.gz", [chat("v1", "Unique validation prompt", "1")])
    _write_gz(corpus / "train.jsonl.gz", train)
    (corpus / "validation.jsonl").write_text(json.dumps({"id": "v1", "answer": "1"}) + "\n")
    monkeypatch.setattr(A, "CORPUS", corpus)
    monkeypatch.setattr(A, "FROZEN", {k: ev / k for k in A.FROZEN})
    monkeypatch.setattr(A, "REAL_V2", tmp_path / "none")
    return ev


def test_planted_contradiction_test_leak_and_label_mismatch_are_reported(planted):
    rep = A.audit(near_sample=0)
    text = " | ".join(rep["problems"])
    assert rep["verdict"] == "REVIEW"
    assert "train__frozen_test_v1" in text and "conflicting answers" in text and "ANSWER line differs" in text
    assert rep["splits"]["train"]["label_mismatch_examples"] == ["t4"]


def test_tampered_frozen_set_fails_integrity(planted):
    p = planted / "frozen_test_v1" / "items.jsonl"
    p.chmod(0o644)
    p.write_text(p.read_text().replace('"answer": "', '"answer": "9', 1))
    rep = A.audit(near_sample=0)
    assert not rep["frozen_integrity"]["frozen_test_v1"]["items_sha256_ok"]
    assert any("manifest hash" in x for x in rep["problems"])


def test_near_duplicate_detector_finds_a_lightly_edited_copy():
    base = " ".join(f"w{i}" for i in range(60))
    edited = base.replace("w30", "x30")
    r = A.near_duplicates([edited, "completely different text " * 5], [base], threshold=0.6, sample=0)
    assert r["pairs_at_or_above"] == 1 and r["max_jaccard"] >= 0.6
