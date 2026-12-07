import hashlib
import json
import os

import pytest

from scripts.databricks_code import prepare
from vincent.code_checks import check_reply, load_contract

WRONG = "def magnitude(x):\n    return x\n"
RIGHT = "def magnitude(x):\n    return abs(x)\n"


def test_cpu_benchmark_excludes_failed_output_and_separates_tasks(tmp_path, monkeypatch):
    prompts = {}
    for index in range(100):
        prompt = f"Return the magnitude for variant {index}."
        digest = hashlib.sha256(prompt.encode()).hexdigest()
        split = "holdout" if int(digest[:8], 16) % 5 == 0 else "train"
        prompts.setdefault(split, prompt)
        if len(prompts) == 2:
            break
    contracts = {
        hashlib.sha256(prompt.encode()).hexdigest(): {
            "entry_point": "magnitude",
            "cases": [{"args": [-9], "expected": 9}, {"args": [4], "expected": 4}],
        }
        for prompt in prompts.values()
    }
    contract_path = tmp_path / "contracts.json"
    contract_path.write_text(json.dumps(contracts))
    monkeypatch.setenv("VINCENT_CODE_CONTRACTS", str(contract_path))
    outcome = check_reply(RIGHT, load_contract(prompts["train"]), 5)
    if outcome.status == "skipped" and os.environ.get("VINCENT_REQUIRE_NAMESPACE_TEST") != "1":
        pytest.skip(outcome.detail)
    assert outcome.status == "passed", outcome.detail

    rows = [{"prompt": prompt, "response": code} for prompt in prompts.values() for code in (WRONG, RIGHT)]
    candidates = tmp_path / "candidates.jsonl"
    candidates.write_text("\n".join(json.dumps(row) for row in rows + rows[:1]))
    output = tmp_path / "results"
    report = prepare(candidates, output)
    assert report["unique_candidates"] == 4
    assert report["statuses"] == {"passed": 2, "failed": 2}
    assert report["ready_for_training"]
    for split, prompt in prompts.items():
        row = json.loads((output / f"{split}.jsonl").read_text())
        assert row["prompt"] == prompt and row["response"] == RIGHT and row["suite"]


def test_malformed_rows_are_reported_and_block_training(tmp_path, monkeypatch):
    from scripts import databricks_code as dc
    from vincent.code_checks import Check

    monkeypatch.setattr(dc, "MAX_LINE", 256)
    monkeypatch.setattr(dc, "load_contract", lambda prompt: ("fixture", [], "suite"))
    monkeypatch.setattr(dc, "check_reply", lambda *args: Check("passed", "fixture", "suite"))
    prompts = {}
    for i in range(100):
        prompt = f"Variant {i}"
        digest = hashlib.sha256(prompt.encode()).hexdigest()
        split = "holdout" if int(digest[:8], 16) % 5 == 0 else "train"
        prompts.setdefault(split, prompt)
        if len(prompts) == 2:
            break

    source = tmp_path / "rows.jsonl"
    rows = [b"not json", b"[]", b"{}", b'{"prompt":"\\ud800","response":"x"}',
            b"x" * 700, b'{"prompt":"ok","response":42}']
    rows += [json.dumps({"prompt": p, "response": RIGHT}).encode() for p in prompts.values()]
    source.write_bytes(b"\n".join(rows))
    output = tmp_path / "out"
    report = prepare(source, output)
    assert report["statuses"] == {"invalid": 6, "passed": 2}
    assert report["rows"] == {"train": 1, "holdout": 1}
    assert report["ready_for_training"] is False
    assert report["unique_candidates"] == 2
    results = [json.loads(row) for row in (output / "results.jsonl").read_text().splitlines()]
    assert [r["line"] for r in results if r["status"] == "invalid"] == list(range(1, 7))
