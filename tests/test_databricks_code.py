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
