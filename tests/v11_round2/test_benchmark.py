from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from vincent.v11_round2.benchmark import DOMAINS, audit_splits, build_panel, digest, verify


def test_independent_large_panels_and_oracles():
    panels = [build_panel(seed) for seed in (11, 29, 47)]
    heldout = [row for panel in panels for split in ("test_a", "test_b") for row in panel[split]]
    assert len({task.prompt for task in heldout}) == len(heldout) == 768
    assert {task.domain for task in heldout} == set(DOMAINS)
    assert all(verify(task, task.gold) for panel in panels for rows in panel.values() for task in rows)


def test_verifier_does_not_use_gold_field():
    for task in build_panel(11, per_domain=4)["test_a"]:
        assert verify(replace(task, gold="fabricated"), task.gold)


@pytest.mark.parametrize("domain", DOMAINS)
def test_answer_and_resource_rejections(domain):
    task = next(row for row in build_panel(11, per_domain=4)["test_a"] if row.domain == domain)
    for wrong in (task.gold + " or 0", task.gold + "#comment", task.gold + "\n0", "NaN",
                  "9" * 129, "\u200b" + task.gold, "", "None", "0/0"):
        assert not verify(task, wrong)


def test_coding_symbolic_equivalence():
    task = next(row for row in build_panel(11, per_domain=4)["train"] if row.domain == "coding")
    a, b, _ = task.operands
    assert verify(task, f"{b}+x*{a}")
    assert not verify(task, task.gold + "+x")
    assert not verify(task, f"({task.gold})*1.0")


def test_exact_and_structural_contamination():
    panel = build_panel(11, per_domain=4)
    row = panel["train"][0]
    with pytest.raises(ValueError, match="exact"):
        audit_splits({"train": [row], "test": [replace(row, task_id="renamed")]})
    with pytest.raises(ValueError, match="structural"):
        audit_splits({"train": [row], "test": [replace(row, task_id="modified", body=row.body.replace("Add", "Combine"))]})
    # Changing operands and an ID still leaves the latent generator family.
    with pytest.raises(ValueError, match="structural"):
        audit_splits({"train": panel["train"], "test": build_panel(29, per_domain=4)["train"]})


def test_deterministic_in_distinct_python_processes():
    code = (
        "import json; from vincent.v11_round2.benchmark import build_panel, digest; "
        "print(json.dumps(digest([t.prompt for t in build_panel(29)['test_a']])))"
    )
    hashes = [
        json.loads(subprocess.check_output(
            [sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[2],
            env={**os.environ, "PYTHONHASHSEED": seed}, text=True, timeout=15,
        ))
        for seed in ("2", "42")
    ]
    assert hashes == [digest([t.prompt for t in build_panel(29)["test_a"]])] * 2
