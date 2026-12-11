"""G20: the machine-readable workstream inventory and gate matrix stay consistent with the repository."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INV = json.loads((ROOT / "docs/gptoss/workstreams.json").read_text())


def _path(entry):
    return entry.split(" (")[0].strip()


def test_every_deliverable_and_test_exists():
    missing = []
    for ws in INV["workstreams"]:
        for p in ws["deliverables"] + [t for t in ws["tests"] if t != "full suite"]:
            q = _path(p)
            if not (ROOT / q.rstrip("/")).exists():
                missing.append((ws["id"], q))
    assert not missing, missing


def test_dependencies_are_known_and_acyclic():
    ids = {ws["id"] for ws in INV["workstreams"]}
    deps = {ws["id"]: set(ws["depends_on"]) for ws in INV["workstreams"]}
    assert all(d <= ids for d in deps.values())
    seen, done = set(), set()

    def visit(n):
        assert n not in seen or n in done, f"cycle at {n}"
        if n in done:
            return
        seen.add(n)
        for m in deps[n]:
            visit(m)
        done.add(n)

    for n in ids:
        visit(n)


def test_every_gate_is_covered_and_classified():
    gates = {g for ws in INV["workstreams"] for g in ws["gates"]}
    assert gates == {f"G{i:02d}" for i in range(1, 21)}
    table = (ROOT / "docs/gptoss/GATES.md").read_text()
    for i in range(1, 21):
        row = re.search(rf"^\| G{i:02d} .*$", table, re.M)
        assert row, f"G{i:02d} missing from GATES.md"
        assert re.search(r"PASS|FAIL|BLOCKED|GPU VALIDATION REQUIRED|see \[", row.group(0)), row.group(0)
