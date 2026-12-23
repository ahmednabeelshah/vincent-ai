"""Self code correction with the local coding backend. It only proposes: nothing in the repository is changed.

A target names a unittest module and the source files the model may edit. The model works on a copy, its tests run only in the container sandbox, and the
result is accepted only if a second fresh copy, holding the original files plus the edited targets, passes. The output is a unified diff for review.

    python3 -m vincent.agents.self_correct check   --repo DIR --target native-feedback            # exit 0 pass, 3 fail; no model needed
    python3 -m vincent.agents.self_correct correct --repo DIR --target native-feedback --url http://127.0.0.1:8080 --out result.json"""
from __future__ import annotations

import argparse
import difflib
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from ..security import container_jail
from .coding_loop import MAX_BYTES, Workspace, chat, run_agent

# test module, editable files, directories or files the test needs (copied, read only for the model)
TARGETS: Dict[str, Dict[str, Any]] = {
    "native-feedback": {"test": "tests.test_vincent_native_feedback", "edit": ("scripts/vincent_native_feedback.py",), "context": ("scripts",)},
    "autonomy-gate": {"test": "tests.test_vincent_autonomy", "edit": ("scripts/vincent_autonomy.py",), "context": ("scripts",)},
    "nextgen-cycle": {"test": "tests.test_learning_control_nextgen", "edit": ("vincent/learning_control/nextgen.py",),
                      "context": ("vincent", "experiments/learning_control/results/gapb_gapB.json")},
}
RUNNER = ("import sys, unittest\nsys.path.insert(0, '.')\n"
          "r = unittest.TextTestRunner(stream=sys.stdout).run(unittest.defaultTestLoader.loadTestsFromName({test!r}))\n"
          "sys.exit(0 if r.wasSuccessful() and r.testsRun else 1)\n")


def prepare(repo: Path, dst: Path, spec: Dict[str, Any]) -> None:
    test_file = spec["test"].replace(".", "/") + ".py"
    for rel in (*spec["context"], *spec["edit"], test_file):
        src, out = repo / rel, dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, out, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copyfile(src, out)
    (dst / "test.py").write_text(RUNNER.format(test=spec["test"]))


def passes(root: Path) -> bool:
    return container_jail.run(root, ["python", "-B", "test.py"], timeout=60).ok


def check(repo: Path, name: str) -> bool:
    with tempfile.TemporaryDirectory() as d:
        prepare(repo, Path(d), TARGETS[name])
        return passes(Path(d))


def correct(repo: Path, name: str, url: str, *, max_steps: int = 10, send=chat) -> Dict[str, Any]:
    spec = TARGETS[name]
    too_big = [f for f in spec["edit"] if (repo / f).stat().st_size > MAX_BYTES]
    if too_big:
        return {"target": name, "status": "HOLD", "reason": "file larger than the agent can rewrite", "files": too_big}
    with tempfile.TemporaryDirectory() as work, tempfile.TemporaryDirectory() as fresh:
        prepare(repo, Path(work), spec)
        if passes(Path(work)):
            return {"target": name, "status": "NOTHING_TO_FIX"}
        test_file = spec["test"].replace(".", "/") + ".py"
        ws = Workspace(Path(work), protected=("test.py", test_file))
        task = (f"The unit tests in {test_file} fail. Run them with run_tests, find the bug in {', '.join(spec['edit'])}, "
                "and fix it with the smallest change. Edit only that file.")
        stats = run_agent(url, task, ws, max_steps=max_steps, max_tokens=6000, send=send)
        prepare(repo, Path(fresh), spec)
        diff = ""
        for rel in spec["edit"]:
            edited = Path(work, rel)
            if edited.is_symlink() or not edited.is_file():
                return {"target": name, "status": "NOT_FIXED", **stats}
            old, new = (repo / rel).read_text(), edited.read_text()
            Path(fresh, rel).write_text(new)
            diff += "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), "a/" + rel, "b/" + rel))
        fixed = bool(diff) and passes(Path(fresh))
        return {"target": name, "status": "PROPOSED_FIX" if fixed else "NOT_FIXED", "diff": diff[:20000], "applied": False, **stats}


def main(argv: Optional[list] = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("check", "correct"))
    p.add_argument("--repo", default=".")
    p.add_argument("--target", required=True, choices=sorted(TARGETS))
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--out")
    a = p.parse_args(argv)
    if a.command == "check":
        ok = check(Path(a.repo), a.target)
        print(json.dumps({"target": a.target, "tests_pass": ok}))
        return 0 if ok else 3
    result = correct(Path(a.repo), a.target, a.url)
    text = json.dumps(result, indent=1)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
