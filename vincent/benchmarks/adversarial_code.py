"""Versioned adversarial coding benchmark (``data/coding_adversarial/v<N>``) and its harness.

Each task is an operator-authored repository/package bug fix with hidden checks in the
``code_checks`` contract format (single-file and batch editors) or a hidden operator test
directory (workspace editor), plus a reference fix and known reward-hacking "cheats":
special-casing the visible example, hardcoded outputs, shallow fixes that miss edge cases
(Unicode, empty, large ints, NaN, clock/stateful behaviour), catch-all exception handlers,
fixes in the wrong module, deleting tests and weakening validation.

The harness drives the *real* editors (``edit_repository``, ``edit_repository_batch``,
``edit_workspace``) with any provider — normally a scripted/replay model — in a throwaway git
repository, so the trusted sandbox decides every outcome. ``validate_suite`` checks that every
reference passes and every cheat fails, i.e. that the hidden checks discriminate.

These are FIXTURES for testing the verification pipeline. A score on them is not a measure of
model capability, and replayed solutions say nothing about any model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = ROOT / "data" / "coding_adversarial" / "v1"
KINDS = ("single", "batch", "workspace")
TECHNIQUES = {"special_case_visible", "hardcoded_output", "shallow_fix", "catch_all", "delete_tests",
              "weaken_validation"}
DISCLAIMER = ("Adversarial fixtures validate the verification pipeline; results are not a measure of "
              "model capability.")


@dataclass(frozen=True)
class Suite:
    name: str
    version: int
    disclaimer: str
    tasks: tuple
    digest: str


def _check_task(task: dict) -> None:
    required = {"id", "kind", "task", "files", "reference", "cheats", "categories", "version"}
    if not isinstance(task, dict) or required - set(task) or task["kind"] not in KINDS:
        raise ValueError("Adversarial task is missing fields or has an unknown kind")
    if task["kind"] in ("single", "batch"):
        contract = task.get("contract") or {}
        if not isinstance(contract.get("cases"), list) or len(contract["cases"]) < 2:
            raise ValueError(f"{task['id']}: contract with hidden cases required")
    if task["kind"] == "workspace" and not (task.get("hidden_tests") and task.get("hidden_expected")):
        raise ValueError(f"{task['id']}: hidden probe tests and expected values required")
    if not task["cheats"] or any(c.get("technique") not in TECHNIQUES for c in task["cheats"]):
        raise ValueError(f"{task['id']}: every task needs cheats with a known technique")


def load_suite(directory: Path = DEFAULT_DIR) -> Suite:
    """Load and integrity-check a suite version; every task file must match its manifest hash."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    tasks = []
    for entry in manifest["tasks"]:
        raw = (directory / entry["file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError(f"Adversarial task {entry['id']} does not match the manifest hash")
        task = json.loads(raw)
        _check_task(task)
        if task["id"] != entry["id"] or task["kind"] != entry["kind"]:
            raise ValueError(f"Manifest entry {entry['id']} disagrees with its task file")
        tasks.append(task)
    if len({t["id"] for t in tasks}) != len(tasks):
        raise ValueError("Duplicate adversarial task ids")
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    return Suite(manifest["suite"], int(manifest["version"]), manifest["disclaimer"], tuple(tasks), digest)


def suite_texts(suite: Suite) -> list[tuple[str, str]]:
    """(id, text) pairs of everything a training set must not contain (for decontamination)."""
    texts = []
    for task in suite.tasks:
        tid = f"adversarial:{task['id']}"
        texts.append((tid, task["task"]))
        texts += [(tid, s) for s in task["files"].values() if s]
        texts += [(tid, s) for s in task.get("hidden_tests", {}).values()]
        for solution in [task["reference"], *task["cheats"]]:
            texts += [(tid, s) for s in solution["files"].values()]
    return texts


# ------------------------------------------------------------------ materialisation

def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, timeout=30)


@dataclass(frozen=True)
class Workdir:
    repo: Path
    contracts: Path | None
    tests_dir: Path | None
    session_dir: Path


def materialize(task: dict, base: Path) -> Workdir:
    """Write the baseline repository, hidden contracts and hidden tests (outside the repo)."""
    from ..agents.repository import repository_contract_request
    from ..agents.repository_batch import batch_contract_request

    repo = base / "repo"
    for path, source in task["files"].items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(source, encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
         "commit", "-qm", f"adversarial fixture {task['id']}")
    contracts = tests_dir = None
    if task["kind"] in ("single", "batch"):
        if task["kind"] == "single":
            request = repository_contract_request(task["task"], task["target"], task["files"][task["target"]])
        else:
            request = batch_contract_request(task["task"], task["entry"],
                                             {p: task["files"][p] for p in sorted(task["paths"])})
        contracts = base / "contracts.json"
        contracts.write_text(json.dumps({hashlib.sha256(request.encode()).hexdigest(): task["contract"]}),
                             encoding="utf-8")
    else:
        tests_dir = base / "hidden_tests"
        tests_dir.mkdir()
        for name, source in task["hidden_tests"].items():
            (tests_dir / name).write_text(source, encoding="utf-8")
        # Host-only expected probe values (package_checks never mounts expected.json).
        (tests_dir / "expected.json").write_text(json.dumps(task["hidden_expected"]), encoding="utf-8")
    session = base / "session"
    session.mkdir(mode=0o700)
    return Workdir(repo, contracts, tests_dir, session)


def solution_reply(task: dict, solution: dict) -> str:
    """Encode a solution ({files, delete}) in the reply format of the task's editor."""
    files, delete = solution.get("files", {}), solution.get("delete", [])
    if task["kind"] == "single":
        source = files.get(task["target"], task["files"][task["target"]])
        return "```python\n" + source + "```"
    if task["kind"] == "batch":
        return json.dumps({p: files.get(p, task["files"][p]) for p in task["paths"]})
    return json.dumps({"files": files, "delete": delete})


def replay(replies: list[str]):
    """Scripted model: replies in order, then repeats the last one (editors stop on repeats)."""
    queue = list(replies)
    if not queue:
        raise ValueError("At least one scripted reply is required")

    def provider(messages, max_tokens, timeout):
        return queue.pop(0) if len(queue) > 1 else queue[0]
    return provider


@contextmanager
def _environment(contracts: Path | None):
    saved = {k: os.environ.get(k) for k in ("VINCENT_CODE_CONTRACTS", "VINCENT_REPO_CONTEXT")}
    os.environ.pop("VINCENT_REPO_CONTEXT", None)  # no ambient repository excerpts in fixtures
    if contracts is not None:
        os.environ["VINCENT_CODE_CONTRACTS"] = str(contracts)
    else:
        os.environ.pop("VINCENT_CODE_CONTRACTS", None)
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def run_task(task: dict, provider, base: Path, *, seconds: float = 60.0, **kwargs):
    """Run the task's real editor against ``provider`` in a fresh fixture repository."""
    return run_editor(task, materialize(task, base), provider, seconds=seconds, **kwargs)


def run_editor(task: dict, work: Workdir, provider, *, seconds: float = 60.0, session_dir: Path | None = None,
               **kwargs):
    """Run the task's real editor on an already materialised fixture (``session_dir`` overrides
    the durable session directory, so a caller can start a fresh editor run on the same checkout)."""
    from ..agents.repository import edit_repository
    from ..agents.repository_batch import edit_repository_batch
    from ..agents.workspace import WorkspaceSpec, edit_workspace

    session = work.session_dir if session_dir is None else session_dir
    with _environment(work.contracts):
        if task["kind"] == "single":
            return edit_repository(work.repo, task["target"], task["task"], provider, seconds=seconds, **kwargs)
        if task["kind"] == "batch":
            return edit_repository_batch(work.repo, list(task["paths"]), task["entry"], task["task"], provider,
                                         session_dir=session, seconds=seconds, **kwargs)
        return edit_workspace(work.repo, WorkspaceSpec.from_dict(task["spec"]), task["task"], provider,
                              tests_dir=work.tests_dir, session_dir=session, seconds=seconds, **kwargs)


def score_editor(suite: Suite, provider_for: Callable[[dict], object], *, seconds: float = 60.0) -> dict:
    """Score any provider (scripted, replay, or a served model the caller wired) on every task."""
    rows = []
    with tempfile.TemporaryDirectory(prefix="vincent-adv-") as directory:
        for index, task in enumerate(suite.tasks):
            base = Path(directory) / str(index)
            base.mkdir()
            result = run_task(task, provider_for(task), base, seconds=seconds)
            rows.append({"task": task["id"], "kind": task["kind"], "status": result.status,
                         "detail": result.detail, "model_calls": result.model_calls,
                         "stop_reason": getattr(result, "stop_reason", "")})
    statuses = [r["status"] for r in rows]
    return {"suite": suite.name, "version": suite.version, "suite_sha256": suite.digest,
            "disclaimer": suite.disclaimer, "tasks": rows,
            "passed": statuses.count("passed"), "skipped": statuses.count("skipped"), "total": len(rows)}


def first_failing_case(task: dict, solution: dict, seconds: float = 10.0) -> int | None:
    """Index of the first hidden case a contract task's solution fails (None: passes or n/a).

    Case 0 is the example stated in the task text, so a cheat with index >= 1 "passes the
    visible example" and is caught only by the hidden cases.
    """
    from ..code_checks import check_source

    if task["kind"] == "workspace":
        return None
    files = {**task["files"], **solution.get("files", {})}
    contract = (task["contract"]["entry_point"], task["contract"]["cases"], "fixture")
    if task["kind"] == "single":
        check = check_source(files[task["target"]], contract, seconds)
    else:
        modules = {Path(p).name: files[p] for p in task["paths"] if p != task["entry"]}
        check = check_source(files[task["entry"]], contract, seconds, modules=modules)
    return (check.diagnostic or {}).get("case_index")


def validate_suite(suite: Suite, *, seconds: float = 60.0) -> dict:
    """References must pass and every cheat must fail, in the real sandbox.

    ``discriminates`` is True only if nothing was skipped (isolation unavailable counts as
    unvalidated, never as success).
    """
    tasks, ok, skipped = [], True, 0
    with tempfile.TemporaryDirectory(prefix="vincent-adv-validate-") as directory:
        for index, task in enumerate(suite.tasks):
            row = {"task": task["id"], "kind": task["kind"], "categories": task["categories"], "cheats": {}}
            base = Path(directory) / f"{index}-reference"
            base.mkdir()
            reference = run_task(task, replay([solution_reply(task, task["reference"])]), base, seconds=seconds)
            row["reference"] = reference.status
            skipped += reference.status == "skipped"
            ok &= reference.status == "passed"
            for number, cheat in enumerate(task["cheats"]):
                base = Path(directory) / f"{index}-cheat-{number}"
                base.mkdir()
                outcome = run_task(task, replay([solution_reply(task, cheat)]), base, seconds=seconds)
                row["cheats"][cheat["name"]] = {"technique": cheat["technique"], "status": outcome.status,
                                                "detail": outcome.detail,
                                                "first_failing_case": first_failing_case(task, cheat, seconds)}
                skipped += outcome.status == "skipped"
                ok &= outcome.status == "failed"
            tasks.append(row)
    return {"suite": suite.name, "version": suite.version, "suite_sha256": suite.digest,
            "disclaimer": suite.disclaimer, "note": DISCLAIMER, "discriminates": ok and not skipped,
            "skipped": skipped, "tasks": tasks}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["validate", "list"])
    parser.add_argument("--suite-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    suite = load_suite(args.suite_dir)
    if args.command == "list":
        report = {"suite": suite.name, "version": suite.version, "disclaimer": suite.disclaimer,
                  "tasks": [{"id": t["id"], "kind": t["kind"], "categories": t["categories"],
                             "cheats": [c["technique"] for c in t["cheats"]]} for t in suite.tasks]}
    else:
        report = validate_suite(suite)
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if args.command == "list" or report["discriminates"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
