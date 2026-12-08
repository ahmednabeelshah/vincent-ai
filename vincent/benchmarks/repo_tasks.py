"""Realistic multi-file repository tasks for the workspace editor (``data/repo_tasks/v1``).

Four small Python packages (a request router, a cache library, a delimited-text parser, a CLI
toolkit) are committed as fixtures. Each task is specified independently of any model: an
operator request, an approved ``WorkspaceSpec``, hidden probe tests with host-side
``expected.json`` (never mounted in the sandbox, never shown to the model), a reference patch,
known-bad patches, and an independent oracle (driver + seed inputs) for generated probes.

Everything here is REAL except the model: candidates are fed to ``edit_workspace`` through a
scripted replay provider (``label: scripted replay``). Sandbox execution, retrieval, staging,
rollback and security checks are the production code paths.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "data" / "repo_tasks" / "v1"
KINDS = {"bug_fix", "refactor", "feature", "debug_traceback"}
SCRIPTED = "scripted replay (no language model): candidate patches are fixed fixtures"


def load_tasks(directory: Path = DEFAULT_DIR) -> list[dict]:
    tasks = []
    for folder in sorted((directory / "tasks").iterdir()):
        task = json.loads((folder / "task.json").read_text(encoding="utf-8"))
        if task["kind"] not in KINDS or task["id"] != folder.name:
            raise ValueError(f"Invalid task: {folder.name}")
        task["hidden_dir"] = str(folder / "hidden")
        tasks.append(task)
    return tasks


def package_tree(task: dict, directory: Path = DEFAULT_DIR) -> dict[str, str]:
    base = directory / "packages" / task["package"]
    return {p.relative_to(base).as_posix(): p.read_text(encoding="utf-8")
            for p in sorted(base.rglob("*.py")) if "__pycache__" not in p.parts}


def _git(root: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, timeout=30).stdout


def materialize(task: dict, base: Path, directory: Path = DEFAULT_DIR) -> Path:
    """A fresh git checkout of the task's package at its baseline commit."""
    repo = base / "repo"
    for path, source in package_tree(task, directory).items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(source, encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "baseline")
    return repo


def reply_for(solution: dict) -> str:
    return json.dumps({"files": solution.get("files", {}), "delete": solution.get("delete", [])})


def oracle_for(task: dict, seed: int = 0):
    from ..agents.independent_verify import WorkspaceOracle

    ref = dict(task["reference"]["files"])
    ref.update({p: None for p in task["reference"].get("delete", [])})
    ind = task["independent"]
    return WorkspaceOracle(ref, ind["driver"], ind["cases"], seed=f"{task['id']}:{seed}")


def run_candidate(task: dict, solution: dict, base: Path, *, apply: bool = False, independent: bool = False,
                  seconds: float = 60.0, directory: Path = DEFAULT_DIR):
    """Run one scripted candidate through the real workspace editor (sandboxed hidden tests)."""
    from ..agents.workspace import WorkspaceSpec, edit_workspace, replay_provider

    repo = materialize(task, base, directory)
    return repo, edit_workspace(repo, WorkspaceSpec.from_dict(task["spec"]), task["request"],
                                replay_provider([reply_for(solution)]), tests_dir=Path(task["hidden_dir"]),
                                session_dir=base / "session", apply=apply, seconds=seconds, completion_budget=4096,
                                independent=oracle_for(task) if independent else None)


# ---------------------------------------------------------------- retrieval accuracy

def retrieval_report(tasks: list[dict] | None = None, k: int = 3, directory: Path = DEFAULT_DIR) -> dict:
    """Does the editor's context contain the files that must change?

    * ``locate``: no approved files; rank the whole package from the task text alone; recall@k of
      the gold files (files the reference patch changes, creates or deletes; new files excluded
      since they do not exist yet).
    * ``context``: the operator approves only the task's ``entry`` file; recall of the remaining
      existing gold files within the first k context files chosen by each selector.
    Selectors: ``import_graph`` (previous editor), ``bm25``, ``graph`` (call-graph proximity),
    ``combined`` (current editor)."""
    from ..agents import symbols
    from ..agents.workspace import import_graph, select_context_import_graph

    tasks = tasks or load_tasks(directory)
    monorepo = {}
    for task in tasks:
        monorepo.update(package_tree(task, directory))
    rows = []
    for task in tasks:
        for scope, tree in (("package", package_tree(task, directory)), ("monorepo", monorepo)):
            roots = tuple(task["spec"]["roots"])
            gold = [p for p in task["gold_files"] if p in tree]
            index = symbols.SymbolIndex(tree, roots)
            row = {"task": task["id"], "kind": task["kind"], "scope": scope, "files": len(tree), "gold": gold}
            for mode in ("bm25", "graph", "combined"):
                ranked = [p for p, _ in symbols.retrieve(task["request"], tree, roots, mode=mode, index=index)]
                row[f"locate_{mode}"] = symbols.recall_at(ranked, gold, k)
            rest = [p for p in gold if p != task["entry"]]
            old = list(select_context_import_graph(task["request"], tree, [task["entry"]],
                                                   import_graph(tree, roots), budget=10 ** 6))
            row["context_import_graph"] = symbols.recall_at(old, rest, k)
            for mode in ("bm25", "graph", "combined"):
                ranked = [p for p, s in symbols.retrieve(task["request"], tree, roots, seeds=[task["entry"]],
                                                         mode=mode, index=index) if p != task["entry"] and s > 0]
                row[f"context_{mode}"] = symbols.recall_at(ranked, rest, k)
            rows.append(row)
    keys = [key for key in rows[0] if key.startswith(("locate_", "context_"))]
    mean = {}
    for scope in ("package", "monorepo"):
        chosen = [r for r in rows if r["scope"] == scope]
        mean[scope] = {key: round(sum(r[key] for r in chosen) / len(chosen), 4) for key in keys}
    return {"k": k, "tasks": len(tasks), "monorepo_files": len(monorepo),
            "label": "recall@k of reference-patch files; fixtures, deterministic, no model", "mean": mean,
            "rows": rows}


# ---------------------------------------------------------------- validation

def validate(directory: Path = DEFAULT_DIR, seconds: float = 60.0) -> dict:
    """References must pass (hidden + independently generated probes, staged with --apply);
    every known-bad patch must fail. Real sandbox; scripted candidates."""
    from ..agents.independent_verify import verify_workspace

    rows = []
    for task in load_tasks(directory):
        tree = package_tree(task, directory)
        roots = task["spec"]["roots"]
        oracle = oracle_for(task)
        candidates = [("reference", task["reference"], "passed")]
        candidates += [("bad:" + bad["name"], bad, "failed") for bad in task["bad"]]
        for name, solution, want in candidates:
            with tempfile.TemporaryDirectory(prefix="vincent-repo-task-") as scratch:
                _, result = run_candidate(task, solution, Path(scratch), apply=name == "reference",
                                          seconds=seconds, directory=directory)
            change = dict(solution.get("files", {}))
            change.update({p: None for p in solution.get("delete", [])})
            verdict = verify_workspace(tree, change, roots, oracle)
            rows.append({"task": task["id"], "kind": task["kind"], "candidate": name, "want": want,
                         "hidden": result.status, "hidden_detail": result.detail,
                         "independent": verdict.status, "generated": verdict.generated})
    ok = [r for r in rows if r["hidden"] == r["want"]]
    ref_ind = [r for r in rows if r["candidate"] == "reference"]
    return {"label": SCRIPTED, "tasks": len({r["task"] for r in rows}),
            "hidden_as_expected": len(ok), "judged": len(rows),
            "references_pass_independent": sum(r["independent"] == "passed" for r in ref_ind),
            "bad_caught_by_independent": sum(r["independent"] == "failed" for r in rows if r["want"] == "failed"),
            "bad_total": sum(r["want"] == "failed" for r in rows),
            "misses": [r for r in rows if r["hidden"] != r["want"]], "rows": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    report = {}
    if args.retrieval:
        report["retrieval"] = retrieval_report()
    if args.validate:
        report["validation"] = validate()
    text = json.dumps(report, indent=1, sort_keys=True)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    ok = not report.get("validation") or not report["validation"]["misses"]
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
