"""Resumable function-level Aider editing of genuine Python repository source.

The controller extracts exact AST-delimited source, lets Aider edit a tiny
disposable capsule, validates its shape, and splices it back into the isolated
worktree. Only independent stage tests advance the durable accepted checkpoint.
"""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile
import time

from .diagnostics import CodingError, DiagnosticJournal, observed_run
from .engine import (CodingConfig, CodingResult, _changed_paths, _git, _run,
                     _safe_env, _safe_paths, _sensitive_path, _validate_editable_files,
                     _require_allowed_changes)
from .budgeted_ollama import budgeted_ollama


@dataclass(frozen=True)
class EditStage:
    name: str
    path: str
    symbol: str
    instruction: str
    test_selector: str
    new_symbols: tuple[str, ...] = ()
    output_tokens: int = 600


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(data)
    os.replace(temp, path)


def _function(source, name):
    matches = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(matches) != 1 or matches[0].decorator_list:
        raise CodingError("target must be one undecorated top-level function")
    return matches[0]


def capsule(source, stage):
    node = _function(source, stage.symbol)
    return "".join(source.splitlines(keepends=True)[node.lineno-1:node.end_lineno])


def splice(source, stage, candidate):
    """Reject changes outside the exact target and reviewed new helper names."""
    if len(candidate.encode()) > 3600 or not candidate.strip():
        raise CodingError("capsule output outside size budget")
    original = _function(source, stage.symbol)
    tree = ast.parse(candidate)
    names = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    if (len(names) != len(tree.body) or len(names) != len(set(names))
            or set(names) != {stage.symbol, *stage.new_symbols}
            or any(n.decorator_list for n in tree.body)):
        raise CodingError("capsule contains unapproved top-level edits")
    updated = _function(candidate, stage.symbol)
    if (ast.dump(updated.args) != ast.dump(original.args)
            or (ast.dump(updated.returns) if updated.returns else None) != (ast.dump(original.returns) if original.returns else None)):
        raise CodingError("target function signature changed")
    for name in stage.new_symbols:
        if any(isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name
               for n in ast.parse(source).body):
            raise CodingError("new helper would shadow existing definition")
    lines = source.splitlines(keepends=True)
    result = "".join(lines[:original.lineno-1]) + candidate.rstrip() + "\n" + "".join(lines[original.end_lineno:])
    ast.parse(result)
    return result


def _confined_file(root, rel):
    path = Path(rel)
    if not rel or path.is_absolute() or ".." in path.parts or path.as_posix() != rel or _sensitive_path(rel):
        raise CodingError("unsafe capsule target")
    current = root
    for part in path.parts:
        current = current / part
        if current.is_symlink():
            raise CodingError("symlink capsule target")
    if not current.is_file() or not current.resolve().is_relative_to(root.resolve()):
        raise CodingError("capsule target must be an existing contained file")
    return current


def _run_group(args, cwd, timeout, env):
    """Terminate the whole disposable editor process group on deadline."""
    proc = subprocess.Popen(list(args), cwd=cwd, env=env, start_new_session=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, err = proc.communicate()
        raise subprocess.TimeoutExpired("isolated editor", timeout, output=out, stderr=err) from None
    return subprocess.CompletedProcess(args, proc.returncode, out, err)


def _receipt(path, state):
    atomic_write(path, (json.dumps(state, indent=2) + "\n").encode())


def _patch(worktree):
    # Preserve exact newline termination of a textual Git patch.
    proc = _run(("git", "diff", "--binary", "HEAD", "--"), worktree, 15, os.environ.copy())
    if proc.returncode:
        raise CodingError("checkpoint diff failed")
    return proc.stdout.encode()


def _make_worktree(root, start):
    data_root = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    work_root = data_root / "vincent-ai" / "worktrees"
    work_root.mkdir(parents=True, exist_ok=True)
    tree = Path(tempfile.mkdtemp(prefix="incremental-", dir=work_root))
    tree.rmdir()
    branch = "vincent/agent/incremental-" + str(time.time_ns())
    _git(root, "worktree", "add", "-b", branch, str(tree), start, timeout=60)
    return tree, branch


def _stage_command(config, regression_path, stage):
    # The trusted controller chooses test selectors, never model output.
    return (config.test_command[0], "-m", "pytest", "-q", "--tb=line",
            str(regression_path), "-k", stage.test_selector)


def _edit_capsule(config, stage, source, feedback, deadline, diagnostics, cycle, prior_edit=None):
    text = prior_edit if prior_edit is not None else capsule(source, stage)
    if len(text.encode()) > (3600 if prior_edit else 2400):
        raise CodingError("target function must be decomposed further")
    with tempfile.TemporaryDirectory(prefix="vincent-aider-capsule-") as temp:
        home = Path(temp) / "home"
        home.mkdir()
        workspace = Path(temp) / "edit"
        workspace.mkdir()
        editable = workspace / "capsule.py"
        editable.write_text(text, encoding="utf-8")
        for name, data in (("config.yml", "{}\n"), ("env", ""), ("models.yml", "[]\n"), ("meta.json", "{}\n")):
            (home / name).write_text(data, encoding="utf-8")
        events = []
        diagnostics.append({"stage":"capsule", "step":stage.name, "attempt":cycle,
                            "editable_bytes":len(text.encode()), "output_tokens":stage.output_tokens})
        prompt = ("Edit only capsule.py. It is an exact source fragment from a real Python module; "
                  "existing external names are already defined in that module. Preserve target signature "
                  "and every unrelated check. Do not add imports, tests, shell commands or examples. "
                  "Return the complete small file in Aider whole-file format. "
                  + stage.instruction + "\nPrior outcome: " + feedback[:500])
        try:
            with budgeted_ollama(events, deadline=deadline, output_tokens=stage.output_tokens) as base:
                env = _safe_env(home, base)
                cmd = ["aider", "--model", config.model, "--edit-format", "whole",
                       "--no-git", "--yes-always", "--no-auto-commits", "--map-tokens", "0",
                       "--no-auto-lint", "--no-auto-test", "--no-suggest-shell-commands",
                       "--no-show-model-warnings", "--no-gitignore", "--disable-playwright",
                       "--config", str(home/"config.yml"), "--env-file", str(home/"env"),
                       "--model-settings-file", str(home/"models.yml"),
                       "--model-metadata-file", str(home/"meta.json"),
                       "--message", prompt, "--file", "capsule.py"]
                remaining = deadline-time.monotonic()
                if remaining < 1:
                    raise CodingError("edit deadline exhausted")
                p = observed_run(_run_group, cmd, workspace, remaining, env, diagnostics, "aider_capsule", cycle)
                if p.returncode != 0:
                    raise CodingError("Aider capsule subprocess failed")
            if editable.is_symlink() or not editable.is_file():
                raise CodingError("invalid capsule output")
            changed = editable.read_text(encoding="utf-8")
            if changed == text:
                raise CodingError("Aider produced no capsule edit")
            if not any(e.get("endpoint") in {"/api/chat", "/api/generate"} and e.get("done")
                       and e.get("eval_count", 0) > 0 for e in events):
                raise CodingError("no completed local generation evidence")
            return changed
        finally:
            diagnostics.append({"stage":"ollama_turn", "step":stage.name, "attempt":cycle,
                                "requests":[dict(e) for e in events]})


def _checkpoint(worktree, state, state_path, patch_path):
    patch = _patch(worktree)
    atomic_write(patch_path, patch)
    state["checkpoint_sha256"] = digest(patch)
    _receipt(state_path, state)


class IncrementalCodingEngine:
    """Selected CPU Aider route. A failed stage never advances its checkpoint."""

    def __init__(self, config: CodingConfig):
        self.config = config

    def run(self, repo, task, stages, regression_path, state_path, *, resume=False):
        config = self.config
        if config.model != "ollama_chat/qwen2.5-coder:7b" or config.provider != "ollama" or config.publish:
            raise CodingError("incremental route requires selected local model and separate publishing")
        root = Path(repo).resolve()
        if (config.base_branch or _git(root, "branch", "--show-current")) in {"main", "master"}:
            raise CodingError("non-production research checkout required")
        if _git(root, "status", "--porcelain"):
            raise CodingError("dirty source checkout")
        start = _git(root, "rev-parse", "HEAD")
        allowed = _validate_editable_files(root, config.editable_files)
        if not allowed or not stages or any(s.path not in allowed for s in stages):
            raise CodingError("every stage requires an explicit editable path")
        if any(not (128 <= s.output_tokens <= 600) for s in stages):
            raise CodingError("stage output budget exceeds selected CPU envelope")
        if len(set(s.name for s in stages)) != len(stages):
            raise CodingError("duplicate stage names")
        identity = digest(json.dumps({"base":start, "model":config.model, "task":task,
                          "stages":[asdict(s) for s in stages]}, sort_keys=True).encode())
        state_path = Path(state_path)
        patch_path = state_path.with_name("coding-checkpoint.patch")
        diagnostics = DiagnosticJournal(config.diagnostic_path)
        worktree, branch = _make_worktree(root, start)
        started = time.monotonic()
        deadline = started + config.total_timeout_seconds
        state = {"schema_version":1, "identity":identity, "base_sha":start,
                 "completed":[], "attempts":{}, "status":"in_progress", "test_runs":0}
        commit = None
        state_owned = False
        # Trusted tests see a scrubbed environment; no GitHub or service tokens.
        test_home = Path(tempfile.mkdtemp(prefix="vincent-incremental-tests-"))
        test_env = _safe_env(test_home, config.ollama_base_url)
        test_env["PYTHONPATH"] = str(worktree)
        try:
            if state_path.exists():
                if not resume:
                    raise CodingError("existing task state requires deliberate resume")
                previous = json.loads(state_path.read_text())
                patch = patch_path.read_bytes()
                completed = previous.get("completed", [])
                if (previous.get("identity") != identity or previous.get("base_sha") != start
                        or previous.get("status") not in {"in_progress","held"}
                        or digest(patch) != previous.get("checkpoint_sha256")
                        or completed != [s.name for s in stages[:len(completed)]]):
                    raise CodingError("checkpoint identity or state mismatch")
                # Reject edits outside the reviewed allowlist before application.
                if patch:
                    names = subprocess.run(["git","apply","--numstat","-z","-"], cwd=worktree,
                              input=patch, capture_output=True, timeout=15, check=True).stdout
                    paths = [line.split(b"\t",2)[-1].decode() for line in names.split(b"\0") if line]
                    if not paths or set(paths)-set(allowed):
                        raise CodingError("checkpoint paths outside allowlist")
                    subprocess.run(["git","apply","--check","-"], cwd=worktree, input=patch,
                                   capture_output=True, timeout=15, check=True)
                    subprocess.run(["git","apply","-"], cwd=worktree, input=patch,
                                   capture_output=True, timeout=15, check=True)
                    _require_allowed_changes(_changed_paths(worktree), allowed)
                    _safe_paths(worktree, _changed_paths(worktree), False)
                state = previous
                state_owned = True
                for s in stages[:len(completed)]:
                    p = observed_run(_run, _stage_command(config, regression_path, s), worktree,
                                     30, test_env, diagnostics, "resume_stage_test", 0)
                    state["test_runs"] += 1
                    if p.returncode:
                        raise CodingError("restored stage failed independent revalidation")
                state["status"] = "in_progress"
            else:
                state_owned = True
                _checkpoint(worktree, state, state_path, patch_path)
            for stage in stages:
                if stage.name in state["completed"]:
                    continue
                target = _confined_file(worktree, stage.path)
                original = target.read_text(encoding="utf-8")
                feedback = "No prior edit; make the smallest complete change."
                if state.get("last_failure", {}).get("stage") == stage.name:
                    feedback = "Previous recorded stage was not verified; make a minimal complete correction."
                prior_edit = None
                passed = False
                # Attempt count is durable evidence, not a daily/global throttle.
                # Reserve time for independent verification and clean checkpointing.
                for turn in range(config.max_repair_cycles + 1):
                    budget = min(config.per_model_timeout_seconds, int(deadline-time.monotonic()-65))
                    if budget < 45:
                        break
                    cycle = state["attempts"].get(stage.name, 0) + 1
                    state["attempts"][stage.name] = cycle
                    _receipt(state_path, state)
                    try:
                        edit = _edit_capsule(config, stage, original, feedback,
                                             time.monotonic()+budget, diagnostics, cycle, prior_edit)
                        merged = splice(original, stage, edit)
                        if merged == original:
                            raise CodingError("no source change")
                        target.write_text(merged, encoding="utf-8")
                        changed = _changed_paths(worktree)
                        _require_allowed_changes(changed, allowed)
                        _safe_paths(worktree, changed, False)
                        p = observed_run(_run, _stage_command(config, regression_path, stage),
                          worktree, min(30, max(1,int(deadline-time.monotonic()-40))),
                          test_env, diagnostics, "independent_stage_test", cycle)
                        state["test_runs"] += 1
                        if p.returncode == 0:
                            state["completed"].append(stage.name)
                            state.pop("last_failure", None)
                            _checkpoint(worktree, state, state_path, patch_path)
                            passed = True
                            break
                        # Keep verified earlier stages, reject this failed edit.
                        # A repair receives the real test verdict, not entire transcripts.
                        summaries = [line.strip() for line in p.stdout.splitlines()
                                     if line.startswith(("FAILED ", "ERROR "))]
                        feedback = "Independent regression failed: " + "; ".join(summaries)[:400]
                        prior_edit = edit
                        state["last_failure"] = {"stage":stage.name, "kind":"independent_test_failure"}
                    except (CodingError, SyntaxError, ValueError, OSError) as exc:
                        state["last_failure"] = {"stage":stage.name, "kind":type(exc).__name__}
                        prior_edit = None
                        feedback = ("Prior bounded edit failed: " + type(exc).__name__
                                    + ". Make a smaller complete edit; preserve all checks.")
                    finally:
                        if not passed:
                            target.write_text(original, encoding="utf-8")
                            _receipt(state_path, state)
                if not passed:
                    raise CodingError("stage not verified: " + stage.name)
            changed = _changed_paths(worktree)
            _require_allowed_changes(changed, allowed)
            _safe_paths(worktree, changed, False)
            if not changed or _run(("git","diff","--check"), worktree, 15, test_env).returncode:
                raise CodingError("final diff check failed")
            remaining = int(deadline-time.monotonic()-20)
            if remaining <= 0:
                raise CodingError("final verification deadline exhausted")
            p = observed_run(_run, config.test_command, worktree, min(60,remaining), test_env,
                             diagnostics, "independent_full_test", 0)
            state["test_runs"] += 1
            if p.returncode:
                raise CodingError("full independent suite failed")
            _git(worktree, "add", "--", *changed)
            commit_process = observed_run(_run, ("git", "commit", "-m", "Vincent autonomous incremental coding: " + stages[-1].name),
                                         worktree, 20, test_env, diagnostics, "verified_commit", 0)
            if commit_process.returncode:
                raise CodingError("verified candidate commit failed")
            commit = _git(worktree, "rev-parse", "HEAD")
            state.update(status="verified", commit=commit)
            _receipt(state_path, state)
            return CodingResult(True,branch,str(worktree),commit,changed,state["test_runs"],
                                "independent stage and full tests passed; git diff --check passed",
                                diagnostics=list(diagnostics))
        except Exception as exc:
            # Do not overwrite a mismatched checkpoint or persist a transcript.
            if state_owned:
                state["status"] = "held"
                state["error_type"] = type(exc).__name__
                _receipt(state_path, state)
            return CodingResult(False,branch,str(worktree),commit,_changed_paths(worktree),
                                state["test_runs"],"not verified",
                                error=str(exc)[:200] if isinstance(exc,CodingError) else type(exc).__name__,
                                diagnostics=list(diagnostics))
        finally:
            shutil.rmtree(test_home, ignore_errors=True)
