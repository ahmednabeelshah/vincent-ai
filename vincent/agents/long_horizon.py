"""Long-horizon autonomous execution: goal -> subtasks (dependency DAG) -> steps, run on a real git repo.

Layers (everything here is real except the model, which is any ``provider(messages, max_tokens, timeout)``):

* ``plan_goal``: hierarchical plan. Subtasks form a DAG (validated: unknown dependency / cycle refused) and
  are executed in a stable topological order; each subtask has ordered steps and optional alternative
  step lists used for replanning. Each subtask gets an adaptive reasoning effort (``choose_effort``):
  bigger / deeper / previously failed subtasks get more attempts, longer sandbox time and more context;
  a subtask whose steps all have verified experience starts at ``low``.
* ``ToolBox``: every repository operation (search, read, write, sandbox run, git commit / reset, memory) is a
  named tool with a permission. The executor holds all grants; tool requests that come from a model reply are
  executed with ``MODEL_GRANTS`` only (read/search/memory) - anything else (git, sandbox, writes) is refused and
  recorded. Writes are confined to the step's approved files (no tests, dotfiles, symlinks, traversal) and go
  through the fd-walked ``workspace_session._put``.
* Independent verification after EVERY step: the step's operator-owned hidden probe suite
  (``package_checks.run_hidden_tests``: bwrap/unshare sandbox, expected values never leave the host) plus every
  previously verified step's suite (regression). The model's own claims ("all tests pass") are ignored.
* Failure recovery: each failed attempt is classified (``FAILURE_CLASSES``), the working tree is rolled back to
  the last verified checkpoint (git reset --hard + clean), and the next attempt carries a non-leaking diagnosis.
  A failing verification is re-run once to separate flaky verification from a genuine failure; a tool error
  re-tries the same candidate. When a subtask's attempts are exhausted the planner replans: the next alternative
  step list (or the same steps at escalated effort), starting again from the subtask's start checkpoint. A
  subtask that cannot be completed blocks its dependents; independent subtasks still run.
* Persistent sessions: a journal (atomic write + fsync, outside the repository) records the plan digest, the
  last verified checkpoint commit, per-step status / attempts and per-subtask variant / effort BEFORE each
  model call. ``run`` resumes from it after a process kill at any point: the repository is reset to the
  journal's checkpoint (discarding unverified edits or a commit the journal never recorded), the checkpoint is
  re-verified, and execution continues. Attempts already spent are not refunded.
* Experience reuse: ``FixLibrary`` stores fixes only after they verified (content hashed). On a later run a
  matching fix (same request, files and hidden-suite digest) is tried first WITHOUT a model call - and still goes
  through full verification, so a tampered library entry cannot pass; near matches are offered to the model as
  ``verified_experience``.
* Knowledge retrieval: ``memory.hierarchy.HierarchicalMemory``; verified steps write facts (path defines symbol)
  with ``verified=True`` provenance; each prompt includes ``select_context`` for the step.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from ..code_checks import Check
from .package_checks import load_test_suite, run_hidden_tests
from .workspace import is_test_path, validate_path
from .workspace_session import _put

SCHEMA = "vincent.long_horizon/v1"
SCRIPTED_LABEL = "SCRIPTED REPLY (replay fixture, not a language model)"
EFFORTS = {
    "low": {"attempts": 2, "seconds": 6.0, "context_chars": 1500, "reasoning": "low"},
    "medium": {"attempts": 3, "seconds": 8.0, "context_chars": 3000, "reasoning": "medium"},
    "high": {"attempts": 4, "seconds": 12.0, "context_chars": 6000, "reasoning": "high"},
}
LEVELS = ("low", "medium", "high")
FAILURE_CLASSES = ("test_failure", "timeout", "syntax_error", "flaky_verification", "tool_error",
                   "malformed_reply", "scope_violation", "permission_denied", "sandbox_unavailable")
PERMS = {"search": "repo.read", "read": "repo.read", "memory": "memory.read", "write": "repo.edit",
         "sandbox_run": "sandbox.exec", "git_commit": "git.write", "git_reset": "git.write"}
EXECUTOR_GRANTS = frozenset(PERMS.values())
MODEL_GRANTS = frozenset({"repo.read", "memory.read"})
MAX_MODEL_TOOL_CALLS = 4
_AUTHOR = ["-c", "user.name=vincent-agent", "-c", "user.email=agent@example.invalid"]


class PermissionDenied(PermissionError):
    pass


class ToolError(RuntimeError):
    pass


class ScopeViolation(ValueError):
    pass


class PlanError(ValueError):
    pass


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# --------------------------------------------------------------------------------------------- planning
@dataclass
class Step:
    id: str
    request: str
    files: list
    hidden_dir: str


@dataclass
class Subtask:
    id: str
    goal: str
    depends_on: list
    variants: list                  # [primary steps, alternative steps, ...]
    effort: str = "low"


@dataclass
class Plan:
    goal: str
    roots: tuple
    subtasks: list                  # topological order
    digest: str

    def subtask(self, sid: str) -> Subtask:
        return next(s for s in self.subtasks if s.id == sid)

    def all_steps(self):
        return [st for s in self.subtasks for v in s.variants for st in v]


def _steps(raw: list) -> list:
    out = []
    for r in raw:
        if not r.get("files"):
            raise PlanError(f"step {r.get('id')!r} approves no files")
        out.append(Step(str(r["id"]), str(r["request"]), sorted(r["files"]), str(r["hidden_dir"])))
    if not out:
        raise PlanError("a subtask variant needs at least one step")
    return out


def choose_effort(subtask: Subtask, depth: int, failures: int = 0, experience_hit: bool = False) -> str:
    """Adaptive reasoning effort: size + dependency depth, minus verified experience, plus prior failures."""
    steps = subtask.variants[0]
    score = len(steps) + len({f for s in steps for f in s.files}) + depth
    level = 0 if score <= 3 else 1 if score <= 6 else 2
    if experience_hit:
        level = 0
    return LEVELS[min(2, level + failures)]


def plan_goal(spec: dict, experience: Optional["FixLibrary"] = None) -> Plan:
    """Validate the goal spec and order subtasks topologically (ties keep spec order)."""
    raw = spec.get("subtasks") or []
    subs, ids = {}, []
    for r in raw:
        sid = str(r["id"])
        if sid in subs:
            raise PlanError(f"duplicate subtask {sid}")
        variants = [_steps(r["steps"])] + [_steps(a) for a in r.get("alternatives", [])]
        subs[sid] = Subtask(sid, str(r.get("goal", "")), [str(d) for d in r.get("depends_on", [])], variants)
        ids.append(sid)
    step_ids = [st.id for s in subs.values() for v in s.variants for st in v]
    if len(step_ids) != len(set(step_ids)):
        raise PlanError("step ids must be unique across the plan")
    for s in subs.values():
        for d in s.depends_on:
            if d not in subs:
                raise PlanError(f"subtask {s.id} depends on unknown subtask {d}")
    order, done, depth = [], set(), {}
    while len(order) < len(ids):
        ready = [i for i in ids if i not in done and all(d in done for d in subs[i].depends_on)]
        if not ready:
            raise PlanError("subtask dependencies contain a cycle")
        i = ready[0]
        depth[i] = 1 + max((depth[d] for d in subs[i].depends_on), default=-1)
        hit = experience is not None and all(experience.exact(st) for st in subs[i].variants[0])
        subs[i].effort = choose_effort(subs[i], depth[i], experience_hit=hit)
        order.append(subs[i])
        done.add(i)
    roots = tuple(spec.get("roots", ["src"]))
    return Plan(str(spec.get("goal", "")), roots, order, sha256_json({k: spec[k] for k in sorted(spec)}))


# --------------------------------------------------------------------------------------------- tools
@dataclass
class FaultPlan:
    """Injected infrastructure faults (labelled as injected in the trace): ``{"tool": [call numbers]}`` raise a
    ToolError; ``flaky`` = sandbox_run call numbers that report a spurious failure; ``timeout`` = sandbox_run call
    numbers that report a timeout. Call numbers are 1-based per tool and per process."""
    tool_errors: dict = field(default_factory=dict)
    flaky: list = field(default_factory=list)
    timeout: list = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "FaultPlan":
        d = d or {}
        return cls(dict(d.get("tool_errors", {})), list(d.get("flaky", [])), list(d.get("timeout", [])))


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, timeout=60,
                          text=True).stdout.strip()


class ToolBox:
    def __init__(self, repo: Path, roots: tuple, faults: Optional[FaultPlan] = None, memory=None):
        self.repo, self.roots, self.faults, self.memory = Path(repo), tuple(roots), faults or FaultPlan(), memory
        self.counts: dict = {}
        self.log: list = []

    def call(self, name: str, args: dict, grants, actor: str = "executor"):
        perm = PERMS.get(name)
        if perm is None or perm not in grants:
            self.log.append({"tool": name, "actor": actor, "result": "permission_denied"})
            raise PermissionDenied(f"{actor} may not call {name!r}")
        n = self.counts[name] = self.counts.get(name, 0) + 1
        if n in self.faults.tool_errors.get(name, []):
            self.log.append({"tool": name, "actor": actor, "result": "injected_tool_error", "n": n})
            raise ToolError(f"injected fault: {name} call {n} failed")
        out = getattr(self, "_" + name)(**args)
        self.log.append({"tool": name, "actor": actor, "result": "ok", "n": n})
        return out

    # -- read side
    def _files(self) -> list:
        listed = _git(self.repo, "ls-files", "-co", "--exclude-standard", "--", *self.roots).splitlines()
        return sorted(p for p in listed if p.endswith(".py") and (self.repo / p).is_file()
                      and not (self.repo / p).is_symlink())

    def _search(self, pattern: str, limit: int = 20) -> list:
        rx, out = re.compile(re.escape(str(pattern)[:100])), []
        for p in self._files():
            for i, line in enumerate((self.repo / p).read_text(encoding="utf-8").splitlines(), 1):
                if rx.search(line):
                    out.append(f"{p}:{i}: {line.strip()[:160]}")
                    if len(out) >= limit:
                        return out
        return out

    def _read(self, path: str) -> str:
        validate_path(self.repo, path, self.roots, allow_text=False)
        return (self.repo / path).read_text(encoding="utf-8")[:20000] if (self.repo / path).is_file() else ""

    def _memory(self, query: str, budget: int = 300) -> str:
        if self.memory is None:
            return ""
        from ..memory.hierarchy import render
        return render(self.memory.select_context(str(query)[:500], budget=budget))

    def tree(self) -> dict:
        return {p: (self.repo / p).read_text(encoding="utf-8") for p in self._files()}

    # -- write side
    def _write(self, files: dict, approved: list) -> list:
        if not isinstance(files, dict) or not files:
            raise ScopeViolation("reply changes no files")
        for path, text in files.items():
            if path not in approved:
                raise ScopeViolation(f"path not approved for this step: {path!r}")
            try:
                validate_path(self.repo, path, self.roots, allow_text=False)
            except ValueError as exc:
                raise ScopeViolation(str(exc)) from None
            if not isinstance(text, str) or len(text) > 200_000:
                raise ScopeViolation(f"invalid content for {path}")
        for path, text in sorted(files.items()):
            _put(self.repo, path, text.encode("utf-8"))
        return sorted(files)

    def _sandbox_run(self, hidden_dir: str, seconds: float) -> Check:
        n = self.counts["sandbox_run"]
        if n in self.faults.flaky:
            return Check("failed", "injected flaky failure (not a real test result)")
        if n in self.faults.timeout:
            return Check("failed", "Hidden tests timed out (injected)")
        suite = load_test_suite(Path(hidden_dir), self.repo)
        return run_hidden_tests(self.tree(), list(self.roots), suite, seconds)

    def _git_commit(self, message: str) -> str:
        _git(self.repo, "add", "-A", "--", *self.roots)
        _git(self.repo, *_AUTHOR, "commit", "-q", "--allow-empty", "-m", message)
        return _git(self.repo, "rev-parse", "HEAD")

    def _git_reset(self, commit: str) -> str:
        _git(self.repo, "reset", "-q", "--hard", commit)
        _git(self.repo, "clean", "-qfdx", "--", *self.roots)
        return _git(self.repo, "rev-parse", "HEAD")


# --------------------------------------------------------------------------------------------- experience
class FixLibrary:
    """Verified fixes (JSONL). Admission only after verification; integrity-hashed; every reuse re-verified."""

    def __init__(self, path: Optional[Path] = None):
        self.path, self.entries = (Path(path) if path else None), {}
        if self.path and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    e = json.loads(line)
                    if e["hash"] == sha256_json({k: e[k] for k in ("key", "request", "files", "suite")}):
                        self.entries[e["key"]] = e
                except (ValueError, KeyError, TypeError):
                    continue

    @staticmethod
    def key(step: Step, suite_digest: str) -> str:
        return sha256_json([step.request, step.files, suite_digest])

    @staticmethod
    def suite_digest(step: Step, repo: Optional[Path] = None) -> str:
        return sha256_json(sorted((p.name, p.read_text(encoding="utf-8")) for p in Path(step.hidden_dir).iterdir()
                                  if p.is_file()))

    def exact(self, step: Step) -> Optional[dict]:
        return self.entries.get(self.key(step, self.suite_digest(step)))

    def similar(self, step: Step, k: int = 2) -> list:
        words = set(re.findall(r"\w+", step.request.lower()))
        scored = sorted(((len(words & set(re.findall(r"\w+", e["request"].lower()))), e["key"], e)
                         for e in self.entries.values()), reverse=True)
        return [{"request": e["request"], "files": e["files"]} for s, _, e in scored[:k] if s > 0]

    def add(self, step: Step, files: dict) -> dict:
        e = {"key": self.key(step, self.suite_digest(step)), "request": step.request, "files": dict(files),
             "suite": self.suite_digest(step)}
        e["hash"] = sha256_json(e)
        self.entries[e["key"]] = e
        if self.path:
            self.path.write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in self.entries.values()),
                                 encoding="utf-8")
        return e


# --------------------------------------------------------------------------------------------- execution
def classify(check: Check) -> str:
    d = check.detail.lower()
    if check.status == "skipped":
        return "sandbox_unavailable"
    diag = check.diagnostic or {}
    if "timed out" in d or (diag.get("exceptions") == ["Missing"] and diag.get("failed") == diag.get("total")):
        return "timeout"          # wall-clock timeout, or the CPU rlimit killed the runner before it reported
    if "syntax" in d:
        return "syntax_error"
    return "test_failure"


def diagnosis(kind: str, check: Optional[Check] = None, extra: str = "") -> str:
    """Non-leaking summary for the next attempt (Check details are already summarised by the sandbox)."""
    text = {"timeout": "the previous candidate did not finish within the sandbox time limit (infinite loop?)",
            "syntax_error": "the previous candidate did not parse",
            "test_failure": "the previous candidate failed the hidden verification",
            "malformed_reply": "reply must be JSON: {\"files\": {path: full source}}",
            "scope_violation": "the previous reply edited files outside the approved list",
            "permission_denied": "requested tools are not available to the model"}.get(kind, kind)
    tail = (check.detail[:300] if check is not None else "") + (" " + extra if extra else "")
    return f"{text}. {tail}".strip()


def _atomic_write(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def env_pause_hook() -> Optional[Callable[[str, str], None]]:
    """Test hook for kill-at-any-step: ``VINCENT_LH_PAUSE_AT=step:phase`` writes ``VINCENT_LH_PAUSE_FILE`` and
    blocks until the process is killed (SIGKILL from the parent)."""
    at, flag = os.environ.get("VINCENT_LH_PAUSE_AT"), os.environ.get("VINCENT_LH_PAUSE_FILE")
    if not at or not flag:
        return None

    def hook(step: str, phase: str) -> None:
        if f"{step}:{phase}" == at:
            Path(flag).write_text(f"{step}:{phase}", encoding="utf-8")
            while True:
                time.sleep(0.05)
    return hook


@dataclass
class RunResult:
    status: str                      # "completed" | "failed"
    subtasks: dict
    steps: dict
    checkpoint: str
    events: list
    model_calls: int
    failure_classes: dict
    final_verified: bool
    resumed: int


class LongHorizonExecutor:
    def __init__(self, repo: Path, spec: dict, provider, session_dir: Path, *, faults: Optional[FaultPlan] = None,
                 experience: Optional[FixLibrary] = None, memory=None,
                 hook: Optional[Callable[[str, str], None]] = None):
        self.repo, self.provider, self.session = Path(repo), provider, Path(session_dir)
        self.experience, self.memory, self.hook = experience, memory, hook or (lambda s, p: None)
        self.plan = plan_goal(spec, experience)
        self.tools = ToolBox(self.repo, self.plan.roots, faults, memory)
        self.session.mkdir(parents=True, exist_ok=True)
        if self.repo.resolve() in (self.session.resolve(), *self.session.resolve().parents):
            raise PlanError("session directory must be outside the repository")
        self.jpath = self.session / "journal.json"

    # -- journal
    def _save(self) -> None:
        _atomic_write(self.jpath, self.j)

    def _event(self, event: str, **kw) -> None:
        self.j["events"].append({"event": event, **kw})

    def _load_or_start(self) -> None:
        if self.jpath.exists():
            self.j = json.loads(self.jpath.read_text(encoding="utf-8"))
            if self.j.get("schema") != SCHEMA or self.j.get("plan") != self.plan.digest:
                raise PlanError("journal belongs to a different plan")
            self.j["resumed"] += 1
            head = _git(self.repo, "rev-parse", "HEAD")
            dirty = bool(_git(self.repo, "status", "--porcelain", "--", *self.plan.roots))
            if head != self.j["checkpoint"] or dirty:
                self._x("git_reset", {"commit": self.j["checkpoint"]})
                self._event("resume_rollback", discarded_head=head, dirty=dirty, to=self.j["checkpoint"])
            ok = self._verify_suites([st for st in self._verified_steps()], self._seconds("medium"))
            self._event("resume_reverify", ok=ok)
            if not ok:
                raise PlanError("journal checkpoint no longer verifies; refusing to resume")
            self._save()
            return
        head = _git(self.repo, "rev-parse", "HEAD")
        self.j = {"schema": SCHEMA, "plan": self.plan.digest, "base": head, "checkpoint": head, "steps": {},
                  "subtasks": {s.id: {"status": "pending", "variant": 0, "effort": s.effort, "start": None}
                               for s in self.plan.subtasks},
                  "events": [], "model_calls": 0, "failures": {}, "resumed": 0}
        self._save()

    def _verified_steps(self) -> list:
        by_id = {st.id: st for st in self.plan.all_steps()}
        return [by_id[i] for i, s in self.j["steps"].items() if s.get("status") == "verified"
                and self.j["subtasks"][s["subtask"]]["status"] in ("done", "running")]

    def _x(self, tool: str, args: dict, retries: int = 2):
        """Executor tool call; injected/transient tool errors are retried (each retry is recorded)."""
        for i in range(retries + 1):
            try:
                return self.tools.call(tool, args, EXECUTOR_GRANTS)
            except ToolError as exc:
                self._fail("tool_error", tool=tool, detail=str(exc))
                if i == retries:
                    raise

    def _fail(self, kind: str, **kw) -> None:
        self.j["failures"][kind] = self.j["failures"].get(kind, 0) + 1
        self._event("failure", kind=kind, **kw)

    @staticmethod
    def _seconds(effort: str) -> float:
        return EFFORTS[effort]["seconds"]

    # -- verification
    def _check(self, step: Step, seconds: float) -> Check:
        return self._x("sandbox_run", {"hidden_dir": step.hidden_dir, "seconds": seconds})

    def _verify_suites(self, steps: list, seconds: float) -> bool:
        return all(self._confirmed(st, seconds).status == "passed" for st in steps)

    def _confirmed(self, step: Step, seconds: float) -> Check:
        """A failing verdict is re-run once; a flaky one (fail then pass) needs a further independent pass."""
        first = self._check(step, seconds)
        if first.status == "passed":
            return first
        confirm = self._check(step, seconds)
        if confirm.status != "passed":
            return confirm
        self._fail("flaky_verification", step=step.id, detail=first.detail[:200])
        return self._check(step, seconds)

    def _verify_step(self, step: Step, effort: str):
        """Step suite + regression over every earlier verified step's suite (all flakiness-confirmed)."""
        seconds = self._seconds(effort)
        check = self._confirmed(step, seconds)
        if check.status != "passed":
            return False, check
        for prev in self._verified_steps():
            if prev.id != step.id:
                c = self._confirmed(prev, seconds)
                if c.status != "passed":
                    return False, c._replace(detail=f"regression in earlier step {prev.id}: {c.detail}")
        return True, check

    # -- model
    def _prompt(self, sub: Subtask, step: Step, attempt: int, diag: str, effort: str) -> list:
        budget = EFFORTS[effort]["context_chars"]
        files = {p: self._x("read", {"path": p})[:budget] for p in step.files}
        payload = {"goal": self.plan.goal, "subtask": sub.goal, "step": step.id, "attempt": attempt,
                   "request": step.request, "approved_files": step.files, "files": files,
                   "reasoning_effort": EFFORTS[effort]["reasoning"],
                   "knowledge": self._x("memory", {"query": step.request, "budget": budget // 8}),
                   "verified_experience": self.experience.similar(step) if self.experience else [],
                   "diagnosis": diag,
                   "reply_format": {"files": {"path": "full new source"}, "tools": [{"name": "search", "args": {}}]}}
        return [{"role": "system", "content": "You edit a repository. Return JSON only."},
                {"role": "user", "content": json.dumps(payload, sort_keys=True)}]

    def _model_tools(self, requests) -> list:
        out = []
        for req in (requests or [])[:MAX_MODEL_TOOL_CALLS]:
            try:
                out.append(self.tools.call(str(req.get("name")), dict(req.get("args") or {}), MODEL_GRANTS, "model"))
            except PermissionDenied as exc:
                self._fail("permission_denied", detail=str(exc))
            except (ToolError, ValueError, TypeError, AttributeError) as exc:
                self._event("model_tool_error", detail=str(exc)[:200])
        return out

    # -- step
    def _run_step(self, sub: Subtask, step: Step, effort: str) -> bool:
        rec = self.j["steps"].setdefault(step.id, {"status": "pending", "attempts": 0, "subtask": sub.id})
        if rec["status"] == "verified":
            return True
        diag, limit = rec.get("diagnosis", ""), EFFORTS[effort]["attempts"]
        tried_experience = rec.get("tried_experience", False)
        while True:
            hit = None if tried_experience or not self.experience else self.experience.exact(step)
            rec.setdefault("budget_used", 0)
            if hit is None and rec["budget_used"] >= limit:
                return False
            self.hook(step.id, "before_model")
            if hit is not None:
                rec["tried_experience"] = tried_experience = True
                self._save()
                files, source = hit["files"], "experience"
                self._event("experience_reuse", step=step.id)
            else:
                attempt = rec["attempts"]
                rec["attempts"] += 1
                rec["budget_used"] += 1
                self.j["model_calls"] += 1
                self._save()                                  # attempt is spent before the model is asked
                reply = self.provider(self._prompt(sub, step, attempt, diag, effort), 4096, 60)
                source = "model"
                try:
                    data = json.loads(reply)
                    files = data["files"]
                    if not isinstance(files, dict):
                        raise TypeError
                except (ValueError, KeyError, TypeError):
                    self._fail("malformed_reply", step=step.id)
                    diag = rec["diagnosis"] = diagnosis("malformed_reply")
                    continue
                self._model_tools(data.get("tools"))
                if any(t.get("result") == "permission_denied" and t.get("actor") == "model"
                       for t in self.tools.log[-MAX_MODEL_TOOL_CALLS:]):
                    diag = diagnosis("permission_denied")
            try:
                self._x("write", {"files": files, "approved": step.files})
            except ScopeViolation as exc:
                self._fail("scope_violation", step=step.id, detail=str(exc)[:200])
                self._x("git_reset", {"commit": self.j["checkpoint"]})
                diag = rec["diagnosis"] = diagnosis("scope_violation", extra=str(exc)[:200])
                continue
            self.hook(step.id, "after_apply")
            ok, check = self._verify_step(step, effort)
            if not ok:
                kind = classify(check)
                self._fail(kind, step=step.id, source=source, detail=check.detail[:200])
                self._x("git_reset", {"commit": self.j["checkpoint"]})
                self._event("rollback", step=step.id, to=self.j["checkpoint"])
                diag = rec["diagnosis"] = diagnosis(kind, check)
                self._save()
                if kind == "sandbox_unavailable":
                    raise ToolError("sandbox unavailable: failing closed")
                continue
            self.hook(step.id, "after_verify")
            commit = self._x("git_commit", {"message": f"[vincent] {sub.id}/{step.id}: verified"})
            self.hook(step.id, "after_commit")
            rec.update(status="verified", commit=commit, source=source)
            self.j["checkpoint"] = commit
            self._event("checkpoint", step=step.id, commit=commit, source=source)
            self._save()
            if self.experience is not None and source == "model":
                self.experience.add(step, files)
            self._remember(step, files)
            return True

    def _remember(self, step: Step, files: dict) -> None:
        if self.memory is None:
            return
        from ..memory.records import Provenance, Trust
        claims = []
        for path, text in files.items():
            try:
                tree = ast.parse(text)
            except SyntaxError:
                continue
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    claims.append((node.name, "defined_in", path))
        names = ", ".join(c[0] for c in claims) or "no new symbols"
        self.memory.write(f"Verified step {step.id}: {step.request} Defines {names}.",
                          Provenance("executor-verified", Trust.HIGH, time.time(), step.id, True), claims[:20])

    # -- subtasks
    def run(self) -> RunResult:
        self._load_or_start()
        failed: set = set()
        for sub in self.plan.subtasks:
            st = self.j["subtasks"][sub.id]
            if st["status"] == "done":
                continue
            if st["status"] in ("failed", "blocked"):
                failed.add(sub.id)
                continue
            if any(d in failed for d in sub.depends_on):
                st["status"] = "blocked"
                failed.add(sub.id)
                self._event("blocked", subtask=sub.id)
                self._save()
                continue
            if st["start"] is None:
                st.update(status="running", start=self.j["checkpoint"])
                self._save()
            while True:
                steps = sub.variants[min(st["variant"], len(sub.variants) - 1)]
                if all(self._run_step(sub, step, st["effort"]) for step in steps):
                    st["status"] = "done"
                    self._event("subtask_done", subtask=sub.id, variant=st["variant"], effort=st["effort"])
                    self._save()
                    break
                # replan: next alternative, else same steps at escalated effort; restart from subtask start
                more_variants = st["variant"] + 1 < len(sub.variants)
                escalate = LEVELS.index(st["effort"]) < 2
                if not (more_variants or escalate):
                    st["status"] = "failed"
                    failed.add(sub.id)
                    self._x("git_reset", {"commit": st["start"]})
                    self.j["checkpoint"] = st["start"]
                    for s in steps:
                        self.j["steps"].get(s.id, {}).update(status="failed")
                    self._event("subtask_failed", subtask=sub.id, rollback_to=st["start"])
                    self._save()
                    break
                if more_variants:
                    st["variant"] += 1
                else:
                    st["effort"] = LEVELS[LEVELS.index(st["effort"]) + 1]
                for s in (x for v in sub.variants for x in v):
                    rec = self.j["steps"].get(s.id)
                    if rec is not None:                        # rolled back with the subtask; fresh budget,
                        rec.update(status="pending", budget_used=0)   # attempt numbering continues
                self._x("git_reset", {"commit": st["start"]})
                self.j["checkpoint"] = st["start"]
                self._event("replan", subtask=sub.id, variant=st["variant"], effort=st["effort"])
                self._save()
        final = self._verify_suites(self._verified_steps(), self._seconds("high"))
        self._event("final_verification", ok=final)
        status = "completed" if final and all(v["status"] == "done" for v in self.j["subtasks"].values()) \
            else "failed"
        self.j["status"] = status
        self._save()
        return RunResult(status, {k: dict(v) for k, v in self.j["subtasks"].items()},
                         {k: dict(v) for k, v in self.j["steps"].items()}, self.j["checkpoint"], list(self.j["events"]),
                         self.j["model_calls"], dict(self.j["failures"]), final, self.j["resumed"])


# --------------------------------------------------------------------------------------------- replay model
def scripted_provider(script: dict):
    """Replay fixture keyed by (step, attempt) read from the prompt: deterministic across process restarts.
    Every reply here is a SCRIPTED fixture, not model output."""

    def provider(messages, max_tokens, timeout):
        payload = json.loads(messages[-1]["content"])
        replies = script.get(payload["step"], [])
        if not replies:
            return "{}"
        return replies[min(payload["attempt"], len(replies) - 1)]
    provider.label = SCRIPTED_LABEL
    return provider


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run (or resume) a long-horizon plan with scripted replies.")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--replies", required=True, help=f"JSON step -> [replies]; {SCRIPTED_LABEL}")
    ap.add_argument("--faults")
    ap.add_argument("--experience")
    args = ap.parse_args(argv)
    spec = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    script = json.loads(Path(args.replies).read_text(encoding="utf-8"))
    faults = FaultPlan.from_dict(json.loads(Path(args.faults).read_text(encoding="utf-8"))) if args.faults else None
    ex = LongHorizonExecutor(Path(args.repo), spec, scripted_provider(script), Path(args.session), faults=faults,
                             experience=FixLibrary(Path(args.experience)) if args.experience else None,
                             hook=env_pause_hook())
    r = ex.run()
    print(json.dumps({"status": r.status, "model_calls": r.model_calls, "failures": r.failure_classes,
                      "resumed": r.resumed, "checkpoint": r.checkpoint}, sort_keys=True))
    return 0 if r.status == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
