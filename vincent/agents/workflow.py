"""Durable multi-stage workflow engine: dependency-aware, crash-resumable, tool-selecting, evidence-backed.

`agents.long_horizon` covers code changes on a git repository. This engine is the domain-agnostic counterpart
for any task built from tool calls: data pipelines, research steps, report generation.

* **Plan.** :class:`Stage` objects form a DAG. Unknown dependencies and cycles are refused. Stages run in a
  stable topological order. A stage whose dependency failed is ``blocked``; independent stages still run.
* **Tool selection.** Each stage lists candidate tools. :class:`ToolStats` keeps a persisted Beta posterior of
  each tool's verified success rate across runs (experience). The engine picks the tool with the highest
  ``posterior mean / cost``, skipping tools already ruled out for this stage.
* **Evidence-backed completion.** A tool's own claim of success is never trusted. Every stage output must pass
  the stage's independent ``postcondition(output, deps) -> (ok, evidence)``. A tool that returns normally but
  fails the postcondition counts as a ``false_claim`` failure. Completed stages are appended to a hash-chained
  ledger (``sha256(prev | stage | tool | output_sha | evidence)``).
* **Failure recovery.**
  - :class:`TransientToolError`: retry the same tool, up to ``retries``.
  - Any other exception, or a false claim: rule the tool out for this stage and switch to the next candidate.
  - All candidates exhausted, or ``max_attempts`` reached: the stage fails.
  - A per-call ``timeout`` turns a hung tool into a transient failure.
* **Persistence and resume.** A journal (atomic write + fsync) records the workflow digest and per-stage status,
  attempts, tool history, output and evidence. ``running`` plus the tool name is recorded BEFORE every call. After
  a process kill at any point, :meth:`Engine.run` resumes:
  - a journal from a different plan is refused;
  - a ``running`` stage is retried. The interrupted call is moved from ``attempts`` (calls that returned an
    outcome) to a separate ``interrupted`` count, bounded by ``max_interruptions`` (crash-loop guard);
  - crash-aware rotation: the tool that was running when the process died is retried only after the stage's
    other candidates have been interrupted as often. Otherwise a tool slower than the gap between crashes
    livelocks the stage;
  - every ``done`` stage is re-verified by re-running its postcondition on the stored output before it is reused.
  Tools receive an idempotency key ``(stage, attempt)`` for external side effects.
* :meth:`Engine.certificate` re-verifies the whole ledger chain and every stored evidence. It is the completion
  proof, not the engine's own status flags.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


class TransientToolError(RuntimeError):
    """Retryable failure (network blip, lock contention, timeout)."""


class PlanError(ValueError):
    pass


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


@dataclass
class Tool:
    name: str
    fn: Callable[[Dict[str, Any], Dict[str, Any]], Any]     # (inputs, call_ctx) -> output (JSON-serialisable)
    cost: float = 1.0


@dataclass
class Stage:
    id: str
    tools: Sequence[str]
    deps: Sequence[str] = ()
    inputs: Callable[[Dict[str, Any]], Dict[str, Any]] = lambda deps: dict(deps)
    postcondition: Callable[[Any, Dict[str, Any]], Tuple[bool, Dict[str, Any]]] = lambda out, deps: (True, {})
    max_attempts: int = 6            # attempts with a recorded outcome (crash-interrupted ones are not counted)
    retries: int = 2                 # transient retries per tool
    timeout: Optional[float] = None
    max_interruptions: int = 25      # crash-loop guard: interrupted attempts beyond this fail the stage


def topo_order(stages: Sequence[Stage]) -> List[str]:
    ids = [s.id for s in stages]
    if len(set(ids)) != len(ids):
        raise PlanError("duplicate stage id")
    by = {s.id: s for s in stages}
    for s in stages:
        for d in s.deps:
            if d not in by:
                raise PlanError(f"stage {s.id!r} depends on unknown stage {d!r}")
    order, state = [], {}

    def visit(i, path):
        if state.get(i) == 1:
            raise PlanError("dependency cycle: " + " -> ".join(path + [i]))
        if state.get(i) == 2:
            return
        state[i] = 1
        for d in by[i].deps:
            visit(d, path + [i])
        state[i] = 2
        order.append(i)
    for i in ids:
        visit(i, [])
    return order


def _atomic_write(path: Path, data: Dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, sort_keys=True, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    try:
        dfd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass


class ToolStats:
    """Persisted Beta(success+1, failure+1) per tool, updated only from verified outcomes."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else None
        self.s: Dict[str, List[int]] = {}
        if self.path and self.path.exists():
            self.s = json.loads(self.path.read_text())

    def update(self, tool: str, ok: bool) -> None:
        a = self.s.setdefault(tool, [0, 0])
        a[0 if ok else 1] += 1
        if self.path:
            _atomic_write(self.path, self.s)

    def mean(self, tool: str) -> float:
        a, b = self.s.get(tool, [0, 0])
        return (a + 1) / (a + b + 2)


class Engine:
    def __init__(self, stages: Sequence[Stage], tools: Dict[str, Tool], journal: Path,
                 stats: Optional[ToolStats] = None, plan_meta: Optional[Dict[str, Any]] = None,
                 log: Optional[Callable[[str], None]] = None):
        self.stages = {s.id: s for s in stages}
        self.order = topo_order(stages)
        for s in stages:
            for t in s.tools:
                if t not in tools:
                    raise PlanError(f"stage {s.id!r} uses unknown tool {t!r}")
            if not s.tools:
                raise PlanError(f"stage {s.id!r} has no tools")
        self.tools, self.journal_path = tools, Path(journal)
        self.stats = stats or ToolStats()
        self.digest = _sha({"stages": [(s.id, list(s.tools), list(s.deps), s.max_attempts, s.retries)
                                       for s in stages], "meta": plan_meta or {}})
        self.log = log or (lambda m: None)
        self.j = self._load()

    # ---------------------------------------------------------- journal
    def _load(self) -> Dict[str, Any]:
        if self.journal_path.exists():
            j = json.loads(self.journal_path.read_text())
            if j.get("digest") != self.digest:
                raise PlanError("journal belongs to a different plan; refusing to resume")
            j["resumed"] = j.get("resumed", 0) + 1
            for sid, st in j["stages"].items():          # a call that never recorded an outcome was interrupted
                if st.get("status") == "running":
                    st["interrupted"] = st.get("interrupted", 0) + 1
                    by = st.setdefault("interrupted_by_tool", {})
                    by[st.get("tool")] = by.get(st.get("tool"), 0) + 1
                    st["attempts"] = max(0, st["attempts"] - 1)
                    st["history"].append({"tool": st.get("tool"), "result": "interrupted"})
                    st["status"] = "pending"
            return j
        return {"digest": self.digest, "stages": {}, "ledger": [], "resumed": 0, "events": []}

    def _save(self) -> None:
        _atomic_write(self.journal_path, self.j)

    def _st(self, sid: str) -> Dict[str, Any]:
        return self.j["stages"].setdefault(sid, {"status": "pending", "attempts": 0, "calls": 0, "interrupted": 0,
                                                 "history": [], "ruled_out": []})

    def _event(self, **kw) -> None:
        self.j["events"].append({"t": time.time(), **kw})

    # ---------------------------------------------------------- execution
    def _deps_out(self, s: Stage) -> Dict[str, Any]:
        return {d: self.j["stages"][d]["output"] for d in s.deps}

    def _reverify(self, sid: str) -> bool:
        st = self.j["stages"][sid]
        s = self.stages[sid]
        if _sha(st.get("output")) != st.get("output_sha"):
            return False
        ok, ev = s.postcondition(st["output"], self._deps_out(s))
        return bool(ok) and _sha(ev) == _sha(st.get("evidence"))

    def _pick(self, s: Stage, st: Dict[str, Any]) -> Optional[str]:
        cands = [t for t in s.tools if t not in st["ruled_out"]]
        if not cands:
            return None
        # Crash-aware rotation: a tool that was running when the process died is retried only after the
        # alternatives have had as many chances. Without this, a slow tool whose run outlasts the gap between
        # crashes is re-picked on every restart and the stage livelocks (observed: 26 consecutive interruptions).
        by = st.get("interrupted_by_tool", {})
        return max(cands, key=lambda t: (-by.get(t, 0), self.stats.mean(t) / max(1e-9, self.tools[t].cost),
                                         -list(s.tools).index(t)))

    def _call(self, tool: Tool, inputs: Dict[str, Any], ctx: Dict[str, Any], timeout: Optional[float]) -> Any:
        if timeout is None:
            return tool.fn(inputs, ctx)
        box: Dict[str, Any] = {}

        def run():
            try:
                box["out"] = tool.fn(inputs, ctx)
            except BaseException as exc:  # noqa: BLE001
                box["err"] = exc
        th = threading.Thread(target=run, daemon=True)
        th.start()
        th.join(timeout)
        if th.is_alive():
            raise TransientToolError(f"timeout after {timeout}s")
        if "err" in box:
            raise box["err"]
        return box["out"]

    def _run_stage(self, sid: str) -> str:
        s, st = self.stages[sid], self._st(sid)
        deps = self._deps_out(s)
        transient: Dict[str, int] = {}
        while st["attempts"] < s.max_attempts and st.get("interrupted", 0) <= s.max_interruptions:
            tool_name = self._pick(s, st)
            if tool_name is None:
                break
            st["attempts"] += 1
            st["calls"] = st.get("calls", 0) + 1             # monotonic across crashes: idempotency key
            st["status"], st["tool"] = "running", tool_name
            self._event(stage=sid, tool=tool_name, kind="start", attempt=st["calls"])
            self._save()                                     # recorded BEFORE the call (crash-safe accounting)
            ctx = {"idempotency_key": f"{sid}:{st['calls']}", "stage": sid, "attempt": st["calls"]}
            try:
                out = self._call(self.tools[tool_name], s.inputs(deps), ctx, s.timeout)
            except TransientToolError as exc:
                transient[tool_name] = transient.get(tool_name, 0) + 1
                st["history"].append({"tool": tool_name, "result": "transient", "detail": str(exc)[:200]})
                if transient[tool_name] > s.retries:
                    st["ruled_out"].append(tool_name)
                    self.stats.update(tool_name, False)
                self._save()
                continue
            except Exception as exc:  # noqa: BLE001
                st["history"].append({"tool": tool_name, "result": "error", "detail": f"{type(exc).__name__}: {exc}"[:200]})
                st["ruled_out"].append(tool_name)
                self.stats.update(tool_name, False)
                self._save()
                continue
            ok, ev = s.postcondition(out, deps)
            if not ok:
                st["history"].append({"tool": tool_name, "result": "false_claim", "detail": json.dumps(ev, default=str)[:200]})
                st["ruled_out"].append(tool_name)
                self.stats.update(tool_name, False)
                self._save()
                continue
            self.stats.update(tool_name, True)
            st.update(status="done", output=out, output_sha=_sha(out), evidence=ev, done_call=st["calls"])
            st["history"].append({"tool": tool_name, "result": "verified"})
            prev = self.j["ledger"][-1]["hash"] if self.j["ledger"] else "0" * 64
            entry = {"stage": sid, "tool": tool_name, "output_sha": st["output_sha"], "evidence_sha": _sha(ev),
                     "prev": prev}
            entry["hash"] = _sha(entry)
            self.j["ledger"].append(entry)
            self._save()
            return "done"
        st["status"] = "failed"
        self._save()
        return "failed"

    def run(self) -> Dict[str, Any]:
        for sid in self.order:
            st = self._st(sid)
            s = self.stages[sid]
            if any(self.j["stages"].get(d, {}).get("status") != "done" for d in s.deps):
                st["status"] = "blocked"
                self._save()
                continue
            if st["status"] == "done":
                if self._reverify(sid):
                    continue
                st["status"] = "pending"                     # stored output no longer verifies: redo
                self.j["ledger"] = [e for e in self.j["ledger"] if e["stage"] != sid]
                self._event(stage=sid, kind="reverify_failed")
            if st["status"] == "blocked":
                st["status"] = "pending"
            self.log(f"stage {sid}")
            self._run_stage(sid)
        return self.summary()

    def summary(self) -> Dict[str, Any]:
        sts = {sid: self.j["stages"].get(sid, {}).get("status", "pending") for sid in self.order}
        return {"status": sts, "done": sum(v == "done" for v in sts.values()),
                "failed": [k for k, v in sts.items() if v == "failed"],
                "blocked": [k for k, v in sts.items() if v == "blocked"],
                "attempts": {k: self.j["stages"].get(k, {}).get("attempts", 0) for k in self.order},
                "interrupted": {k: self.j["stages"].get(k, {}).get("interrupted", 0) for k in self.order},
                "resumed": self.j.get("resumed", 0)}

    def certificate(self) -> Dict[str, Any]:
        """Independent completion proof: ledger hash chain intact, each ledger entry matches the stored output and
        evidence, and every completed stage's postcondition still holds."""
        prev = "0" * 64
        problems = []
        seen = set()
        for e in self.j["ledger"]:
            body = {k: e[k] for k in ("stage", "tool", "output_sha", "evidence_sha", "prev")}
            if e["prev"] != prev or _sha(body) != e["hash"]:
                problems.append(f"chain broken at {e['stage']}")
            st = self.j["stages"].get(e["stage"], {})
            if st.get("output_sha") != e["output_sha"] or _sha(st.get("evidence")) != e["evidence_sha"]:
                problems.append(f"ledger/output mismatch at {e['stage']}")
            seen.add(e["stage"])
            prev = e["hash"]
        for sid in self.order:
            if self.j["stages"].get(sid, {}).get("status") == "done":
                if sid not in seen:
                    problems.append(f"{sid} done without ledger entry")
                elif not self._reverify(sid):
                    problems.append(f"{sid} evidence no longer verifies")
        complete = all(self.j["stages"].get(sid, {}).get("status") == "done" for sid in self.order)
        return {"valid": not problems, "complete": complete and not problems, "problems": problems,
                "root": prev, "stages_verified": len(seen)}
