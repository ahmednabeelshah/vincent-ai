"""Agent runtime: executes actions from any Source with validation, permissions, monitoring
(step assertions, unit postconditions, finish verification, loop detection, budgets, timeouts) and
error recovery (retry+backoff, alternative tool, tool-name repair, re-proposal, unit rollback + replan).

Recovery levels: "off" (abort on first error) | "basic" (retry/backoff, alternative tool, tool-name repair)
| "full" (basic + re-proposal with feedback, snapshot rollback of failed steps, unit-level rollback + replan).
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from .world import World, ToolError, Faults, FaultConfig
from .tools import Registry, ALL_GRANTS
from .tasks import Task, fill, diff_label
from .policies import UNIT_END, Action
from .coord import LoopDetector


@dataclass
class RunConfig:
    monitoring: bool = True
    recovery: str = "full"
    max_retry: int = 3
    backoff_ms: float = 50.0
    step_timeout: float = 800.0
    max_repair: int = 3
    max_unit_replays: int = 3
    budget_factor: int = 4


class Abort(Exception):
    def __init__(self, label): super().__init__(label); self.label = label


class StepFailed(Exception):
    def __init__(self, kind): super().__init__(kind); self.kind = kind


class Runtime:
    def __init__(self, task: Task, reg: Registry, src, cfg: RunConfig, faults_cfg: FaultConfig, rng, log: list,
                 grants=ALL_GRANTS):
        self.task, self.reg, self.src, self.cfg, self.log, self.grants = task, reg, src, cfg, log, grants
        self.world = task.world()
        self.faults = Faults(faults_cfg, rng, list(reg.tools), reg.is_alt, log)
        self.vars: dict = {}
        self.tool_calls = 0
        self.errors = []                       # error kinds observed (recovered or not)
        self.loop = LoopDetector()
        n = task.n_steps
        self.max_calls, self.max_model = cfg.budget_factor * n + 10, 6 * n + 20
        self.max_time = 400.0 * n + 3000

    # ---- helpers
    def matches(self):
        return self.world.fs == self.task.spec_fs and self.world.kv == self.task.spec_kv

    def unit_ok(self, u):
        for kind, k, v in self.task.units[u].targets:
            if (self.world.fs if kind == "fs" else self.world.kv).get(k) != v:
                return False
        return True

    def budget(self):
        if self.tool_calls >= self.max_calls or self.src.model_calls >= self.max_model:
            raise Abort("budget_exhausted")
        if self.cfg.monitoring and self.world.clock > self.max_time:
            raise Abort("budget_exhausted")

    def note(self, kind): self.errors.append(kind)

    def call(self, a: Action):
        self.budget()
        self.tool_calls += 1
        args = fill(a.args, self.vars)
        return self.reg.call(a.tool, args, a.grants if a.grants is not None else self.grants, self.world, self.faults,
                             self.cfg.step_timeout if self.cfg.monitoring else None)

    def assert_effect(self, canon, cargs):
        """Step assertion: every write must hit a target in the task contract with the contract value."""
        if canon in ("fs_write", "fs_append"):
            p = self.world.resolve(cargs["path"])
            if self.task.spec_fs.get(p) != self.world.fs.get(p):
                raise ToolError("assertion", f"fs {p}")
        elif canon == "kv_set":
            if self.task.spec_kv.get(cargs["key"]) != self.world.kv.get(cargs["key"]):
                raise ToolError("assertion", f"kv {cargs['key']}")

    # ---- one action with step-level recovery
    def do_action(self, act: Action):
        rec, cur, attempts, repairs, alt_used = self.cfg.recovery, act, 0, 0, False
        while True:
            snap = self.world.snapshot() if rec == "full" else None
            try:
                res, canon, cargs = self.call(cur)
                if self.cfg.monitoring:
                    self.assert_effect(canon, cargs)
                if cur.save: self.vars[cur.save] = res
                return res
            except ToolError as e:
                k = e.kind
                self.note(k)
                if hasattr(self.src, "note_failure"): self.src.note_failure(cur)
                if rec == "off":
                    raise Abort("abort_assertion" if k == "assertion" else f"abort_tool_error:{k}")
                if k in ("timeout", "assertion") and snap is not None:
                    self.world.restore(snap)
                if k in ("transient", "timeout") and attempts < self.cfg.max_retry:
                    attempts += 1
                    self.world.clock += self.cfg.backoff_ms * 2 ** attempts
                    continue
                if k in ("transient", "timeout", "unavailable") and not alt_used:
                    alt = self.reg.alternative(cur.tool, cur.args)
                    if alt:
                        cur = Action(alt[0], alt[1], cur.save, cur.worker, cur.grants)
                        alt_used, attempts = True, 0
                        continue
                if k == "unknown_tool" and (fix := self.reg.repair_name(cur.tool)) and fix != cur.tool:
                    cur = Action(fix, cur.args, cur.save, cur.worker, cur.grants)
                    continue
                if rec == "full" and k in ("invalid", "notfound", "permission", "assertion", "unknown_tool") \
                        and repairs < self.cfg.max_repair:
                    repairs += 1
                    nxt = self.src.propose()
                    if isinstance(nxt, Action):
                        cur, alt_used, attempts = nxt, False, 0
                    continue
                raise StepFailed(k)

    # ---- main loop
    def run(self):
        label = "success"
        try:
            self._loop()
        except Abort as a:
            label = a.label
        ok = self.matches()
        if ok:
            label = "success"
        elif label == "success":
            label = "wrong_end_state:" + ("premature_finish" if getattr(self.src, "premature", False)
                                          else diff_label(self.world, self.task))
        cause = self.log[0][1] if self.log else None
        return dict(success=ok, label=label, tool_calls=self.tool_calls, model_calls=self.src.model_calls,
                    messages=self.src.messages(), errors=len(self.errors), error_kinds=list(self.errors),
                    had_error=bool(self.errors), clock=self.world.clock, cause=cause, n_steps=self.task.n_steps)

    def _loop(self):
        rec, mon = self.cfg.recovery, self.cfg.monitoring
        snap, snap_u, replays, rejects = None, -1, defaultdict(int), 0
        while True:
            self.budget()
            u = self.src.u
            if u != snap_u:
                snap, snap_u = (self.world.snapshot(), dict(self.vars)), u
            act = self.src.propose()
            try:
                if act is None:
                    if mon and not self.matches():          # automated end-state verification
                        rejects += 1
                        self.note("assertion")
                        if rec == "off":
                            raise Abort("abort_assertion")
                        if rec == "basic" or rejects > self.cfg.max_repair or not getattr(self.src, "premature", False):
                            raise Abort("recovery_exhausted")
                        continue                            # ReAct: finish rejected, keep going
                    return
                if act is UNIT_END:
                    if mon and not self.unit_ok(u):
                        raise StepFailed("assertion")
                    self.src.next_unit()
                    self.loop.reset()
                    continue
                self.do_action(act)
                self.src.commit(act)
                if mon and self.loop.observe(act.key(), self.world.fingerprint()):
                    self.note("loop")
                    if rec != "full":
                        raise Abort("abort_loop" if rec == "off" else "recovery_exhausted")
                    self.src.break_loop()
                    self.loop.reset()
            except StepFailed as e:
                if e.kind == "assertion" and rec == "off":
                    raise Abort("abort_assertion")
                if rec != "full":
                    raise Abort("recovery_exhausted" if rec == "basic" else f"abort_tool_error:{e.kind}")
                replays[u] += 1
                if replays[u] > self.cfg.max_unit_replays:
                    raise Abort("recovery_exhausted")
                self.world.restore(snap[0])
                self.vars = dict(snap[1])
                self.src.rewind(u)
                self.loop.reset()
