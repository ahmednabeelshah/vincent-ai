"""Model-agnostic action sources (policies). The runtime only needs the `Source` protocol:

    u: int                       current unit index
    propose() -> Action | UNIT_END | None(finish)
    commit(action)               action executed without error
    next_unit() / rewind(u) / break_loop()
    model_calls: int

A real LLM backend (Qwen3 function calling) would implement this protocol (see docs/research/ws_agents.md).
The classes below are *mock* policies: they know the oracle plan and corrupt it with seeded noise.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
from .tasks import Task, Step
from .coord import MessageBus, Blackboard, ContractNet, Msg, MsgKind
from .tools import Registry, ALL_GRANTS

UNIT_END = object()
HALLU = ["write_file", "get_value", "read_file", "run_calculation", "web_search", "set_key"]
KINDS = [("wrong_value", .35), ("bad_args", .20), ("wrong_tool", .15), ("traversal", .05),
         ("skip", .10), ("loop", .05), ("finish", .10)]


@dataclass
class Noise:
    e_react: float = 0.10     # per-turn error prob, single ReAct loop
    drift: float = 0.03       # relative increase of error per executed step (context growth)
    e_plan: float = 0.06      # per-plan-step error prob (persistent until replanned)
    e_exec: float = 0.03      # per-execution slip prob (re-sampled on retry)
    critic_detect: float = 0.75
    critic_fp: float = 0.03
    scale: float = 1.0        # global multiplier (sensitivity sweep)


@dataclass
class Action:
    tool: object
    args: dict
    save: str = None
    worker: str = None
    grants: frozenset = None

    def key(self): return (self.tool, repr(sorted(self.args.items(), key=str)))


def _kind(rng, allowed):
    ks = [(k, w) for k, w in KINDS if k in allowed]
    x, a = rng.random() * sum(w for _, w in ks), 0
    for k, w in ks:
        a += w
        if x <= a: return k
    return ks[-1][0]


def perturb(step: Step, kind, rng, tools) -> Step:
    a = dict(step.args)
    tool = step.tool
    if kind == "traversal" and "path" in a:
        a["path"] = "../secret.txt"
    elif kind == "bad_args" and a:
        k = rng.choice(sorted(a))
        if rng.random() < .5: del a[k]
        else: a[k] = 12345
    elif kind == "wrong_tool":
        tool = rng.choice(HALLU) if rng.random() < .3 else rng.choice([t for t in tools if t != tool])
    else:   # wrong_value (also traversal fallback)
        ks = [k for k, v in a.items() if isinstance(v, str)]
        if ks:
            k = rng.choice(ks); v = a[k]
            if k in ("path", "id", "key") or not any(c.isdigit() for c in v):
                a[k] = v + "x" if k != "id" else "d99"
            else:
                i = max(i for i, c in enumerate(v) if c.isdigit())
                a[k] = v[:i] + str((int(v[i]) + 1) % 10) + v[i + 1:]
    return Step(tool, a, step.save)


def _act(s: Step, **kw): return Action(s.tool, dict(s.args), s.save, **kw)


class ReActSource:
    """Single loop: one (noisy) model call per action; nothing is planned in advance."""
    def __init__(self, task: Task, noise: Noise, rng, reg: Registry, log: list):
        self.task, self.n, self.rng, self.log = task, noise, rng, log
        self.tools = [t for t in reg.tools if not reg.is_alt(t)]
        self.flat = task.steps
        self.starts, c = [], 0
        for un in task.units:
            self.starts.append(c); c += len(un.steps)
        self.u, self.ptr, self.skip, self.last, self.stuck = 0, 0, 0, None, False
        self.model_calls = 0
        self.premature = False

    def end(self, u): return self.starts[u + 1] if u + 1 < len(self.starts) else len(self.flat)
    def messages(self): return 0

    def propose(self):
        self.model_calls += 1
        self.premature = False
        if self.stuck and self.last:
            return Action(self.last.tool, dict(self.last.args), self.last.save)
        if self.u >= len(self.task.units):
            return None
        if self.ptr >= self.end(self.u):
            return UNIT_END
        e = self.n.e_react * self.n.scale * (1 + self.n.drift * self.ptr)
        self.skip = 0
        if self.rng.random() < e:
            k = _kind(self.rng, {x for x, _ in KINDS})
            self.log.append(("policy", k))
            if k == "finish":
                self.premature = True
                return None
            if k == "loop" and self.last:
                self.stuck = True
                return Action(self.last.tool, dict(self.last.args), self.last.save)
            if k == "skip" and self.ptr + 1 < self.end(self.u):
                self.skip = 1
                return _act(self.flat[self.ptr + 1])
            if k in ("loop", "skip"): k = "wrong_value"
            return _act(perturb(self.flat[self.ptr], k, self.rng, self.tools))
        return _act(self.flat[self.ptr])

    def commit(self, a):
        if self.stuck:              # repeated action: no progress
            return
        self.last = a
        self.ptr += 1 + self.skip
        self.skip = 0

    def next_unit(self): self.u += 1
    def rewind(self, u): self.u, self.ptr, self.stuck, self.skip = u, self.starts[u], False, 0
    def break_loop(self): self.stuck = False


class PlanSource:
    """Plan-and-execute: the planner emits all units once (errors are *persistent* in the plan);
    the executor adds small per-execution slips. rewind(u) = plan repair of unit u (fresh planner call)."""
    def __init__(self, task: Task, noise: Noise, rng, reg: Registry, log: list):
        self.task, self.n, self.rng, self.log = task, noise, rng, log
        self.tools = [t for t in reg.tools if not reg.is_alt(t)]
        self.u, self.i, self.model_calls, self.plan = 0, 0, 1, None
        self.plan = [self.plan_unit(u) for u in range(len(task.units))]

    def messages(self): return 0

    def _sample(self, s, allowed):
        if self.rng.random() < self.n.e_plan * self.n.scale:
            k = _kind(self.rng, allowed)
            return k, (None if k == "skip" else perturb(s, k, self.rng, self.tools))
        return None, s

    def plan_unit(self, u):
        out = []
        for s in self.task.units[u].steps:
            k, st = self._sample(s, {"wrong_value", "bad_args", "wrong_tool", "traversal", "skip"})
            if k: self.log.append(("policy", k))
            if st is not None: out.append(st)
        return out

    def _exec_noise(self, s):
        if self.rng.random() < self.n.e_exec * self.n.scale:
            k = _kind(self.rng, {"wrong_value", "bad_args", "wrong_tool", "traversal"})
            self.log.append(("policy", k))
            return perturb(s, k, self.rng, self.tools)
        return s

    def propose(self):
        if self.u >= len(self.plan):
            return None
        if self.i >= len(self.plan[self.u]):
            return UNIT_END
        return self._action(self._exec_noise(self.plan[self.u][self.i]))

    def _action(self, s): return _act(s)
    def commit(self, a): self.i += 1
    def next_unit(self): self.u += 1; self.i = 0

    def rewind(self, u):
        self.u, self.i = u, 0
        self.model_calls += 1
        self.plan[u] = self.plan_unit(u)

    def break_loop(self): pass


WORKERS = {"A": frozenset({"fs.read", "fs.write", "kv.read", "kv.write"}),
           "B": frozenset({"calc", "kv.read", "kv.write", "web.read"}),
           "C": frozenset({"fs.read", "fs.write", "calc", "web.read", "kv.read", "kv.write"})}
MULT = {"A": 1.0, "B": 1.0, "C": 2.5}     # worker C is the flaky generalist


class MultiAgentSource(PlanSource):
    """Planner + executors (contract-net allocation over a typed bus, shared blackboard) + critic.
    Critic reviews plans (catches a corrupted step w.p. critic_detect, forcing a resample) and executor
    actions before they run (rejects a slip w.p. critic_detect, a correct action w.p. critic_fp)."""
    def __init__(self, task, noise, rng, reg, log):
        self.reg = reg
        self.bus = MessageBus(["manager", "planner", "critic", *WORKERS])
        self.board = Blackboard()
        self.cn = ContractNet(WORKERS, self.bus, self.board)
        self.cur = None
        super().__init__(task, noise, rng, reg, log)
        self.bus.send(Msg(MsgKind.PLAN, "planner", "manager", {"unit": "all"}))

    def messages(self): return len(self.bus)

    def plan_unit(self, u):
        out = []
        for s in self.task.units[u].steps:
            for _ in range(3):
                k, st = self._sample(s, {"wrong_value", "bad_args", "wrong_tool", "traversal", "skip"})
                if not k: break
                self.model_calls += 1       # critic review of a flawed step
                self.bus.send(Msg(MsgKind.CRITIQUE, "critic", "planner", {"task": f"u{u}", "approve": False}))
                if self.rng.random() >= self.n.critic_detect:
                    self.log.append(("policy", k))
                    break
            else:
                st = s                      # critic forced three resamples; fall back to a clean step
            if st is not None: out.append(st)
        return out

    def _action(self, s):
        for _ in range(3):
            w = self.cn.allocate(f"{self.u}.{self.i}", self.reg.perm_of(s.tool))
            slip = self.rng.random() < self.n.e_exec * MULT.get(w, 1.0) * self.n.scale
            if slip:
                k = _kind(self.rng, {"wrong_value", "bad_args", "wrong_tool", "traversal"})
                a = perturb(s, k, self.rng, self.tools)
            else:
                k, a = None, s
            self.model_calls += 1           # critic review
            bad = k is not None
            reject = self.rng.random() < (self.n.critic_detect if bad else self.n.critic_fp)
            self.bus.send(Msg(MsgKind.CRITIQUE, "critic", "manager", {"task": f"{self.u}.{self.i}", "approve": not reject}))
            if not reject:
                if bad: self.log.append(("policy", k))
                self.cur = w
                return _act(a, worker=w, grants=WORKERS[w] if w else frozenset())
        self.cur = None
        return _act(s, worker=None, grants=ALL_GRANTS)

    def commit(self, a):
        super().commit(a)
        if a.worker: self.cn.report(f"{self.u}.{self.i}", a.worker, True)

    def note_failure(self, a):
        if a.worker: self.cn.report("fail", a.worker, False)
