"""Multi-agent coordination primitives: typed message bus, blackboard, contract-net allocation,
loop detection, deadlock (wait-for cycle) detection."""
from __future__ import annotations
from collections import deque, defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class MsgKind(Enum):
    PLAN = "plan"; ANNOUNCE = "announce"; BID = "bid"; AWARD = "award"
    RESULT = "result"; CRITIQUE = "critique"; ESCALATE = "escalate"


REQUIRED = {MsgKind.PLAN: ("unit",), MsgKind.ANNOUNCE: ("task",), MsgKind.BID: ("task", "cost"),
            MsgKind.AWARD: ("task", "worker"), MsgKind.RESULT: ("task", "ok"),
            MsgKind.CRITIQUE: ("task", "approve"), MsgKind.ESCALATE: ("reason",)}


@dataclass(frozen=True)
class Msg:
    kind: MsgKind
    sender: str
    to: str
    body: dict = field(default_factory=dict)


class MessageBus:
    """Typed pub/sub: messages are validated against REQUIRED body keys; `to` may be '*' (broadcast)."""
    def __init__(self, agents):
        self.agents = set(agents)
        self.inbox = defaultdict(deque)
        self.log: list[Msg] = []

    def send(self, m: Msg):
        if not isinstance(m.kind, MsgKind):
            raise ValueError("kind must be MsgKind")
        miss = [k for k in REQUIRED[m.kind] if k not in m.body]
        if miss:
            raise ValueError(f"{m.kind.name} missing {miss}")
        if m.sender not in self.agents or (m.to != "*" and m.to not in self.agents):
            raise ValueError("unknown agent")
        self.log.append(m)
        for a in (self.agents - {m.sender} if m.to == "*" else [m.to]):
            self.inbox[a].append(m)

    def recv(self, agent):
        q = self.inbox[agent]
        return q.popleft() if q else None

    def __len__(self): return len(self.log)


class Blackboard:
    """Shared versioned key-value store with author provenance."""
    def __init__(self):
        self.data: dict[str, Any] = {}
        self.ver: dict[str, int] = defaultdict(int)
        self.history: list[tuple] = []

    def put(self, key, val, author):
        self.data[key] = val
        self.ver[key] += 1
        self.history.append((key, self.ver[key], author))

    def get(self, key, default=None): return self.data.get(key, default)


class ContractNet:
    """Manager announces a task needing permission `perm`; capable workers bid
    cost = estimated failure rate (Beta(1,9)-smoothed from blackboard stats) + 0.02*load; lowest cost wins."""
    def __init__(self, workers: dict, bus: MessageBus, board: Blackboard, manager="manager"):
        self.workers, self.bus, self.board, self.manager = workers, bus, board, manager
        self.load = defaultdict(int)
        self.no_bidders = 0

    def fail_rate(self, w):
        ok, bad = self.board.get(f"stats:{w}", (0, 0))
        return (bad + 1) / (ok + bad + 10)

    def allocate(self, task_id, perm):
        self.bus.send(Msg(MsgKind.ANNOUNCE, self.manager, "*", {"task": task_id, "perm": perm}))
        bids = []
        for w, grants in self.workers.items():
            if perm in grants:
                c = self.fail_rate(w) + 0.02 * self.load[w]
                self.bus.send(Msg(MsgKind.BID, w, self.manager, {"task": task_id, "cost": c}))
                bids.append((c, w))
        if not bids:
            self.no_bidders += 1
            self.bus.send(Msg(MsgKind.ESCALATE, self.manager, self.manager, {"reason": f"no bidders for {perm}"}))
            return None
        _, w = min(bids)
        self.load[w] += 1
        self.bus.send(Msg(MsgKind.AWARD, self.manager, w, {"task": task_id, "worker": w}))
        return w

    def report(self, task_id, w, ok):
        okc, bad = self.board.get(f"stats:{w}", (0, 0))
        self.board.put(f"stats:{w}", (okc + ok, bad + (not ok)), w)
        self.bus.send(Msg(MsgKind.RESULT, w, self.manager, {"task": task_id, "ok": ok}))


class LoopDetector:
    """Flags (a) the same (action, state-fingerprint) `window` times in a row, (b) a period-2 cycle ABABAB."""
    def __init__(self, window=4):
        self.window, self.h = window, []

    def observe(self, key, fp) -> bool:
        self.h.append((key, fp))
        h = self.h[-self.window:]
        if len(h) == self.window and len(set(h)) == 1:
            return True
        h6 = self.h[-6:]
        return len(h6) == 6 and h6[0] == h6[2] == h6[4] and h6[1] == h6[3] == h6[5] and h6[0] != h6[1]

    def reset(self): self.h.clear()


def find_cycle(wait_for: dict):
    """Deadlock detection: return a cycle in the wait-for graph {agent: [agents it waits on]} or None (DFS)."""
    color, stack = {}, []

    def dfs(u):
        color[u] = 1; stack.append(u)
        for v in wait_for.get(u, ()):
            if color.get(v, 0) == 1:
                return stack[stack.index(v):] + [v]
            if color.get(v, 0) == 0:
                c = dfs(v)
                if c: return c
        stack.pop(); color[u] = 2
        return None

    for n in list(wait_for):
        if color.get(n, 0) == 0:
            c = dfs(n)
            if c: return c
    return None
