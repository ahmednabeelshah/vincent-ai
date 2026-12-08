"""Real-model evaluation suites with known answers and independent checkers.

Each suite yields deterministic `Item`s (same seed -> byte-identical prompts) and scores a reply on the host:

  math        data/reasoning_bench/v1 math tasks: exact sympy check of one marked final answer (no tolerance)
  coding      data/reasoning_bench/v1 code tasks: one fenced block, run case by case in the real sandbox
              (``skipped`` when isolation is unavailable: never counted as a pass)
  logic       generated syllogisms (evalab.tasks.gen_logic) + total-order puzzles; exact final-answer match
  planning    multi-turn agent task in a scripted text environment (rooms, key, locked chest); success only
              when the environment reports the chest opened within the step limit
  selfcorrect math + order puzzles; a wrong first attempt gets verifier feedback (no gold leaked) and one retry
  longctx     needle retrieval (evalab.tasks.gen_long_context) + aggregation (count/sum over log lines)
  custom      operator JSONL {"id", "prompt", "answer"}: exact match of the whole reply or its final answer
"""
from __future__ import annotations

import functools
import hashlib
import json
import random
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SUITE_VERSION = 1
SUITES = ("math", "coding", "logic", "planning", "selfcorrect", "longctx")
FINAL_RE = re.compile(r"final answer\s*(?:is|:|=)\s*([^\n]+)", re.I)
ACTION_RE = re.compile(r"^\s*ACTION:\s*(.+?)\s*$", re.I | re.M)
FEEDBACK = ("A verifier checked your final answer and found it incorrect. Re-examine the problem step by step and give "
            "a corrected final answer in exactly the same format.")


@dataclass(frozen=True)
class Item:
    suite: str
    id: str
    kind: str                      # single | selfcorrect | agent
    prompt: str
    gold: Any = None
    meta: Dict[str, Any] = field(default_factory=dict)
    system: str = ""

    def canonical(self) -> Dict[str, Any]:
        return {"suite": self.suite, "id": self.id, "kind": self.kind, "prompt": self.prompt, "system": self.system,
                "gold": self.gold, "meta": self.meta}


@dataclass(frozen=True)
class Verdict:
    ok: bool
    status: str                    # passed | failed | skipped (unverified) | error
    detail: str = ""


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def final_answer(text: str) -> Optional[str]:
    """The LAST explicit `Final answer:` line (no fallback to "last number in the text")."""
    found = FINAL_RE.findall(text or "")
    return found[-1].strip().strip(".").strip("*").strip() if found else None


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower().strip(".").strip())


# ------------------------------------------------------------------------------------------------ math / coding
_MATH_SUFFIX = "\n\nReason step by step, then give exactly one final answer as \\boxed{...}."
_CODE_SUFFIX = "\n\nReply with exactly one ```python``` code block that defines the function. No tests, no prints."


@functools.lru_cache(maxsize=1)
def _bench():
    from ..reasoning_bench import load_suite
    return load_suite()


def _reasoning_tasks(domain: str):
    suite = _bench()
    return suite, [t for t in suite.tasks if t["domain"] == domain]


def math_items() -> List[Item]:
    suite, tasks = _reasoning_tasks("math")
    return [Item("math", t["id"], "single", t["question"] + _MATH_SUFFIX, t["answer"],
                 {"source": f"reasoning_bench/v{suite.version}", "source_sha256": suite.digest, "difficulty": t["difficulty"]})
            for t in tasks]


def coding_items() -> List[Item]:
    suite, tasks = _reasoning_tasks("code")
    return [Item("coding", t["id"], "single", t["question"] + _CODE_SUFFIX, None,
                 {"source": f"reasoning_bench/v{suite.version}", "source_sha256": suite.digest, "difficulty": t["difficulty"]})
            for t in tasks]


def _bench_task(item: Item) -> dict:
    return _bench().by_id()[item.id.split(":", 1)[-1]]


# ------------------------------------------------------------------------------------------------ logic
_PEOPLE = ["Ada", "Ben", "Cleo", "Dov", "Esme", "Finn", "Gus", "Hana"]


def _order_puzzle(rng: random.Random, i: int, seed: int, n: int) -> Item:
    people = rng.sample(_PEOPLE, n)                     # people[0] is the tallest ... people[-1] the shortest
    facts = [f"{people[k]} is taller than {people[k + 1]}." for k in range(n - 1)]
    rng.shuffle(facts)
    ask_tallest = rng.random() < 0.5
    q = (" ".join(facts) + f" Who is the {'tallest' if ask_tallest else 'shortest'}? "
         "End with a line 'Final answer: <name>'.")
    return Item("logic", f"order-{seed}-{i}", "single", q, people[0] if ask_tallest else people[-1], {"n": n, "type": "order"})


def logic_items(seed: int, n: int = 24) -> List[Item]:
    from ...evalab.tasks import gen_logic
    rng = random.Random(f"realeval-logic-{seed}")
    out = []
    for i in range(n):
        if i % 2 == 0:
            t = gen_logic(rng, i, seed, 1)
            out.append(Item("logic", t.id, "single", t.prompt + " End with a line 'Final answer: <answer>'.",
                            t.spec["gold"], {"type": "syllogism"}))
        else:
            out.append(_order_puzzle(rng, i, seed, 3 + i % 4))
    return out


# ------------------------------------------------------------------------------------------------ planning
class PlanningEnv:
    """Scripted, deterministic text world. Rooms form a random tree; the key and the locked chest are in different
    rooms. Commands: `go <room>` (adjacent only), `take key`, `open chest`, `look`. Success = chest opened."""

    def __init__(self, spec: Dict[str, Any]):
        self.adj = {r: list(v) for r, v in spec["adj"].items()}
        self.key_room, self.chest_room = spec["key_room"], spec["chest_room"]
        self.room, self.has_key, self.opened, self.steps = spec["start"], False, False, 0

    def observe(self) -> str:
        items = []
        if self.room == self.key_room and not self.has_key:
            items.append("a key")
        if self.room == self.chest_room:
            items.append("an open chest" if self.opened else "a locked chest")
        return (f"You are in the {self.room}. Exits: {', '.join(sorted(self.adj[self.room]))}. "
                f"You see: {', '.join(items) or 'nothing'}. Holding key: {'yes' if self.has_key else 'no'}.")

    def step(self, command: str) -> str:
        self.steps += 1
        c = _norm(command)
        if c.startswith("go "):
            dest = c[3:].strip().removeprefix("to ").removeprefix("the ").strip()
            if dest not in self.adj[self.room]:
                return "You cannot go there. " + self.observe()
            self.room = dest
        elif c == "take key":
            if self.room != self.key_room or self.has_key:
                return "There is no key here. " + self.observe()
            self.has_key = True
        elif c == "open chest":
            if self.room != self.chest_room:
                return "There is no chest here. " + self.observe()
            if not self.has_key:
                return "The chest is locked. " + self.observe()
            self.opened = True
            return "You opened the chest. Task complete."
        elif c != "look":
            return "Unknown command. " + self.observe()
        return self.observe()

    def _path(self, a: str, b: str) -> List[str]:
        prev, q = {a: None}, deque([a])
        while q:
            u = q.popleft()
            for v in sorted(self.adj[u]):
                if v not in prev:
                    prev[v] = u
                    q.append(v)
        out, u = [], b
        while u != a:
            out.append(u)
            u = prev[u]
        return out[::-1]

    def oracle_action(self) -> str:
        """Reference policy (validates the environment and drives harness tests)."""
        target = self.chest_room if self.has_key else self.key_room
        if self.room == target:
            return "open chest" if self.has_key else "take key"
        return "go " + self._path(self.room, target)[0]

    def optimal_steps(self) -> int:
        return (len(self._path(self.room, self.key_room)) + 1
                + len(PlanningEnv({"adj": self.adj, "key_room": self.key_room, "chest_room": self.chest_room,
                                   "start": self.key_room})._path(self.key_room, self.chest_room)) + 1)


_ROOMS = ["hall", "kitchen", "library", "cellar", "attic", "garden", "study", "pantry", "gallery", "vault"]
PLAN_SYSTEM = ("You control an agent in a text world. Each turn you receive an observation. Reply with exactly one "
               "line 'ACTION: <command>'. Commands: go <room>, take key, open chest, look. Goal: open the locked "
               "chest; it needs the key.")


def planning_items(seed: int, n: int = 12) -> List[Item]:
    rng = random.Random(f"realeval-planning-{seed}")
    out = []
    for i in range(n):
        rooms = rng.sample(_ROOMS, 4 + i % 5)
        adj: Dict[str, List[str]] = {r: [] for r in rooms}
        for k in range(1, len(rooms)):
            p = rooms[rng.randrange(k)]
            adj[p].append(rooms[k])
            adj[rooms[k]].append(p)
        start, key_room, chest_room = rng.sample(rooms, 3)
        spec = {"adj": adj, "start": start, "key_room": key_room, "chest_room": chest_room}
        env = PlanningEnv(spec)
        opt = env.optimal_steps()
        out.append(Item("planning", f"plan-{seed}-{i}", "agent", env.observe(), None,
                        {"env": spec, "optimal_steps": opt, "max_steps": opt + 6}, PLAN_SYSTEM))
    return out


def parse_action(reply: str) -> Optional[str]:
    found = ACTION_RE.findall(reply or "")
    return found[-1] if len(found) == 1 else None      # zero or several actions = invalid turn


# ------------------------------------------------------------------------------------------------ self-correction
def selfcorrect_items(seed: int) -> List[Item]:
    items = [Item("selfcorrect", "math:" + m.id, "selfcorrect", m.prompt, m.gold, {**m.meta, "base": "math"}) for m in math_items()]
    rng = random.Random(f"realeval-selfcorrect-{seed}")
    for i in range(12):
        o = _order_puzzle(rng, i, seed, 5 + i % 3)
        items.append(Item("selfcorrect", "order:" + o.id, "selfcorrect", o.prompt, o.gold, {**o.meta, "base": "logic"}))
    return items


# ------------------------------------------------------------------------------------------------ long context
def longctx_items(seed: int, n: int = 12) -> List[Item]:
    from ...evalab.tasks import gen_long_context
    rng = random.Random(f"realeval-longctx-{seed}")
    out = []
    for i in range(n):
        level = 1 + i % 3
        if i % 2 == 0:
            t = gen_long_context(rng, i, seed, level)
            out.append(Item("longctx", t.id, "single", t.prompt.replace("Answer with the number only.",
                            "End with a line 'Final answer: <number>'."), t.spec["gold"], {"type": "needle", **t.meta}))
        else:
            lines, count, total = [], 0, 0
            for k in range(60 * 2 ** (level - 1)):
                status = rng.choice(["OK", "OK", "OK", "ERROR", "WARN"])
                v = rng.randint(1, 99)
                lines.append(f"[{k:04d}] service={rng.choice(['api', 'db', 'cache'])} status={status} latency_ms={v}")
                if status == "ERROR":
                    count, total = count + 1, total + v
            ask_sum = rng.random() < 0.5
            q = ("\n".join(lines) + "\n\n" + ("What is the sum of latency_ms over all lines with status=ERROR?" if ask_sum
                 else "How many lines have status=ERROR?") + " End with a line 'Final answer: <number>'.")
            out.append(Item("longctx", f"agg-{seed}-{i}", "single", q, str(total if ask_sum else count),
                            {"type": "aggregate_sum" if ask_sum else "aggregate_count", "n_lines": len(lines)}))
    return out


# ------------------------------------------------------------------------------------------------ custom
def custom_items(path: Path) -> List[Item]:
    out = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        if not isinstance(r, dict) or not {"id", "prompt", "answer"} <= set(r):
            raise ValueError(f"{path}:{n}: custom rows need id, prompt, answer")
        out.append(Item("custom", str(r["id"]), "single", str(r["prompt"]), str(r["answer"]), {"source": str(path)}))
    return out


# ------------------------------------------------------------------------------------------------ registry / scoring
def build(suite: str, seed: int, custom: Optional[Path] = None) -> List[Item]:
    if suite == "math":
        return math_items()
    if suite == "coding":
        return coding_items()
    if suite == "logic":
        return logic_items(seed)
    if suite == "planning":
        return planning_items(seed)
    if suite == "selfcorrect":
        return selfcorrect_items(seed)
    if suite == "longctx":
        return longctx_items(seed)
    if suite == "custom":
        if custom is None:
            raise ValueError("custom suite needs --custom-suite")
        return custom_items(custom)
    raise ValueError(f"unknown suite {suite!r}")


def score(item: Item, reply: str, *, seconds: float = 20.0) -> Verdict:
    """Single-reply check (planning is scored by the environment, see harness)."""
    base = item.meta.get("base", item.suite)
    if base == "math":
        from ..reasoning_bench import check_math_answer
        v = check_math_answer(reply, {"answer": item.gold, "answer_kind": _bench_task_kind(item)})
        return Verdict(v.ok, v.status, v.detail)
    if base == "coding":
        from ..reasoning_bench import check_code_answer
        v = check_code_answer(reply, _bench_task(item), seconds=seconds)
        return Verdict(v.ok, v.status, v.detail)
    if base == "custom":
        got = (reply or "").strip()
        ok = got == item.gold or final_answer(got) == item.gold
        return Verdict(ok, "passed" if ok else "failed", "exact match" if ok else "mismatch")
    got = final_answer(reply)
    if got is None:
        return Verdict(False, "failed", "no 'Final answer:' line")
    ok = _norm(got) == _norm(str(item.gold))
    return Verdict(ok, "passed" if ok else "failed", "exact match" if ok else "wrong answer")


def _bench_task_kind(item: Item) -> str:
    return _bench_task(item)["answer_kind"]


def reference_reply(item: Item) -> str:
    """A known-correct reply (validates checkers; used by the harness tests' fake server)."""
    base = item.meta.get("base", item.suite)
    if base == "math":
        return f"Working...\n\\boxed{{{item.gold}}}"
    if base == "coding":
        from ..reasoning_bench import code_reply
        return code_reply(_bench_task(item)["reference"])
    if base == "custom":
        return str(item.gold)
    return f"Reasoning...\nFinal answer: {item.gold}"
