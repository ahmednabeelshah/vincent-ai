"""Simulated in-memory world: sandboxed filesystem, KV DB, document web, calculator, fault injection.
No host side effects: every operation touches only Python dicts."""
from __future__ import annotations
import ast, copy, operator, posixpath, hashlib
from dataclasses import dataclass

ROOT = "/work"


class ToolError(Exception):
    """kind in: transient unavailable invalid permission notfound timeout unknown_tool assertion loop"""
    def __init__(self, kind: str, msg: str = ""):
        super().__init__(f"{kind}: {msg}")
        self.kind = kind


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}


def safe_eval(expr) -> str:
    """Arithmetic-only evaluation via AST whitelist (no names, calls, attributes)."""
    if not isinstance(expr, str) or not expr.strip() or len(expr) > 200:
        raise ToolError("invalid", "bad expression")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError:
        raise ToolError("invalid", "syntax error")

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and (abs(b) > 12 or abs(a) > 1e6):
                raise ToolError("invalid", "power too large")
            try:
                return _OPS[type(n.op)](a, b)
            except ZeroDivisionError:
                raise ToolError("invalid", "division by zero")
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            v = ev(n.operand)
            return v if isinstance(n.op, ast.UAdd) else -v
        raise ToolError("invalid", "disallowed syntax")

    try:
        v = ev(tree)
    except RecursionError:
        raise ToolError("invalid", "too deep")
    if isinstance(v, float):
        v = int(v) if v == int(v) and abs(v) < 1e15 else round(v, 6)
    return str(v)


class World:
    def __init__(self, files=None, kv=None, docs=None, ro=()):
        self.fs = dict(files or {})
        self.kv = dict(kv or {})
        self.docs = docs or {}      # id -> {"title","text","facts":{}}
        self.ro = set(ro)           # read-only paths (writes denied)
        self.clock = 0.0            # simulated ms

    def resolve(self, path) -> str:
        """Path-traversal protection: everything is confined under ROOT after normalisation."""
        if not isinstance(path, str) or not path or "\x00" in path:
            raise ToolError("invalid", "bad path")
        p = posixpath.normpath(path if path.startswith("/") else ROOT + "/" + path)
        if p != ROOT and not p.startswith(ROOT + "/"):
            raise ToolError("permission", "path escapes sandbox")
        return p

    def write(self, path, content, append=False):
        p = self.resolve(path)
        if p in self.ro:
            raise ToolError("permission", "read-only file")
        self.fs[p] = (self.fs.get(p, "") if append else "") + content
        return "ok"

    def read(self, path):
        p = self.resolve(path)
        if p not in self.fs:
            raise ToolError("notfound", p)
        return self.fs[p]

    def listdir(self, path):
        p = self.resolve(path)
        pre = p.rstrip("/") + "/"
        return "\n".join(sorted(k[len(pre):] for k in self.fs if k.startswith(pre) and "/" not in k[len(pre):]))

    def kv_set(self, k, v):
        self.kv[k] = v
        return "ok"

    def kv_get(self, k):
        if k not in self.kv:
            raise ToolError("notfound", k)
        return self.kv[k]

    def doc_search(self, query, limit=1):
        q = set(query.lower().split())
        sc = []
        for i, d in self.docs.items():
            s = len(q & set((d["title"] + " " + d["text"]).lower().split()))
            if s:
                sc.append((-s, i))
        return ",".join(i for _, i in sorted(sc)[:limit])

    def doc_get(self, i, field=None):
        if i not in self.docs:
            raise ToolError("notfound", i)
        d = self.docs[i]
        if field in (None, "text"):
            return d["text"]
        if field not in d["facts"]:
            raise ToolError("notfound", field)
        return str(d["facts"][field])

    def snapshot(self):
        return copy.deepcopy((self.fs, self.kv))

    def restore(self, snap):
        self.fs, self.kv = copy.deepcopy(snap)

    def fingerprint(self) -> str:
        return hashlib.md5(repr((sorted(self.fs.items()), sorted(self.kv.items()))).encode()).hexdigest()


@dataclass
class FaultConfig:
    p_transient: float = 0.0   # call fails before effect; retry succeeds
    p_slow: float = 0.0        # +1500 sim-ms latency (timeout when monitored)
    p_corrupt: float = 0.0     # silent payload corruption on writes
    p_outage: float = 0.0      # per-episode permanent tool outage (alternatives 4x less likely down)


FAULT_LEVELS = {"none": FaultConfig(), "moderate": FaultConfig(.05, .03, .02, .08),
                "severe": FaultConfig(.12, .08, .05, .2)}


class Faults:
    def __init__(self, cfg: FaultConfig, rng, tool_names, is_alt, log):
        self.cfg, self.rng, self.log = cfg, rng, log
        self.down = {t for t in tool_names if rng.random() < cfg.p_outage * (0.25 if is_alt(t) else 1.0)}
        for _ in self.down:
            log.append(("fault", "outage"))

    def before(self, tool) -> float:
        if tool in self.down:
            raise ToolError("unavailable", tool)
        if self.rng.random() < self.cfg.p_transient:
            self.log.append(("fault", "transient"))
            raise ToolError("transient", tool)
        if self.rng.random() < self.cfg.p_slow:
            self.log.append(("fault", "slow"))
            return 1500.0
        return 0.0

    def corrupt(self, s):
        if isinstance(s, str) and s and self.rng.random() < self.cfg.p_corrupt:
            self.log.append(("fault", "corrupt"))
            return s[:-1]
        return s
