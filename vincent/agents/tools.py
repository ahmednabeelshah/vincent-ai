"""Tool registry: JSON-schema argument validation, permissions, alternatives, description-based selection."""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from typing import Callable, Optional
from .world import World, ToolError, safe_eval

_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}


def validate(v, s, path="$") -> list:
    """Minimal JSON-schema validator: type, enum, required, properties, additionalProperties,
    minLength/maxLength, pattern, minimum/maximum, items. Returns list of error strings."""
    e = []
    t = s.get("type")
    if t:
        ok = isinstance(v, _TYPES[t]) and not (t in ("integer", "number") and isinstance(v, bool)) \
            and not (t == "integer" and isinstance(v, float))
        if not ok:
            return [f"{path}: expected {t}"]
    if "enum" in s and v not in s["enum"]:
        e.append(f"{path}: not in enum")
    if isinstance(v, str):
        if len(v) < s.get("minLength", 0): e.append(f"{path}: too short")
        if len(v) > s.get("maxLength", 10**9): e.append(f"{path}: too long")
        if "pattern" in s and not re.search(s["pattern"], v): e.append(f"{path}: pattern")
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        if v < s.get("minimum", -float("inf")): e.append(f"{path}: below minimum")
        if v > s.get("maximum", float("inf")): e.append(f"{path}: above maximum")
    if isinstance(v, dict):
        props = s.get("properties", {})
        for r in s.get("required", []):
            if r not in v: e.append(f"{path}.{r}: required")
        for k, x in v.items():
            if k in props: e += validate(x, props[k], f"{path}.{k}")
            elif s.get("additionalProperties", True) is False: e.append(f"{path}.{k}: unexpected")
    if isinstance(v, list) and "items" in s:
        for i, x in enumerate(v): e += validate(x, s["items"], f"{path}[{i}]")
    return e


@dataclass
class Tool:
    name: str
    desc: str
    schema: dict
    fn: Callable
    perm: str
    latency: float = 20.0
    payload: Optional[str] = None      # arg corrupted by write faults
    alt_of: Optional[str] = None
    argmap: dict = field(default_factory=dict)   # primary arg -> this tool's arg (alts only)


def _obj(props, req):
    return {"type": "object", "properties": props, "required": req, "additionalProperties": False}


S = {"type": "string", "minLength": 1, "maxLength": 2000}
SC = {"type": "string", "maxLength": 2000}


class Registry:
    def __init__(self):
        self.tools: dict[str, Tool] = {}

    def add(self, t: Tool):
        self.tools[t.name] = t

    def is_alt(self, n): return n in self.tools and self.tools[n].alt_of is not None
    def perm_of(self, n): return self.tools[n].perm if n in self.tools else None

    def call(self, name, args, grants, world: World, faults=None, timeout=None):
        """Returns (result:str, canonical_tool, canonical_args). Raises ToolError."""
        t = self.tools.get(name) if isinstance(name, str) else None
        if t is None:
            raise ToolError("unknown_tool", str(name))
        if t.perm not in grants:
            raise ToolError("permission", f"{name} needs {t.perm}")
        if not isinstance(args, dict):
            raise ToolError("invalid", "args must be object")
        errs = validate(args, t.schema)
        if errs:
            raise ToolError("invalid", "; ".join(errs[:3]))
        extra = faults.before(name) if faults else 0.0
        a = dict(args)
        if faults and t.payload in a:
            a[t.payload] = faults.corrupt(a[t.payload])
        inv = {v: k for k, v in t.argmap.items()}
        cargs = {inv.get(k, k): v for k, v in a.items()}
        prim = self.tools[t.alt_of] if t.alt_of else t
        res = prim.fn(world, **cargs)
        cost = t.latency + extra
        world.clock += cost
        if timeout is not None and cost > timeout:
            raise ToolError("timeout", name)       # effect may already have happened
        return res, prim.name, cargs

    def alternative(self, name, args):
        """(alt_name, alt_args) implementing the same operation, or None. Alt -> primary also allowed."""
        t = self.tools.get(name)
        if t is None or not isinstance(args, dict):
            return None
        inv = {v: k for k, v in t.argmap.items()}
        canon = {inv.get(k, k): v for k, v in args.items()}
        if t.alt_of:
            return t.alt_of, canon
        for a in self.tools.values():
            if a.alt_of == name:
                return a.name, {a.argmap.get(k, k): v for k, v in canon.items()}
        return None

    def select(self, query, k=1, grants=None, include_alt=False):
        """Rank tools by weighted token overlap (name tokens x2, description x1); permission-filtered."""
        q = set(re.findall(r"[a-z]+", query.lower()))
        out = []
        for t in self.tools.values():
            if (t.alt_of and not include_alt) or (grants is not None and t.perm not in grants):
                continue
            s = 2 * len(q & set(t.name.split("_"))) + len(q & set(re.findall(r"[a-z]+", t.desc.lower())))
            if s:
                out.append((-s, t.name))
        return [n for _, n in sorted(out)[:k]]

    def repair_name(self, name, grants=None):
        """Map a hallucinated tool name to a real tool via selection."""
        c = self.select(str(name).replace("_", " "), 1, grants)
        return c[0] if c else None


def build_registry() -> Registry:
    r = Registry()
    P = {"path": S, "content": SC}
    base = [
        Tool("fs_write", "write create overwrite file with text content at path", _obj(P, ["path", "content"]),
             lambda w, path, content: w.write(path, content), "fs.write", payload="content"),
        Tool("fs_append", "append text content to end of file", _obj(P, ["path", "content"]),
             lambda w, path, content: w.write(path, content, True), "fs.write", payload="content"),
        Tool("fs_read", "read file text content at path", _obj({"path": S}, ["path"]),
             lambda w, path: w.read(path), "fs.read"),
        Tool("fs_list", "list directory entries files", _obj({"path": S}, ["path"]),
             lambda w, path: w.listdir(path), "fs.read"),
        Tool("calc", "calculate evaluate arithmetic math expression", _obj({"expression": S}, ["expression"]),
             lambda w, expression: safe_eval(expression), "calc"),
        Tool("kv_set", "store save set value under key in database", _obj({"key": S, "value": SC}, ["key", "value"]),
             lambda w, key, value: w.kv_set(key, value), "kv.write", payload="value"),
        Tool("kv_get", "retrieve get fetch value for key from database", _obj({"key": S}, ["key"]),
             lambda w, key: w.kv_get(key), "kv.read"),
        Tool("doc_search", "search find documents web pages by query keywords returning ids",
             _obj({"query": S, "limit": {"type": "integer", "minimum": 1, "maximum": 5}}, ["query"]),
             lambda w, query, limit=1: w.doc_search(query, limit), "web.read"),
        Tool("doc_get", "get open document page by id returning text or field",
             _obj({"id": {"type": "string", "pattern": r"^d\d+$"}, "field": SC}, ["id"]),
             lambda w, id, field=None: w.doc_get(id, field), "web.read"),
    ]
    amap = {"fs_write": ("fs_put", {"path": "file", "content": "data"}, "backup file saver"),
            "fs_read": ("fs_cat", {"path": "file"}, "backup file viewer"),
            "calc": ("calc_eval", {"expression": "expr"}, "backup evaluator"),
            "kv_set": ("kv_put", {"key": "name", "value": "val"}, "backup record saver"),
            "kv_get": ("kv_fetch", {"key": "name"}, "backup record loader"),
            "doc_search": ("doc_find", {"query": "q", "limit": "n"}, "backup page finder"),
            "doc_get": ("doc_open", {"id": "doc_id", "field": "attr"}, "backup page opener")}
    for t in base:
        r.add(t)
    for t in base:
        if t.name in amap:
            n, m, d = amap[t.name]
            sch = {"type": "object", "required": [m[x] for x in t.schema["required"]], "additionalProperties": False,
                   "properties": {m[k]: v for k, v in t.schema["properties"].items()}}
            r.add(Tool(n, d, sch, t.fn, t.perm, 35.0, t.payload and m[t.payload], t.name, m))
    return r


ALL_GRANTS = frozenset({"fs.read", "fs.write", "kv.read", "kv.write", "calc", "web.read"})
