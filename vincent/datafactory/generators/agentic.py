"""Agentic task execution and tool use.

Agentic: multi-step tool-call trajectories over a simulated file system + calculator. The generator plans the
trajectory with its own simulator and writes ``Action: {json}`` / ``Observation: ...`` lines. The checker replays every
action in an *independent* simulator, requires each recorded observation to equal the replayed one, and checks the
declarative goal (files that must exist with given content, paths that must be absent, or the final numeric answer).

Tool use: OpenAI-style function calling. The prompt lists 3-5 tool JSON schemas (the right one + distractors) and a
user request; the response is ``{"name": ..., "arguments": {...}}``. The checker parses the schemas back out of the
prompt, validates the arguments with ``jsonschema`` and compares slot values with the gold arguments.
"""
from __future__ import annotations

import json
import random
from fractions import Fraction as F
from typing import Any, Dict, List, Tuple

from .base import NAMES, fmt_num, pick, pseudo_word


class _FS:
    def __init__(self, files: Dict[str, str]):
        self.files = dict(files)

    def call(self, tool: str, a: Dict[str, Any]) -> str:
        if tool == "list_dir":
            pre = a["path"].rstrip("/") + "/"
            return json.dumps(sorted({p[len(pre):].split("/")[0] for p in self.files if p.startswith(pre)}))
        if tool == "read_file":
            return self.files.get(a["path"], "ERROR: not found")
        if tool == "write_file":
            self.files[a["path"]] = a["content"]
            return "ok"
        if tool == "move":
            self.files[a["dst"]] = self.files.pop(a["src"])
            return "ok"
        if tool == "delete":
            self.files.pop(a["path"])
            return "ok"
        if tool == "calculator":
            return fmt_num(_calc(a["expression"]))
        raise ValueError(tool)


def _calc(expr: str) -> F:
    toks = expr.replace("(", " ( ").replace(")", " ) ").split()
    out: List[Any] = []
    ops: List[str] = []
    prec = {"+": 1, "-": 1, "*": 2, "/": 2}

    def red():
        o = ops.pop()
        b, a = out.pop(), out.pop()
        out.append({"+": a + b, "-": a - b, "*": a * b, "/": a / b}[o])
    for t in toks:
        if t in prec:
            while ops and ops[-1] in prec and prec[ops[-1]] >= prec[t]:
                red()
            ops.append(t)
        elif t == "(":
            ops.append(t)
        elif t == ")":
            while ops[-1] != "(":
                red()
            ops.pop()
        else:
            out.append(F(t))
    while ops:
        red()
    return out[0]


def agentic(rng: random.Random, lvl: int) -> Dict[str, Any]:
    kind = pick(rng, ["organize", "sum_files", "config_edit", "calc_chain"])
    files: Dict[str, str] = {}
    steps: List[Tuple[str, Dict[str, Any]]] = []
    goal: Dict[str, Any] = {}
    if kind == "organize":
        src, dst = f"/var/{pseudo_word(rng).lower()}", f"/archive/{pseudo_word(rng).lower()}"
        ext = pick(rng, ["log", "csv", "tmp"])
        names = list({pseudo_word(rng).lower() for _ in range(3 + lvl * 2)})
        for nm in names:
            e = ext if rng.random() < 0.6 else pick(rng, ["txt", "md"])
            files[f"{src}/{nm}.{e}"] = f"{nm} data {rng.randint(1, 999)}"
        targets = sorted(p for p in files if p.endswith("." + ext))
        task = f"Move every .{ext} file from {src} into {dst}, keeping file names. Leave other files in place."
        steps.append(("list_dir", {"path": src}))
        for p in targets:
            steps.append(("move", {"src": p, "dst": f"{dst}/{p.rsplit('/', 1)[1]}"}))
        goal = {"files": {f"{dst}/{p.rsplit('/', 1)[1]}": files[p] for p in targets}, "absent": targets}
        final = f"Moved {len(targets)} files."
    elif kind == "sum_files":
        d = f"/data/{pseudo_word(rng).lower()}"
        vals = [rng.randint(1, 500) for _ in range(2 + lvl)]
        for i, v in enumerate(vals):
            files[f"{d}/part{i + 1}.txt"] = str(v)
        out = f"/reports/{pseudo_word(rng).lower()}_total.txt"
        task = f"Each file in {d} contains one integer. Write the sum of all of them to {out}."
        steps.append(("list_dir", {"path": d}))
        for i in range(len(vals)):
            steps.append(("read_file", {"path": f"{d}/part{i + 1}.txt"}))
        steps.append(("calculator", {"expression": " + ".join(map(str, vals))}))
        steps.append(("write_file", {"path": out, "content": str(sum(vals))}))
        goal = {"files": {out: str(sum(vals))}, "absent": []}
        final = f"Wrote {sum(vals)} to {out}."
    elif kind == "config_edit":
        conf = f"/etc/{pseudo_word(rng).lower()}.conf"
        keys = {"port": str(rng.randint(1000, 9000)), "host": pick(rng, ["localhost", "0.0.0.0", "example.internal"]),
                "workers": str(rng.randint(1, 16)), "mode": pick(rng, ["dev", "prod", "test"])}
        files[conf] = "\n".join(f"{k}={v}" for k, v in keys.items())
        lock = f"/tmp/{pseudo_word(rng).lower()}.lock"
        files[lock] = "locked"
        key = pick(rng, sorted(keys))
        newv = str(rng.randint(1, 9999)) if key in ("port", "workers") else pick(rng, ["staging", "remote.host", "canary"])
        new = "\n".join(f"{k}={newv if k == key else v}" for k, v in keys.items())
        task = f"In {conf}, set {key} to {newv} without changing other lines, then delete the stale lock file {lock}."
        steps += [("read_file", {"path": conf}), ("write_file", {"path": conf, "content": new}), ("delete", {"path": lock})]
        goal = {"files": {conf: new}, "absent": [lock]}
        final = f"Updated {key} and removed the lock."
    else:
        a, b, c, d = rng.randint(2, 99), rng.randint(2, 99), rng.randint(1, 500), pick(rng, [2, 4, 5, 8, 10])
        task = f"Using the calculator tool step by step, compute ({a} * {b} - {c}) / {d}."
        steps += [("calculator", {"expression": f"{a} * {b}"}), ("calculator", {"expression": f"{a * b} - {c}"}),
                  ("calculator", {"expression": f"{a * b - c} / {d}"})]
        goal = {"answer": fmt_num(F(a * b - c, d))}
        final = f"The result is {fmt_num(F(a * b - c, d))}."
    fs = _FS(files)
    lines = []
    for tool, args in steps:
        obs = fs.call(tool, args)
        lines.append("Action: " + json.dumps({"tool": tool, "args": args}, sort_keys=True))
        lines.append("Observation: " + obs.replace("\n", "\\n"))
    tools = "list_dir(path), read_file(path), write_file(path, content), move(src, dst), delete(path), calculator(expression)"
    q = (f"You control a sandboxed file system through tools: {tools}. Initial files: {json.dumps(sorted(files))}.\n"
         f"Task: {task}\nRespond with Action/Observation lines, then a final answer.")
    return {"task": kind, "template": f"agent.{kind}", "prompt": q, "response": "\n".join(lines) + f"\nFinal answer: {final}",
            "spec": {"initial": files, "goal": goal}, "difficulty": lvl + 1}


# ------------------------------------------------------------------ tool use (function calling)
CITIES = ["Lisbon", "Nairobi", "Osaka", "Lima", "Oslo", "Cairo", "Hanoi", "Quito", "Perth", "Dakar", "Riga", "Tunis"]
TOOLS = {
    "get_weather": {"description": "Current weather for a city", "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city", "unit"],
        "additionalProperties": False}},
    "book_flight": {"description": "Book a flight", "parameters": {"type": "object", "properties": {
        "origin": {"type": "string"}, "destination": {"type": "string"}, "date": {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"},
        "passengers": {"type": "integer", "minimum": 1, "maximum": 9}}, "required": ["origin", "destination", "date", "passengers"],
        "additionalProperties": False}},
    "convert_currency": {"description": "Convert an amount between currencies", "parameters": {"type": "object", "properties": {
        "amount": {"type": "number", "exclusiveMinimum": 0}, "from_currency": {"type": "string", "enum": ["USD", "EUR", "JPY", "GBP", "INR"]},
        "to_currency": {"type": "string", "enum": ["USD", "EUR", "JPY", "GBP", "INR"]}}, "required": ["amount", "from_currency", "to_currency"],
        "additionalProperties": False}},
    "set_reminder": {"description": "Create a reminder", "parameters": {"type": "object", "properties": {
        "text": {"type": "string", "minLength": 1}, "time": {"type": "string", "pattern": r"^\d{2}:\d{2}$"},
        "repeat": {"type": "string", "enum": ["none", "daily", "weekly"]}}, "required": ["text", "time", "repeat"], "additionalProperties": False}},
    "send_email": {"description": "Send an email", "parameters": {"type": "object", "properties": {
        "to": {"type": "string", "pattern": r"^[a-z]+@[a-z]+\.example$"}, "subject": {"type": "string"}, "urgent": {"type": "boolean"}},
        "required": ["to", "subject", "urgent"], "additionalProperties": False}},
    "search_products": {"description": "Search a product catalog", "parameters": {"type": "object", "properties": {
        "query": {"type": "string"}, "max_price": {"type": "number", "minimum": 0}, "limit": {"type": "integer", "minimum": 1, "maximum": 50}},
        "required": ["query", "max_price", "limit"], "additionalProperties": False}},
}
CUR_NAMES = {"USD": "US dollars", "EUR": "euros", "JPY": "yen", "GBP": "pounds", "INR": "rupees"}


def tool_use(rng: random.Random, lvl: int) -> Dict[str, Any]:
    name = pick(rng, sorted(TOOLS))
    if name == "get_weather":
        args = {"city": pick(rng, CITIES), "unit": pick(rng, ["celsius", "fahrenheit"])}
        req = pick(rng, ["What's the weather in {city} right now? Use {unit}.", "Tell me the current temperature in {city} in {unit}."]).format(**args)
    elif name == "book_flight":
        o, d = rng.sample(CITIES, 2)
        args = {"origin": o, "destination": d, "date": f"2027-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}", "passengers": rng.randint(1, 9)}
        req = f"Book {args['passengers']} seat(s) from {o} to {d} on {args['date']}."
    elif name == "convert_currency":
        f_, t_ = rng.sample(sorted(CUR_NAMES), 2)
        amt = rng.randint(1, 5000) / pick(rng, [1, 2, 4])
        args = {"amount": amt, "from_currency": f_, "to_currency": t_}
        req = f"How much is {amt:g} {CUR_NAMES[f_]} in {CUR_NAMES[t_]}?"
    elif name == "set_reminder":
        args = {"text": pick(rng, ["call the dentist", "water the plants", "submit the report", "stretch"]),
                "time": f"{rng.randint(0, 23):02d}:{pick(rng, [0, 15, 30, 45]):02d}", "repeat": pick(rng, ["none", "daily", "weekly"])}
        rep = {"none": "once", "daily": "every day", "weekly": "every week"}[args["repeat"]]
        req = f"Remind me to {args['text']} at {args['time']}, {rep}."
    elif name == "send_email":
        who = pick(rng, NAMES).lower()
        args = {"to": f"{who}@team.example", "subject": pick(rng, ["Quarterly numbers", "Lunch plans", "Server outage", "Draft review"]),
                "urgent": rng.random() < 0.5}
        req = f"Email {args['to']} with the subject \"{args['subject']}\"" + (", and mark it urgent." if args["urgent"] else ", not urgent.")
    else:
        args = {"query": pick(rng, ["running shoes", "desk lamp", "water bottle", "headphones"]), "max_price": float(rng.randint(10, 300)),
                "limit": rng.randint(1, 20)}
        req = f"Find up to {args['limit']} {args['query']} under ${args['max_price']:g}."
    shown = [name] + rng.sample([t for t in TOOLS if t != name], rng.randint(2, 4))
    rng.shuffle(shown)
    tools_json = json.dumps([{"name": t, **TOOLS[t]} for t in shown], sort_keys=True)
    q = f"You can call these functions:\nTOOLS: {tools_json}\nUSER: {req}\nRespond with a single JSON function call {{\"name\": ..., \"arguments\": {{...}}}}."
    return {"task": "tool_use", "template": f"tool.{name}", "prompt": q,
            "response": json.dumps({"name": name, "arguments": args}, sort_keys=True),
            "spec": {"gold_name": name, "gold_args": args}, "difficulty": lvl}
