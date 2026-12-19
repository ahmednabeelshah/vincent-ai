"""Public CPU-only mechanics fixture: NOT neural-model or SWE-bench evidence."""
from __future__ import annotations

import ast
import json
import operator
import random
import time

from vincent.agents.adaptive_repair import Config, Verdict, digest, repair

PATH = "vincent/agents/fixture_math.py"
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}
SYMBOLS = ["+", "-", "*"]


def source(op):
    return f"def compute(a, b):\n    return a {op} b\n"


def interpret(text, a, b):
    # Evaluate ONLY the explicitly supported fixture grammar, not Python code.
    if len(text) > 400:
        raise ValueError("fixture length")
    t = ast.parse(text)
    if len(t.body) != 1 or type(t.body[0]) is not ast.FunctionDef:
        raise ValueError("fixture grammar")
    fn = t.body[0]
    if (fn.name != "compute" or fn.decorator_list or len(fn.body) != 1
            or type(fn.body[0]) is not ast.Return):
        raise ValueError("fixture grammar")
    e = fn.body[0].value
    if (type(e) is not ast.BinOp or type(e.op) not in OPS
            or type(e.left) is not ast.Name or e.left.id != "a"
            or type(e.right) is not ast.Name or e.right.id != "b"):
        raise ValueError("fixture grammar")
    return OPS[type(e.op)](a, b)


def verifier(expected, public_hint):
    # Two hidden target cases and two regression cases, never exposed to backend.
    target = [(5, 2), (-3, 4)]
    regression = [(0, 0), (2, 0)]
    def check(view):
        try:
            want = lambda a, b: interpret(source(expected), a, b)
            got = lambda a, b: interpret(view[PATH], a, b)
            n = sum(got(a, b) == want(a, b) for a, b in target)
            m = sum(got(a, b) == want(a, b) for a, b in regression)
        except (ValueError, SyntaxError):
            n = m = 0
        return Verdict(n, len(target), m, len(regression), public_hint)
    return check


class ScriptedBackend:
    """A deliberately simple mock policy, not a trained model.

    Same seeded candidate stream in all arms; feedback arm avoids repeating
    rejected operators and can read the public diagnostic. No hidden tests.
    """
    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.calls = 0

    def generate(self, messages, max_tokens, temperature):
        self.calls += 1
        data = json.loads(messages[-1]["content"])
        choices = SYMBOLS[:]
        # Use diagnostic only after initial blind proposal, like repair feedback.
        if self.calls > 1 and "operation=" in data["public_diagnostic"]:
            hint = data["public_diagnostic"].split("operation=")[1][:1]
            if hint in choices:
                choices = [hint]
        op = self.rng.choice(choices)
        text = json.dumps({"path": data["path"], "expected_sha256": data["expected_sha256"],
                           "replacement": source(op)})
        return {"text": text, "prompt_tokens": sum(len(m["content"]) // 4 for m in messages),
                "completion_tokens": len(text) // 4}


def benchmark():
    started = time.perf_counter()
    arms = {"one_shot": (1, False), "matched_open_loop": (3, False),
            "adaptive_feedback": (3, True)}
    rows = []
    for seed in (11, 23, 37, 51, 73):
        for i in range(30):
            # plus and minus preserve regression with b=0; fixture has a known
            # incorrect starting operation, no checkpoint or private data.
            expected = ["+", "-"][i % 2]
            wrong = "-" if expected == "+" else "+"
            snapshot = {PATH: source(wrong)}
            for name, (n, feedback) in arms.items():
                m = ScriptedBackend(seed * 100 + i)
                result = repair(m, snapshot, PATH, "Correct the arithmetic operation.",
                                verifier(expected, "operation=" + expected),
                                allowed_paths=frozenset([PATH]), config=Config(attempts=n),
                                feedback=feedback)
                rows.append({"seed": seed, "case": i, "arm": name,
                             "success": result.status == "verified_candidate",
                             "calls": m.calls,
                             "regression": sum(a.status == "regression" for a in result.attempts)})
                assert snapshot[PATH] == source(wrong)
    summary = {}
    for name in arms:
        a = [r for r in rows if r["arm"] == name]
        summary[name] = {"cases": len(a), "accepted": sum(r["success"] for r in a),
                         "model_calls": sum(r["calls"] for r in a),
                         "regressions_rejected": sum(r["regression"] for r in a)}
    return {"scope": "synthetic_scripted_policy_mechanics_only", "actual_model": False,
            "training": False, "seeds": [11,23,37,51,73], "results": summary,
            "elapsed_s": time.perf_counter()-started, "rows": rows}


if __name__ == "__main__":
    print(json.dumps(benchmark(), sort_keys=True))
