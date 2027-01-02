"""Code-generation benchmarks executed in the ``vincent.verifiers.run_python`` sandbox: HumanEval, MBPP, LiveCodeBench.

Metric: unbiased pass@k (Chen et al., 2021; see ``metrics.pass_at_k``). A sample passes iff the program built from the
completion and the benchmark's tests exits 0 (HumanEval/MBPP) or matches every expected output (LiveCodeBench).

SECURITY: generated code is untrusted. ``run_python`` applies CPU/memory/file-size rlimits, a scrubbed environment, a
temp cwd and a wall-clock timeout, but it does NOT block network access - on a shared cluster run code benchmarks in a
disposable container without network. LiveCodeBench's private tests are distributed as base64(zlib(pickle(json-str)));
we unpickle with a restricted Unpickler that refuses every global, so a malicious file cannot execute code.
"""
from __future__ import annotations

import base64
import io
import json
import pickle
import re
import zlib
from datetime import date
from typing import Any, Dict, List, Optional

from ...verifiers import extract_code, run_python
from ..base import (BenchmarkAdapter, BenchmarkItem, BenchmarkMeta, Capability, Request, apply_stop,
                    python_sandbox_capability)
from ..io import maybe_json


class _CodeBase(BenchmarkAdapter):
    timeout_s: float = 10.0

    def capability(self) -> Capability:
        return python_sandbox_capability()


# ------------------------------------------------------------------ HumanEval
class HumanEval(_CodeBase):
    meta = BenchmarkMeta(
        name="humaneval", full_name="HumanEval", source="openai/openai_humaneval", split="test", n_items="164",
        primary_metric="pass", metrics=("pass",),
        prompt_format="0-shot: the function signature+docstring `prompt` is completed. Base models: raw continuation with "
                      "stop sequences [\\nclass, \\ndef, \\n#, \\nif, \\nprint]; chat models: an instruction asking for the full "
                      "function in a ```python block. Program = prompt + completion + test + check(entry_point)",
        license="MIT", access="open", terms="Free use with citation.",
        canary="none published; HumanEval solutions are widely copied on GitHub - decontaminate code corpora",
        citation="Chen et al., 2021. Evaluating Large Language Models Trained on Code. arXiv:2107.03374.",
        execution="python_sandbox")
    STOP = ["\nclass", "\ndef", "\n#", "\nif", "\nprint"]

    def parse(self, r: Dict[str, Any], i: int) -> BenchmarkItem:
        return BenchmarkItem(str(r["task_id"]), self.meta.name, r, r["canonical_solution"],
                             meta={"entry_point": r["entry_point"]})

    def build_request(self, item: BenchmarkItem, mode: str = "generate") -> Request:
        if self.options.get("chat", True):
            return Request("generate", "Complete the following Python function. Return the complete function (with imports) "
                                       f"in a single ```python code block.\n\n```python\n{item.raw['prompt']}```",
                           max_new_tokens=1024)
        return Request("generate", item.raw["prompt"], stop=list(self.STOP), max_new_tokens=512)

    def program(self, item: BenchmarkItem, text: str) -> str:
        ep = item.meta["entry_point"]
        code = extract_code(text)
        if re.search(rf"^\s*def\s+{re.escape(ep)}\s*\(", code, re.M):
            body = item.raw["prompt"] + "\n    pass\n\n" + code        # full function given: it overrides the stub
        else:
            body = item.raw["prompt"] + apply_stop(text, self.STOP)  # raw continuation of the prompt
        return f"{body}\n\n{item.raw['test']}\n\ncheck({ep})\n"

    def score_sample(self, item: BenchmarkItem, text: str) -> Dict[str, Any]:
        r = run_python(self.program(item, text), timeout=self.timeout_s)
        return {"metrics": {"pass": float(r.ok)}, "extracted": None, "detail": r.detail[-200:]}

    def reference_response(self, item: BenchmarkItem) -> str:
        return item.raw["canonical_solution"]


# ------------------------------------------------------------------ MBPP
class MBPP(_CodeBase):
    meta = BenchmarkMeta(
        name="mbpp", full_name="MBPP (full or sanitized)", source="google-research-datasets/mbpp", split="test",
        n_items="500 (full) / 257 (sanitized)", primary_metric="pass", metrics=("pass",),
        prompt_format="3-shot (prompt split, task ids 2-4) as in Austin et al. / lm-eval mbpp: 'You are an expert Python "
                      "programmer, and here is your task: {text} Your code should pass these tests:\\n\\n{tests}\\n[BEGIN]\\n' "
                      "... '[DONE]'; program = test_setup_code + code + test_list asserts",
        license="CC-BY-4.0", access="open", terms="Attribution required.",
        canary="none published", citation="Austin et al., 2021. Program Synthesis with Large Language Models. arXiv:2108.07732.",
        execution="python_sandbox")

    def parse(self, r: Dict[str, Any], i: int) -> BenchmarkItem:
        text = r.get("text") or r.get("prompt")
        setup = (r.get("test_setup_code") or "") + "\n" + "\n".join(r.get("test_imports") or [])
        return BenchmarkItem(str(r["task_id"]), self.meta.name, r, r["code"],
                             meta={"text": text, "tests": list(r["test_list"]), "setup": setup.strip()})

    def _q(self, it: BenchmarkItem) -> str:
        return (f"You are an expert Python programmer, and here is your task: {it.meta['text']} "
                f"Your code should pass these tests:\n\n" + "\n".join(it.meta["tests"]) + "\n")

    def build_request(self, item: BenchmarkItem, mode: str = "generate") -> Request:
        k = (3 if self.fewshot else 0) if self.n_shot is None else self.n_shot
        shots = "".join(f"{self._q(f)}[BEGIN]\n{f.raw['code']}\n[DONE]\n\n" for f in self.fewshot_for(item, k))
        return Request("generate", shots + self._q(item) + "[BEGIN]\n", stop=["[DONE]"], max_new_tokens=512)

    def program(self, item: BenchmarkItem, text: str) -> str:
        code = extract_code(apply_stop(text.replace("[BEGIN]", ""), ["[DONE]"]))
        return f"{item.meta['setup']}\n{code}\n\n" + "\n".join(item.meta["tests"]) + "\n"

    def score_sample(self, item: BenchmarkItem, text: str) -> Dict[str, Any]:
        r = run_python(self.program(item, text), timeout=self.timeout_s)
        return {"metrics": {"pass": float(r.ok)}, "extracted": None, "detail": r.detail[-200:]}

    def reference_response(self, item: BenchmarkItem) -> str:
        return f"{item.raw['code']}\n[DONE]"


# ------------------------------------------------------------------ LiveCodeBench
class _StrOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:  # noqa: D401 - refuse every global
        raise pickle.UnpicklingError(f"refusing global {module}.{name} in LiveCodeBench test payload")


def decode_lcb_tests(v: Any) -> List[Dict[str, Any]]:
    """Decode ``public_test_cases`` / ``private_test_cases``: plain JSON, or base64(zlib(pickle(str(JSON))))."""
    if isinstance(v, list):
        return v
    j = maybe_json(v)
    if isinstance(j, list):
        return j
    if not v:
        return []
    raw = zlib.decompress(base64.b64decode(v))
    s = _StrOnlyUnpickler(io.BytesIO(raw)).load()
    if not isinstance(s, str):
        raise ValueError("LiveCodeBench payload did not decode to a JSON string")
    return json.loads(s)


def encode_lcb_tests(tests: List[Dict[str, Any]]) -> str:
    """Inverse of ``decode_lcb_tests`` (used to build fixtures in the official compressed format)."""
    return base64.b64encode(zlib.compress(pickle.dumps(json.dumps(tests)))).decode()


_LCB_HARNESS = r'''
import sys, io, json, contextlib
CODE = {code!r}
TESTS = {tests!r}
FUNC = {func!r}
def _eq_text(out, exp):
    a = [l.strip() for l in out.strip().splitlines()]
    b = [l.strip() for l in exp.strip().splitlines()]
    if a == b:
        return True
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        xs, ys = x.split(), y.split()
        if len(xs) != len(ys):
            return False
        for u, v in zip(xs, ys):
            if u == v:
                continue
            try:
                if abs(float(u) - float(v)) > 1e-6 * max(1.0, abs(float(v))):
                    return False
            except ValueError:
                return False
    return True
res = []
for t in TESTS:
    try:
        if t.get("testtype") == "functional":
            g = {{"__name__": "solution"}}
            exec(compile("from typing import *\nimport collections, math, heapq, bisect, itertools, functools\n" + CODE, "solution", "exec"), g)
            args = [json.loads(l) for l in t["input"].split("\n") if l.strip()]
            got = getattr(g["Solution"](), FUNC)(*args)
            res.append(json.loads(json.dumps(got)) == json.loads(t["output"]))
        else:
            sys.stdin = io.StringIO(t["input"])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                try:
                    exec(compile(CODE, "solution", "exec"), {{"__name__": "__main__"}})
                except SystemExit:
                    pass
            res.append(_eq_text(buf.getvalue(), t["output"]))
    except BaseException as e:
        res.append(False)
print("LCB_RESULT " + json.dumps(res))
'''


class LiveCodeBench(_CodeBase):
    meta = BenchmarkMeta(
        name="livecodebench", full_name="LiveCodeBench (code generation)", source="livecodebench/code_generation_lite",
        split="test (release_vN; filter by contest_date)", n_items="release-dependent (e.g. 400 v1 ... 1055 v6)",
        primary_metric="pass", metrics=("pass",),
        prompt_format="official LCB generation prompt: '### Question:' + statement + '### Format:' (starter code -> class "
                      "Solution method; else stdin/stdout program) + '### Answer: (use the provided format with backticks)'; "
                      "pass@1 over public+private tests; evaluate only problems with contest_date after the model cutoff",
        license="CC-BY-4.0 per HF card (problems scraped from LeetCode/AtCoder/Codeforces; platform terms apply)",
        access="open", terms="Evaluation use; problem statements belong to the contest platforms - do not redistribute.",
        canary="none; contamination is controlled by the contest_date window (use start_date > model training cutoff)",
        citation="Jain et al., 2024. LiveCodeBench: Holistic and Contamination Free Evaluation of LLMs for Code. arXiv:2403.07974.",
        execution="python_sandbox")
    SYSTEM = ("You are an expert Python programmer. You will be given a question (problem specification) and will generate a "
              "correct Python program that matches the specification and passes all tests.")

    def __init__(self, *a: Any, start_date: Optional[str] = None, end_date: Optional[str] = None, **kw: Any):
        self.start = date.fromisoformat(start_date) if start_date else None
        self.end = date.fromisoformat(end_date) if end_date else None
        super().__init__(*a, **kw)

    def parse(self, r: Dict[str, Any], i: int) -> BenchmarkItem:
        tests = decode_lcb_tests(r.get("public_test_cases")) + decode_lcb_tests(r.get("private_test_cases"))
        md = maybe_json(r.get("metadata") or {}) or {}
        return BenchmarkItem(str(r.get("question_id", i)), self.meta.name, r, None, subset=str(r.get("difficulty", "")),
                             meta={"tests": tests, "func_name": md.get("func_name") if isinstance(md, dict) else None,
                                   "date": str(r.get("contest_date", ""))[:10]})

    def keep(self, item: BenchmarkItem) -> bool:
        if not item.meta["date"] or not (self.start or self.end):
            return True
        d = date.fromisoformat(item.meta["date"])
        return (self.start is None or d >= self.start) and (self.end is None or d <= self.end)

    def build_request(self, item: BenchmarkItem, mode: str = "generate") -> Request:
        r = item.raw
        p = f"### Question:\n{r['question_content']}\n\n"
        if r.get("starter_code"):
            p += ("### Format: You will use the following starter code to write the solution to the problem and enclose your "
                  f"code within delimiters.\n```python\n{r['starter_code']}\n```\n\n")
        else:
            p += ("### Format: Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test "
                  "on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program "
                  "runs, it reads the inputs, runs the algorithm and writes output to STDOUT.\n```python\n# YOUR CODE HERE\n```\n\n")
        p += "### Answer: (use the provided format with backticks)\n\n"
        return Request("generate", p, system=self.SYSTEM, max_new_tokens=8192)

    def score_sample(self, item: BenchmarkItem, text: str) -> Dict[str, Any]:
        tests = item.meta["tests"]
        if not tests:
            return {"metrics": {"pass": 0.0}, "extracted": None, "detail": "no tests"}
        script = _LCB_HARNESS.format(code=extract_code(text), tests=tests, func=item.meta["func_name"])
        r = run_python(script, timeout=self.timeout_s + 2.0 * len(tests))
        m = re.search(r"LCB_RESULT (\[.*\])", r.meta.get("stdout", ""))
        res = json.loads(m.group(1)) if m else []
        ok = bool(res) and len(res) == len(tests) and all(res)
        return {"metrics": {"pass": float(ok)}, "extracted": None, "detail": f"{sum(res)}/{len(tests)} tests" if m else r.detail[-200:]}

    def reference_response(self, item: BenchmarkItem) -> str:
        sol = item.raw.get("_fixture_reference_solution")
        if not sol:
            raise ValueError("LiveCodeBench ships no reference solutions; the oracle is only available for fixtures")
        return f"```python\n{sol}\n```"
