"""Run one arm against a local OpenAI compatible server: coding problems, one visible example repair round, reasoning,
tool calls and agent bug fixes. Writes outputs/<arm>/<id>.r0.txt for OpenSet's bench/evaluate.py plus metrics.json."""
from __future__ import annotations

import argparse
import doctest
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vincent.agents.coding_loop import TOOLS, Workspace, chat, run_agent   # noqa: E402
from agent_tasks import TASKS                                              # noqa: E402

FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", re.S)
TOOL_CASES = [("Show me the file src/app.py.", "read_file", "path", "src/app.py"),
              ("What files are in the project?", "list_files", None, None),
              ("Run the test suite now.", "run_tests", None, None),
              ("Create notes.txt containing exactly the word hello.", "write_file", "path", "notes.txt"),
              ("Open README.md and tell me what it says.", "read_file", "path", "README.md")]


def ask(url, messages, max_tokens):
    t = time.time()
    res = chat(url, {"messages": messages, "temperature": 0, "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False}})
    c = res["choices"][0]
    tm = res.get("timings", {})
    return (c["message"].get("content") or ""), {"seconds": round(time.time() - t, 2), "finish": c.get("finish_reason"),
            "prompt_n": tm.get("prompt_n"), "prompt_tps": tm.get("prompt_per_second"), "gen_n": tm.get("predicted_n"),
            "gen_tps": tm.get("predicted_per_second")}


def visible_failures(problem, reply):
    """Failures on the examples printed in the problem statement only. The hidden tests are never consulted."""
    examples = doctest.DocTestParser().get_examples(problem.get("src_prompt") or "")
    entry = problem.get("entry_point")
    if not examples or not entry:
        return []
    blocks = FENCE.findall(reply)
    code = next((b for b in blocks if re.search(rf"^\s*def {re.escape(entry)}\s*\(", b, re.M)), blocks[0] if blocks else reply)
    lines = ["import json"]
    for i, ex in enumerate(examples):
        if ex.want.strip():
            lines.append(f"_g = repr({ex.source.strip()})\nif _g != {ex.want.strip()!r} and _g != repr(eval({ex.want.strip()!r})): print(json.dumps([{ex.source.strip()!r}, {ex.want.strip()!r}, _g]))")
    header = problem["src_prompt"].split("def " + entry)[0]
    with tempfile.TemporaryDirectory() as d:
        Path(d, "p.py").write_text(header + "\n" + code + "\n\n" + "\n".join(lines) + "\n")
        try:
            r = subprocess.run([sys.executable, "-I", "p.py"], cwd=d, capture_output=True, text=True, timeout=10)
        except subprocess.TimeoutExpired:
            return ["the examples timed out"]
    if r.returncode:
        return [r.stderr.strip().splitlines()[-1][:300] if r.stderr.strip() else "the program crashed"]
    return [f"{s} should give {w} but gives {g}" for s, w, g in (json.loads(x) for x in r.stdout.splitlines() if x.startswith("["))]


def number(text):
    found = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return found[-1].replace(",", "").rstrip(".") if found else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--arm", required=True)
    p.add_argument("--openset", required=True, help="checkout of openset-llm (problem sets)")
    p.add_argument("--out", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--reasoning", type=int, default=40)
    p.add_argument("--extras", type=int, default=1, help="1: tool call cases and agent tasks")
    p.add_argument("--max-tokens", type=int, default=768)
    p.add_argument("--deadline", type=float, default=19000)
    a = p.parse_args()
    start, out = time.time(), Path(a.out)
    for arm in (a.arm, a.arm + "+repair"):
        (out / "outputs" / arm).mkdir(parents=True, exist_ok=True)
    m = {"arm": a.arm, "shard": a.shard, "shards": a.shards, "coding": [], "reasoning": [], "tools": [], "agent": [], "skipped": 0}

    def save():
        m["elapsed_s"] = round(time.time() - start, 1)
        (out / "metrics.json").write_text(json.dumps(m, indent=1))

    def left():
        return a.deadline - (time.time() - start)

    if a.extras:
        for prompt, name, key, val in TOOL_CASES:
            res = chat(a.url, {"messages": [{"role": "user", "content": prompt}], "tools": TOOLS, "temperature": 0, "max_tokens": 300,
                               "chat_template_kwargs": {"enable_thinking": False}})
            calls = res["choices"][0]["message"].get("tool_calls") or []
            ok = bool(calls) and calls[0]["function"]["name"] == name
            if ok and key:
                try:
                    ok = json.loads(calls[0]["function"]["arguments"]).get(key) == val
                except ValueError:
                    ok = False
            m["tools"].append({"case": prompt, "pass": int(ok)})
            save()
        for t in TASKS:
            if left() < 600:
                break
            with tempfile.TemporaryDirectory() as d:
                for name, text in t["files"].items():
                    Path(d, name).write_text(text)
                t0 = time.time()
                try:
                    r = run_agent(a.url, t["task"], Workspace(Path(d)))
                except Exception as exc:
                    r = {"error": type(exc).__name__}
                Path(d, "hidden_check.py").write_text(t["hidden"])
                try:
                    ok = all(subprocess.run([sys.executable, "-B", f], cwd=d, capture_output=True, timeout=20).returncode == 0 for f in ("test.py", "hidden_check.py"))
                except subprocess.TimeoutExpired:
                    ok = False
                m["agent"].append({"id": t["id"], "pass": int(ok), "seconds": round(time.time() - t0, 1), **r})
                save()

    bench = Path(a.openset) / "bench"
    probs = [json.loads(x) for x in (bench / "problems_q160.jsonl").read_text().splitlines() if x.strip()]
    probs = probs[a.shard::a.shards]
    probs = probs[:a.limit] if a.limit else probs
    gsm = [json.loads(x) for x in (bench / "gsm8k.jsonl").read_text().splitlines() if x.strip()][a.shard::a.shards][:a.reasoning]
    for i, pr in enumerate(probs):
        if left() < 900:
            m["skipped"] = len(probs) - i
            break
        try:
            reply, st = ask(a.url, pr["messages"], a.max_tokens)
        except Exception as exc:
            m["coding"].append({"id": pr["id"], "error": type(exc).__name__})
            save()
            continue
        (out / "outputs" / a.arm / f"{pr['id']}.r0.txt").write_text(reply)
        fails = visible_failures(pr, reply)
        final = reply
        if fails and left() > 900:
            fix = ("Your solution fails the examples from the problem statement:\n" + "\n".join(fails[:3]) +
                   "\nReturn the full corrected solution in one python code block.")
            try:
                final, st2 = ask(a.url, pr["messages"] + [{"role": "assistant", "content": reply}, {"role": "user", "content": fix}], a.max_tokens)
                st["repair_seconds"] = st2["seconds"]
            except Exception as exc:
                st["repair_error"] = type(exc).__name__
        (out / "outputs" / (a.arm + "+repair") / f"{pr['id']}.r0.txt").write_text(final)
        m["coding"].append({"id": pr["id"], "repaired": int(final != reply), **st})
        save()
    for pr in gsm:
        if left() < 600:
            break
        try:
            reply, st = ask(a.url, pr["messages"], a.max_tokens)
        except Exception as exc:
            m["reasoning"].append({"id": pr["id"], "error": type(exc).__name__})
            continue
        m["reasoning"].append({"id": pr["id"], "pass": int(number(reply) == pr["gold"]), **st})
        save()
    save()
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in m.items()}))


if __name__ == "__main__":
    main()
