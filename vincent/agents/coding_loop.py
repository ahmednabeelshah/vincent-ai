"""Tool calling coding agent for a local OpenAI compatible server (OpenSet or llama.cpp). No external API.

The model gets a small workspace and four tools (list_files, read_file, write_file, run_tests). The loop ends when the
model stops calling tools or the step limit is reached. Success is decided by the caller's own check, never by the model.
The workspace runs model written code, so use it only on a throwaway machine (CI runner or container)."""
from __future__ import annotations

import json
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List

MAX_BYTES = 20000
SYSTEM = ("You are a coding agent working in a small repository. Inspect files with the tools, fix the problem, "
          "run the tests, and stop with a one line summary once they pass. Do not edit the test file.")


def _fn(name: str, desc: str, **props: str) -> Dict[str, Any]:
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": {k: {"type": "string", "description": v} for k, v in props.items()}, "required": list(props)}}}


TOOLS = [_fn("list_files", "List the files in the workspace."),
         _fn("read_file", "Read one file.", path="Relative file path"),
         _fn("write_file", "Replace the whole content of one file.", path="Relative file path", content="New file content"),
         _fn("run_tests", "Run test.py and return its output.")]


class Workspace:
    def __init__(self, root: Path, protected=("test.py",)):
        self.root, self.protected = Path(root).resolve(), set(protected)

    def _path(self, path: str) -> Path:
        p = (self.root / path).resolve()
        if not p.is_relative_to(self.root) or p == self.root:
            raise ValueError("path outside the workspace")
        return p

    def list_files(self) -> str:
        return "\n".join(sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file() and "__pycache__" not in p.parts))

    def read_file(self, path: str) -> str:
        return self._path(path).read_text()[:MAX_BYTES]

    def write_file(self, path: str, content: str) -> str:
        p = self._path(path)
        if p.relative_to(self.root).as_posix() in self.protected:
            raise ValueError("protected file")
        if len(content) > MAX_BYTES:
            raise ValueError("file too large")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        return "written"

    def run_tests(self) -> str:
        try:
            r = subprocess.run([sys.executable, "-B", "test.py"], cwd=self.root, capture_output=True, text=True, timeout=20, env={"PATH": "/usr/bin:/bin"})
        except subprocess.TimeoutExpired:
            return "FAILED: timeout"
        return ("PASSED" if r.returncode == 0 else "FAILED") + "\n" + (r.stdout + r.stderr)[-3000:]

    def call(self, name: str, args: Dict[str, Any]) -> str:
        try:
            if name not in {t["function"]["name"] for t in TOOLS}:
                raise ValueError("unknown tool")
            return getattr(self, name)(**args)
        except Exception as exc:                                      # the model sees the error and can recover
            return f"error: {type(exc).__name__}: {exc}"


def chat(url: str, payload: Dict[str, Any], timeout: float = 3600.0) -> Dict[str, Any]:
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def run_agent(url: str, task: str, workspace: Workspace, max_steps: int = 8, max_tokens: int = 1200,
              send: Callable[[str, Dict[str, Any]], Dict[str, Any]] = chat) -> Dict[str, Any]:
    messages: List[Dict[str, Any]] = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]
    calls, tokens, steps = 0, 0, 0
    for steps in range(1, max_steps + 1):
        res = send(url, {"messages": messages, "tools": TOOLS, "temperature": 0, "max_tokens": max_tokens,
                         "chat_template_kwargs": {"enable_thinking": False}})
        msg = res["choices"][0]["message"]
        tokens += res.get("usage", {}).get("completion_tokens", 0)
        wanted = msg.get("tool_calls") or []
        messages.append({"role": "assistant", "content": msg.get("content") or "", **({"tool_calls": wanted} if wanted else {})})
        if not wanted:
            break
        for c in wanted:
            calls += 1
            try:
                args = json.loads(c["function"].get("arguments") or "{}")
                out = workspace.call(c["function"]["name"], args)
            except (ValueError, TypeError) as exc:
                out = f"error: bad arguments: {exc}"
            messages.append({"role": "tool", "tool_call_id": c.get("id", str(calls)), "content": out})
    return {"steps": steps, "tool_calls": calls, "completion_tokens": tokens}
