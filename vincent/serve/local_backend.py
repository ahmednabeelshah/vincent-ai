"""Local CPU coding backend: an OpenSet or llama.cpp server on this machine. No external API, no key.

models.yaml:  backend: local, base_url: http://127.0.0.1:8080/v1, served_model: openset-llm
Agent use:    python3 -m vincent.serve.local_backend --root DIR "fix the failing test"
Model written code (DIR/test.py) runs only in the container sandbox (vincent.security.container_jail); without docker no test runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict
from urllib.parse import urlparse

from ..agents.coding_loop import Workspace, run_agent
from .backends import UpstreamBackend

DEFAULT_URL, DEFAULT_MODEL = "http://127.0.0.1:8080/v1", "openset-llm"


class LocalCoderBackend(UpstreamBackend):
    name = "local"

    def __init__(self, base_url: str = DEFAULT_URL, model: str = DEFAULT_MODEL, timeout: float = 3600.0):
        if urlparse(base_url).hostname not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("the local backend only talks to a server on this machine")
        super().__init__(base_url, model, "", timeout)

    def solve(self, task: str, root: Path, **kw: Any) -> Dict[str, Any]:
        return run_agent(self.base.removesuffix("/v1"), task, Workspace(root), **kw)


def main() -> None:
    p = argparse.ArgumentParser(description="Run the coding agent on a directory that contains test.py")
    p.add_argument("task")
    p.add_argument("--root", required=True)
    p.add_argument("--url", default=DEFAULT_URL)
    p.add_argument("--max-steps", type=int, default=8)
    a = p.parse_args()
    backend = LocalCoderBackend(a.url)
    result = backend.solve(a.task, Path(a.root), max_steps=a.max_steps)
    result["tests"] = Workspace(Path(a.root)).run_tests().split("\n", 1)[0]     # decided by the test run, not the model
    print(json.dumps(result))


if __name__ == "__main__":
    main()
