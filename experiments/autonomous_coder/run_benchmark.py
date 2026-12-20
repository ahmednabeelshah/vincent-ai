"""Bounded CPU-only Aider + Ollama model benchmark. Public model weights only."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CANDIDATES = ["qwen2.5-coder:3b", "qwen2.5-coder:7b"]
BASE = os.environ.get("OLLAMA_API_BASE", "http://127.0.0.1:11434")
MAX_TASK_SECONDS = 60

TASKS = [
    {
        "name": "bugfix",
        "editable_files": ["solution.py"],
        "files": {
            "solution.py": "def normalize_username(value):\n    return value.lower()\n",
            "tests/test_solution.py": "from solution import normalize_username\n\ndef test_normalizes_whitespace_and_case():\n    assert normalize_username('  Alice  ') == 'alice'\n",
        },
        "prompt": "Fix normalize_username so it strips leading and trailing whitespace and lowercases the value. Do not change tests.",
    },
    {
        "name": "feature",
        "editable_files": ["solution.py"],
        "files": {
            "solution.py": "def slugify(value):\n    raise NotImplementedError\n",
            "tests/test_solution.py": "from solution import slugify\n\ndef test_slugify():\n    assert slugify('Hello, World!') == 'hello-world'\n    assert slugify('  A  B  ') == 'a-b'\n",
        },
        "prompt": "Implement slugify: lowercase, trim, replace runs of non-alphanumeric characters with one hyphen, and remove leading/trailing hyphens. Do not change tests.",
    },
    {
        "name": "multifile",
        "editable_files": ["samplepkg/calculator.py", "samplepkg/__init__.py"],
        "files": {
            "samplepkg/calculator.py": "def add(a, b):\n    return a + b\n",
            "samplepkg/__init__.py": "from .calculator import add\n\n__all__ = ['add']\n",
            "tests/test_calculator.py": "from samplepkg import add, safe_divide\n\ndef test_add():\n    assert add(2, 3) == 5\n\ndef test_safe_divide():\n    assert safe_divide(8, 2) == 4\n    assert safe_divide(5, 0) is None\n",
        },
        "prompt": "Add safe_divide(a, b) to samplepkg/calculator.py; return a / b, and return None for division by zero. Export it from samplepkg/__init__.py. Do not change tests.",
    },
]


def api(path: str, payload: dict | None = None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(BASE.rstrip("/") + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as response:
        return json.loads(response.read())


def wait_server():
    for _ in range(60):
        try:
            api("/api/version")
            return
        except Exception:
            time.sleep(2)
    raise RuntimeError("Ollama did not become ready within 120 seconds")


def generation_probe(model: str) -> dict:
    result = api("/api/generate", {
        "model": model,
        "prompt": "Write a Python function named clamp(value, low, high) that returns value bounded by low and high. Output code only.",
        "stream": False,
        "options": {"num_predict": 96, "temperature": 0, "num_ctx": 4096},
    })
    count = int(result.get("eval_count", 0))
    duration = int(result.get("eval_duration", 0))
    return {
        "generated_tokens": count,
        "decode_seconds": duration / 1e9,
        "decode_tokens_per_second": (count / (duration / 1e9)) if duration else 0.0,
        "load_seconds": int(result.get("load_duration", 0)) / 1e9,
        "prompt_tokens": int(result.get("prompt_eval_count", 0)),
    }


def make_repo(parent: Path, task: dict) -> Path:
    repo = parent / task["name"]
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "benchmark"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Vincent Benchmark"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "benchmark@users.noreply.github.com"], cwd=repo, check=True)
    for rel, content in task["files"].items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "benchmark fixture"], cwd=repo, check=True, capture_output=True)
    return repo


def main():
    wait_server()
    version = api("/api/version").get("version")
    admission_path = os.environ.get("VINCENT_CPU_ADMISSION_RECEIPT")
    admission = json.loads(Path(admission_path).read_text()) if admission_path and Path(admission_path).is_file() else {}
    ollama_admission_path = os.environ.get("VINCENT_OLLAMA_ADMISSION_RECEIPT")
    ollama_admission = json.loads(Path(ollama_admission_path).read_text()) if ollama_admission_path and Path(ollama_admission_path).is_file() else {}
    candidates_to_run = CANDIDATES if int(admission.get("address_limit", 0)) >= 8 * 1024**3 else CANDIDATES[:1]
    results = []
    with tempfile.TemporaryDirectory(prefix="vincent-coder-bench-") as tmp:
        parent = Path(tmp)
        for model in candidates_to_run:
            candidate = {"model": model, "tasks": [], "error": None}
            try:
                subprocess.run(["ollama", "pull", model], check=True, timeout=240, capture_output=True, text=True)
                tag = next((x for x in api("/api/tags").get("models", []) if x.get("name") == model), {})
                candidate.update({
                    "digest": tag.get("digest"),
                    "size_bytes": tag.get("size"),
                    "generation_probe": generation_probe(model),
                })
                for task in TASKS:
                    task_parent = parent / (model.replace(":", "-") + "-" + task["name"])
                    task_parent.mkdir()
                    repo = make_repo(task_parent, task)
                    from vincent.autonomous_coding.engine import CodingConfig, CodingEngine
                    from vincent.autonomous_coding.memory import ProjectMemory
                    cfg = CodingConfig(
                        model="ollama_chat/" + model,
                        ollama_base_url=BASE,
                        test_command=(os.environ.get("VINCENT_TEST_PYTHON", sys.executable), "-m", "pytest", "-q"),
                        editable_files=tuple(task["editable_files"]),
                        max_repair_cycles=1,
                        total_timeout_seconds=MAX_TASK_SECONDS,
                        per_model_timeout_seconds=MAX_TASK_SECONDS,
                        keep_worktree=False,
                    )
                    start = time.monotonic()
                    outcome = CodingEngine(cfg, ProjectMemory(task_parent / "memory.sqlite3")).run(repo, task["prompt"])
                    elapsed = time.monotonic() - start
                    candidate["tasks"].append({
                        "name": task["name"], "passed": outcome.ok,
                        "elapsed_seconds": round(elapsed, 2),
                        "test_runs": outcome.test_runs,
                        "changed_files": outcome.changed_files,
                        "verification": outcome.verification,
                        "error": outcome.error,
                    })
            except Exception as exc:
                candidate["error"] = f"{type(exc).__name__}: {str(exc)[:1000]}"
            candidate["passed_tasks"] = sum(1 for x in candidate["tasks"] if x["passed"])
            candidate["all_tasks_passed"] = candidate["passed_tasks"] == len(TASKS)
            results.append(candidate)
    # Quality dominates speed. Speed breaks ties only after independent test passes.
    results.sort(key=lambda x: (x["passed_tasks"], x.get("generation_probe", {}).get("decode_tokens_per_second", 0.0)), reverse=True)
    if len(candidates_to_run) < len(CANDIDATES):
        results.extend({"model": m, "passed_tasks": 0, "all_tasks_passed": False,
                        "tasks": [], "error": "HOLD_CAPACITY: native admitted address space below 8 GiB"}
                       for m in CANDIDATES if m not in candidates_to_run)
    winner = results[0]["model"] if results and results[0]["passed_tasks"] else None
    report = {
        "schema_version": 1,
        "ollama_version": version,
        "runner": {
            "platform": platform.platform(),
            "cpu": os.environ.get("RUNNER_CPU_INFO", platform.processor() or "unknown"),
            "cpu_count": os.cpu_count(),
            "ram_bytes": int(os.environ.get("RUNNER_RAM_BYTES", "0")),
            "disk_free_bytes": int(os.environ.get("RUNNER_DISK_FREE_BYTES", "0")),
            "gpu_used": False,
            "cpu_admission": admission,
            "ollama_cpu_admission": ollama_admission,
            "skipped_candidates": [m for m in CANDIDATES if m not in candidates_to_run],
        },
        "framework": "Aider CLI (aider-chat==0.86.2)",
        "task_suite": [x["name"] for x in TASKS],
        "selection_rule": "highest independently passing task count; decode tok/s breaks ties; no winner if zero tasks pass",
        "winner": winner,
        "candidates": results,
    }
    out = ROOT / "artifacts"
    out.mkdir(exist_ok=True)
    (out / "autonomous-coder-benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if winner else 2


if __name__ == "__main__":
    raise SystemExit(main())
