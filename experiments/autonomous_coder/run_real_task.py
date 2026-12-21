"""Run the isolated selected-model task and atomically preserve terminal evidence."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

from vincent.autonomous_coding.engine import CodingConfig, CodingEngine


def write_receipt(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main():
    runner_temp = Path(os.environ["RUNNER_TEMP"])
    path = runner_temp / "coding-result.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    try:
        request_path = Path("experiments/autonomous_coder/requests/real-symlink-path-hardening.json")
        raw = request_path.read_bytes()
        request = json.loads(raw)
        if (request["schema_version"] != 1 or request["model"] != "qwen2.5-coder:7b"
                or request["editor"] != "aider"
                or request["editable_files"] != ["vincent/autonomous_coding/engine.py"]
                or request["base_branch"] != os.environ["GITHUB_REF_NAME"]):
            raise ValueError("Unreviewed task request")
        payload.update(request_sha256=hashlib.sha256(raw).hexdigest(), status="coding",
                       model=request["model"], editor=request["editor"])
        write_receipt(path, payload)
        test_command = (
            os.environ["VINCENT_TEST_PYTHON"], "-m", "pytest", "-q",
            "tests/test_autonomous_coding.py", "tests/test_autonomous_coding_patch.py",
            "tests/test_autonomous_coding_context_security.py",
            str(runner_temp / "test_symlink_parent.py"),
        )
        config = CodingConfig(
            model="ollama_chat/" + request["model"],
            ollama_base_url=os.environ.get("OLLAMA_API_BASE", "http://127.0.0.1:11434"),
            test_command=test_command, max_repair_cycles=2,
            total_timeout_seconds=request["timeout_seconds"],
            per_model_timeout_seconds=request["per_model_timeout_seconds"],
            editable_files=tuple(request["editable_files"]), keep_worktree=True,
        )
        result = CodingEngine(config).run(Path("."), request["task"])
        payload.update(result.to_dict())
        verified = result.ok and result.changed_files == request["editable_files"] and bool(result.commit)
        payload["status"] = "coding_verified" if verified else "coding_failed"
        if not verified:
            payload["ok"] = False
            if result.ok:
                payload["error"] = "unexpected changed files or missing commit"
        write_receipt(path, payload)
        if not verified:
            return 1
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
            output.write("branch=" + result.branch + "\n")
            output.write("worktree=" + result.worktree + "\n")
            output.write("commit=" + str(result.commit) + "\n")
        return 0
    except Exception as exc:
        # Do not serialize repr(exc), argv, environment, or raw source/transcripts.
        payload.update(ok=False, status="task_runner_failed", error_type=type(exc).__name__)
        write_receipt(path, payload)
        return 1


if __name__ == "__main__":
    sys.exit(main())
