"""Live, bounded, sanitized verification of Inferaft integration and pipeline.

Runs inside existing GitHub Actions (free CPU + configured INFERAFT_API_KEY) on
the isolated research PR branch. Never prints API keys, prompts, hidden
reasoning traces, or private checkpoint data. Never writes to main or the
production external-coding state branch.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vincent.external_coding.inferaft import (
    INFERAFT_BASE_URL,
    INFERAFT_MODEL,
    InferaftClient,
    SAFE_READONLY_TOOLS,
    SafeToolExecutor,
)
from vincent.external_coding.quota import DailyTokenLedger
from vincent.external_coding.sandbox import _run_command, _validate_test_command
from vincent.external_coding.worker import (
    command_claim,
    command_commit,
    command_propose,
    command_record,
    command_test,
)


def _git(repo: Path, *args: str, env: dict[str, str] | None = None) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=repo, text=True, env=env, stderr=subprocess.PIPE
    ).strip()


def _create_buggy_fixture(repo: Path) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q", "-b", "main")
    (repo / "src").mkdir()
    (repo / "tests").mkdir()
    (repo / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "src" / "math_util.py").write_text(
        "def clamp(value: float, low: float, high: float) -> float:\n"
        "    \"\"\"Clamp value into [low, high].\"\"\"\n"
        "    if low > high:\n"
        "        raise ValueError('low must be <= high')\n"
        "    if value < low:\n"
        "        return high\n"
        "    if value > high:\n"
        "        return low\n"
        "    return value\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_math_util.py").write_text(
        "import unittest\n"
        "from src.math_util import clamp\n\n"
        "class TestClamp(unittest.TestCase):\n"
        "    def test_below_low(self):\n"
        "        self.assertEqual(clamp(-5, 0, 10), 0)\n"
        "    def test_above_high(self):\n"
        "        self.assertEqual(clamp(25, 0, 10), 10)\n"
        "    def test_in_range(self):\n"
        "        self.assertEqual(clamp(4, 0, 10), 4)\n"
        "    def test_invalid_bounds(self):\n"
        "        with self.assertRaises(ValueError):\n"
        "            clamp(1, 5, 2)\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    env = dict(
        os.environ,
        GIT_AUTHOR_NAME="Vincent Verification",
        GIT_AUTHOR_EMAIL="vincent-ai@users.noreply.github.com",
        GIT_COMMITTER_NAME="Vincent Verification",
        GIT_COMMITTER_EMAIL="vincent-ai@users.noreply.github.com",
        GIT_AUTHOR_DATE="2026-12-24T00:00:00Z",
        GIT_COMMITTER_DATE="2026-12-24T00:00:00Z",
    )
    _git(repo, "commit", "-qm", "Isolated buggy clamp fixture", env=env)
    return _git(repo, "rev-parse", "HEAD")


def _probe_capabilities(state_dir: Path) -> dict:
    # Hard safety cap for live verification run: at most 100,000 tokens.
    ledger = DailyTokenLedger(state_dir, provider="inferaft", vincent_cap=100_000, personal_reserve=2_000_000)
    results: dict = {
        "provider": "inferaft",
        "base_url": INFERAFT_BASE_URL,
        "model": INFERAFT_MODEL,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with InferaftClient(ledger=ledger, timeout=60.0, run_id="verify-live", task_id="capability-probe") as client:
        # 1. Authentication & free-plan eligibility
        results["auth_eligibility"] = client.check_auth_and_eligibility(timeout=30.0)

        # 2. Streaming check
        try:
            r = client.complete(
                INFERAFT_MODEL,
                [
                    {"role": "system", "content": "Reply concisely with plain text only."},
                    {"role": "user", "content": "Respond with exactly: STREAM_OK"},
                ],
                stream=True,
                reasoning_effort="low",
                max_output_tokens=256,
            )
            results["streaming"] = {
                "ok": "STREAM_OK" in r.text,
                "requests": r.requests,
                "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens,
                "latency_seconds": r.latency_seconds,
                "reasoning_present": r.reasoning_present,
                "finish_reason": r.finish_reason,
                "tokens_per_second": round(r.completion_tokens / r.latency_seconds, 2) if r.latency_seconds > 0 and r.completion_tokens > 0 else None,
            }
        except Exception as exc:
            results["streaming"] = {"ok": False, "error_code": getattr(exc, "code", type(exc).__name__)}

        # 3. Structured JSON output check
        try:
            r = client.complete(
                INFERAFT_MODEL,
                [
                    {"role": "system", "content": "Return a single JSON object only."},
                    {"role": "user", "content": 'Return JSON: {"verdict": "PASS", "code": 42}'},
                ],
                response_format={"type": "json_object"},
                reasoning_effort="low",
                max_output_tokens=512,
            )
            parsed = json.loads(r.text.strip().strip("`").removeprefix("json").strip())
            results["structured_output"] = {
                "ok": parsed.get("verdict") == "PASS" and parsed.get("code") == 42,
                "structured_valid": r.structured_valid,
                "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens,
                "latency_seconds": r.latency_seconds,
                "reasoning_present": r.reasoning_present,
            }
        except Exception as exc:
            results["structured_output"] = {"ok": False, "error_code": getattr(exc, "code", type(exc).__name__)}

        # 4. Reasoning compatibility check
        try:
            r = client.complete_role(
                "reasoning",
                [
                    {"role": "system", "content": "Think carefully but output only the final integer."},
                    {"role": "user", "content": "What is 17 * 23? Output only the number."},
                ],
            )
            results["reasoning"] = {
                "ok": "391" in r.text,
                "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens,
                "latency_seconds": r.latency_seconds,
                "reasoning_present": r.reasoning_present,
            }
        except Exception as exc:
            results["reasoning"] = {"ok": False, "error_code": getattr(exc, "code", type(exc).__name__)}

        # 5. Safe read-only tool calling round-trip
        try:
            executor = SafeToolExecutor(REPO_ROOT, max_calls=4)
            r = client.complete(
                INFERAFT_MODEL,
                [
                    {"role": "system", "content": "Use list_public_files with prefix 'vincent/external_coding/' and then answer with the count only."},
                    {"role": "user", "content": "How many public files are returned under vincent/external_coding/? Call the tool first."},
                ],
                tools=SAFE_READONLY_TOOLS,
                tool_executor=executor,
                reasoning_effort="low",
                max_output_tokens=512,
                max_tool_rounds=3,
            )
            results["tool_calling"] = {
                "ok": executor.call_count > 0 and bool(r.text),
                "tool_calls_executed": executor.call_count,
                "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens,
                "latency_seconds": r.latency_seconds,
            }
        except Exception as exc:
            results["tool_calling"] = {"ok": False, "error_code": getattr(exc, "code", type(exc).__name__)}

        results["quota_snapshot"] = ledger.snapshot()
        results["last_telemetry"] = client.last_telemetry.to_dict() if client.last_telemetry else None
    return results


def _run_isolated_e2e_task(work_dir: Path) -> dict:
    """Execute genuine claim -> Inferaft propose -> Docker test -> commit -> record task."""
    repo = work_dir / "fixture"
    remote = work_dir / "remote.git"
    state = work_dir / "state"
    cand_dir = work_dir / "candidate"
    test_dir = work_dir / "test-results"
    pub_file = work_dir / "published.json"
    fail_file = work_dir / "failure.json"

    base_sha = _create_buggy_fixture(repo)
    _git(work_dir, "init", "--bare", "-q", str(remote))
    _git(repo, "remote", "add", "origin", str(remote))
    _git(repo, "push", "-qu", "origin", "main")

    # Verify independent baseline FAILURE in sandbox before invoking Inferaft.
    test_cmd = ["python3", "-m", "unittest", "discover", "-s", "tests", "-p", "test_math_util.py"]
    baseline_run = _run_command(_validate_test_command(test_cmd, repo), repo, timeout_seconds=60, max_ram_mb=1024)
    if baseline_run["passed"]:
        return {"ok": False, "reason": "BASELINE_UNEXPECTEDLY_PASSED"}

    task_id = "inferaft-live-clamp-001"
    run_id = os.environ.get("GITHUB_RUN_ID", "inferaft-verify-001")
    state.mkdir(parents=True, exist_ok=True)
    (state / "queue.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "tasks": [
                    {
                        "task_id": task_id,
                        "status": "QUEUED",
                        "target_branch": "main",
                        "logical_base_sha": base_sha,
                        "task": (
                            "Fix clamp(value, low, high) in src/math_util.py so values below low "
                            "return low and values above high return high. Keep ValueError when low > high."
                        ),
                        "context_paths": ["src/math_util.py", "tests/test_math_util.py"],
                        "editable_paths": ["src/math_util.py"],
                        "test_command": test_cmd,
                        "owner_authorization": {
                            "owner_authorized": True,
                            "authorized_task_id": task_id,
                            "billing_status": "VERIFIED_FREE",
                            "maximum_live_cycles": 1,
                            "allow_cpu_self_correction": True,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (state / "journal.json").write_text(
        json.dumps({"schema_version": 1, "active": None, "entries": {}}),
        encoding="utf-8",
    )

    # Cap verification run tightly via env while running real production worker code.
    orig_env = dict(os.environ)
    os.environ["GITHUB_RUN_ID"] = run_id
    os.environ["VINCENT_CODING_PROVIDER_ORDER"] = "inferaft"
    os.environ["VINCENT_INFERAFT_DAILY_CAP"] = "200000"
    os.environ.pop("GITHUB_OUTPUT", None)
    try:
        command_claim(SimpleNamespace(state_dir=str(state), run_id=run_id, lease_seconds=900))
        command_propose(
            SimpleNamespace(
                repo=str(repo),
                state_dir=str(state),
                task_id=task_id,
                output_dir=str(cand_dir),
                failure_output=str(fail_file),
                cycle_seconds=240,
            )
        )
        command_test(
            SimpleNamespace(
                repo=str(repo),
                state_dir=str(state),
                candidate_dir=str(cand_dir),
                output_dir=str(test_dir),
            )
        )
        test_res = json.loads((test_dir / "test-result.json").read_text(encoding="utf-8"))
        if not test_res.get("passed"):
            return {
                "ok": False,
                "reason": "CANDIDATE_TEST_FAILED",
                "baseline_passed": baseline_run["passed"],
                "baseline_returncode": baseline_run["returncode"],
                "candidate_passed": test_res.get("passed"),
                "os_isolation": test_res.get("test", {}).get("os_isolation"),
            }
        _git(work_dir, "--git-dir", str(remote), "symbolic-ref", "HEAD", "refs/heads/main")
        publish_repo = work_dir / "publish-repo"
        _git(work_dir, "clone", "-q", "-b", "main", str(remote), str(publish_repo))
        command_commit(
            SimpleNamespace(
                repo=str(publish_repo),
                candidate_dir=str(cand_dir),
                test_result=str(test_dir / "test-result.json"),
                output=str(pub_file),
            )
        )
        command_record(
            SimpleNamespace(
                state_dir=str(state),
                task_id=task_id,
                run_id=run_id,
                candidate_dir=str(cand_dir),
                test_result=str(test_dir / "test-result.json"),
                published=str(pub_file),
                failure=None,
            )
        )
        cand_meta = json.loads((cand_dir / "candidate.json").read_text(encoding="utf-8"))
        pub_meta = json.loads(pub_file.read_text(encoding="utf-8"))
        receipt = json.loads((state / "receipts" / f"{run_id}.json").read_text(encoding="utf-8"))
        main_unchanged = _git(work_dir, "--git-dir", str(remote), "rev-parse", "refs/heads/main") == base_sha
        return {
            "ok": bool(test_res["passed"] and main_unchanged and receipt["status"] == "AWAITING_HUMAN_REVIEW"),
            "task_id": task_id,
            "base_sha": base_sha,
            "main_unchanged": main_unchanged,
            "baseline_passed": baseline_run["passed"],
            "baseline_returncode": baseline_run["returncode"],
            "baseline_os_isolation": baseline_run["os_isolation"],
            "candidate_passed": test_res["passed"],
            "candidate_returncode": test_res["test"]["returncode"],
            "candidate_os_isolation": test_res["test"]["os_isolation"],
            "primary_provider": cand_meta.get("primary_provider"),
            "models": cand_meta.get("models"),
            "usage": cand_meta.get("usage"),
            "patch_sha256": cand_meta.get("patch_sha256"),
            "published_branch": pub_meta.get("branch"),
            "published_commit": pub_meta.get("commit_sha"),
            "receipt_status": receipt.get("status"),
            "quota_snapshot": receipt.get("quota_snapshot"),
        }
    finally:
        os.environ.clear()
        os.environ.update(orig_env)


def main() -> int:
    out_path = Path(os.environ.get("INFERAFT_VERIFY_OUTPUT", "inferaft-verify-receipt.json"))
    if not os.environ.get("INFERAFT_API_KEY"):
        report = {"ok": False, "error": "INFERAFT_API_KEY_NOT_CONFIGURED"}
        out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(report, sort_keys=True))
        return 1

    with tempfile.TemporaryDirectory(prefix="inferaft-live-") as tmp:
        tmp_path = Path(tmp)
        capabilities = _probe_capabilities(tmp_path / "cap-state")
        e2e = _run_isolated_e2e_task(tmp_path / "e2e")
        ok = bool(
            capabilities.get("auth_eligibility", {}).get("authenticated")
            and capabilities.get("auth_eligibility", {}).get("free_plan_eligible")
            and capabilities.get("streaming", {}).get("ok")
            and capabilities.get("structured_output", {}).get("ok")
            and capabilities.get("reasoning", {}).get("ok")
            and capabilities.get("tool_calling", {}).get("ok")
            and e2e.get("ok")
        )
        report = {
            "ok": ok,
            "capabilities": capabilities,
            "isolated_e2e_task": e2e,
        }
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
