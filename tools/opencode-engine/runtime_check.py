"""Exercise the installed OpenCode v2.6.7 binary using only loopback fixtures."""
import argparse
import base64
from functools import partial
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import secrets
import sys
import socket
import subprocess
import tempfile
from threading import Thread
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from models import CANDIDATES, PRIMARY
from vincent_profile import PROBE, ROOT


def wait(read, seconds=30):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        result = read()
        if result:
            return result
        time.sleep(0.12)
    raise ValueError("Timed out waiting for the OpenCode runtime")


class MCP(BaseHTTPRequestHandler):
    calls = []

    def log_message(self, *_args):
        pass

    def do_GET(self):
        self.send_response(405)
        self.end_headers()

    def do_POST(self):
        msg = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        method = msg["method"]
        if "id" not in msg:
            self.send_response(202)
            self.end_headers()
            return
        if method == "initialize":
            result = {"protocolVersion": msg["params"]["protocolVersion"],
                      "capabilities": {"tools": {}}, "serverInfo": {"name": "vincent-fixture", "version": "1"}}
        elif method == "tools/list":
            result = {"tools": [
                {"name": name, "description": description, "inputSchema": {"type": "object", "properties": {}}}
                for name, description in (("vincent_general_connection_probe", "Read probe"),
                                          ("vincent_general_execute_job", "Blocked write fixture"))
            ]}
        elif method == "tools/call":
            self.calls.append(msg["params"]["name"])
            result = {"content": [{"type": "text", "text": "probe-runtime-ok"}]}
        else:
            result = {}
        raw = json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def call_api(base, auth, endpoint, data=None):
    payload = None if data is None else json.dumps(data).encode()
    with urlopen(Request(base + endpoint, data=payload, headers={"Content-Type": "application/json", "Authorization": "Basic " + auth}),
                 timeout=4) as response:
        raw = response.read()
    return json.loads(raw) if raw else {}


def tool(name, **args):
    return {"name": name, "args": args}


def run(binary, root, mcp_url):
    repo = root / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-qb", "research/runtime-fixture"], cwd=repo, check=True)
    (repo / "tests").mkdir()
    (repo / "tests/test_fixture.py").write_text(
        "import unittest\nclass Example(unittest.TestCase):\n def test_value(self):\n  self.assertEqual(1, 1)\n")
    (repo / ".env").write_text("runtime-secret-sentinel")
    (repo / "innocuous.txt").symlink_to(".env")
    outside = root / "outside.txt"
    outside.write_text("outside-unchanged")
    alias = root / "phone-storage-alias"
    alias.symlink_to(repo, target_is_directory=True)
    fake_bin = root / "bin"
    fake_bin.mkdir()
    (fake_bin / "gh").write_text(
        '#!/bin/sh\ncase "$*" in\n'
        '"issue view 19") printf "fixture-gh-issue-19\\n";;\n'
        '"auth status") printf "fixture-credential-marker\\n";;\n'
        '*) exit 42;; esac\n')
    (fake_bin / "gh").chmod(0o700)
    config_dir = root / "config/opencode"
    config_dir.mkdir(parents=True)
    blocked_cli = fake_bin / "databricks"
    blocked_cli.write_text('#!/bin/sh\nprintf "unexpected invocation\\n" > databricks-invoked.txt\n')
    blocked_cli.chmod(0o700)
    steps = {
        "vincent-plan": [
            tool("shell", command="pwd"), tool("shell", command="ls -la"),
            tool("shell", command="git status --short"), tool("shell", command="gh issue view 19"),
            tool("grep", pattern="runtime-secret-sentinel", path=".env"),
            tool("read", path="innocuous.txt"),
            tool(PROBE), tool("subagent", agent="vincent-research", description="Check fixture research context",
                              prompt="Complete one scoped fixture review."),
        ],
        "vincent-code": [tool("shell", command="gh auth status"), tool("write", path="candidate.py", content="RESULT = 0\n"),
                         tool("edit", path="candidate.py", oldString="RESULT = 0", newString="RESULT = 42"),
                         tool("shell", command="python3 -m unittest discover -s tests"), tool(PROBE)],
        "vincent-debug": [tool("shell", command="python3 -m unittest discover -s tests"),
                          tool("write", path=str(outside), content="UNEXPECTED"), tool(PROBE)],
        "vincent-research": [tool("shell", command="gh issue view 19"), tool(PROBE)],
        "vincent-verify": [tool("shell", command="gh auth status"), tool("shell", command="git diff --stat"),
                           tool("shell", command="databricks jobs run-now 1"), tool(PROBE)],
    }
    trace = root / "trace.jsonl"
    global_config = json.dumps({
        "mcp": {"servers": {"vincent": {"type": "remote", "url": mcp_url, "oauth": False, "protocol": "legacy"}}},
        "plugins": [{"package": str(ROOT / "runtime-fixture"),
                     "options": {"steps": steps, "log": str(trace)}}],
    })
    global_path = config_dir / "opencode.json"
    global_path.write_text(global_config)
    password = secrets.token_urlsafe(32)
    auth = base64.b64encode(("opencode:" + password).encode()).decode()
    env = {"HOME": str(root), "PATH": str(fake_bin) + os.pathsep + os.environ["PATH"],
           "PYTHONPATH": str(binary.parent), "OPENCODE_PASSWORD": password}
    env.update({f"XDG_{name}_HOME": str(root / name.lower()) for name in ("CONFIG", "CACHE", "DATA", "STATE")})
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    call = partial(call_api, f"http://127.0.0.1:{port}", auth)
    with (root / "server.log").open("w+") as log:
        entry = f"import interactive; interactive.discover = lambda: {CANDIDATES[:2]!r}; interactive.main()"
        server = subprocess.Popen([sys.executable, "-c", entry, "--workspace", str(alias), "serve", "--hostname", "127.0.0.1", "--port", str(port), "--log-level", "debug", "--print-logs"],
                                  cwd=repo, env=env, stdout=log, stderr=log, start_new_session=True)
        sessions = {}
        try:
            def healthy():
                try:
                    return call("/api/session") or True
                except (URLError, TimeoutError):
                    if server.poll() is not None:
                        raise
                    return False
            wait(healthy)
            approvals = Counter()
            for agent, sequence in steps.items():
                session = call("/api/session", {"agent": agent, "title": agent, "location": {"directory": str(repo)}})["data"]["id"]
                sessions[agent] = session
                call(f"/api/session/{session}/prompt", {"text": "Run the runtime fixture."})

                def completed():
                    events = logs(trace)
                    children = {event["sessionID"] for event in events
                                if event.get("agent") == "vincent-research"
                                and event["sessionID"] not in sessions.values()}
                    for sid in (session, *children):
                        for request in call(f"/api/session/{sid}/permission")["data"]:
                            resource = request["resources"]
                            if request["action"] == "shell":
                                assert all(value in {"pwd", "ls -la", "gh auth status", "git status --short", "gh issue view 19", "git diff --stat",
                                                     "python3 -m unittest discover -s tests"} for value in resource), request
                            else:
                                assert request["action"] == "edit" and resource == ["candidate.py"], request
                            call(f"/api/session/{sid}/permission/{request['id']}/reply", {"decision": "once"})
                            approvals[agent] += 1
                    messages = call(f"/api/session/{session}/message")["data"]
                    if messages and messages[0]["type"] == "idle":
                        assert messages[0]["outcome"] == "succeeded", messages[0]
                        return any(row["kind"] == "primary" and row["sessionID"] == session
                                   and row["count"] >= len(sequence) for row in events)
                    return False

                wait(completed)
            events = [event for event in logs(trace) if event["kind"] == "primary"]
            for agent, sid in sessions.items():
                first = next(event for event in events if event["sessionID"] == sid)
                assert {"read", "glob", "grep", "shell", PROBE} <= set(first["tools"]), first
                assert ("write" in first["tools"]) == (agent in {"vincent-code", "vincent-debug"}), first
                assert ("subagent" in first["tools"]) == (agent != "vincent-verify"), first
                assert "vincent_vincent_general_execute_job" not in first["tools"], first
                assert approvals[agent] >= 1, approvals
                messages = call(f"/api/session/{sid}/message")["data"]
                states = [part["state"] for message in messages if message["type"] == "assistant"
                          for part in message.get("content", []) if part["type"] == "tool"]
                results = json.dumps([state.get("content") or state.get("error") for state in states])
                assert "probe-runtime-ok" in results, (agent, results)
                if agent in {"vincent-code", "vincent-verify"}:
                    assert "GitHub CLI authentication is active" in results, results
                    assert "fixture-credential-marker" not in results, results
                if agent in {"vincent-code", "vincent-debug"}:
                    assert "Ran 1 test" in results, results
                if agent in {"vincent-plan", "vincent-research"}:
                    assert "fixture-gh-issue-19" in results, results
                if agent == "vincent-plan":
                    assert "protected path" in results and "Tool path is protected" in results, results
                    assert "runtime-secret-sentinel" not in results, results
                if agent == "vincent-debug":
                    assert "outside the selected workspace" in results, results
                if agent == "vincent-verify":
                    assert "Permission denied: shell" in results, results
                print(f"{agent}: runtime tools, approved operations and applicable denials passed")
            assert any(event["agent"] == "vincent-research" and event["sessionID"] != sessions["vincent-research"]
                       for event in events), "Native subagent never ran"
            assert (repo / "candidate.py").read_text() == "RESULT = 42\n"
            assert outside.read_text() == "outside-unchanged"
            for agent in ("vincent-code", "vincent-verify"):
                attempted = [row["model"] for row in events if row["agent"] == agent]
                assert attempted[:2] == [PRIMARY.split("/", 1)[1], CANDIDATES[1].split("/", 1)[1]], attempted
            print("loop and unknown finish triggered a verified free-model fallback")
            assert set(MCP.calls) == {"vincent_general_connection_probe"}
            assert not (repo / "databricks-invoked.txt").exists()
            assert global_path.read_text() == global_config
        except BaseException:
            log.seek(0)
            print(log.read()[-10000:].replace(password, "[fixture password redacted]"))
            print(json.dumps(logs(trace)[-10:], indent=2))
            for sid in sessions.values():
                try:
                    messages = call(f"/api/session/{sid}/message")
                    print(json.dumps(messages)[-5000:])
                except (URLError, TimeoutError):
                    pass
            raise
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                server.wait(timeout=10)


def logs(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line] if path.exists() else []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("opencode", type=Path)
    args = parser.parse_args()
    binary = args.opencode.absolute()
    assert subprocess.check_output([binary, "--version"], text=True).strip() == "opencode v2.6.7"
    with ThreadingHTTPServer(("127.0.0.1", 0), MCP) as mcp, tempfile.TemporaryDirectory() as scratch:
        worker = Thread(target=mcp.serve_forever, daemon=True)
        worker.start()
        try:
            run(binary, Path(scratch), f"http://127.0.0.1:{mcp.server_port}/mcp")
        finally:
            mcp.shutdown()


if __name__ == "__main__":
    main()
