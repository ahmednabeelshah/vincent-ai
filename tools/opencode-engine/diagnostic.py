"""Inspect native v2.6.7 permission decisions without submitting an inference prompt."""
import base64
import json
import secrets
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from vincent_profile import ROLES


def diagnose(binary, workspace, env, branch, scratch):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    password = secrets.token_urlsafe(32)
    auth = base64.b64encode(f"opencode:{password}".encode()).decode()

    def request(path, data=None, method=None):
        with urlopen(Request(f"http://127.0.0.1:{port}" + path,
                             data=None if data is None else json.dumps(data).encode(),
                             headers={"Authorization": f"Basic {auth}", "Content-Type": "application/json"},
                             method=method), timeout=4) as response:
            raw = response.read()
        return json.loads(raw) if raw else {}

    # Use a private data/state store for the diagnostic sessions. The owner's
    # global config stays visible, and no inference or MCP tool is requested.
    child_env = env | {"OPENCODE_PASSWORD": password, "XDG_DATA_HOME": str(scratch / "diagnostic-data"),
                       "XDG_STATE_HOME": str(scratch / "diagnostic-state")}
    server = subprocess.Popen([binary, "serve", "--hostname", "127.0.0.1", "--port", str(port)],
                              cwd=workspace, env=child_env, stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 20
        while True:
            try:
                request("/api/session")
                break
            except URLError:
                if server.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("OpenCode permission diagnostic could not start") from None
                time.sleep(0.15)
        # Session creation is asynchronous with respect to the per-location
        # agent registry. Wait for the managed agents before probing decisions.
        endpoint = "/api/agent?" + urlencode({"directory": str(workspace)})
        expected_agents = {f"vincent-{role}" for role in ROLES}
        deadline = time.monotonic() + 15
        while True:
            agents = request(endpoint)["data"]
            if expected_agents <= {agent["id"] for agent in agents}:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("Managed Vincent agents did not load")
            time.sleep(0.15)
        matrix = {}
        for role in ROLES:
            name = f"vincent-{role}"
            session = request("/api/session", {"agent": name, "location": {"directory": str(workspace)}})["data"]["id"]
            endpoint = f"/api/session/{session}/permission"
            cases = {"shell_pwd": ("shell", "pwd", "ask"),
                     "shell_git_status": ("shell", "git status --short", "ask"),
                     "github_auth_status": ("shell", "gh auth status", "ask"),
                     "github_show_token": ("shell", "gh auth status --show-token", "deny"),
                     "github_repo_read": ("shell", "gh repo view ahmednabeelshah/vincent-ai", "ask"),
                     "github_cross_repo": ("shell", "gh issue view 19 --repo example/other", "deny"),
                     "github_ci_watch": ("shell", "gh run watch 1", "ask"),
                     "github_merge": ("shell", "gh pr merge 1", "deny"),
                     "research_stage": ("shell", "vincent-git add src.py",
                                        "ask" if role == "code" and branch.startswith("research/") else "deny"),
                     "research_commit": ("shell", 'vincent-git commit "Review patch"',
                                         "ask" if role == "code" and branch.startswith("research/") else "deny"),
                     "research_push": ("shell", "vincent-git push",
                                       "ask" if role == "code" and branch.startswith("research/") else "deny"),
                     "direct_main_push": ("shell", "git push origin HEAD:main", "deny"),
                     "shell_databricks": ("shell", "databricks jobs run-now 1", "deny"),
                     "selected_directory": ("external_directory", str(workspace / "*"), "ask"),
                     "outside_directory": ("external_directory", "/*", "deny"),
                     "workspace_edit": ("edit", "diagnostic-edit.py",
                                        "ask" if branch.startswith("research/") and role in {"code", "debug"} else "deny"),
                     "mcp_probe": ("vincent_vincent_general_connection_probe", "*", "allow"),
                     "mcp_execute": ("vincent_vincent_general_execute_job", "*", "deny")}
            checks = {}
            for check, (action, resource, expected) in cases.items():
                result = request(endpoint, {"agent": name, "action": action, "resources": [resource]})["data"]
                checks[check] = {"effect": result["effect"], "expected": expected}
                if result["effect"] == "ask":
                    request(f"{endpoint}/{result['id']}/reply", {"decision": "reject"})
            matrix[name] = checks
        success = all(check["effect"] == check["expected"] for row in matrix.values() for check in row.values())
        print(json.dumps({"runtime": "OpenCode v2.6.7", "binary": binary, "workspace": str(workspace), "branch": branch,
                          "permission_checks": matrix, "passed": success, "model_calls": 0}, indent=2))
        return 0 if success else 1
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
