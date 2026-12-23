import json

from vincent.agents.coding_loop import Workspace, run_agent


def call(name, **args):
    return {"choices": [{"message": {"content": "", "tool_calls": [{"id": "1", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}]}}], "usage": {"completion_tokens": 3}}


def make(tmp_path):
    (tmp_path / "a.py").write_text("def f():\n    return 1\n")
    (tmp_path / "test.py").write_text("from a import f\nassert f() == 2\n")
    return Workspace(tmp_path)


def test_agent_fixes_the_bug_through_tools(tmp_path):
    ws = make(tmp_path)
    script = [call("run_tests"), call("write_file", path="a.py", content="def f():\n    return 2\n"), call("run_tests"),
              {"choices": [{"message": {"content": "fixed"}}], "usage": {"completion_tokens": 1}}]
    seen = []

    def send(url, payload):
        seen.append(payload["messages"][-1])
        return script.pop(0)

    r = run_agent("http://unused", "fix it", ws, send=send)
    assert r == {"steps": 4, "tool_calls": 3, "completion_tokens": 10}
    assert seen[1]["content"].startswith("FAILED") and seen[3]["content"].startswith("PASSED")


def test_workspace_blocks_escape_and_test_edits(tmp_path):
    ws = make(tmp_path)
    assert ws.call("read_file", {"path": "../x"}).startswith("error")
    assert ws.call("write_file", {"path": "test.py", "content": "pass"}).startswith("error")
    assert ws.call("write_file", {"path": "/etc/passwd", "content": "x"}).startswith("error")
    assert ws.call("shell", {}).startswith("error")
    assert "a.py" in ws.call("list_files", {})


def test_step_limit(tmp_path):
    r = run_agent("http://unused", "loop", make(tmp_path), max_steps=3, send=lambda u, p: call("list_files"))
    assert r["steps"] == 3 and r["tool_calls"] == 3
