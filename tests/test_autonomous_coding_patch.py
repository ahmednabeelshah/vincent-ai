from vincent.autonomous_coding.context import retrieve_context
from vincent.autonomous_coding.patch_engine import _prompt

def test_context_retrieval_prioritizes_edit_target_and_imported_dependency(tmp_path):
    (tmp_path/"pkg").mkdir()
    (tmp_path/"pkg"/"__init__.py").write_text("from .maths import add\n")
    (tmp_path/"pkg"/"maths.py").write_text("def add(a, b): return a + b\n")
    (tmp_path/"unrelated.py").write_text("def unrelated_zebra(): pass\n")
    result=retrieve_context(tmp_path,"fix add arithmetic",["pkg/__init__.py"])
    paths=[p for p,_ in result]
    assert "pkg/__init__.py" in paths and "pkg/maths.py" in paths
    assert "unrelated.py" not in paths

def test_repair_prompt_retains_objective_context_previous_diff_and_failure():
    prompt=_prompt("Implement safe_divide",[("pkg/math.py","def safe_divide(): pass")],
                   "diff --git a/pkg/math.py","ZeroDivisionError: division by zero","previous verified task")
    assert "ORIGINAL OBJECTIVE" in prompt and "Implement safe_divide" in prompt
    assert "PREVIOUS CHANGES" in prompt and "diff --git" in prompt
    assert "ZeroDivisionError" in prompt and "RELEVANT REPOSITORY CONTEXT" in prompt
    assert "VERIFIED TASK HISTORY" in prompt


def test_direct_patch_engine_corrects_test_failure_with_full_context(tmp_path, monkeypatch):
    import subprocess
    import sys
    from vincent.autonomous_coding.engine import CodingConfig
    from vincent.autonomous_coding.memory import ProjectMemory
    from vincent.autonomous_coding import patch_engine

    (tmp_path/"src").mkdir()
    (tmp_path/"tests").mkdir()
    (tmp_path/"src"/"calc.py").write_text("def add(a, b):\n    return a - b\n")
    (tmp_path/"tests"/"test_calc.py").write_text("from src.calc import add\ndef test_add():\n    assert add(2, 3) == 5\n")
    subprocess.run(["git","init","-b","research"],cwd=tmp_path,check=True,capture_output=True)
    subprocess.run(["git","config","user.name","test"],cwd=tmp_path,check=True)
    subprocess.run(["git","config","user.email","test@example.com"],cwd=tmp_path,check=True)
    subprocess.run(["git","add","-A"],cwd=tmp_path,check=True)
    subprocess.run(["git","commit","-m","fixture"],cwd=tmp_path,check=True,capture_output=True)
    patches=[
      "--- a/src/calc.py\n+++ b/src/calc.py\n@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return a\n",
      "--- a/src/calc.py\n+++ b/src/calc.py\n@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return a + b\n",
    ]
    prompts=[]
    def fake_generate(base, model, prompt, timeout, provider="ollama"):
        prompts.append(prompt)
        return patches.pop(0)
    monkeypatch.setattr(patch_engine,"_generate",fake_generate)
    cfg=CodingConfig(model="qwen2.5-coder:3b",test_command=(sys.executable,"-m","pytest","-q"),
                     editable_files=("src/calc.py",),max_repair_cycles=1,
                     total_timeout_seconds=60,per_model_timeout_seconds=30,keep_worktree=False)
    result=patch_engine.StructuredPatchEngine(cfg,ProjectMemory(tmp_path.parent/"patch-engine-memory.sqlite3")).run(
        tmp_path,"Fix add so it returns the sum of both arguments")
    assert result.ok, result.error
    assert result.test_runs==2
    assert len(prompts)==2
    assert "ORIGINAL OBJECTIVE" in prompts[1]
    assert "Fix add so it returns the sum" in prompts[1]
    assert "PREVIOUS CHANGES" in prompts[1]
    assert "ACTUAL INDEPENDENT TEST FAILURE" in prompts[1]
    assert "assert 2 == 5" in prompts[1]


def test_pocketpal_provider_uses_local_openai_compatible_endpoint(monkeypatch):
    import json
    from vincent.autonomous_coding.patch_engine import _generate
    captured={}
    class Response:
        def __enter__(self): return self
        def __exit__(self,*args): return False
        def read(self):
            return json.dumps({"choices":[{"message":{"content":json.dumps({"patch":"--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n"})}}]}).encode()
    def fake_urlopen(request,timeout):
        captured["url"]=request.full_url
        captured["headers"]=dict(request.header_items())
        captured["payload"]=json.loads(request.data)
        return Response()
    monkeypatch.setattr("urllib.request.urlopen",fake_urlopen)
    monkeypatch.setenv("POCKETPAL_API_KEY","local-test-key")
    patch=_generate("http://192.168.1.20:12345","loaded-model","generate patch",20,"pocketpal")
    assert patch.startswith("--- a/x.py")
    assert captured["url"]=="http://192.168.1.20:12345/v1/chat/completions"
    assert captured["payload"]["model"]=="loaded-model"
    assert captured["headers"]["Authorization"]=="Bearer local-test-key"
