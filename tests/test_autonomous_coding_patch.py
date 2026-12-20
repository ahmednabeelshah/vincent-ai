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
