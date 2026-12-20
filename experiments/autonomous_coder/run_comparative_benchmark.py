"""Paired Aider versus direct-patch benchmark on identical task fixtures."""
from __future__ import annotations
import json, os, platform, sys, tempfile, time, subprocess
from pathlib import Path
from experiments.autonomous_coder.run_benchmark import TASKS, make_repo, generation_probe, api, wait_server
from vincent.autonomous_coding.engine import CodingConfig, CodingEngine
from vincent.autonomous_coding.patch_engine import StructuredPatchEngine
from vincent.autonomous_coding.memory import ProjectMemory

BASE=os.environ.get("OLLAMA_API_BASE","http://127.0.0.1:11434")
CANDIDATES=["qwen2.5-coder:3b","qwen2.5-coder:7b"]

def failure_stage(outcome, route):
    error=(outcome.error or "")
    if outcome.ok: return "verified_pass"
    if "Structured output parsing failure" in error: return "model_output_format"
    if "Unified-diff parsing/application failure" in error or "Structured patch rejected" in error: return "patch_parser_or_apply"
    if "Tests failed" in error or "test command" in error.lower(): return "independent_test_failure"
    if "Aider failed" in error: return "aider_adapter_or_model_call"
    if "without changing" in error or "did not change" in error: return "no_edit"
    if "allowlist" in error or "Protected" in error or "Sensitive" in error: return "safety_guard"
    return "other_harness_or_runtime_failure"

def main():
    wait_server()
    report={"schema_version":1,"ollama_version":api("/api/version").get("version"),
            "platform":platform.platform(),"cpu_count":os.cpu_count(),"gpu_used":False,
            "paired_rule":"same task content, editable paths, model tag and independent pytest command; separate clean fixture clones",
            "candidates":[]}
    with tempfile.TemporaryDirectory(prefix="vincent-paired-") as tmp:
        root=Path(tmp)
        for model in CANDIDATES:
            item={"model":model,"tasks":[],"error":None}
            try:
                subprocess.run(["ollama","pull",model],check=True,timeout=240,capture_output=True,text=True)
                tag=next((x for x in api("/api/tags").get("models",[]) if x.get("name")==model),{})
                item["digest"]=tag.get("digest")
                item["size_bytes"]=tag.get("size")
                item["generation_probe"]=generation_probe(model)
                for task in TASKS:
                    pair={"name":task["name"],"routes":{}}
                    tree_ids=[]
                    for route in ("aider","structured_patch"):
                        parent=root/(model.replace(":","-")+"-"+task["name"]+"-"+route)
                        parent.mkdir()
                        fixture=dict(task); fixture["name"]="fixture"
                        repo=make_repo(parent,fixture)
                        tree=subprocess.run(["git","rev-parse","HEAD^{tree}"],cwd=repo,text=True,capture_output=True,check=True).stdout.strip()
                        tree_ids.append(tree)
                        cfg=CodingConfig(model="ollama_chat/"+model,ollama_base_url=BASE,
                          test_command=(os.environ.get("VINCENT_TEST_PYTHON",sys.executable),"-m","pytest","-q"),
                          editable_files=tuple(task["editable_files"]),max_repair_cycles=2,
                          total_timeout_seconds=150,per_model_timeout_seconds=120,keep_worktree=False)
                        memory=ProjectMemory(parent/(route+"-memory.sqlite3"))
                        engine=CodingEngine(cfg,memory) if route=="aider" else StructuredPatchEngine(cfg,memory)
                        started=time.monotonic(); outcome=engine.run(repo,task["prompt"])
                        pair["routes"][route]={"passed":outcome.ok,"elapsed_seconds":round(time.monotonic()-started,2),
                          "test_runs":outcome.test_runs,"changed_files":outcome.changed_files,
                          "verification":outcome.verification,"failure_stage":failure_stage(outcome,route),"error":outcome.error}
                    pair["identical_initial_tree"]=len(set(tree_ids))==1
                    item["tasks"].append(pair)
            except Exception as exc:
                item["error"]=f"{type(exc).__name__}: {str(exc)[:1000]}"
            item["aider_passes"]=sum(t["routes"].get("aider",{}).get("passed",False) for t in item["tasks"])
            item["patch_passes"]=sum(t["routes"].get("structured_patch",{}).get("passed",False) for t in item["tasks"])
            item["paired_tasks"]=sum(t.get("identical_initial_tree",False) for t in item["tasks"])
            report["candidates"].append(item)
    out=Path("artifacts"); out.mkdir(exist_ok=True)
    (out/"autonomous-coder-comparative.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))
    return 0 if any(x["aider_passes"] or x["patch_passes"] for x in report["candidates"]) else 2

if __name__=="__main__": raise SystemExit(main())
