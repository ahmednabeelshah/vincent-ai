"""Controlled model/editor screen. No write token, arbitrary model tool execution,
production access, hidden test edits, private assets or cloud inference."""
from __future__ import annotations
import json
import hashlib
import os
import resource
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import urllib.error
from experiments.frontier_cpu.contracts import ContractError, response_schema, validate_response, unique_object
from pathlib import Path
from experiments.autonomous_coder.campaign.preflight import ROOT, capacity, manifest, admit
from experiments.autonomous_coder.campaign.tasks import TASKS
from experiments.autonomous_coder.run_benchmark import make_repo, wait_server
from vincent.autonomous_coding.engine import CodingConfig, CodingEngine
from vincent.autonomous_coding.diagnostics import _process_diagnostic
from vincent.autonomous_coding.memory import ProjectMemory
from vincent.autonomous_coding import budgeted_ollama as relay

BASE = "http://127.0.0.1:11434"
TURN = 155
TOTAL = 335
READ_CONTEXT_BYTES = 1024  # retrieve_aider_context contract: 1024..16000
SMOKE_TASK = dict(name="adapter_smoke", files={"limits.py":"def clamp_nonnegative(value):\n    return value\n"}, prompt="Fix clamp_nonnegative: return 0 for negative values; otherwise return value unchanged.", verify="from limits import clamp_nonnegative\nassert clamp_nonnegative(-4)==0\nassert clamp_nonnegative(0)==0\nassert clamp_nonnegative(5)==5\n")
METRICS = ("prompt_eval_count","eval_count","prompt_eval_duration","eval_duration","load_duration","total_duration")

def api(endpoint, payload=None, timeout=15):
    req = urllib.request.Request(BASE+endpoint, data=json.dumps(payload).encode() if payload is not None else None,
                                 headers={"Content-Type":"application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as r:
        return json.loads(r.read())

def clean_env(root):
    return {"PATH": os.environ["PATH"], "HOME": str(root), "PYTHONPATH": str(root),
            "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "", "OLLAMA_NO_CLOUD":"1",
            "LANG":"C.UTF-8", "GIT_CONFIG_NOSYSTEM":"1", "GIT_CONFIG_GLOBAL":"/dev/null"}

def run(args, cwd, timeout=15, env=None):
    return subprocess.run(args, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)

def check(repo, checkfile):
    # Independent verifier lives outside candidate repo, import candidate code only.
    return run([sys.executable, "-c", "import sys,runpy;sys.path.insert(0,'.');runpy.run_path(sys.argv[1])", str(checkfile)],
               repo, env=clean_env(repo))

def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2)+"\n")
    tmp.replace(path)

def stats(events):
    count = sum(int(x.get("eval_count", 0)) for x in events)
    seconds = sum(int(x.get("eval_duration", 0)) for x in events)/1e9
    return {"generated_tokens":count, "decode_seconds":seconds, "decode_tokens_per_second":count/seconds if seconds else None}

def whole_file(repo, task, checkfile, model, *, inject_failed_candidate=False):
    """Strict structured replacement tool. No unified diff parsing, no shell tools."""
    turns, tests = [], 0
    feedback = ""
    allowed = set(task["files"])
    schema = response_schema(sorted(allowed))
    schema["properties"]["files"]["required"] = sorted(allowed)  # exact tiny-file schema
    original = {p:(repo/p).read_bytes() for p in allowed}
    result = {"passed":False, "test_runs":0, "attempts":0, "requests":turns}
    deadline = time.monotonic()+TOTAL
    for attempt in range(2):
        attempt_started=time.monotonic()
        result["attempts"] += 1
        prompt = ("You are editing an isolated Python repository. Return a JSON object with key files mapping "
                  "every allowed relative path to its entire new UTF-8 source (include unchanged files verbatim). No shell or other paths. "
                  "Preserve unrelated behavior.\nObjective: "+task["prompt"]+"\n"
                  +"Current files: "+json.dumps({p:(repo/p).read_text() for p in sorted(allowed)})
                  +"\nIndependent verifier feedback: "+feedback)
        try:
            if inject_failed_candidate and attempt == 0:
                # Smoke-only controlled negative candidate; no inference credited for this turn.
                # It changes the source but fails the independent assertion.
                data = {"message":{"content":json.dumps({"files":{"limits.py":"def clamp_nonnegative(value):\n    return value + 1\n"}})}}
                result["injected_failure_candidate"]=True
            else:
                data = api("/api/chat", {"model":model,"messages":[{"role":"user","content":prompt}],
                    "stream":False,"format":schema,"options":{"temperature":0,"num_ctx":4096,"num_predict":600,"num_gpu":0},
                    "keep_alive":"5m"}, min(TURN,max(1,deadline-time.monotonic())))
                turns.append({k:data[k] for k in METRICS if isinstance(data.get(k),(int,float))})
            replacements=validate_response(data,repo,sorted(allowed))
            if set(replacements)!=allowed:
                raise ContractError("missing_allowed_file")
            for p,src in replacements.items():
                (repo/p).write_text(src.rstrip()+"\n")
            changed={p for p in allowed if (repo/p).read_bytes()!=original[p]}
            if not changed:
                feedback="No implementation change accepted."
                continue
            tests+=1
            verified=check(repo,checkfile)
            whitespace=run(["git","diff","--check"],repo)
            result.setdefault("diagnostics",[]).extend([
                _process_diagnostic("independent_tests",attempt,time.monotonic()-attempt_started,
                    status="passed" if verified.returncode==0 else "failed",
                    stdout=verified.stdout,stderr=verified.stderr,returncode=verified.returncode,timeout=None),
                _process_diagnostic("diff_check",attempt,time.monotonic()-deadline+TOTAL,
                    status="passed" if whitespace.returncode==0 else "failed",
                    stdout=whitespace.stdout,stderr=whitespace.stderr,returncode=whitespace.returncode,timeout=None),
            ])
            paths=run(["git","status","--porcelain","--untracked-files=all"],repo)
            # Disallow side effects, additions and unapproved paths.
            modified={x[3:] for x in paths.stdout.splitlines() if x.startswith(" M ")}
            if any(not x.startswith(" M ") for x in paths.stdout.splitlines()) or modified!=changed:
                result["failure"]="scope_violation"; break
            if verified.returncode==0 and whitespace.returncode==0:
                if run(["git","add","--",*sorted(changed)],repo).returncode or run(["git","commit","-m","Verified fixture change"],repo).returncode:
                    result["failure"]="commit_failed"; break
                if check(repo,checkfile).returncode:
                    result["failure"]="post_commit_verification_failed"; break
                result.pop("failure",None)
                result.update(passed=True,changed_files=sorted(changed), commit=run(["git","rev-parse","HEAD"],repo).stdout.strip()); break
            # Feedback includes only the independent assertion category, not model text or private information.
            feedback="Independent tests failed; re-check the complete objective and edge cases."
            if verified.stderr:
                last=verified.stderr.strip().splitlines()[-1]
                if last.startswith(("AssertionError","TypeError","ValueError","ImportError","NameError")):
                    feedback+=" "+last.split(":")[0]
            result["failure"]="independent_test_failure"
            result["failure_category"]="independent_test_failure"
            result["failed_independent_tests"]=result.get("failed_independent_tests",0)+1
        except ContractError as e:
            result["failure"]="response_contract:"+str(e)
            result.setdefault("contract_failures",[]).append(str(e))
            feedback="Previous response rejected: "+str(e)+". Return the exact files schema and complete source."
        except Exception as e:
            result["failure"]=type(e).__name__
            if isinstance(e,urllib.error.HTTPError): result["http_status"]=e.code
            feedback="Previous request failed. Retry only within the same bounded task."
            if isinstance(e,(TimeoutError, OSError)):
                break
        if time.monotonic()>=deadline-15:
            break
    result["test_runs"]=tests
    result.update(stats(turns))
    return result

def tool_probe(model):
    """Test native calls separately from the portable, constrained tool protocol."""
    args_schema={"type":"object","properties":{"task_id":{"type":"string","enum":["receipt-17"]}},
                 "required":["task_id"],"additionalProperties":False}
    tools=[{"type":"function","function":{"name":"lookup_status","description":"Read a synthetic task status by ID","parameters":args_schema}}]
    result={"passed":False,"native_passed":False,"structured_passed":False,"requests":[]}
    start=time.monotonic()
    prompt="Use lookup_status to look up task receipt-17. Do not invent the status."
    def execute(call,route):
        if not isinstance(call,dict) or set(call)!={"name","arguments"} or call.get("name")!="lookup_status" or call.get("arguments")!={"task_id":"receipt-17"}:
            return False
        result.update(passed=True,route=route,tool_executed=True,verified_tool_result={"task_id":"receipt-17","status":"held"})
        result[route+"_passed"]=True
        return True
    try:
        data=api("/api/chat",{"model":model,"messages":[{"role":"user","content":prompt}],
                "tools":tools,"stream":False,"options":{"num_gpu":0,"num_ctx":4096,"num_predict":100,"temperature":0}},TURN)
        result["requests"].append({k:data[k] for k in METRICS if isinstance(data.get(k),(int,float))})
        calls=data.get("message",{}).get("tool_calls",[])
        if isinstance(calls,list) and len(calls)==1:
            execute(calls[0].get("function",{}),"native")
        if not result["native_passed"]: result["native_failure"]="incorrect_or_missing_native_tool_call"
    except urllib.error.HTTPError as e:
        result["native_failure"]="http_error"; result["native_http_status"]=e.code
    except Exception as e:
        result["native_failure"]=type(e).__name__
    # Portable fallback is an allowlisted tool call, not a claim of native tool capability.
    schema={"type":"object","required":["name","arguments"],"additionalProperties":False,
            "properties":{"name":{"type":"string","enum":["lookup_status"]},"arguments":args_schema}}
    try:
        data=api("/api/chat",{"model":model,"messages":[{"role":"user","content":prompt+" Return a JSON object with name and arguments."}],
              "format":schema,"stream":False,"options":{"num_gpu":0,"num_ctx":4096,"num_predict":100,"temperature":0}},TURN)
        result["requests"].append({k:data[k] for k in METRICS if isinstance(data.get(k),(int,float))})
        content=data.get("message",{}).get("content")
        if not isinstance(content,str): result["structured_failure"]="missing_content"
        elif not execute(json.loads(content,object_pairs_hook=unique_object),"structured"): result["structured_failure"]="invalid_tool_arguments"
    except urllib.error.HTTPError as e:
        result["structured_failure"]="http_error"; result["structured_http_status"]=e.code
    except Exception as e:
        result["structured_failure"]=type(e).__name__
    result.update(stats(result["requests"]),elapsed_seconds=round(time.monotonic()-start,3))
    return result

def sample(stop, peak):
    while not stop.wait(.5):
        try:
            text=Path("/proc/meminfo").read_text().splitlines()
            m={x.split(":")[0]:int(x.split()[1])*1024 for x in text if x.startswith(("MemTotal:","MemAvailable:"))}
            peak["peak_host_used_bytes"]=max(peak.get("peak_host_used_bytes",0),m["MemTotal"]-m["MemAvailable"])
            rss=0
            for p in Path("/proc").iterdir():
                if not p.name.isdecimal(): continue
                try:
                    status=(p/"status").read_text()
                    if status.splitlines()[0].split()[-1] not in {"ollama","ollama_llama_ser","ollama-runner"}: continue
                    rss+=next(int(x.split()[1])*1024 for x in status.splitlines() if x.startswith("VmRSS:"))
                except (OSError,StopIteration): pass
            peak["peak_ollama_sampled_rss_bytes"]=max(peak.get("peak_ollama_sampled_rss_bytes",0),rss)
        except (OSError,ValueError): pass

def main():
    model=os.environ["CAMPAIGN_MODEL"]; digest=os.environ["CAMPAIGN_DIGEST"]
    smoke=os.environ.get("CAMPAIGN_SMOKE")=="1"
    ROOT.mkdir(parents=True,exist_ok=True); path=ROOT/"result.json"
    report={"schema_version":1,"status":"started","model":model,"expected_digest":digest,
            "run_id":os.environ["GITHUB_RUN_ID"],"head_sha":os.environ["GITHUB_SHA"],"tasks":[],
            "paid_compute_usd":0,"gpu_used":False,"turn_timeout_seconds":TURN,"task_timeout_seconds":TOTAL,"smoke":smoke,"adapter_contract_version":2}
    save(path,report)
    started=time.monotonic()
    stop=threading.Event(); peak={}
    thread=threading.Thread(target=sample,args=(stop,peak),daemon=True); thread.start()
    try:
        # Runtime's actual RLIMIT_AS was created by the existing reviewed launcher.
        server=json.loads(Path(os.environ["VINCENT_OLLAMA_ADMISSION_RECEIPT"]).read_text())
        actual=capacity(); actual["admission_ceiling_bytes"]=min(actual["admission_ceiling_bytes"],server["address_limit"])
        report["capacity_before_download"]=actual; report["runtime_admission"]=server
        meta=manifest(model); report["manifest"]=meta
        if meta["manifest_sha256"]!=digest or not admit(meta,actual):
            report["status"]="HOLD_CAPACITY_OR_DIGEST"; return
        wait_server()
        # Pull once after admission; no repeated failed downloads.
        pull=run(["ollama","pull",model],Path.cwd(),timeout=420)
        if pull.returncode:
            report["status"]="pull_failed"; return
        tags=api("/api/tags").get("models",[])
        actual_tag=next((x for x in tags if x.get("digest")==digest),None)
        if not actual_tag:
            report["status"]="HOLD_DIGEST_MISMATCH"; return
        report["actual_digest"]=digest; report["ollama_version"]=api("/api/version").get("version")
        show=api("/api/show",{"model":model})
        report["model_details"]={k:v for k,v in show.get("details",{}).items() if k in {"family","parameter_size","quantization_level","format"}}
        relay.MODEL=model
        with tempfile.TemporaryDirectory(prefix="vincent-campaign-") as t:
            root=Path(t)
            for task in ([SMOKE_TASK] if smoke else TASKS):
                pair={"name":task["name"],"routes":{}}
                report["tasks"].append(pair)
                verifier=root/(task["name"]+"_verify.py"); verifier.write_text(task["verify"]); verifier.chmod(0o444)
                verifier_digest=hashlib.sha256(verifier.read_bytes()).hexdigest()
                trees=[]
                for route in ("aider","structured_file"):
                    parent=root/(task["name"]+"-"+route); parent.mkdir()
                    fixture={"name":"fixture","files":task["files"]}
                    repo=make_repo(parent,fixture)
                    trees.append(run(["git","rev-parse","HEAD^{tree}"],repo).stdout.strip())
                    failed=check(repo,verifier)
                    result={"passed":False,"baseline_fails":failed.returncode!=0}
                    if failed.returncode==0:
                        result["failure"]="baseline_unexpectedly_passed"
                    else:
                        start=time.monotonic()
                        try:
                            if route=="aider":
                                events=[]
                                with relay.budgeted_ollama(events,deadline=start+TOTAL,context_tokens=4096,output_tokens=600) as url:
                                    cfg=CodingConfig(model="ollama_chat/"+model,ollama_base_url=url,
                                        test_command=(sys.executable,"-c","import sys,runpy;sys.path.insert(0,'.');runpy.run_path(sys.argv[1])",str(verifier)),
                                        editable_files=tuple(task["files"]),max_repair_cycles=1,
                                        read_context_bytes=READ_CONTEXT_BYTES,total_timeout_seconds=TOTAL,per_model_timeout_seconds=TURN,keep_worktree=True)
                                    outcome=CodingEngine(cfg,ProjectMemory(parent/"memory.sqlite3")).run(repo,task["prompt"])
                                result.update(passed=outcome.ok,test_runs=outcome.test_runs,changed_files=[p for p in outcome.changed_files if p in task["files"]],
                                    commit=outcome.commit,verification=outcome.verification,requests=events,diagnostics=outcome.diagnostics,**stats(events))
                                if not outcome.ok: result["failure"]="aider_or_independent_verification_failed"
                                elif not any(x.get("eval_count",0)>0 for x in events): result.update(passed=False,failure="no_verified_inference")
                                elif check(Path(outcome.worktree),verifier).returncode:
                                    result.update(passed=False,failure="post_commit_verification_failed")
                                run(["git","worktree","remove","--force",outcome.worktree],repo,timeout=60)
                            else:
                                result.update(whole_file(repo,task,verifier,model,inject_failed_candidate=smoke))
                        except Exception as e: result["failure"]=type(e).__name__
                        result["elapsed_seconds"]=round(time.monotonic()-start,3)
                    if not verifier.exists() or hashlib.sha256(verifier.read_bytes()).hexdigest()!=verifier_digest:
                        result.update(passed=False,failure="verifier_integrity_violation")
                        pair["routes"][route]=result
                        save(path,report)
                        raise RuntimeError("verifier_integrity_violation")
                    pair["routes"][route]=result
                    save(path,report)
                pair["identical_initial_tree"]=len(set(trees))==1
            report["tool_calling"]=tool_probe(model)
        report["status"]="completed_fixture_screen_only"
        if smoke:
            routes=report["tasks"][0]["routes"]
            report["smoke_passed"]=bool(routes["aider"]["passed"] and routes["structured_file"]["passed"] and routes["structured_file"].get("failed_independent_tests",0)>=1 and routes["structured_file"].get("generated_tokens",0)>0 and report["tool_calling"].get("structured_passed") and report["tasks"][0]["identical_initial_tree"])
    except Exception as e:
        report["status"]="failed"; report["error_type"]=type(e).__name__
    finally:
        stop.set(); thread.join(timeout=2)
        report["elapsed_seconds"]=round(time.monotonic()-started,3)
        report["peak_ram"]=peak
        report["benchmark_process_peak_rss_bytes"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        report["passes"]={r:sum(t.get("identical_initial_tree",False) and t["routes"].get(r,{}).get("passed",False) for t in report["tasks"]) for r in ("aider","structured_file")}
        save(path,report)
        print(json.dumps({"model":model,"status":report["status"],"passes":report["passes"]}))
if __name__=="__main__":
    main()
