"""Fail-closed Claude Code routine trigger for Vincent research batches."""
from __future__ import annotations
import argparse, json, os, re, subprocess, time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

SCHEMA=1
COOLDOWN_SECONDS=300
MAX_RETRY_AFTER_SECONDS=30
API_VERSION="2026-10-21"
TEST_FILE=".github/claude-routine-test.json"
STATE_NAME="CLAUDE_TRIGGER_STATE.json"
KEY_RE=re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
SESSION_RE=re.compile(r"^session_[A-Za-z0-9_-]+$")
ROUTINE_PATH_RE=re.compile(r"^/v1/claude_code/routines/trig_[A-Za-z0-9_-]+/fire$")

def read_json(path: Path, default=None):
    if not path.is_file() or path.is_symlink(): return default
    if path.stat().st_size > 2_000_000: raise ValueError("JSON file exceeds limit")
    return json.loads(path.read_text(encoding="utf-8"))

def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(value,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    tmp.replace(path)

def load_state(path: Path):
    state=read_json(path,{"schema":SCHEMA,"last_success_at":0,"entries":{}})
    if not isinstance(state,dict) or state.get("schema")!=SCHEMA or not isinstance(state.get("entries"),dict) or not isinstance(state.get("last_success_at",0),(int,float)):
        raise ValueError("invalid Claude trigger state; refusing to fire")
    return state

def changed_paths(event_path: Path):
    event=read_json(event_path,{})
    paths=set()
    if not isinstance(event,dict): return paths
    commits=event.get("commits",[]) or []
    if isinstance(commits,list):
        commits=[*commits,event.get("head_commit")]
    for commit in commits:
        if not isinstance(commit,dict): continue
        for field in ("added","modified"):
            paths.update(x for x in (commit.get(field,[]) or []) if isinstance(x,str))
    # GitHub push payloads delivered by some API-created commits omit the file list.
    # Checkout fetch-depth=2 makes the current commit's tree diff authoritative.
    if not paths and os.environ.get("GITHUB_SHA"):
        try:
            out=subprocess.check_output(
                ["git","diff-tree","--no-commit-id","--name-only","-r",os.environ["GITHUB_SHA"]],
                text=True,stderr=subprocess.DEVNULL)
            paths.update(x for x in out.splitlines() if x)
        except (OSError,subprocess.CalledProcessError):
            pass
    return paths

def batch_context(root: Path, changed: set[str]):
    if not any(p.startswith("research/controller/results/") and p.endswith(".json") for p in changed): return None
    state=read_json(root/"STATE.json")
    if not isinstance(state,dict): raise ValueError("controller STATE.json missing")
    latest=state.get("latest")
    if not isinstance(latest,str) or not re.fullmatch(r"[0-9]+_[0-9]+",latest): raise ValueError("invalid batch/run key")
    result=read_json(root/"results"/(latest+".json"))
    if not isinstance(result,dict): raise ValueError("latest result JSON missing")
    attention,remaining=state.get("attention"),state.get("work_remaining")
    if attention not in (0,1,False,True) or remaining not in (0,1,None,False,True): raise ValueError("invalid controller flags")
    kind="intervention_required" if bool(attention) else "batch_completed"
    active=read_json(root/"ACTIVE_RUN.json",{}) or {}
    monitor_note=""
    if active.get("schema")==2 and active.get("monitor_future_runs") is True:
        monitor_note=(f"\nFuture-run monitoring is automatic for task key {active.get('task_key')} on source branch "
                      f"{active.get('source_branch')}. The gateway creates a new job for each batch, so do not expect "
                      "the previous job. After submitting, record `submitted RUN_ID --job-id JOB_ID` in the submission "
                      "ledger: the watcher binds the run from it, so do not edit ACTIVE_RUN.json.")
    text=(f"Vincent Databricks research controller event: {kind}.\nBatch/run key: {latest}\n"
          f"Batch: {latest.split('_',1)[0]}\nDatabricks run ID: {latest.split('_',1)[1]}\n"
          f"attention={int(bool(attention))}; work_remaining={remaining}\n"
          f"Result: research/controller/results/{latest}.json\n"
          "Read main-branch AGENTS.md and HANDOFF.md for current global constraints. "
          "Then use the existing research branch research/cpu-bridge-folding-20261223 (do not merge it) "
          "and read that branch's HANDOFF.md, docs/research_intelligence/RESEARCH_CONTROLLER.md and exact controller sources. "
          "Independently validate this exact result, update the research registry and handoff on that research branch. "
          "Prepare/submit the next registered batch only when work_remaining=1, attention=0, exact source review "
          "and owner-push CI pass, Databricks CPU PREPARE is READY, and the exact submission remains authorized. "
          "Never resubmit this run, bypass a gate, mutate the parent checkpoint, use GPU/paid compute or invent results. "
          "If attention=1 or evidence is missing, diagnose and stop for owner action. Preserve the separate 15-minute frontier system."
          + monitor_note)
    return {"key":"batch:"+latest,"kind":kind,"text":text}

def test_context(changed: set[str], test_file: Path):
    if TEST_FILE not in changed or not test_file.is_file() or test_file.is_symlink(): return None
    obj=read_json(test_file)
    if not isinstance(obj,dict) or not isinstance(obj.get("test_id"),str) or not KEY_RE.fullmatch(obj["test_id"]):
        raise ValueError("invalid Claude routine test marker")
    test_id=obj["test_id"]
    text=("CONTROLLED END-TO-END ROUTINE TEST ONLY. Test ID: "+test_id+". Read AGENTS.md, HANDOFF.md and "
          "docs/research_intelligence/RESEARCH_CONTROLLER.md on this branch. Do not edit/commit files, submit/cancel "
          "Databricks jobs, alter the registry/checkpoints, or start another routine. After actually reading all three, "
          "post exactly one comment to GitHub issue #19 containing marker CLAUDE_ROUTINE_E2E_TEST_"+test_id+
          " and state whether all three reads succeeded. If unable to comment, report the blocker in the session.")
    return {"key":"test:"+test_id,"kind":"controlled_test","text":text}

def prepare(root: Path,event_path: Path,test_file: Path,now=None):
    now=time.time() if now is None else float(now)
    changed=changed_paths(event_path)
    context=test_context(changed,test_file) or batch_context(root,changed)
    if context is None: return {"status":"SKIP","reason":"no relevant result or test marker changed","changed_paths":sorted(changed)}
    state_path=root/STATE_NAME
    state=load_state(state_path)
    key=context["key"]
    existing=state["entries"].get(key)
    if existing and existing.get("status") in ("dispatching","fired","unknown","failed_http","reconciled","reconciled_not_fired"):
        return {"status":"SKIP","reason":"event already reserved or consumed","key":key}
    for other,entry in state["entries"].items():
        if other!=key and isinstance(entry,dict) and entry.get("status") in ("dispatching","unknown"):
            return {"status":"SKIP","reason":"another event has ambiguous in-flight state","key":key}
    last=float(state.get("last_success_at",0))
    if last and now-last<COOLDOWN_SECONDS:
        state["entries"][key]={**context,"status":"deferred","deferred_at":now,
            "cooldown_remaining":max(0,int(COOLDOWN_SECONDS-(now-last)))}
        write_json(state_path,state)
        return {"status":"DEFERRED","reason":"cooldown active","key":key}
    state["entries"][key]={**context,"status":"dispatching","reserved_at":now,
        "github_run_id":str(os.environ.get("GITHUB_RUN_ID","local")),
        "github_run_attempt":str(os.environ.get("GITHUB_RUN_ATTEMPT","1"))}
    write_json(state_path,state)
    return {"status":"RESERVED","key":key,"kind":context["kind"]}

def validate_endpoint(url):
    p=urlsplit(url)
    if p.scheme!="https" or p.hostname!="api.anthropic.com" or p.username or p.password or p.query or p.fragment or not ROUTINE_PATH_RE.fullmatch(p.path):
        raise ValueError("CLAUDE_ROUTINE_URL is not an official Claude routine-fire URL")

def fire_once(url,token,text):
    req=Request(url,data=json.dumps({"text":text},ensure_ascii=False).encode(),method="POST",
        headers={"Authorization":"Bearer "+token,"anthropic-version":API_VERSION,"Content-Type":"application/json",
                 "Accept":"application/json","User-Agent":"vincent-databricks-research-controller/1"})
    with urlopen(req,timeout=30) as response:
        raw=response.read(65537)
        if len(raw)>65536: raise ValueError("routine response too large")
        return response.status,raw

def dispatch(root: Path,key: str,now=None):
    now=time.time() if now is None else float(now)
    path=root/STATE_NAME
    state=load_state(path)
    entry=state["entries"].get(key)
    if not isinstance(entry,dict) or entry.get("status")!="dispatching" or entry.get("github_run_id")!=str(os.environ.get("GITHUB_RUN_ID","local")) or entry.get("github_run_attempt","1")!=str(os.environ.get("GITHUB_RUN_ATTEMPT","1")):
        return {"status":"SKIP","reason":"no matching durable reservation","key":key}
    try:
        url,token=os.environ.get("CLAUDE_ROUTINE_URL",""),os.environ.get("CLAUDE_ROUTINE_TOKEN","")
        validate_endpoint(url)
        if not token: raise ValueError("CLAUDE_ROUTINE_TOKEN is missing")
        text=entry.get("text")
        if not isinstance(text,str) or not text or len(text)>65536: raise ValueError("invalid routine context")
        try:
            status,raw=fire_once(url,token,text)
        except HTTPError as exc:
            if exc.code==429:
                retry=exc.headers.get("Retry-After","")
                if retry.isdigit() and int(retry)<=MAX_RETRY_AFTER_SECONDS:
                    time.sleep(int(retry))
                    status,raw=fire_once(url,token,text) # one retry only after explicit rate-limit rejection
                else:
                    entry.update(status="failed_http",http_status=429,finished_at=now); write_json(path,state)
                    return {"status":"FAILED","reason":"rate limited; retry window not eligible"}
            else:
                entry.update(status="failed_http",http_status=exc.code,finished_at=now); write_json(path,state)
                return {"status":"FAILED","reason":"HTTP "+str(exc.code)}
        payload=json.loads(raw.decode())
        sid=payload.get("claude_code_session_id") if isinstance(payload,dict) else None
        surl=payload.get("claude_code_session_url") if isinstance(payload,dict) else None
        if status!=200 or not isinstance(payload,dict) or payload.get("type")!="routine_fire" or not isinstance(sid,str) or not SESSION_RE.fullmatch(sid) or not isinstance(surl,str) or not surl.startswith("https://claude.ai/code/"+sid):
            entry.update(status="unknown",finished_at=now,http_status=status); write_json(path,state)
            return {"status":"UNKNOWN","reason":"response did not prove routine session creation"}
        entry.update(status="fired",fired_at=now,session_id=sid,session_url=surl)
        state["last_success_at"]=now
        write_json(path,state)
        return {"status":"FIRED","session_id":sid,"session_url":surl,"key":key}
    except (URLError,TimeoutError,OSError) as exc:
        entry.update(status="unknown",finished_at=now,error_type=type(exc).__name__); write_json(path,state)
        return {"status":"UNKNOWN","reason":"transport outcome ambiguous; no retry"}
    except Exception as exc:
        entry.update(status="unknown",finished_at=now,error_type=type(exc).__name__); write_json(path,state)
        return {"status":"UNKNOWN","reason":"validation/response error; no retry"}

def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("prepare"); p.add_argument("--root",default="research/controller")
    p.add_argument("--event-file",default=os.environ.get("GITHUB_EVENT_PATH","")); p.add_argument("--test-file",default=TEST_FILE)
    d=sub.add_parser("dispatch"); d.add_argument("--root",default="research/controller"); d.add_argument("--key",required=True)
    args=parser.parse_args()
    try:
        if args.command=="prepare":
            if not args.event_file: raise ValueError("missing GitHub event payload")
            result=prepare(Path(args.root),Path(args.event_file),Path(args.test_file))
        else: result=dispatch(Path(args.root),args.key)
        print(json.dumps(result,sort_keys=True))
        if result["status"] in ("FAILED","UNKNOWN"): raise SystemExit(1)
    except SystemExit: raise
    except Exception as exc:
        print(json.dumps({"status":"ERROR","reason":type(exc).__name__+": "+str(exc)})); raise SystemExit(1)

if __name__=="__main__": main()
