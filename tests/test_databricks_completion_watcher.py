import json
from pathlib import Path
from scripts import databricks_completion_watcher as m

class Response:
    def __init__(self, obj): self.raw=json.dumps(obj).encode()
    def __enter__(self): return self
    def __exit__(self,*a): pass
    def read(self,n): return self.raw

def config():
    return {"batch":1,"run_id":715219516282053,"job_id":791539388474967,"task_run_id":886977148969384}

def result():
    return json.dumps({"status":"RESEARCH_CONTROLLER_CPU_V1_COMPLETE","execution_device":"cpu",
      "quality_claim_allowed":False,"promotion_allowed":False,
      "quality_gate":{"status":"RESEARCH_CONTROLLER_CPU_V1_COMPLETE","result":{
       "batch":1,"units_run":2,"records_total":4,"halted":0,"blocked_chain":0,"blocked_noise":0,
       "noise_verdict":1,"fold_verdict":0,"work_remaining":1}}})

def opener_for(run, output=None):
    calls=[]
    def open_(req,timeout):
        calls.append(req.full_url)
        if "runs/get-output" in req.full_url:
            return Response(output or {"notebook_output":{"result":result()}})
        return Response(run)
    return open_,calls

def base_run(life="RUNNING", outcome=None):
    return {"run_id":715219516282053,"job_id":791539388474967,
      "tasks":[{"run_id":886977148969384,"task_key":"vincent"}],
      "state":{"life_cycle_state":life,"result_state":outcome}}

def test_running_state_never_fetches_output_or_publishes(tmp_path):
    op,calls=opener_for(base_run())
    r=m.poll(config(),tmp_path/"state.json",tmp_path/"results",host="https://dbc.example",token="readonly",opener=op)
    assert r["status"]=="RUNNING" and len(calls)==1
    assert not list((tmp_path/"results").glob("*.json"))

def test_completed_state_validates_and_publishes_once(tmp_path):
    op,calls=opener_for(base_run("TERMINATED","SUCCESS"))
    state=tmp_path/"state.json"; results=tmp_path/"results"
    r=m.poll(config(),state,results,host="https://dbc.example",token="readonly",opener=op)
    assert r["status"]=="PUBLISHED" and len(calls)==2
    p=results/"1_715219516282053.json"
    assert json.loads(p.read_text())["status"]=="RESEARCH_CONTROLLER_CPU_V1_COMPLETE"
    again=m.poll(config(),state,results,host="https://dbc.example",token="readonly",opener=op)
    assert again["status"]=="PUBLISHED" and again["deduplicated"] and len(calls)==2

def test_failed_terminal_state_never_fetches_output_or_publishes(tmp_path):
    op,calls=opener_for(base_run("TERMINATED","FAILED"))
    r=m.poll(config(),tmp_path/"state.json",tmp_path/"results",host="https://dbc.example",token="readonly",opener=op)
    assert r["status"]=="FAILED" and len(calls)==1
    assert not list((tmp_path/"results").glob("*.json"))

def test_wrong_job_or_task_fails_closed(tmp_path):
    bad=base_run("TERMINATED","SUCCESS"); bad["job_id"]=99
    op,_=opener_for(bad)
    try: m.poll(config(),tmp_path/"state.json",tmp_path/"results",host="https://dbc.example",token="readonly",opener=op)
    except ValueError: pass
    else: assert False, "identity mismatch must fail"

def test_invalid_output_is_not_published(tmp_path):
    op,_=opener_for(base_run("TERMINATED","SUCCESS"),{"notebook_output":{"result":"{}"}})
    try: m.poll(config(),tmp_path/"state.json",tmp_path/"results",host="https://dbc.example",token="readonly",opener=op)
    except ValueError: pass
    else: assert False, "invalid result must fail"
    assert not list((tmp_path/"results").glob("*.json"))

def test_missing_credentials_is_non_mutating(tmp_path):
    r=m.poll(config(),tmp_path/"state.json",tmp_path/"results",host="",token="")
    assert r["status"]=="BLOCKED_CREDENTIALS"
    assert not (tmp_path/"state.json").exists() and not (tmp_path/"results").exists()
