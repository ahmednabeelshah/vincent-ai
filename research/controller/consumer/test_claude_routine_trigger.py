import json
from io import BytesIO
from urllib.error import HTTPError
from research.controller.consumer import claude_routine_trigger as m

def event(tmp_path,paths):
    p=tmp_path/"event.json"; p.write_text(json.dumps({"commits":[{"added":paths,"modified":[],"removed":[]}]})); return p

def batch_root(tmp_path,attention=0,work_remaining=1):
    root=tmp_path/"research"/"controller"; (root/"results").mkdir(parents=True)
    latest="2_715219516282053"
    (root/"STATE.json").write_text(json.dumps({"latest":latest,"attention":attention,"work_remaining":work_remaining}))
    (root/"results"/(latest+".json")).write_text(json.dumps({"quality_gate":{"result":{"batch":2,"units_run":3}}}))
    return root,latest


def test_head_commit_paths_are_detected(tmp_path):
    p=tmp_path/"event.json"
    p.write_text(json.dumps({"commits": [], "head_commit": {"added": [m.TEST_FILE], "modified": [], "removed": []}}))
    assert m.changed_paths(p) == {m.TEST_FILE}


def test_git_commit_diff_fallback_when_push_payload_omits_paths(tmp_path,monkeypatch):
    p=tmp_path/"event.json"
    p.write_text(json.dumps({"commits":[],"head_commit":None}))
    monkeypatch.setenv("GITHUB_SHA","abc123")
    monkeypatch.setattr(m.subprocess,"check_output",lambda *a,**k:m.TEST_FILE+"\n")
    assert m.changed_paths(p)=={m.TEST_FILE}


def test_git_diff_fallback_when_payload_has_no_paths(tmp_path,monkeypatch):
    p=tmp_path/"event.json"
    p.write_text(json.dumps({"commits":[],"head_commit":None}))
    monkeypatch.setenv("GITHUB_SHA","abc123")
    monkeypatch.setattr(m.subprocess,"check_output",lambda *a,**k:m.TEST_FILE+"\n")
    assert m.changed_paths(p)=={m.TEST_FILE}

def test_reservation_and_duplicate_suppression(tmp_path,monkeypatch):
    root,latest=batch_root(tmp_path); ev=event(tmp_path,["research/controller/results/"+latest+".json"]); monkeypatch.setenv("GITHUB_RUN_ID","100")
    assert m.prepare(root,ev,tmp_path/"none.json",now=1000)["status"]=="RESERVED"
    assert m.prepare(root,ev,tmp_path/"none.json",now=1001)["status"]=="SKIP"
    assert m.load_state(root/m.STATE_NAME)["entries"]["batch:"+latest]["status"]=="dispatching"

def test_attention_is_intervention(tmp_path,monkeypatch):
    root,latest=batch_root(tmp_path,1,0); ev=event(tmp_path,["research/controller/results/"+latest+".json"]); monkeypatch.setenv("GITHUB_RUN_ID","101")
    assert m.prepare(root,ev,tmp_path/"none.json",now=1000)["status"]=="RESERVED"
    e=m.load_state(root/m.STATE_NAME)["entries"]["batch:"+latest]
    assert e["kind"]=="intervention_required" and "attention=1" in e["text"]

def test_cooldown(tmp_path,monkeypatch):
    root,_=batch_root(tmp_path); m.write_json(root/m.STATE_NAME,{"schema":1,"last_success_at":1000,"entries":{}})
    latest="3_715219516282054"; (root/"STATE.json").write_text(json.dumps({"latest":latest,"attention":0,"work_remaining":1}))
    (root/"results"/(latest+".json")).write_text("{}"); ev=event(tmp_path,["research/controller/results/"+latest+".json"]); monkeypatch.setenv("GITHUB_RUN_ID","102")
    assert m.prepare(root,ev,tmp_path/"none.json",now=1100)["status"]=="DEFERRED"

def test_ambiguous_event_blocks_new_event(tmp_path,monkeypatch):
    root,latest=batch_root(tmp_path); m.write_json(root/m.STATE_NAME,{"schema":1,"last_success_at":0,"entries":{"batch:old":{"status":"unknown"}}})
    ev=event(tmp_path,["research/controller/results/"+latest+".json"]); monkeypatch.setenv("GITHUB_RUN_ID","103")
    assert m.prepare(root,ev,tmp_path/"none.json",now=1000)["status"]=="SKIP"

def test_test_marker_requires_changed_path(tmp_path,monkeypatch):
    root=tmp_path/"research"/"controller"; root.mkdir(parents=True); marker=tmp_path/m.TEST_FILE
    marker.parent.mkdir(parents=True); marker.write_text(json.dumps({"test_id":"unit-test-1"}))
    ev=event(tmp_path,[m.TEST_FILE]); monkeypatch.setenv("GITHUB_RUN_ID","104")
    assert m.prepare(root,ev,marker,now=1000)["status"]=="RESERVED"
    assert "Do not edit" in m.load_state(root/m.STATE_NAME)["entries"]["test:unit-test-1"]["text"]

def test_fire_success_persists_session_and_does_not_log_token(tmp_path,monkeypatch,capsys):
    root,latest=batch_root(tmp_path); ev=event(tmp_path,["research/controller/results/"+latest+".json"]); monkeypatch.setenv("GITHUB_RUN_ID","105")
    m.prepare(root,ev,tmp_path/"none.json",now=1000)
    monkeypatch.setenv("CLAUDE_ROUTINE_URL","https://api.anthropic.com/v1/claude_code/routines/trig_example/fire")
    monkeypatch.setenv("CLAUDE_ROUTINE_TOKEN","sk-ant-oat01-secret-test")
    class R:
        status,headers=200,{}
        def __enter__(self): return self
        def __exit__(self,*a): pass
        def read(self,n): return json.dumps({"type":"routine_fire","claude_code_session_id":"session_abc123","claude_code_session_url":"https://claude.ai/code/session_abc123"}).encode()
    monkeypatch.setattr(m,"urlopen",lambda req,timeout:R())
    assert m.dispatch(root,"batch:"+latest,now=1001)["status"]=="FIRED"
    assert m.load_state(root/m.STATE_NAME)["entries"]["batch:"+latest]["status"]=="fired"
    assert "secret-test" not in capsys.readouterr().out

def test_429_has_one_safe_retry(tmp_path,monkeypatch):
    root,latest=batch_root(tmp_path); ev=event(tmp_path,["research/controller/results/"+latest+".json"]); monkeypatch.setenv("GITHUB_RUN_ID","106")
    m.prepare(root,ev,tmp_path/"none.json",now=1000)
    monkeypatch.setenv("CLAUDE_ROUTINE_URL","https://api.anthropic.com/v1/claude_code/routines/trig_example/fire")
    monkeypatch.setenv("CLAUDE_ROUTINE_TOKEN","sk-ant-oat01-secret-test"); calls=[]
    class R:
        status,headers=200,{}
        def __enter__(self): return self
        def __exit__(self,*a): pass
        def read(self,n): return json.dumps({"type":"routine_fire","claude_code_session_id":"session_retry","claude_code_session_url":"https://claude.ai/code/session_retry"}).encode()
    def fake(req,timeout):
        calls.append(req)
        if len(calls)==1: raise HTTPError(req.full_url,429,"rate limit",{"Retry-After":"0"},BytesIO(b""))
        return R()
    monkeypatch.setattr(m,"urlopen",fake); monkeypatch.setattr(m.time,"sleep",lambda _:None)
    assert m.dispatch(root,"batch:"+latest,now=1001)["status"]=="FIRED" and len(calls)==2


def test_reconciled_unknown_entry_allows_new_event_without_replaying_old_key(tmp_path,monkeypatch):
    root,latest=batch_root(tmp_path)
    m.write_json(root/m.STATE_NAME,{"schema":1,"last_success_at":0,"entries":{"test:old":{"status":"reconciled"}}})
    ev=event(tmp_path,["research/controller/results/"+latest+".json"])
    monkeypatch.setenv("GITHUB_RUN_ID","108")
    assert m.prepare(root,ev,tmp_path/"none.json",now=1000)["status"]=="RESERVED"
    assert m.prepare(root,event(tmp_path,["research/controller/results/"+latest+".json"]),tmp_path/"none.json",now=1001)["status"]=="SKIP"

def test_bad_endpoint_fails_closed(tmp_path,monkeypatch):
    root,latest=batch_root(tmp_path); ev=event(tmp_path,["research/controller/results/"+latest+".json"]); monkeypatch.setenv("GITHUB_RUN_ID","107")
    m.prepare(root,ev,tmp_path/"none.json",now=1000); monkeypatch.setenv("CLAUDE_ROUTINE_URL","https://example.com/fire"); monkeypatch.setenv("CLAUDE_ROUTINE_TOKEN","secret")
    assert m.dispatch(root,"batch:"+latest,now=1001)["status"]=="UNKNOWN"
    assert m.load_state(root/m.STATE_NAME)["entries"]["batch:"+latest]["status"]=="unknown"

def test_reconciled_not_fired_entry_is_terminal(tmp_path,monkeypatch):
    root,_=batch_root(tmp_path)
    m.write_json(root/m.STATE_NAME,{"schema":1,"last_success_at":0,"entries":{
        "batch:4_715219516282055":{"status":"reconciled_not_fired"}}})
    latest="4_715219516282055"
    (root/"STATE.json").write_text(json.dumps({"latest":latest,"attention":0,"work_remaining":1}))
    (root/"results"/(latest+".json")).write_text("{}")
    ev=event(tmp_path,["research/controller/results/"+latest+".json"])
    monkeypatch.setenv("GITHUB_RUN_ID","109")
    assert m.prepare(root,ev,tmp_path/"none.json",now=1000)["status"]=="SKIP"
    state=m.load_state(root/m.STATE_NAME)
    assert state["entries"]["batch:4_715219516282055"]["status"]=="reconciled_not_fired"

def test_github_rerun_attempt_cannot_replay_durable_reservation(tmp_path,monkeypatch):
    root,latest=batch_root(tmp_path)
    ev=event(tmp_path,["research/controller/results/"+latest+".json"])
    monkeypatch.setenv("GITHUB_RUN_ID","110")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT","1")
    assert m.prepare(root,ev,tmp_path/"none.json",now=1000)["status"]=="RESERVED"
    monkeypatch.setenv("CLAUDE_ROUTINE_URL","https://api.anthropic.com/v1/claude_code/routines/trig_example/fire")
    monkeypatch.setenv("CLAUDE_ROUTINE_TOKEN","test-token")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT","2")
    def forbidden(*a,**k):
        raise AssertionError("a rerun must not make a second provider request")
    monkeypatch.setattr(m,"urlopen",forbidden)
    assert m.dispatch(root,"batch:"+latest,now=1001)["status"]=="SKIP"
    assert m.load_state(root/m.STATE_NAME)["entries"]["batch:"+latest]["status"]=="dispatching"

def test_monitor_context_names_task_and_branch_and_requires_no_previous_job(tmp_path):
    root=tmp_path/"research"/"controller"
    (root/"results").mkdir(parents=True)
    latest="2_715219516282053"
    (root/"STATE.json").write_text(json.dumps({"latest":latest,"attention":0,"work_remaining":1}))
    (root/"results"/(latest+".json")).write_text(json.dumps({"quality_gate":{"result":{"batch":2}}}))
    (root/"ACTIVE_RUN.json").write_text(json.dumps({
        "schema":2,"job_id":791539388474967,"task_key":"vincent",
        "source_branch":"research/cpu-bridge-folding-20261223","monitor_future_runs":True
    }))
    ctx=m.batch_context(root,{"research/controller/results/"+latest+".json"})
    assert ctx["key"]=="batch:"+latest
    assert "automatic" in ctx["text"]
    assert "791539388474967" not in ctx["text"]
    assert "--job-id" in ctx["text"]
    assert "task key vincent" in ctx["text"]
    assert "research/cpu-bridge-folding-20261223" in ctx["text"]
    assert "do not edit ACTIVE_RUN.json" in ctx["text"]
