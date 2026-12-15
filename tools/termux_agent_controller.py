#!/usr/bin/env python3
"""Bounded autonomous development router. No arbitrary model-generated code execution."""
import argparse, ast, datetime, hashlib, itertools, json, os, re, signal, subprocess, tempfile, time
from pathlib import Path
import urllib.request, urllib.error
import termux_router_pilot as pilot

# Only the verified free account routes and explicitly free OpenCode model IDs.
API = {p:(p,m,u,k) for p,m,u,k in pilot.ROUTES if p!="opencode"}
OC = ("deepseek-v4.1-flash-free","mimo-v2.6-flash-free","subq-savant-1.4-free")
ROUTES = dict(API, **{"oc:"+m:("opencode",m,None,None) for m in OC})
ORDER = {
    "reasoning": ["gemini","oc:"+OC[0],"groq","kilo","openrouter","oc:"+OC[1],"oc:"+OC[2]],
    "coding": ["oc:"+OC[0],"groq","oc:"+OC[1],"kilo","gemini","openrouter","oc:"+OC[2]],
    "review": ["groq","gemini","oc:"+OC[1],"openrouter","kilo","oc:"+OC[0],"oc:"+OC[2]],
}
STATE = pilot.HOME / "controller-v1.json"
SCOPE = Path("termux_agent_development")
SCHEMA = 1
# Trusted development task: bounded scheduling and quota-policy primitives.
# The model does not receive the independent test fixtures.
TASKS = [
    ("remaining","reasoning",("limit","used"),"Return remaining nonnegative quota: zero when limit or used is negative; otherwise max(0, limit-used).", "int"),
    ("admissible","coding",("limit","used","requested","now","until"),"Return a boolean. Reject if any argument is negative, requested exceeds remaining quota, or now is before until. Otherwise allow, including when requested is zero and used equals limit. Reject used greater than limit.", "bool"),
    ("cooldown","coding",("failures","retry_after","base","cap"),"Return a nonnegative cooldown. If any argument is negative return zero. Otherwise return the greater of retry_after and exponential base times 2 to the power of min(failures, 8), capped at cap.", "int"),
    ("priority","review",("quality","latency","failures","remaining"),"Return an integer routing score. Negative arguments return -1000000. Zero remaining also returns -1000000. Otherwise return 10 times quality minus latency minus 100 times failures.", "int"),
]
def expected(name,v):
    if name=="remaining":
        l,u=v;return 0 if min(v)<0 else max(0,l-u)
    if name=="admissible":
        l,u,r,n,t=v;return min(v)>=0 and u+r<=l and n>=t
    if name=="cooldown":
        f,r,b,c=v;return 0 if min(v)<0 else min(c,max(r,b*2**min(f,8)))
    q,l,f,r=v;return -1000000 if min(v)<0 or r==0 else 10*q-l-100*f

def validate(task,expression):
    name,_,args,_,kind=task
    tree=pilot.parse_expr(expression,set(args))
    values=(-1,0,1,3,8,9,25,100)
    # 8^n cases, including negative inputs, saturation, and cooldown boundaries.
    n=0
    for v in itertools.product(values,repeat=len(args)):
        result=pilot.interpret(tree,dict(zip(args,v)))
        want=expected(name,v)
        if type(result) is not type(want) or result!=want:
            raise ValueError("independent functional test failed")
        n+=1
    return ast.unparse(tree),n

def decode_answer(raw):
    if not isinstance(raw,str) or len(raw)>50000: raise ValueError("response size")
    s=raw.strip()
    fence=chr(96)*3
    if s.startswith(fence): s=s.split("\n",1)[1].rsplit(fence,1)[0].strip()
    result=json.loads(s)
    if not isinstance(result,dict) or set(result)!={"expression"} or not isinstance(result["expression"],str):
        raise ValueError("invalid response schema")
    return result["expression"]

def api_call(route,keys,prompt):
    p,m,u,k=route
    if k and not keys.get(k): raise RuntimeError("key_missing")
    headers={"Content-Type":"application/json","User-Agent":"vincent-free-controller/1"}
    if k: headers["Authorization"]="Bearer "+keys[k]
    body=json.dumps({"model":m,"messages":[{"role":"user","content":prompt}],"max_tokens":4096}).encode()
    with pilot.HTTP.open(urllib.request.Request(u,body,headers),timeout=90) as resp:
        raw=resp.read(500001)
    if len(raw)>500000: raise ValueError("response bound")
    d=json.loads(raw)
    return decode_answer(d["choices"][0]["message"]["content"])

def oc_command(model,prompt):
    if model not in OC: raise ValueError("non-allowlisted model")
    # V2 config: no tools, no subagents, no external reads/edits; no --auto.
    deny={"action":"*","resource":"*","effect":"deny"}
    config={"agents":{"router-text":{"mode":"primary","description":"Return text only","permissions":[deny]}},
            "permissions":[deny],"policies":[{"action":"tool.use","resource":"*","effect":"deny"}]}
    return ["proot-distro","login","ubuntu","--","/usr/bin/env",
            "OPENCODE_CONFIG_CONTENT="+json.dumps(config,separators=(",",":")),
            "/bin/bash","-c","cd /tmp && exec /root/.opencode/bin/opencode \"$@\"","router",
            "run","--standalone","--format","json","--agent","router-text","--model","opencode/"+model,prompt]

def oc_text(raw):
    texts=[]
    for line in raw.splitlines():
        try: event=json.loads(line)
        except ValueError: continue
        if not isinstance(event,dict): continue
        if event.get("type") in ("error","session.error"): raise RuntimeError("cli_error")
        part=event.get("part")
        if isinstance(part,dict) and part.get("type")=="text" and isinstance(part.get("text"),str):
            texts.append(part["text"])
        elif event.get("type")=="text" and isinstance(event.get("text"),str):
            texts.append(event["text"])
        # V2 event envelope
        elif event.get("type")=="message.part.updated":
            props=event.get("properties",{})
            part=props.get("part",{}) if isinstance(props,dict) else {}
            if isinstance(part,dict) and part.get("type")=="text" and isinstance(part.get("text"),str):
                texts.append(part["text"])
    for candidate in list(reversed(texts))+["".join(texts),raw]:
        try: return decode_answer(candidate)
        except (ValueError,IndexError): pass
    raise ValueError("no valid CLI JSON answer")

def oc_call(model,prompt):
    # No native key file is mounted or passed to the CLI. The existing Ubuntu
    # login handles its own provider authentication. PRoot is not a sandbox.
    cmd=oc_command(model,prompt)
    with tempfile.TemporaryFile() as out:
        proc=subprocess.Popen(cmd,stdout=out,stderr=subprocess.DEVNULL,stdin=subprocess.DEVNULL,start_new_session=True)
        try: code=proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            try: os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            proc.wait()
            raise
        if code: raise RuntimeError("cli_exit_"+str(code))
        out.seek(0)
        raw=out.read(500001)
    if len(raw)>500000: raise ValueError("CLI response bound")
    return oc_text(raw.decode("utf-8",errors="replace"))

def call_route(route,keys,prompt):
    p,m,_,_=ROUTES[route]
    return oc_call(m,prompt) if p=="opencode" else api_call(ROUTES[route],keys,prompt)

def prompt_for(task):
    name,role,args,description,kind=task
    return ("Implement one pure Python return expression for "+name+"("+", ".join(args)+"). "
            "All inputs are bounded integers. "+description+" Result type: "+kind+". "
            'Return only JSON {"expression":"..."} without explanation. Allowed: named arguments, '
            "integer/boolean constants, comparisons, boolean operations, conditional expressions, + - * // **, min/max. "
            "No imports, attributes, indexing, statements, other calls or strings. Do not use tools.")

def identity():
    return hashlib.sha256(json.dumps(TASKS,separators=(",",":")).encode()).hexdigest()

def fresh():
    return {"schema":SCHEMA,"task_digest":identity(),"completed":{},"attempts":[],"status":"running","cooldowns":{}}

def load_state(path):
    if not path.exists(): return fresh()
    state=json.loads(path.read_text())
    if state.get("schema")!=SCHEMA or state.get("task_digest")!=identity(): raise ValueError("incompatible journal")
    for t in TASKS:
        if t[0] in state["completed"]: validate(t,state["completed"][t[0]]["expression"])
    if not set(state["completed"]) <= {t[0] for t in TASKS}: raise ValueError("unexpected stage")
    return state

def save(path,state):
    pilot.private_json(path,state)

def eligible(route,keys,enabled_oc):
    p,m,_,k=ROUTES[route]
    return (p!="opencode" or enabled_oc) and (not k or bool(keys.get(k)))

def run_tasks(state,keys,save_state,call=call_route,enabled_oc=True,clock=time.time,emit=print):
    for task in TASKS:
        name,role,*_=task
        if name in state["completed"]: continue
        # Previous successful routes influence ranking within their task class.
        prior=state["attempts"]
        order=ORDER[role]
        def rank(r):
            rows=[x for x in prior if x["route"]==r and x["role"]==role]
            wins=sum(x["status"]=="passed" for x in rows)
            failures=len(rows)-wins
            return order.index(r)+min(failures,3)*0.5-min(wins,2)*0.25
        for route in sorted(order,key=rank):
            if not eligible(route,keys,enabled_oc): continue
            if state["cooldowns"].get(route,0)>clock(): continue
            start=time.monotonic()
            row={"stage":name,"role":role,"route":route}
            try:
                answer=call(route,keys,prompt_for(task))
                expression,count=validate(task,answer)
                row.update(status="passed",tests=count)
                state["completed"][name]={"expression":expression,"route":route,"tests":count}
            except urllib.error.HTTPError as exc:
                row.update(status="failed",reason="HTTP "+str(exc.code))
                retry=exc.headers.get("Retry-After","") if exc.headers else ""
                # Do not retry rate limits in the same stage. Honor numeric Retry-After.
                # If unavailable use a conservative one-hour cooldown for HTTP 429.
                wait=max(3600,int(retry)) if exc.code==429 and retry.isdigit() and len(retry)<10 else (3600 if exc.code==429 else 300)
                state["cooldowns"][route]=clock()+wait
            except Exception as exc:
                row.update(status="failed",reason=type(exc).__name__)
                state["cooldowns"][route]=clock()+300
            row["seconds"]=round(time.monotonic()-start,3)
            state["attempts"].append(row)
            save_state(state)
            emit(name+" | "+route+" | "+row["status"]+" | "+str(row["seconds"])+"s")
            if row["status"]=="passed": break
        if name not in state["completed"]:
            state["status"]="paused_no_eligible_route"
            save_state(state)
            return state
    state["status"]="validated"
    save_state(state)
    return state

def module_text(state):
    # AST-validated expressions only; wrapper validates all inputs and bounds.
    lines=['"""Generated scheduling primitives; bounded integer inputs."""','']
    for task in TASKS:
        name,_,args,description,_=task
        expr,_=validate(task,state["completed"][name]["expression"])
        # Reuse the bounded interpreter for all future inputs. No eval/exec.
        lines += ["def "+name+"("+", ".join(args)+"):",
                  "    "+repr(description),
                  "    from pathlib import Path",
                  "    import sys",
                  "    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))",
                  "    try:",
                  "        from termux_router_pilot import parse_expr, interpret",
                  "    finally:",
                  "        sys.path.pop(0)",
                  "    values = "+ "{"+", ".join(repr(a)+": "+a for a in args)+"}",
                  "    if any(type(v) is not int or abs(v)>1000000 for v in values.values()):",
                  "        raise ValueError('bounded integer inputs required')",
                  "    return interpret(parse_expr("+repr(expr)+", set(values)), values)",""]
    result="\n".join(lines)+"\n"
    compile(result,"route_policy.py","exec")
    return result

def publish(state):
    if state["status"]!="validated": raise RuntimeError("incomplete work")
    if pilot.git("status","--porcelain"): raise RuntimeError("clean worktree required")
    if pilot.git("branch","--show-current")!="test/termux-router-setup": raise RuntimeError("setup branch required")
    if pilot.git("remote","get-url","origin") not in (
        "https://github.com/ahmednabeelshah/vincent-ai.git","https://github.com/ahmednabeelshah/vincent-ai"):
        raise RuntimeError("unexpected remote")
    if SCOPE.exists(): raise RuntimeError("refusing to overwrite output")
    branch="test/termux-development-"+datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
    source=module_text(state)
    pilot.git("switch","-c",branch)
    SCOPE.mkdir()
    (SCOPE/"route_policy.py").write_text(source)
    receipt={"task_digest":identity(),"status":"validated","stages":state["completed"],"attempts":state["attempts"],
             "test_cases":sum(x["tests"] for x in state["completed"].values()),"scope":"bounded scheduling primitives; no live model quality claim"}
    (SCOPE/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    pilot.git("add","--",str(SCOPE/"route_policy.py"),str(SCOPE/"receipt.json"))
    pilot.git("commit","-m","Implement validated multi-model scheduling primitives")
    sha=pilot.git("rev-parse","HEAD")
    state["publish"]={"branch":branch,"sha":sha,"status":"pending"}
    save(STATE,state)
    print(pilot.git("push","-u","origin",branch))
    state["publish"]["status"]="pushed"
    save(STATE,state)
    print("Pushed:",branch,sha)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--push",action="store_true")
    p.add_argument("--no-opencode",action="store_true")
    args=p.parse_args()
    keys=json.loads(pilot.KEYS.read_text()) if pilot.KEYS.exists() else {}
    state=load_state(STATE)
    if state.get("publish"):
        record=state["publish"]
        if record["status"]=="pending" and args.push:
            if pilot.git("branch","--show-current")!=record["branch"] or pilot.git("rev-parse","HEAD")!=record["sha"]:
                raise RuntimeError("pending publish branch/commit mismatch")
            print(pilot.git("push","-u","origin",record["branch"]))
            record["status"]="pushed";save(STATE,state)
        print(json.dumps(record));return
    run_tasks(state,keys,lambda s:save(STATE,s),enabled_oc=not args.no_opencode)
    print("Status:",state["status"],"Stages:",len(state["completed"]),"/",len(TASKS))
    if state["status"]=="validated" and args.push: publish(state)
    elif state["status"]!="validated": print("Journal retained; rerun this command after free quota recovers.")
if __name__=="__main__":main()
