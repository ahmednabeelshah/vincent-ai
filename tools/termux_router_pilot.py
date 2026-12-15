#!/usr/bin/env python3
"""Free-only Termux coding pilot. No arbitrary model code execution."""
import argparse, ast, datetime, getpass, itertools, json, operator, os
from pathlib import Path
import subprocess, time, urllib.request, urllib.error

HOME = Path.home() / ".config" / "vincent-termux-pilot"
KEYS, STATE = HOME / "keys.json", HOME / "benchmark.json"
ROUTES = [
    ("kilo", "kilo-auto/free", "https://ai-gateway.kilo.ai/api/v1/chat/completions", None),
    ("gemini", "gemini-3.5-flash", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "GEMINI_API_KEY"),
    ("opencode", "north-mini-code-free", "https://opencode.ai/zen/v1/chat/completions", "OPENCODE_API_KEY"),
    ("opencode", "mimo-v2.5-free", "https://opencode.ai/zen/v1/chat/completions", "OPENCODE_API_KEY"),
    ("groq", "openai/gpt-oss-120b", "https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY"),
    ("openrouter", "openrouter/free", "https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY"),
]
PROMPT = """Implement two Python return expressions (not functions).
delay: with nonnegative integer attempt, base and cap, return min(cap, base times 2 to the power of min(attempt, 10)).
admit: with integers used, limit and requested, return true if all are nonnegative and used+requested <= limit.
Return ONLY JSON {"delay":"Python expression","admit":"Python expression"}.
Allowed names are the described arguments, min, max. Allowed syntax: integer and boolean constants, comparisons, conditional expressions, boolean operators, + - * // **. No imports, attributes, indexing, other calls, strings or statements."""
BIN = {ast.Add:operator.add, ast.Sub:operator.sub, ast.Mult:operator.mul, ast.FloorDiv:operator.floordiv, ast.Pow:operator.pow}
CMP = {ast.Lt:operator.lt, ast.LtE:operator.le, ast.Gt:operator.gt, ast.GtE:operator.ge, ast.Eq:operator.eq, ast.NotEq:operator.ne}
NAMES = {"delay":{"attempt","base","cap"}, "admit":{"used","limit","requested"}}
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None
HTTP = urllib.request.build_opener(NoRedirect)

def private_json(path,value):
    HOME.mkdir(mode=0o700,parents=True,exist_ok=True)
    temp = path.with_suffix(".tmp")
    fd = os.open(temp,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600)
    with os.fdopen(fd,"w") as out: json.dump(value,out,indent=2)
    os.chmod(temp,0o600)
    os.replace(temp,path)

def setup():
    data = json.loads(KEYS.read_text()) if KEYS.exists() else {}
    print("Use ONLY unbilled Free Tier accounts/projects. Disable auto top-up.")
    for label,url,name in [
        ("Gemini","https://aistudio.google.com/api-keys","GEMINI_API_KEY"),
        ("OpenCode Zen","https://opencode.ai/auth","OPENCODE_API_KEY"),
        ("Groq","https://console.groq.com/keys","GROQ_API_KEY"),
        ("OpenRouter","https://openrouter.ai/keys","OPENROUTER_API_KEY"),
    ]:
        print(label,url)
        value=getpass.getpass("Free-only key (blank keeps existing or skips): ").strip()
        if value:
            if input("Confirmed no billing/top-up on this account? [yes/no] ").strip().lower()=="yes":
                data[name]=value
            else: data.pop(name,None)
    private_json(KEYS,data)
    print("Keys saved outside repository; Kilo uses anonymous free access.")

def parse_expr(src,names):
    if not isinstance(src,str) or len(src)>450 or not src.isascii() or "\n" in src:
        raise ValueError("invalid expression")
    tree=ast.parse(src,mode="eval")
    if sum(1 for _ in ast.walk(tree))>80: raise ValueError("expression too complex")
    def check(n):
        if isinstance(n,ast.Constant) and type(n.value) in (int,bool) and abs(n.value)<=1000000: return
        if isinstance(n,ast.Name) and n.id in names: return
        if isinstance(n,ast.BinOp) and type(n.op) in BIN:
            check(n.left);check(n.right);return
        if isinstance(n,ast.Compare) and all(type(o) in CMP for o in n.ops):
            check(n.left)
            for c in n.comparators: check(c)
            return
        if isinstance(n,ast.BoolOp) and type(n.op) in (ast.And,ast.Or):
            for x in n.values: check(x)
            return
        if isinstance(n,ast.UnaryOp) and type(n.op) in (ast.Not,ast.USub,ast.UAdd):
            check(n.operand);return
        if isinstance(n,ast.IfExp):
            check(n.test);check(n.body);check(n.orelse);return
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in ("min","max") and not n.keywords and 2<=len(n.args)<=4:
            for x in n.args: check(x)
            return
        raise ValueError("unsupported syntax")
    check(tree.body)
    return tree.body

def interpret(n,env):
    def ev(x): return interpret(x,env)
    if isinstance(n,ast.Constant): return n.value
    if isinstance(n,ast.Name): return env[n.id]
    if isinstance(n,ast.BinOp):
        a,b=ev(n.left),ev(n.right)
        if isinstance(n.op,ast.Pow) and not 0<=b<=10: raise ValueError("exponent bound")
        v=BIN[type(n.op)](a,b)
        if type(v) is not int or abs(v)>10**12: raise ValueError("numeric bound")
        return v
    if isinstance(n,ast.Compare):
        a=ev(n.left)
        for op,c in zip(n.ops,n.comparators):
            b=ev(c)
            if not CMP[type(op)](a,b): return False
            a=b
        return True
    if isinstance(n,ast.BoolOp):
        v=ev(n.values[0])
        for x in n.values[1:]:
            if (isinstance(n.op,ast.And) and not v) or (isinstance(n.op,ast.Or) and v): return v
            v=ev(x)
        return v
    if isinstance(n,ast.UnaryOp):
        v=ev(n.operand)
        return not v if isinstance(n.op,ast.Not) else -v if isinstance(n.op,ast.USub) else +v
    if isinstance(n,ast.IfExp): return ev(n.body) if ev(n.test) else ev(n.orelse)
    if isinstance(n,ast.Call): return (min if n.func.id=="min" else max)(ev(x) for x in n.args)
    raise ValueError("unsupported node")

def verify(candidate):
    if not isinstance(candidate,dict) or set(candidate)!=set(NAMES): raise ValueError("wrong JSON keys")
    trees={k:parse_expr(candidate[k],v) for k,v in NAMES.items()}
    cases=0
    for a,b,c in itertools.product((0,1,3,9,10,11,100),(0,1,5,999),(0,1,10,1000,1000000)):
        got=interpret(trees["delay"],dict(attempt=a,base=b,cap=c))
        if type(got) is not int or got!=min(c,b*(2**min(a,10))): raise ValueError("delay test failed")
        cases+=1
    for u,l,r in itertools.product((-1,0,1,10,100),(-1,0,10,100),(-1,0,1,10,100)):
        got=interpret(trees["admit"],dict(used=u,limit=l,requested=r))
        if type(got) is not bool or got!=(min(u,l,r)>=0 and u+r<=l): raise ValueError("admission test failed")
        cases+=1
    return cases

def request(route,keys):
    provider,model,url,key=route
    headers={"Content-Type":"application/json","User-Agent":"vincent-termux-pilot/1"}
    if key: headers["Authorization"]="Bearer "+keys[key]
    body=json.dumps({"model":model,"messages":[{"role":"user","content":PROMPT}],"max_tokens":4096}).encode()
    with HTTP.open(urllib.request.Request(url,body,headers),timeout=120) as resp:
        raw=resp.read(500001)
    if len(raw)>500000: raise ValueError("response bound")
    data=json.loads(raw)
    answer=data["choices"][0]["message"]["content"]
    if not isinstance(answer,str): raise ValueError("no text")
    answer=answer.strip()
    fence=chr(96)*3
    if answer.startswith(fence): answer=answer.split("\n",1)[1].rsplit(fence,1)[0].strip()
    return json.loads(answer),data.get("usage") or {}

def benchmark(keys,resume=False,call=request):
    saved=json.loads(STATE.read_text()) if resume and STATE.exists() else {"results":[],"winner":None}
    good=[r for r in saved["results"] if r["status"]=="passed"]
    done={(r["provider"],r["model"]) for r in good}
    for route in ROUTES:
        p,m,_,k=route
        if (p,m) in done or (k and not keys.get(k)): continue
        t=time.monotonic()
        row={"provider":p,"model":m}
        try:
            candidate,usage=call(route,keys)
            row.update(status="passed",tests=verify(candidate),candidate=candidate)
            row["tokens"]={k:v for k,v in usage.items() if k in ("prompt_tokens","completion_tokens","total_tokens") and type(v) is int}
            good.append(row)
        except urllib.error.HTTPError as e: row.update(status="failed",reason="HTTP "+str(e.code))
        except Exception as e: row.update(status="failed",reason=type(e).__name__)
        row["seconds"]=round(time.monotonic()-t,3)
        saved["results"].append(row)
        saved["winner"]=min(good,key=lambda x:x["seconds"]) if good else None
        private_json(STATE,saved)
        print(p,m,row["status"],row["seconds"],row.get("reason",""),flush=True)
    return saved

def git(*args):
    return subprocess.check_output(["git","-c","core.hooksPath=/dev/null",*args],text=True).strip()

def publish(report):
    if not report["winner"]: raise SystemExit("No validated result; nothing pushed.")
    if git("status","--porcelain"): raise SystemExit("Working tree must be clean.")
    remote=git("remote","get-url","origin")
    if remote not in ("https://github.com/ahmednabeelshah/vincent-ai.git","https://github.com/ahmednabeelshah/vincent-ai","git@github.com:ahmednabeelshah/vincent-ai.git"):
        raise SystemExit("Unexpected remote; refusing to push.")
    if git("branch","--show-current")!="test/termux-router-setup":
        raise SystemExit("Use dedicated setup branch.")
    winner=report["winner"]
    verify(winner["candidate"])
    branch="test/termux-agent-"+datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
    git("switch","-c",branch)
    path=Path("termux_agent_pilot/results.json")
    path.parent.mkdir(exist_ok=True)
    if path.exists(): raise SystemExit("Results file exists; refusing overwrite.")
    path.write_text(json.dumps(report,indent=2)+"\n")
    git("add","--",str(path))
    git("commit","-m","Record verified Termux free-model coding pilot")
    print(git("push","-u","origin",branch))
    print("Pushed:",branch,git("rev-parse","HEAD"))

def self_test():
    valid={"delay":"min(cap, base * 2**min(attempt, 10))","admit":"min(used, limit, requested) >= 0 and used + requested <= limit"}
    assert verify(valid)==240
    for bad in ("__import__('os')","attempt.__class__","(lambda: 1)()","2**100"):
        try: verify({**valid,"delay":bad})
        except (ValueError,SyntaxError): pass
        else: raise AssertionError("unsafe expression accepted")
    print("PASS: 240 functional cases and 4 hostile expression checks.")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--setup",action="store_true")
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--push",action="store_true")
    args=parser.parse_args()
    if args.self_test: self_test();return
    if args.setup: setup()
    keys=json.loads(KEYS.read_text()) if KEYS.exists() else {}
    report=benchmark(keys,args.resume)
    print(json.dumps({"winner":report["winner"],"result_count":len(report["results"])},indent=2))
    if args.push: publish(report)
if __name__=="__main__": main()
