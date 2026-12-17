"""One-shot, public-fixture LLM comparison. Never execute model-generated code."""
import json,os,re,time,urllib.request,urllib.error

PROMPT="""You are reviewing a public synthetic neural engineering fixture. Return ONLY a JSON object with keys answers and code.
answers must be an array of five integers in order:
1. Three scalar parameters begin with Adam step counts [0,0,0]. Active sets are {0}, {0,1,2}, {1}, {0}. Sum the final per-parameter step counts.
2. Compute bytes for 617426443 FP32 weights plus two FP32 Adam moment arrays, excluding gradients.
3. A causal signal uses the close at t. If the next open is 110 and a 2% long stop is defined from entry, give the stop in cents.
4. A strategy makes 12 trades gaining 3 units each and 18 trades losing 1 unit each. Give profit factor times 100 before fees.
5. Of 64 heldout cases, 19 were previously correct. A candidate gets 24 correct, but loses 3 of the previously correct cases. How many new cases are correct?
code must contain only a Python function advance(state, gradients, active, lr). state maps names to tuples (weight, first_moment, second_moment, step), gradients maps exactly active names to finite scalar gradients. Implement standard Adam with beta1=.9 beta2=.999 epsilon=1e-8, per-name step counts, inactive state unchanged, no input mutation, fail closed on unknown or duplicate active names, mismatched gradient coverage, nonfinite input/state or invalid rate. No imports except math, no I/O, no external dependencies. Return a new dictionary. Do not include markdown fences in code."""
EXPECTED=[6,7409117316,10780,200,8]
CONFIG=[
 ("groq","openai/gpt-oss-120b","GROQ_API_KEY","https://api.groq.com/openai/v1/chat/completions"),
 ("groq","qwen/qwen3.8-27b","GROQ_API_KEY","https://api.groq.com/openai/v1/chat/completions"),
 ("gemini","gemini-4-hydrogen","GEMINI_API_KEY","https://generativelanguage.googleapis.com/v1beta/models/gemini-4-hydrogen:generateContent"),
 ("openrouter","deepseek/deepseek-v4.1-flash-1214:free","OPENROUTER_API_KEY","https://openrouter.ai/api/v1/chat/completions"),
]
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None
def query(provider,model,key,url):
    if provider=="gemini":
        body={"contents":[{"parts":[{"text":PROMPT}]}],"generationConfig":{"maxOutputTokens":2500,"temperature":0}}
        headers={"x-goog-api-key":key}
    else:
        body={"model":model,"messages":[{"role":"user","content":PROMPT}],"max_tokens":2500,"temperature":0}
        headers={"Authorization":"Bearer "+key}
        if provider=="openrouter":body["provider"]={"allow_fallbacks":False,"max_price":{"prompt":0,"completion":0}}
    req=urllib.request.Request(url,data=json.dumps(body).encode(),headers={**headers,"Content-Type":"application/json"},method="POST")
    with urllib.request.build_opener(NoRedirect()).open(req,timeout=70) as r:
        raw=r.read(500001)
        if len(raw)>500000:raise ValueError("oversize response")
        data=json.loads(raw)
    if provider=="gemini":
        answer="".join(p.get("text","") for p in data["candidates"][0]["content"]["parts"] if not p.get("thought"))
        usage=data.get("usageMetadata",{})
        served=data.get("modelVersion",model)
    else:
        answer=data["choices"][0]["message"]["content"]
        usage=data.get("usage",{})
        served=data.get("model",model)
    return answer,usage,served
def assess(answer):
    if not isinstance(answer,str):raise ValueError("missing text")
    value=json.loads(answer.strip())
    if not isinstance(value,dict) or set(value)!={"answers","code"}:raise ValueError("schema")
    a=value["answers"]; code=value["code"]
    if not isinstance(a,list) or len(a)!=5 or not all(type(x) is int for x in a):raise ValueError("answers")
    if not isinstance(code,str) or len(code)>12000:raise ValueError("code")
    return {"answers":a,"reasoning_correct":sum(x==y for x,y in zip(a,EXPECTED)),"reasoning_total":5,"code_unexecuted":code}
def main():
    if not all(os.getenv(x) for x in ("GROQ_API_KEY","GEMINI_API_KEY","OPENROUTER_API_KEY")):
        print("HOLD: all three provider secrets must be configured before comparison");return 2
    # The owner must confirm provider accounts are unbilled/free tier.
    if os.getenv("VINCENT_FREE_ACCOUNTS_CONFIRMED")!="yes":
        print("HOLD: free-only account confirmation required");return 2
    for provider,model,env,url in CONFIG:
        start=time.monotonic();row={"provider":provider,"requested_model":model,"fixture":True}
        try:
            answer,usage,served=query(provider,model,os.environ[env],url)
            row.update(assess(answer),status="RESPONSE",served_model=served,
                       usage={k:v for k,v in usage.items() if type(v) in (int,float)})
        except urllib.error.HTTPError as e:row.update(status="HTTP_ERROR",http_status=e.code)
        except Exception as e:row.update(status="HOLD",error_type=type(e).__name__)
        row["elapsed_s"]=round(time.monotonic()-start,3)
        print(json.dumps(row,ensure_ascii=True,allow_nan=False),flush=True)
    return 0
if __name__=="__main__":raise SystemExit(main())
