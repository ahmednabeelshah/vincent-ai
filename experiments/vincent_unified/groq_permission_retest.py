"""Bounded Groq retest after owner updated project model permissions.
Only public synthetic inputs. Never execute model output or print raw errors."""
import json, os, time, urllib.request, urllib.error
from experiments.vincent_unified.llm_probe import PROMPT, assess, NoRedirect
MODELS=("openai/gpt-oss-120b","qwen/qwen3.8-27b")
def call(path,key,body=None):
    req=urllib.request.Request("https://api.groq.com/openai/v1/"+path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"},
        method="GET" if body is None else "POST")
    with urllib.request.build_opener(NoRedirect()).open(req,timeout=90) as r:
        raw=r.read(500001)
        if len(raw)>500000:raise ValueError("response too large")
        return json.loads(raw)
def error(e):
    out={"status":"HTTP_ERROR","http_status":e.code}
    try:
        d=json.loads(e.read(100000)).get("error",{})
        if not isinstance(d,dict):return out
        code=d.get("code")
        allowed={"model_permission_blocked","model_not_found","invalid_api_key","rate_limit_exceeded","unsupported_country_region_territory","insufficient_quota","permission_denied","organization_restricted","project_restricted"}
        if isinstance(code,str) and code in allowed:out["error_code"]=code
        msg=str(d.get("message","")).lower()
        for name,terms in (("model_permission",("model permission","model is disabled","model is not enabled","not allowed to access model")),("region",("country","region","territory")),("authentication",("api key","authentication")),("network_policy",("cloudflare","blocked","access denied","ip address")),("quota",("quota","rate limit")),("billing",("billing","payment"))):
            if any(t in msg for t in terms):out.setdefault("categories",[]).append(name)
    except Exception:pass
    return out
def main():
    key=os.getenv("GROQ_API_KEY")
    if not key:raise SystemExit("GROQ_API_KEY missing")
    if os.getenv("VINCENT_FREE_ACCOUNTS_CONFIRMED")!="yes":raise SystemExit("free-only authorization missing")
    try:
        d=call("models",key);ids={m.get("id") for m in d.get("data",[])}
        print(json.dumps({"operation":"catalog","http_status":200,"listed":{m:m in ids for m in MODELS}}),flush=True)
    except urllib.error.HTTPError as e:print(json.dumps({"operation":"catalog",**error(e)}),flush=True)
    except Exception as e:print(json.dumps({"operation":"catalog","status":"HOLD","error_type":type(e).__name__}),flush=True)
    for model in MODELS:
        t=time.monotonic();row={"model":model,"operation":"comparison"}
        try:
            data=call("chat/completions",key,{"model":model,"messages":[{"role":"user","content":PROMPT}],"max_completion_tokens":6144,"temperature":0})
            c=data["choices"][0];a=c["message"].get("content");u=data.get("usage") or {}
            row.update(finish_reason=c.get("finish_reason"),content_chars=len(a) if isinstance(a,str) else 0,usage={k:v for k,v in u.items() if type(v) in (int,float)})
            if c.get("finish_reason")=="length":row.update(status="HOLD",reason="token_limit")
            else:
                try:row.update(assess(a),status="RESPONSE")
                except json.JSONDecodeError:row.update(status="HOLD",reason="invalid_json")
                except ValueError as e:row.update(status="HOLD",reason=str(e) if str(e) in ("empty_content","schema","answers","code") else "validation")
        except urllib.error.HTTPError as e:row.update(error(e))
        except Exception as e:row.update(status="HOLD",error_type=type(e).__name__)
        row["elapsed_s"]=round(time.monotonic()-t,3)
        print(json.dumps(row,allow_nan=False),flush=True)
if __name__=="__main__":main()
