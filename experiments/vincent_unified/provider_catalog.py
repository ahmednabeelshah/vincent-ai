"""Read-only provider catalog checks. No inference, no secret or raw error output."""
import json, os, urllib.request, urllib.error
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None
def fetch(url,headers):
    req=urllib.request.Request(url,headers=headers,method="GET")
    try:
        with urllib.request.build_opener(NoRedirect()).open(req,timeout=30) as r:
            raw=r.read(4000001)
            if len(raw)>4000000:raise ValueError("oversize")
            return json.loads(raw),200,None
    except urllib.error.HTTPError as e:
        try:
            err=json.loads(e.read(100000)).get("error",{})
            if not isinstance(err,dict):err={}
            s=str(err.get("message","")).lower()
            flags=[k for k,terms in {
              "model_permission":["model permissions","model is disabled","enable this model","model is not enabled"],
              "region_restriction":["unsupported country","unsupported region","country not supported","region is not supported"],
              "authentication":["invalid api key","invalid_api_key","unauthorized","authentication"],
              "no_endpoint":["no endpoints","no endpoint"],
              "quota":["quota","rate limit"],
              "capacity":["high demand","overloaded","temporarily unavailable"],
              "billing":["billing","payment required","credits"],
            }.items() if any(t in s for t in terms)]
            return None,e.code,flags
        except Exception:return None,e.code,[]
def run():
    for provider,url,secret,target in [
        ("groq","https://api.groq.com/openai/v1/models","GROQ_API_KEY",["openai/gpt-oss-120b","qwen/qwen3.8-27b"]),
        ("gemini","https://generativelanguage.googleapis.com/v1beta/models?pageSize=100","GEMINI_API_KEY",["models/gemini-4-hydrogen"]),
        ("openrouter","https://openrouter.ai/api/v1/models","OPENROUTER_API_KEY",["deepseek/deepseek-v4.1-flash-1214:free"])]:
        row={"provider":provider,"operation":"GET model catalog"}
        try:
            key=os.environ.get(secret)
            if not key:raise ValueError("missing key")
            headers={"x-goog-api-key":key} if provider=="gemini" else {"Authorization":"Bearer "+key}
            data,status,flags=fetch(url,headers)
            row.update(http_status=status,error_categories=flags)
            if data is not None:
                models=data.get("models" if provider=="gemini" else "data",[])
                ids={x.get("name" if provider=="gemini" else "id") for x in models}
                row["target_listed"]={t:t in ids for t in target}
                if provider=="openrouter":
                    def free(x):
                        p=x.get("pricing",{})
                        try:return float(p["prompt"])==0 and float(p["completion"])==0
                        except (KeyError,ValueError,TypeError):return False
                    row["free_chat_candidates"]=[x["id"] for x in models if free(x) and isinstance(x.get("id"),str) and x["id"].endswith(":free")][:60]
                if provider=="gemini":
                    row["pagination_remaining"]=bool(data.get("nextPageToken"))
            print(json.dumps(row),flush=True)
        except Exception as e:
            row.update(status="HOLD",error_type=type(e).__name__);print(json.dumps(row),flush=True)
if __name__=="__main__":run()
