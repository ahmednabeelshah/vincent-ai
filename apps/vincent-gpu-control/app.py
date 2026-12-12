"""Private Databricks App. OAuth credentials injected by the platform."""
import json
import os
from flask import Flask, abort, jsonify, request, send_from_directory
from core import HOST, ACTIVE, TERMINAL, positive, code, number, report, fingerprint, verified_policy, launch

class BackendError(RuntimeError):
    """Only fixed, non-secret diagnostic codes may reach the owner dashboard."""
    def __init__(self, stage, code):
        super().__init__(stage + ": " + code)
        self.stage, self.code = stage, code

def diagnostic(exc, stage):
    if isinstance(exc, BackendError):
        return {"stage": exc.stage, "code": exc.code}
    name=type(exc).__name__
    codes={"PermissionDenied":"PERMISSION_DENIED","Unauthenticated":"AUTHENTICATION_FAILED",
           "Unauthorized":"AUTHENTICATION_FAILED","BadRequest":"BAD_REQUEST",
           "InvalidParameterValue":"BAD_REQUEST","NotFound":"NOT_FOUND",
           "ResourceDoesNotExist":"NOT_FOUND","AttributeError":"SDK_INTERFACE_ERROR",
           "TypeError":"SDK_INTERFACE_ERROR","ValueError":"SDK_CONFIGURATION_ERROR",
           "Timeout":"TIMEOUT","ConnectTimeout":"TIMEOUT","ConnectionError":"CONNECTION_ERROR"}
    return {"stage":stage,"code":codes.get(name,"UPSTREAM_FAILURE")}

class API:
    def __init__(self):
        from databricks.sdk import WorkspaceClient
        host=os.environ.get("DATABRICKS_HOST","").strip().rstrip("/")
        if host and "://" not in host:
            host="https://"+host
        # Databricks may supply a canonical numeric workspace hostname.
        # Both forms are explicitly tied to the secondary workspace.
        allowed={HOST,"https://7474647262437809.cloud.databricks.com"}
        if host not in allowed:
            raise BackendError("native_identity","WORKSPACE_HOST_MISMATCH")
        client_id=os.environ.get("DATABRICKS_CLIENT_ID")
        secret=os.environ.get("DATABRICKS_CLIENT_SECRET")
        if not client_id or not secret:
            raise BackendError("native_identity","APP_CREDENTIALS_MISSING")
        try:
            self.client=WorkspaceClient(host=host,client_id=client_id,client_secret=secret,auth_type="oauth-m2m")
        except Exception as e:
            d=diagnostic(e,"native_oauth")
            raise BackendError(d["stage"],d["code"]) from None
    def call(self,method,path,**kw):
        try:
            return self.client.api_client.do(method,"/api/2.2/jobs/"+path,**kw)
        except Exception as e:
            d=diagnostic(e,"jobs/"+path)
            raise BackendError(d["stage"],d["code"]) from None
    def get_job(self,job_id):
        return self.call("GET","get",query={"job_id":str(job_id)})
    def get_run(self,run_id):
        return self.call("GET","runs/get",query={"run_id":str(run_id)})
    def list_runs(self,job_id):
        r=self.call("GET","runs/list",query={"job_id":str(job_id),"limit":"10"})
        return r.get("runs",[])
    def active_runs(self):
        runs=[];seen=set();page=None
        for _ in range(40):
            q={"active_only":"true","limit":"25"}
            if page: q["page_token"]=page
            r=self.call("GET","runs/list",query=q)
            arr=r.get("runs",[])
            if not isinstance(arr,list): raise RuntimeError("Invalid inventory")
            for x in arr:
                if not positive(x.get("run_id")) or x["run_id"] in seen or x.get("state",{}).get("life_cycle_state") not in ACTIVE:
                    raise RuntimeError("Invalid active-run inventory")
                seen.add(x["run_id"]);runs.append(x)
            page=r.get("next_page_token")
            if not page:
                if r.get("has_more"): raise RuntimeError("Incomplete inventory")
                return runs
            if not isinstance(page,str) or len(page)>4096:
                raise RuntimeError("Invalid page token")
        raise RuntimeError("Incomplete inventory")
    def get_output(self,run_id):
        return self.call("GET","runs/get-output",query={"run_id":str(run_id)})
    def run_now(self,job_id,token):
        return self.call("POST","run-now",body={"job_id":job_id,"idempotency_token":token})

def summary(r):
    s=r.get("state") or {}
    return {"run_id":r.get("run_id"),"state":code(s.get("life_cycle_state")),"result":code(s.get("result_state")),"duration_ms":number(r.get("run_duration"))}

def create_app(api_factory=API,config=None):
    env=os.environ if config is None else config
    app=Flask(__name__,static_folder=None)
    app.config["MAX_CONTENT_LENGTH"]=4096
    def job_id():
        try: i=int(env.get("VINCENT_GPU_JOB_ID","0"))
        except ValueError: abort(503)
        if not positive(i): abort(503)
        return i
    @app.before_request
    def authorize():
        # Native Databricks reverse proxy authenticates the request. Restrict further to
        # administrator-configured owner email; no wildcard and no local-auth fallback.
        owner=env.get("VINCENT_OWNER_EMAIL","").strip().casefold()
        user=request.headers.get("X-Forwarded-Email","").strip().casefold()
        if not owner or owner=="configure-owner" or user!=owner or not request.headers.get("X-Forwarded-User"):
            abort(403)
    @app.after_request
    def secure(resp):
        resp.headers.update({"Cache-Control":"no-store","X-Content-Type-Options":"nosniff","Referrer-Policy":"no-referrer","Content-Security-Policy":"default-src 'self'; script-src 'self'; style-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'self'"})
        return resp
    @app.get("/")
    def index(): return send_from_directory(app.root_path,"index.html")
    @app.get("/ui.js")
    def script(): return send_from_directory(app.root_path,"ui.js")
    @app.get("/style.css")
    def css(): return send_from_directory(app.root_path,"style.css")
    @app.get("/api/status")
    def status():
        try:
            stage="job_resource"
            i=job_id()
            stage="native_identity"
            api=api_factory()
            stage="jobs/get"
            j=api.get_job(i)
            if j.get("job_id")!=i or j.get("next_page_token") or j.get("has_more"): abort(502)
            settings=j.get("settings") or {}
            stage="jobs/runs/list"
            rows=[summary(r) for r in api.list_runs(i) if r.get("job_id")==i and positive(r.get("run_id"))]
            return jsonify(job_id=i,settings_sha256=fingerprint(settings),launch_policy_valid=bool(verified_policy(env.get("VINCENT_GPU_POLICY","{}"),i,settings)),runs=rows)
        except Exception as e:
            from werkzeug.exceptions import HTTPException
            if isinstance(e,HTTPException): raise
            d=diagnostic(e,locals().get("stage","job_resource"))
            return jsonify(error="Job status unavailable: "+d["stage"]+" / "+d["code"],diagnostic=d),502
    @app.get("/api/runs/<int:run_id>")
    def result(run_id):
        if not positive(run_id): abort(400)
        try:
            api=api_factory();r=api.get_run(run_id)
            if r.get("run_id")!=run_id or r.get("job_id")!=job_id(): abort(404)
            out=summary(r);out["reports"]=[]
            if out["state"] in TERMINAL:
                tasks=r.get("tasks") or ([r] if r.get("notebook_task") else [])
                for t in tasks[:8]:
                    tid=t.get("run_id")
                    if not positive(tid) or not t.get("notebook_task"): continue
                    entry={"task_run_id":tid,"status":"UNAVAILABLE"}
                    try:
                        d=api.get_output(tid)
                        if d.get("metadata",{}).get("run_id")==tid:
                            v=d.get("notebook_output") or {}
                            if v.get("truncated"): entry["status"]="TRUNCATED"
                            else:
                                parsed=report(v.get("result"))
                                if parsed: entry.update(status="RETRIEVED",report=parsed)
                    except Exception: pass
                    out["reports"].append(entry)
            return jsonify(out)
        except Exception as e:
            from werkzeug.exceptions import HTTPException
            if isinstance(e,HTTPException): raise
            return jsonify(error="Run or output unavailable."),502
    def submit_reviewed():
        try:
            i=job_id()
            run_id=launch(api_factory(),i,env.get("VINCENT_GPU_POLICY","{}"))
            return jsonify(run_id=run_id,status="SUBMITTED"),202
        except Exception:
            return jsonify(error="Launch held. Verify approved policy, free compute, exclusive launch path and job history. Do not retry with a new authorization."),409
    @app.post("/api/launch")
    def start():
        if not request.is_json or request.headers.get("X-Vincent-Action")!="launch-reviewed-job" or request.get_json(silent=True)!={"confirm":True}:
            abort(400)
        return submit_reviewed()
    # Separate CPU job resource. Disabled by default; never substitutes the GPU job.
    from cpu_acquisition import verified_cpu_policy, launch_cpu
    def cpu_id():
        try:
            i=int(env.get("VINCENT_CPU_JOB_ID","0"))
            gpu=int(env.get("VINCENT_GPU_JOB_ID","0"))
        except (TypeError,ValueError): abort(503)
        if not positive(i) or i==gpu: abort(503)
        return i
    @app.get("/api/cpu/status")
    def cpu_status():
        try:
            i=cpu_id();api=api_factory();j=api.get_job(i)
            if j.get("job_id")!=i or j.get("has_more") or j.get("next_page_token"): abort(502)
            return jsonify(job_id=i,settings_sha256=fingerprint(j.get("settings") or {}),
                launch_policy_valid=bool(verified_cpu_policy(env.get("VINCENT_CPU_POLICY","{}"),j,i)),
                runs=[summary(r) for r in api.list_runs(i) if r.get("job_id")==i and positive(r.get("run_id"))])
        except Exception:
            return jsonify(error="CPU job resource unavailable or not configured."),503
    def submit_cpu():
        try:
            i=cpu_id()
            rid=launch_cpu(api_factory(),i,env.get("VINCENT_CPU_POLICY","{}"))
            return jsonify(run_id=rid,status="SUBMITTED"),202
        except Exception:
            return jsonify(error="CPU launch held; review permissions, policy and job history."),409
    @app.post("/api/cpu/launch")
    def cpu_start():
        if not request.is_json or request.headers.get("X-Vincent-Action")!="launch-reviewed-cpu" or request.get_json(silent=True)!={"confirm":True}: abort(400)
        return submit_cpu()
    from native_mcp import install
    # Expose CPU tools only after a separate job resource is configured.
    try:
        cpu_configured=positive(int(env.get("VINCENT_CPU_JOB_ID","0"))) and int(env.get("VINCENT_CPU_JOB_ID","0"))!=int(env.get("VINCENT_GPU_JOB_ID","0"))
    except (ValueError,TypeError):
        cpu_configured=False
    install(app,status,result,submit_reviewed,cpu_status=cpu_status if cpu_configured else None,cpu_submit=submit_cpu if cpu_configured else None)
    return app

app=create_app()
