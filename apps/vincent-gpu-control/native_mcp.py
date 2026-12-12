"""Stateless MCP JSON transport behind the native Databricks authenticated proxy."""
from flask import jsonify, request, make_response
from core import positive
import json

SCHEMA_EMPTY={"type":"object","properties":{},"additionalProperties":False}
TOOLS=[
 {"name":"vincent_app_status","description":"Read the fixed Vincent job's status and launch-policy readiness. No compute.","inputSchema":SCHEMA_EMPTY,"annotations":{"readOnlyHint":True,"openWorldHint":False}},
 {"name":"vincent_app_run_report","description":"Retrieve the sanitized status and notebook report of a run belonging to the fixed Vincent saved job. No compute.","inputSchema":{"type":"object","properties":{"run_id":{"type":"integer","minimum":1,"maximum":9007199254740991}},"required":["run_id"],"additionalProperties":False},"annotations":{"readOnlyHint":True,"openWorldHint":False}},
 {"name":"vincent_app_launch_reviewed","description":"Submit the single administrator-reviewed saved GPU job only when the installed bounded authorization is valid. Requires explicit user intent. No parameter overrides, no automatic retries. A locked policy rejects the call.","inputSchema":{"type":"object","properties":{"confirm":{"type":"boolean","const":True}},"required":["confirm"],"additionalProperties":False},"annotations":{"readOnlyHint":False,"destructiveHint":False,"idempotentHint":True,"openWorldHint":False}}
]
CPU_TOOLS=[
 {"name":"vincent_app_cpu_status","description":"Read the fixed Neural Fusion CPU pilot job status and authorization readiness. No compute.","inputSchema":SCHEMA_EMPTY,"annotations":{"readOnlyHint":True,"openWorldHint":False}},
 {"name":"vincent_app_cpu_launch_reviewed","description":"Launch only the fixed administrator-reviewed 10 GB Neural Fusion CPU pilot. Requires explicit confirmation and valid protected policy; no overrides.","inputSchema":{"type":"object","properties":{"confirm":{"type":"boolean","const":True}},"required":["confirm"],"additionalProperties":False},"annotations":{"readOnlyHint":False,"destructiveHint":False,"idempotentHint":True,"openWorldHint":False}}
]
VERSIONS={"2025-03-26","2025-06-18","2025-11-25"}
ORIGIN="https://vincent-gpu-control-7474647262437809.aws.databricksapps.com"

def install(app,status,result,submit,cpu_status=None,cpu_submit=None):
    @app.route("/mcp",methods=["POST","GET","DELETE"])
    @app.route("/api/mcp",methods=["POST","GET","DELETE"])
    def mcp():
        # The same owner-only before_request authorization applies to all routes.
        # No browser cross-origin access. Native bearer authentication at proxy.
        origin=request.headers.get("Origin")
        if origin and origin!=ORIGIN:
            return jsonify(error="Invalid origin"),403
        if request.method!="POST":
            return make_response("",405,{"Allow":"POST"})
        if not request.is_json:
            return jsonify(error="JSON required"),415
        payload=request.get_json(silent=True)
        def reply(result=None,error=None,ident=None):
            return jsonify({"jsonrpc":"2.0","id":ident,**({"error":error} if error else {"result":result})})
        def fail(code,message,ident=None):
            return reply(error={"code":code,"message":message},ident=ident)
        if not isinstance(payload,dict) or payload.get("jsonrpc")!="2.0" or not isinstance(payload.get("method"),str):
            return fail(-32600,"Invalid Request")
        ident=payload.get("id"); method=payload["method"]; params=payload.get("params",{})
        if "id" not in payload:
            return make_response("",202)
        if type(ident) not in (str,int) or not isinstance(params,dict):
            return fail(-32600,"Invalid Request")
        if method=="initialize":
            v=params.get("protocolVersion")
            if not isinstance(v,str):return fail(-32602,"Invalid params",ident)
            return reply({"protocolVersion":v if v in VERSIONS else "2025-11-25","capabilities":{"tools":{"listChanged":False}},"serverInfo":{"name":"vincent-gpu-control","version":"1.1.0"}},ident=ident)
        v=request.headers.get("MCP-Protocol-Version")
        if v and v not in VERSIONS:return fail(-32600,"Unsupported protocol version",ident)
        if method=="ping": return reply({},ident=ident)
        if method=="tools/list":
            if params:return fail(-32602,"Unexpected parameters",ident)
            return reply({"tools":TOOLS+(CPU_TOOLS if cpu_status and cpu_submit else [])},ident=ident)
        if method!="tools/call":return fail(-32601,"Method not found",ident)
        args=params.get("arguments",{});name=params.get("name")
        if not isinstance(args,dict) or not isinstance(name,str):return fail(-32602,"Invalid params",ident)
        try:
            if name=="vincent_app_status" and not args: value=status()
            elif name=="vincent_app_run_report" and set(args)=={"run_id"} and positive(args["run_id"]):value=result(args["run_id"])
            elif name=="vincent_app_launch_reviewed" and set(args)=={"confirm"} and args["confirm"] is True:value=submit()
            elif name=="vincent_app_cpu_status" and not args and cpu_status:value=cpu_status()
            elif name=="vincent_app_cpu_launch_reviewed" and cpu_submit and set(args)=={"confirm"} and args["confirm"] is True:value=cpu_submit()
            else:return fail(-32602,"Unknown tool or invalid arguments",ident)
            response=app.make_response(value)
            data=response.get_json()
            if not isinstance(data,dict):data={"error":"Tool request unavailable"}
            return reply({"content":[{"type":"text","text":json.dumps(data,separators=(",",":"))}],"isError":response.status_code>=400},ident=ident)
        except Exception:
            return reply({"content":[{"type":"text","text":"Tool request blocked or unavailable."}],"isError":True},ident=ident)
