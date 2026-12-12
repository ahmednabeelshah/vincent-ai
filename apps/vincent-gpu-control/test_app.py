import json, unittest
from core import fingerprint, verified_policy, launch, report
from app import create_app, BackendError, diagnostic
NOW=1800000000
SETTINGS={"max_concurrent_runs":1,"queue":{"enabled":False},"timeout_seconds":600,
"git_source":{"git_url":"https://github.com/ahmednabeelshah/vincent-ai","git_commit":"a"*40},
"environments":[{"environment_key":"gpu","spec":{"base_environment":"databricks_ai_v6"}}],
"tasks":[{"compute":{"hardware_accelerator":"GPU_1xA10"},"max_retries":0,"disable_auto_optimization":True,"timeout_seconds":600,"environment_key":"gpu","notebook_task":{"source":"GIT","notebook_path":"notebooks/check.ipynb","base_parameters":{"REPO_COMMIT":"a"*40,"EXPECT_NOTEBOOK_SHA256":"b"*64,"ALLOW_A10G_FALLBACK":"no","RUN":"yes","DRY_RUN":"no","CONFIRM_GPU":"I-AUTHORIZE-GPU-VALIDATION","AUTH_EXPIRES_UNIX":str(NOW+3600)}}}]}
def policy():
 return {"schema":"vincent-native-app-v1","job_id":123,"settings_sha256":fingerprint(SETTINGS),"not_before":NOW-1,"expires":NOW+3600,"nonce":"c"*64,"reviewed":True,"free_compute_verified":True,"exclusive_launch_path":True,"workspace_inventory_verified":True}
class API:
 def __init__(self):self.calls=[];self.active=[];self.settings=SETTINGS
 def get_job(self,i):return {"job_id":i,"settings":self.settings}
 def active_runs(self):return self.active
 def run_now(self,i,token):self.calls.append((i,token));return {"run_id":99}
 def list_runs(self,i):return []
 def get_run(self,i):return {"run_id":i,"job_id":999}
class Tests(unittest.TestCase):
 def test_default_denied(self):
  a=API()
  with self.assertRaises(RuntimeError):launch(a,123,"{}",NOW)
  self.assertEqual(a.calls,[])
 def test_approved_one_token(self):
  a=API();p=json.dumps(policy())
  self.assertEqual(launch(a,123,p,NOW),99)
  self.assertEqual(launch(a,123,p,NOW),99)
  self.assertEqual(a.calls[0],a.calls[1])
 def test_active_denied(self):
  a=API();a.active=[{"run_id":5}]
  with self.assertRaises(RuntimeError):launch(a,123,json.dumps(policy()),NOW)
  self.assertEqual(a.calls,[])
 def test_policy_evidence_required(self):
  for k in ("reviewed","free_compute_verified","exclusive_launch_path","workspace_inventory_verified"):
   p=policy();p[k]=False
   self.assertIsNone(verified_policy(json.dumps(p),123,SETTINGS,NOW))
 def test_hash_drift_and_expiry(self):
  self.assertIsNone(verified_policy(json.dumps(policy()),123,{**SETTINGS,"timeout_seconds":1200},NOW))
  self.assertIsNone(verified_policy(json.dumps(policy()),123,SETTINGS,NOW+3601))
 def test_report_redacts(self):
  r=report(json.dumps({"verdict":"INCOMPLETE_RESUMABLE","secret":"private","stages":{"selection":{"step":900,"validation_loss":.21}}}))
  self.assertEqual(r["selected_step"],900);self.assertNotIn("private",json.dumps(r))
 def test_native_owner_and_cross_job_guard(self):
  a=API();w=create_app(lambda:a,{"VINCENT_OWNER_EMAIL":"owner@example.test","VINCENT_GPU_JOB_ID":"123"}).test_client()
  self.assertEqual(w.get("/api/status").status_code,403)
  h={"X-Forwarded-Email":"owner@example.test","X-Forwarded-User":"1"}
  self.assertEqual(w.get("/api/status",headers=h).status_code,200)
  self.assertEqual(w.get("/api/runs/42",headers=h).status_code,404)
  self.assertEqual(w.post("/api/launch",headers=h,json={"confirm":True}).status_code,400)
  self.assertEqual(w.post("/api/launch",headers={**h,"X-Vincent-Action":"launch-reviewed-job"},json={"confirm":True}).status_code,409)
  self.assertEqual(a.calls,[])
 def test_status_diagnostic_does_not_leak(self):
  def bad():raise BackendError("native_identity","WORKSPACE_HOST_MISMATCH")
  h={"X-Forwarded-Email":"owner@example.test","X-Forwarded-User":"1"}
  w=create_app(bad,{"VINCENT_OWNER_EMAIL":"owner@example.test","VINCENT_GPU_JOB_ID":"123"}).test_client()
  r=w.get("/api/status",headers=h)
  self.assertEqual(r.status_code,502)
  self.assertEqual(r.json["diagnostic"],{"stage":"native_identity","code":"WORKSPACE_HOST_MISMATCH"})
  self.assertEqual(diagnostic(ValueError("SECRET_TOKEN"),"native_oauth")["code"],"SDK_CONFIGURATION_ERROR")
  self.assertNotIn("SECRET_TOKEN",json.dumps(diagnostic(ValueError("SECRET_TOKEN"),"native_oauth")))
 def test_mcp_protocol_and_guards(self):
  a=API();w=create_app(lambda:a,{"VINCENT_OWNER_EMAIL":"owner@example.test","VINCENT_GPU_JOB_ID":"123"}).test_client()
  h={"X-Forwarded-Email":"owner@example.test","X-Forwarded-User":"1"}
  def req(method,params=None,headers=h):
   return w.post("/mcp",headers=headers,json={"jsonrpc":"2.0","id":1,"method":method,"params":params or {}})
  self.assertEqual(req("tools/list",headers={}).status_code,403)
  self.assertEqual(req("tools/list",headers={**h,"Origin":"https://evil.example"}).status_code,403)
  self.assertEqual(req("initialize",{"protocolVersion":"2025-06-18"}).json["result"]["protocolVersion"],"2025-06-18")
  self.assertEqual(len(req("tools/list").json["result"]["tools"]),3)
  self.assertFalse(req("tools/call",{"name":"vincent_app_status","arguments":{}}).json["result"]["isError"])
  self.assertTrue(req("tools/call",{"name":"vincent_app_launch_reviewed","arguments":{"confirm":True}}).json["result"]["isError"])
  self.assertIn("error",req("tools/call",{"name":"vincent_app_launch_reviewed","arguments":{"confirm":True,"job_id":999}}).json)
  self.assertEqual(a.calls,[])
 def test_cpu_mcp_discovery_and_default_lock(self):
  a=API()
  h={"X-Forwarded-Email":"owner@example.test","X-Forwarded-User":"1"}
  env={"VINCENT_OWNER_EMAIL":"owner@example.test","VINCENT_GPU_JOB_ID":"123","VINCENT_CPU_JOB_ID":"456"}
  w=create_app(lambda:a,env).test_client()
  def req(method,params=None):
   return w.post("/mcp",headers=h,json={"jsonrpc":"2.0","id":1,"method":method,"params":params or {}})
  self.assertEqual(len(req("tools/list").json["result"]["tools"]),5)
  self.assertFalse(req("tools/call",{"name":"vincent_app_cpu_status","arguments":{}}).json["result"]["isError"])
  self.assertTrue(req("tools/call",{"name":"vincent_app_cpu_launch_reviewed","arguments":{"confirm":True}}).json["result"]["isError"])
  self.assertIn("error",req("tools/call",{"name":"vincent_app_cpu_launch_reviewed","arguments":{"confirm":True,"job_id":123}}).json)
  self.assertEqual(a.calls,[])
  same=create_app(lambda:a,{**env,"VINCENT_CPU_JOB_ID":"0123"}).test_client()
  self.assertEqual(len(same.post("/mcp",headers=h,json={"jsonrpc":"2.0","id":1,"method":"tools/list"}).json["result"]["tools"]),3)
if __name__=="__main__":unittest.main()
