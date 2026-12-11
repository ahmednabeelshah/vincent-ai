// One owner-approved recovery job. No arbitrary inputs; existing GPU grant and exact recovery approval required.
import {PIN,grant,payload,readinessOK,makeDatabricks} from './worker.mjs';
import {AUDIT_SOURCE,auditStatus,PARENT,OPTIMIZED} from './resume-audit.mjs';
export const AUDIT_ID=25916183676544;
export const NAME='vincent-v8-mcp-recovery-627461729533330-r1';
const TERMINAL=new Set(['TERMINATED','SKIPPED','INTERNAL_ERROR']);
const assert=(x,m)=>{if(!x)throw Error(m);};
const config='dc2bf73625f6f8128078d159996ff76db731f4e6ba3f50765e53d3ccc3225e0e';
const trainHash='e6de54edbcfed560dbbb9f0c46a0f97dc5cc49e80607befd432165d3d955a07d';
const valHash='089e8d62fed5a58da5f472d678e915cca4ea74aa96e82eaec846e4f94fe39ac8';
const expected={
 initial:['ckpt-00000000-3610eed7fbed','54b33926efecf21e13b3dd0d6256d14bb2a40a8e90ab6ad70b5edaed4511eccf',0],
 '1e-05':['ckpt-00000900-de92c545612f','57d87b32fb7504cdc783a912a5688b0b3114356d0d021b02a7e268d16d06f4e4',900],
 '2e-05':['ckpt-00000300-879bcd3dd6b0','e57d7702bbb69cf074343b7a2c21b79766efbf552119b4b24aac3c48f6348a36',300],
 resume:['ckpt-00000250-faaf42be7b1f','7be21085f07f3a461054d93215ac4cad548cbc7d415358bd6ca1e56af93460b0',250]
};
export function auditOK(r){
 const match=(x,k)=>x?.id===expected[k][0]&&x?.manifest_sha256===expected[k][1]&&x?.step===expected[k][2];
 return r?.verdict==='CHECKPOINT_BYTES_VERIFIED'&&r.config_hash===config&&r.train_sha256===trainHash&&r.validation_sha256===valHash&&r.gpu_authorized===false&&match(r.initial,'initial')&&Object.keys(r.completed||{}).sort().join(',')==='1e-05,2e-05'&&match(r.completed['1e-05'],'1e-05')&&match(r.completed['2e-05'],'2e-05')&&match(r.resume,'resume')&&r.resume.optimizer_verified===true;
}
export const STRICT_SOURCE=AUDIT_SOURCE.replace('dbutils.notebook.exit(json.dumps(report, sort_keys=True))',`expected = json.loads(${JSON.stringify(JSON.stringify(expected))})
require(report.get("verdict") == "CHECKPOINT_BYTES_VERIFIED", "Recovery audit did not pass")
require(report["train_sha256"] == "${trainHash}" and report["validation_sha256"] == "${valHash}", "Dataset hashes changed")
for key, pin in expected.items():
    row = report[key] if key in ("initial", "resume") else report["completed"][key]
    require([row["id"], row["manifest_sha256"], row["step"]] == pin, "Audited checkpoint changed")
require(report["resume"]["optimizer_verified"] is True, "Optimizer not verified")
dbutils.notebook.exit(json.dumps(report, sort_keys=True))`);
const norm=s=>String(s||'').replace(/^\/Workspace/,'').replace(/\/$/,'');
const textNorm=s=>s.replace(/\r\n/g,'\n').trimEnd();
export function authorize(env,now=Math.floor(Date.now()/1000)){
 const g=grant(env,now);
 assert(env.VINCENT_GPU_RECOVERY_APPROVAL===NAME,'No exact recovery approval');
 assert(['VINCENT_GPU_EXECUTION_ENABLED','VINCENT_GPU_ACL_ATTESTED','VINCENT_GPU_BUDGET_ATTESTED'].every(k=>env[k]==='true'),'GPU flags not enabled');
 assert(g.stage==='train'&&g.platform==='rtx6000'&&g.mode==='conservative'&&g.timeout_seconds===43200&&g.validation_run_id===474820182373119,'Wrong standing grant');
 assert(g.expires-now>=3600,'Authorization too close to expiry');
 return g;
}
export async function recoveryPayload(g,path,now=Math.floor(Date.now()/1000)){
 const ready=await payload({...g,stage:'readiness',timeout_seconds:3600,validation_run_id:null,license_ack:''},now);
 const train=await payload({...g,timeout_seconds:39600},now);
 const idempotency_token=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(NAME))),x=>x.toString(16).padStart(2,'0')).join('');
 return {run_name:NAME,timeout_seconds:g.timeout_seconds,idempotency_token,environments:train.environments,
 tasks:[{task_key:'checkpoint_audit',timeout_seconds:1800,max_retries:0,notebook_task:{notebook_path:path,source:'WORKSPACE'}},
 {...ready.tasks[0],depends_on:[{task_key:'checkpoint_audit'}],run_if:'ALL_SUCCESS'},
 {...train.tasks[0],depends_on:[{task_key:'readiness'}],run_if:'ALL_SUCCESS'}]};
}
export async function launchRecovery(env,api=makeDatabricks(env),now=Math.floor(Date.now()/1000)){
 const g=authorize(env,now);
 for(const [id,mode] of [[PARENT,'conservative'],[OPTIMIZED,'optimized']]){
  const r=await api.getRun(id);
  assert(r.run_id===id&&r.run_name==='vincent-v8-mcp-train-rtx6000-'+mode+'-'+PIN.commit.slice(0,7)&&TERMINAL.has(r.state?.life_cycle_state),'Previous run not terminal or pin mismatch');
 }
 const a=await auditStatus(env,AUDIT_ID,api);
 assert(a.result==='SUCCESS'&&a.state==='TERMINATED'&&auditOK(a.report),'Original checkpoint audit mismatch');
 const repo=await api.getRepo();
 assert(repo.head_commit_id===PIN.commit&&norm(repo.path)===norm(PIN.root)&&String(repo.url).toLowerCase().replace(/\.git$/,'').replace(/\/$/,'')===PIN.repository.toLowerCase(),'Pinned repo mismatch');
 for(const s of ['readiness','train'])assert((await api.getNotebook(s)).object_type==='NOTEBOOK','Pinned notebook missing');
 for(const id of PIN.known_runs){
  const r=await api.getRun(id);
  assert(r.run_id===id&&TERMINAL.has(r.state?.life_cycle_state),'Prior readiness not terminal');
  if(id===g.validation_run_id){
   assert(r.state.result_state==='SUCCESS'&&r.tasks?.length===1&&r.tasks[0].task_key==='readiness'&&r.tasks[0].state?.result_state==='SUCCESS','Prior readiness task not successful');
   const o=await api.getOutput(r.tasks[0].run_id);
   assert(!o.notebook_output?.truncated&&typeof o.notebook_output?.result==='string'&&readinessOK(JSON.parse(o.notebook_output.result),g),'Prior readiness evidence rejected');
  }
 }
 let n;try{n=await api.strictRecoveryAuditStatus();}catch(e){if(e.message!=='Databricks HTTP 404')throw e;}
 if(!n){await api.strictRecoveryAuditImport(STRICT_SOURCE);n=await api.strictRecoveryAuditStatus();}
 assert(n.object_type==='NOTEBOOK'&&norm(n.path)===norm(api.strictRecoveryAuditPath),'Strict audit notebook identity mismatch');
 const e=await api.strictRecoveryAuditExport();
 assert(textNorm(new TextDecoder().decode(Uint8Array.from(atob(e.content),c=>c.charCodeAt(0))))===textNorm(STRICT_SOURCE),'Strict audit notebook source mismatch');
 authorize(env,Math.floor(Date.now()/1000));
 const body=await recoveryPayload(g,api.strictRecoveryAuditPath,now);
 const x=await api.submit(body);
 assert(Number.isSafeInteger(x.run_id)&&x.run_id>0,'Ambiguous recovery submit');
 return {run_id:x.run_id,plan:NAME,checkpoint:expected.resume[0],step:250,mode:'conservative',gpu:'GPU_1xRTX6000',timeout_seconds:g.timeout_seconds,submitted:true};
}
export async function recoveryStatus(env,id,api=makeDatabricks(env)){
 const r=await api.getRun(id);assert(r.run_id===id&&r.run_name===NAME,'Recovery identity mismatch');
 const wanted=['checkpoint_audit','readiness','train'];
 const tasks=(r.tasks||[]).filter(t=>wanted.includes(t.task_key)).map(t=>({key:t.task_key,run_id:t.run_id,state:t.state?.life_cycle_state,result:t.state?.result_state}));
 return {run_id:id,state:r.state?.life_cycle_state,result:r.state?.result_state,tasks};
}

export const A10_NAME='vincent-v8-mcp-recovery-627461729533330-a10g-r1';
export const A10_READY=912077984954743;
const RTX_RECOVERY=488579417272432;
const A10_DEADLINE=1796997159;
export function authorizeA10(env,now=Math.floor(Date.now()/1000)){
 const g=grant(env,now);
 assert(env.VINCENT_GPU_A10_RECOVERY_APPROVAL===A10_NAME,'No exact A10 recovery approval');
 assert(['VINCENT_GPU_EXECUTION_ENABLED','VINCENT_GPU_ACL_ATTESTED','VINCENT_GPU_BUDGET_ATTESTED'].every(k=>env[k]==='true'),'GPU flags not enabled');
 assert(g.stage==='readiness'&&g.platform==='a10g'&&g.mode==='conservative'&&g.timeout_seconds===7200,'Wrong A10 standing readiness grant');
 assert(A10_DEADLINE-now>=3600,'Authorization too close to expiry');
 return g;
}
export async function a10RecoveryPayload(license,path,now=Math.floor(Date.now()/1000)){
 const g={stage:'train',platform:'a10g',mode:'conservative',timeout_seconds:41400,not_before:now-1,expires:A10_DEADLINE,validation_run_id:A10_READY,license_ack:license};
 const train=await payload(g,now);
 const idempotency_token=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(A10_NAME))),x=>x.toString(16).padStart(2,'0')).join('');
 return {run_name:A10_NAME,timeout_seconds:43200,idempotency_token,environments:train.environments,
 tasks:[{task_key:'checkpoint_audit',timeout_seconds:1800,max_retries:0,notebook_task:{notebook_path:path,source:'WORKSPACE'}},
 {...train.tasks[0],depends_on:[{task_key:'checkpoint_audit'}],run_if:'ALL_SUCCESS'}]};
}
export async function launchA10Recovery(env,api=makeDatabricks(env),now=Math.floor(Date.now()/1000)){
 const g=authorizeA10(env,now);
 const old=await api.getRun(RTX_RECOVERY);
 assert(old.run_id===RTX_RECOVERY&&old.run_name===NAME&&TERMINAL.has(old.state?.life_cycle_state)&&old.state.result_state==='FAILED','Previous RTX recovery is not terminal failed');
 const oldTrain=old.tasks?.find(t=>t.task_key==='train');
 assert(oldTrain?.state?.life_cycle_state==='SKIPPED'&&oldTrain.state.result_state==='UPSTREAM_FAILED'&&oldTrain.execution_duration===0,'RTX train may have executed');
 const license=oldTrain.notebook_task?.base_parameters?.LICENSE_ACK;
 assert(typeof license==='string'&&license.length>=8&&license.length<=512&&!/[\r\n]/.test(license),'Missing existing license acknowledgement');
 for(const [id,mode] of [[PARENT,'conservative'],[OPTIMIZED,'optimized']]){
  const p=await api.getRun(id);
  assert(p.run_id===id&&p.run_name==='vincent-v8-mcp-train-rtx6000-'+mode+'-'+PIN.commit.slice(0,7)&&TERMINAL.has(p.state?.life_cycle_state),'Previous run not terminal or pin mismatch');
 }
 const a=await auditStatus(env,AUDIT_ID,api);
 assert(a.result==='SUCCESS'&&a.state==='TERMINATED'&&auditOK(a.report),'Original checkpoint audit mismatch');
 const r=await api.getRun(A10_READY);
 assert(r.run_id===A10_READY&&r.run_name==='vincent-v8-mcp-readiness-a10g-conservative-'+PIN.commit.slice(0,7)&&r.state?.life_cycle_state==='TERMINATED'&&r.state.result_state==='SUCCESS'&&r.tasks?.length===1,'A10 readiness identity/state mismatch');
 const t=r.tasks[0],p=t.notebook_task?.base_parameters;
 assert(t.task_key==='readiness'&&t.state?.result_state==='SUCCESS'&&norm(t.notebook_task?.notebook_path)===norm(PIN.root+'/notebooks/12_gpu_readiness')&&p?.REPO_COMMIT===PIN.commit&&p?.REQUEST==='a10g'&&p?.MODE==='conservative'&&p?.EXPECT_NOTEBOOK_SHA256===PIN.readiness_sha,'A10 readiness configuration mismatch');
 const o=await api.getOutput(t.run_id);
 assert(!o.notebook_output?.truncated&&typeof o.notebook_output?.result==='string'&&readinessOK(JSON.parse(o.notebook_output.result),g),'A10 readiness evidence rejected');
 const repo=await api.getRepo();
 assert(repo.head_commit_id===PIN.commit&&norm(repo.path)===norm(PIN.root)&&String(repo.url).toLowerCase().replace(/\.git$/,'').replace(/\/$/,'')===PIN.repository.toLowerCase(),'Pinned repo mismatch');
 assert((await api.getNotebook('train')).object_type==='NOTEBOOK','Pinned train notebook missing');
 const n=await api.strictRecoveryAuditStatus();
 assert(n.object_type==='NOTEBOOK'&&norm(n.path)===norm(api.strictRecoveryAuditPath),'Strict audit notebook identity mismatch');
 const e=await api.strictRecoveryAuditExport();
 assert(textNorm(new TextDecoder().decode(Uint8Array.from(atob(e.content),c=>c.charCodeAt(0))))===textNorm(STRICT_SOURCE),'Strict audit notebook source mismatch');
 authorizeA10(env,Math.floor(Date.now()/1000));
 const body=await a10RecoveryPayload(license,api.strictRecoveryAuditPath,now);
 const x=await api.submit(body);
 assert(Number.isSafeInteger(x.run_id)&&x.run_id>0,'Ambiguous A10 recovery submit');
 return {run_id:x.run_id,plan:A10_NAME,checkpoint:expected.resume[0],step:250,mode:'conservative',gpu:'GPU_1xA10',timeout_seconds:43200,submitted:true};
}
export async function a10RecoveryStatus(env,id,api=makeDatabricks(env)){
 const r=await api.getRun(id);assert(r.run_id===id&&r.run_name===A10_NAME,'A10 recovery identity mismatch');
 return {run_id:id,state:r.state?.life_cycle_state,result:r.state?.result_state,tasks:(r.tasks||[]).filter(t=>['checkpoint_audit','train'].includes(t.task_key)).map(t=>({key:t.task_key,run_id:t.run_id,state:t.state?.life_cycle_state,result:t.state?.result_state,message:String(t.state?.state_message||'').slice(0,400)}))};
}
