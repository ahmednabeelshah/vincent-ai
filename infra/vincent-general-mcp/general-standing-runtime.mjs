import {zeroTimeoutGrant} from './owner-zero-timeout.mjs';
// Owner-delegated standing policy. The policy is installed only through the
// authenticated Cloudflare administrator control plane, never via MCP arguments.
// No per-job signature: authenticated owner selects a reviewed workload and
// bounded parameters. Existing signed-plan route remains intact and separate.
import {validPlan} from './general-approval-review.mjs';
import {buildJobPayload} from './general-execution-controller.mjs';
import {collectEvidence} from './general-production-runtime.mjs';
import {makeGeneralDatabricksTransport} from './general-databricks-transport.mjs';
const exact=(x,k)=>!!x&&typeof x==='object'&&!Array.isArray(x)&&Object.keys(x).sort().join(',')===k.slice().sort().join(',');
const hex=(x,n)=>typeof x==='string'&&x.length===n&&/^[a-f0-9]+$/.test(x);
const id=x=>Number.isSafeInteger(x)&&x>0;
const own=(x,k)=>Object.hasOwn(x,k);
const fail=()=>{throw Error('Standing authorization unavailable');};
const deny=()=>({status:'DENIED'});
const path=(x,root,ext)=>typeof x==='string'&&x.length<=200&&x.startsWith(root+'/')&&x.split('/').every(s=>/^[A-Za-z0-9_-][A-Za-z0-9_.-]*$/.test(s))&&ext.test(x);
const safeValue=x=>typeof x==='string'&&x.length<=256&&!/[\u0000-\u001f\u007f]/.test(x);
const reserved=new Set(['REPO_COMMIT','EXPECT_NOTEBOOK_SHA256','EXPECT_CONFIG_SHA256','VINCENT_CONFIG_PATH','AUTH_EXPIRES_UNIX','ALLOW_A10G_FALLBACK','CONFIRM_GPU','RUN','DRY_RUN']);
const paramKey=k=>/^[A-Z][A-Z0-9_]{0,63}$/.test(k)&&!reserved.has(k);
const workloadKey=k=>typeof k==='string'&&/^[a-z0-9][a-z0-9_-]{0,63}$/.test(k);
const digest=async x=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(JSON.stringify(x)))),b=>b.toString(16).padStart(2,'0')).join('');
const statuses=new Set(['TERMINATED','SKIPPED','INTERNAL_ERROR']);
const RUNNER='25bdd244-46f5-4d44-a661-d040d7624235';
const REPO='https://github.com/ahmednabeelshah/vincent-ai';
function ruleOK(r){
 if(r?.type==='enum')return exact(r,['type','values'])&&Array.isArray(r.values)&&r.values.length>0&&r.values.length<=64&&r.values.every(safeValue)&&new Set(r.values).size===r.values.length;
 if(r?.type==='integer')return exact(r,['type','min','max'])&&Number.isSafeInteger(r.min)&&Number.isSafeInteger(r.max)&&r.min<=r.max&&Math.abs(r.min)<=1e9&&Math.abs(r.max)<=1e9;
 if(r?.type==='number')return exact(r,['type','min','max'])&&Number.isFinite(r.min)&&Number.isFinite(r.max)&&r.min<=r.max&&Math.abs(r.min)<=1e9&&Math.abs(r.max)<=1e9;
 return false;
}
function paramOK(x,r){
 if(r.type==='enum')return r.values.includes(x);
 if(typeof x!=='number'||!Number.isFinite(x)||r.type==='integer'&&!Number.isSafeInteger(x))return false;
 return x>=r.min&&x<=r.max;
}
const policyFields=['schema','account','project','not_before','expires','max_concurrent','paid_compute','reviewed','cpu_tests_passed','runner_acl_verified','free_compute_verified','legacy_launches_retired','inventory_scope_attested','prior_run_ids','workloads'];
const workloadFields=['repo_commit','notebook_sha256','config_sha256','notebook_path','config_path','purpose','operation','platform','max_timeout_seconds','fixed_parameters','parameter_rules','readiness','checkpoint','checkpoint_audit_run_id','checkpoint_audit_report_sha256'];
export function parseStandingPolicy(raw,now){
 try{
  if(typeof raw!=='string'||raw.length>65536||!Number.isSafeInteger(now))return null;
  const p=JSON.parse(raw);
  if(!exact(p,policyFields)||p.schema!=='vincent-owner-standing-v1'||p.account!=='secondary'||p.project!=='vincent'||p.max_concurrent!==1||p.paid_compute!==false||
   !['reviewed','cpu_tests_passed','runner_acl_verified','free_compute_verified','legacy_launches_retired','inventory_scope_attested'].every(k=>p[k]===true)||
   !Number.isSafeInteger(p.not_before)||!Number.isSafeInteger(p.expires)||p.not_before>now||p.expires<=now||p.expires-p.not_before>30*86400||
   !Array.isArray(p.prior_run_ids)||p.prior_run_ids.length>128||!p.prior_run_ids.includes(685738115387835)||!p.prior_run_ids.every(id)||new Set(p.prior_run_ids).size!==p.prior_run_ids.length||
   !p.workloads||Array.isArray(p.workloads)||typeof p.workloads!=='object'||Object.keys(p.workloads).length<1||Object.keys(p.workloads).length>32)return null;
  for(const [k,w] of Object.entries(p.workloads)){
   if(!workloadKey(k)||!exact(w,workloadFields)||!path(w.notebook_path,'notebooks',/\.(ipynb|py)$/)||!path(w.config_path,'configs',/\.(yaml|yml|json)$/)||
    !Number.isSafeInteger(w.max_timeout_seconds)||w.max_timeout_seconds<600||w.max_timeout_seconds>(w.operation==='validate'?14400:43200)||
    !w.fixed_parameters||typeof w.fixed_parameters!=='object'||Array.isArray(w.fixed_parameters)||!w.parameter_rules||typeof w.parameter_rules!=='object'||Array.isArray(w.parameter_rules)||
    Object.keys(w.fixed_parameters).length+Object.keys(w.parameter_rules).length>24||
    !Object.entries(w.fixed_parameters).every(([k,v])=>paramKey(k)&&safeValue(v))||
    !Object.entries(w.parameter_rules).every(([k,r])=>paramKey(k)&&!own(w.fixed_parameters,k)&&ruleOK(r)))return null;
   const check={schema:'vincent-general-approval-v1',approval_id:'0'.repeat(32),account:'secondary',project:'vincent',repository:'ahmednabeelshah/vincent-ai',
    repo_commit:w.repo_commit,notebook_sha256:w.notebook_sha256,config_sha256:w.config_sha256,purpose:w.purpose,operation:w.operation,platform:w.platform,
    timeout_seconds:600,not_before:now,expires:now+600,max_concurrent:1,paid_compute:false,readiness:w.readiness,checkpoint:w.checkpoint};
   if(!validPlan(check,now))return null;
   if(w.operation==='resume'){if(!id(w.checkpoint_audit_run_id)||!hex(w.checkpoint_audit_report_sha256,64))return null;}
   else if(w.checkpoint_audit_run_id!==null||w.checkpoint_audit_report_sha256!==null)return null;
  }
  return p;
 }catch{return null;}
}
export async function resolveStandingRequest(policy,request,now,zeroPolicy=null){
 if(!policy||!exact(request,['request_id','workload_id','timeout_seconds','parameters'])||!hex(request.request_id,32)||!workloadKey(request.workload_id)||
  !own(policy.workloads,request.workload_id)||!Number.isSafeInteger(request.timeout_seconds)||(request.timeout_seconds!==0&&request.timeout_seconds<600))return null;
 const w=policy.workloads[request.workload_id],zero=request.timeout_seconds===0,t=zero?w.max_timeout_seconds:request.timeout_seconds;
 if(zero&&!zeroTimeoutGrant(zeroPolicy,request.workload_id,w,now))return null;
 if(t>w.max_timeout_seconds||policy.expires-now<t||!exact(request.parameters,Object.keys(w.parameter_rules)))return null;
 if(!Object.entries(request.parameters).every(([k,v])=>paramOK(v,w.parameter_rules[k])))return null;
 // No override of reviewed commit, notebook, config, GPU, safety controls or verified checkpoint.
 const parameters=Object.fromEntries([...Object.entries(w.fixed_parameters),...Object.entries(request.parameters).map(([k,v])=>[k,String(v)])].sort(([a],[b])=>a.localeCompare(b)));
 const plan={schema:'vincent-general-approval-v1',approval_id:request.request_id,account:'secondary',project:'vincent',repository:'ahmednabeelshah/vincent-ai',
  repo_commit:w.repo_commit,notebook_sha256:w.notebook_sha256,config_sha256:w.config_sha256,purpose:w.purpose,operation:w.operation,platform:w.platform,
  timeout_seconds:t,not_before:now,expires:Math.min(policy.expires,now+86400),max_concurrent:1,paid_compute:false,readiness:w.readiness,checkpoint:w.checkpoint};
 if(!validPlan(plan,now))return null;
 const manifest={schema:'vincent-general-job-v1',plan,notebook_path:w.notebook_path,config_path:w.config_path,base_parameters:parameters};
 // Stable digest across retries; per-request ID is permanently consumed by journal.
 const approval_sha256=await digest({schema:'vincent-standing-request-v1',policy:await digest(policy),request_id:request.request_id,workload_id:request.workload_id,timeout_seconds:t,parameters,...(zero?{provider_timeout_seconds:0}:{})});
 return {manifest,approval_sha256,...(zero?{zero_timeout_workload:request.workload_id}:{}),release:{...policy,checkpoint_audit_run_id:w.checkpoint_audit_run_id,checkpoint_audit_report_sha256:w.checkpoint_audit_report_sha256}};
}
function identityMatches(r,run_id,approval_id){return r?.run_id===run_id&&r.run_name==='vincent-general-'+approval_id&&r.run_as_user_name===RUNNER&&r.git_source?.git_url===REPO&&hex(r.git_source?.git_commit,40);}
export function createStandingRuntime(env,{verifyExecuteScope,clock=()=>Math.floor(Date.now()/1000),apiFactory=makeGeneralDatabricksTransport,journalFactory}={}){
 if(env.VINCENT_GENERAL_EXECUTION_ENABLED!=='true'||env.VINCENT_GENERAL_AUTHORIZATION_MODE!=='owner-standing-v1'||typeof verifyExecuteScope!=='function'||typeof journalFactory!=='function')return null;
 try{
  const policy=parseStandingPolicy(env.VINCENT_GENERAL_STANDING_POLICY,clock());if(!policy)return null;
  const journal=journalFactory(env),api=apiFactory(env);
  return Object.freeze({
   listWorkloads(){return Object.entries(policy.workloads).map(([workload_id,w])=>({workload_id,operation:w.operation,platform:w.platform,repo_commit:w.repo_commit,notebook_path:w.notebook_path,max_timeout_seconds:w.max_timeout_seconds,zero_timeout_authorized:zeroTimeoutGrant(env.VINCENT_GENERAL_ZERO_TIMEOUT_POLICY,workload_id,w,clock()),parameter_rules:w.parameter_rules}));},
   async executeJob(request,authorization){
    if(!await verifyExecuteScope(authorization))return deny();
    let v;
    try{
     v=await resolveStandingRequest(policy,request,clock(),env.VINCENT_GENERAL_ZERO_TIMEOUT_POLICY);if(!v)return deny();
     const e=await collectEvidence(api,v,v.release,clock),now=clock(),p=v.manifest.plan;
     if(!validPlan(p,now)||policy.expires<now+p.timeout_seconds)return deny();
     const r=await journal.reserve({approval:{approval_id:p.approval_id,approval_sha256:v.approval_sha256,expires:p.expires,verified:true},inventory:e.inventory,now});
     if(r?.status!=='RESERVED')return {status:r?.status??'HOLD'};
     const s=await journal.markSubmissionUncertain({approval_id:p.approval_id,now:clock()});
     if(s?.status!=='RECONCILE_SUBMISSION')return {status:'HOLD'};
    }catch{return {status:'HOLD'};}
    try{
     const payload=buildJobPayload(v);
     const r=v.zero_timeout_workload?await api.submitOwnerZeroTimeoutPayload(payload,v.zero_timeout_workload):await api.submitApprovedPayload(payload);
     if(!id(r?.run_id))return {status:'RECONCILE_SUBMISSION'};
     const x=await journal.registerObservedRun({approval_id:v.manifest.plan.approval_id,run_id:r.run_id,approval_sha256:v.approval_sha256});
     return x?.status==='TRACKING'?{status:'SUBMITTED',run_id:r.run_id}:{status:'RECONCILE_SUBMISSION'};
    }catch{return {status:'RECONCILE_SUBMISSION'};}
   },
   async getRegisteredRun(run_id){
    const x=await journal.lookupRun({run_id});if(!x?.approval_id||x.run_id!==run_id)fail();
    const r=await api.getRun(run_id);if(!identityMatches(r,run_id,x.approval_id))fail();return r;
   },
   async reconcile(authorization){
    if(!await verifyExecuteScope(authorization))return deny();
    const lease=await journal.current();
    if(lease?.status==='IDLE')return {status:'IDLE'};
    if(!['TRACKING','CANCELLATION_UNCERTAIN'].includes(lease?.status)||!id(lease.run_id))return {status:'HOLD_RECONCILE'};
    const r=await api.getRun(lease.run_id);
    if(!identityMatches(r,lease.run_id,lease.approval_id)||!statuses.has(r.state?.life_cycle_state))return {status:'HOLD'};
    const observed_at=clock(),runs=await api.listActiveRuns(),now=clock();
    if(now-observed_at>120||now<observed_at)return {status:'HOLD'};
    const x=await journal.observeTerminal({approval_id:lease.approval_id,run_id:lease.run_id,now,inventory:{account:'secondary',project:'vincent',complete:true,observed_at,unresolved_submission:false,unresolved_cancellation:false,runs:[...runs,{run_id:lease.run_id,state:r.state.life_cycle_state}]}});
    return {status:x.status};
   }
  });
 }catch{return null;}
}
