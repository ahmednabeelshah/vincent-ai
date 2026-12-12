// Fixed CPU-only acquisition path, separate from GPU policy. No caller-selected parameters.
import {standingConsent} from './standing-consent.mjs';
const REPO='https://github.com/ahmednabeelshah/vincent-ai';
export const CPU=Object.freeze({commit:'e0809f76299177aa9412b0273809a8a003903727',notebook:'notebooks/31_neural_fusion_pilot.py',model:'mistral.ministral-3-3b-instruct',max_bytes:10000000000,timeout_seconds:3600,workers:8});
const id=n=>Number.isSafeInteger(n)&&n>0;
const exact=(x,keys)=>!!x&&typeof x==='object'&&!Array.isArray(x)&&Object.keys(x).sort().join(',')===keys.slice().sort().join(',');
const terminal=new Set(['TERMINATED','SKIPPED','INTERNAL_ERROR']);
const active=new Set(['QUEUED','PENDING','RUNNING','TERMINATING','BLOCKED','WAITING_FOR_RETRY']);
const hex=(x,n)=>typeof x==='string'&&x.length===n&&/^[a-f0-9]+$/.test(x);
const PARAMS=Object.freeze({CONFIRM:'I-AUTHORIZE-CHECKPOINT-DOWNLOAD',FILE_WORKERS:'8'});
// Owner-approved fixed pilot; no separate manual attestation form.
 // Databricks still enforces workspace/volume access. Free-credit coverage is not asserted.
export function cpuGrant(env,now){
 const consent=standingConsent(env);
 if(env.VINCENT_CPU_ACQUISITION_ENABLED!=='true'||!Number.isSafeInteger(now)||!consent.approved||!consent.operations.includes('download_weights'))return null;
 return Object.freeze({account:'secondary',commit:CPU.commit,max_bytes:CPU.max_bytes,timeout_seconds:CPU.timeout_seconds,approval_id:CPU.commit.slice(0,32)});
}
export function cpuCapabilities(env,now){
 const g=cpuGrant(env,now);
 return {supported:true,execution_enabled:!!g&&!!env.VINCENT_RUN_REGISTRY,policy_valid:!!g,authorization:'standing_owner_approval',shared_registry_configured:!!env.VINCENT_RUN_REGISTRY,commit:CPU.commit,max_bytes:CPU.max_bytes,timeout_seconds:CPU.timeout_seconds,credit_coverage_verified:false,workspace_acl:'enforced_by_databricks',inventory_scope:'runner_visible'};
}
export async function cpuPayload(p,digest=async s=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(s))),b=>b.toString(16).padStart(2,'0')).join('')){
 const run_name='vincent-cpu-acquisition-'+p.approval_id;
 const token=await digest(run_name+':'+CPU.commit);
 if(!hex(token,64))throw Error('Invalid digest');
 return {run_name,idempotency_token:token,timeout_seconds:CPU.timeout_seconds,git_source:{git_url:REPO,git_provider:'gitHub',git_commit:CPU.commit},tasks:[{task_key:'acquire',max_retries:0,timeout_seconds:CPU.timeout_seconds,notebook_task:{source:'GIT',notebook_path:CPU.notebook,base_parameters:{...PARAMS}}}]};
}
export async function activeInventory(api){
 let next;const seen=new Set(),tokens=new Set(),runs=[];
 for(let page=0;page<20;page++){
  const x=await api.listCpuActive(next);
  if(!Array.isArray(x.runs)&&!(x.runs===undefined&&!x.has_more&&!x.next_page_token))throw Error('Invalid run inventory');
  for(const r of x.runs||[]){
   if(!id(r.run_id)||seen.has(r.run_id)||!active.has(r.state?.life_cycle_state)||runs.length>=1024)throw Error('Invalid run inventory');
   seen.add(r.run_id);runs.push(r.run_id);
  }
  next=x.next_page_token;
  if(!next){if(x.has_more)throw Error('Incomplete run inventory');return runs;}
  if(typeof next!=='string'||next.length>4096||tokens.has(next))throw Error('Incomplete run inventory');
  tokens.add(next);
 }
 throw Error('Incomplete run inventory');
}
export async function cpuSubmit({env,api,registry,clock,authorized,digest}){
 if(!authorized)return {status:'DENIED'};
 const p=cpuGrant(env,clock());if(!p||!registry)return {status:'HOLD_POLICY_OR_REGISTRY'};
 let body,stage='payload';
 try{
  body=await cpuPayload(p,digest);
  stage='inventory';if((await activeInventory(api)).length)return {status:'HOLD_ACTIVE_RUN'};
  if(!cpuGrant(env,clock()))return {status:'HOLD_POLICY'};
  const plan={id:body.idempotency_token,grant:{kind:'neural-cpu',run_name:body.run_name,commit:CPU.commit}};
  stage='registry_claim';const claim=await registry.claim(plan);
  if(claim.kind==='existing')return {status:'EXISTING',run_id:claim.run_id};
  if(claim.kind!=='claimed')return {status:'HOLD_RECONCILE'};
  // Claim stays held on all uncertain outcomes; no retries or automatic release.
  stage='post_claim_inventory';if(!cpuGrant(env,clock())||(await activeInventory(api)).length)return {status:'HOLD_RECONCILE'};
 }catch(e){return {status:'HOLD_RECONCILE',stage,reason:/^Databricks (HTTP [0-9]{3}|OAuth HTTP [0-9]{3})$/.test(e.message)?e.message:'UNAVAILABLE'};}
 try{
  const x=await api.submit(body);
  if(!id(x?.run_id))return {status:'HOLD_RECONCILE'};
  await registry.record(body.idempotency_token,x.run_id);
  return {status:'SUBMITTED',run_id:x.run_id,commit:CPU.commit};
 }catch(e){return {status:'HOLD_RECONCILE',stage:'submit_or_record',reason:/^Databricks (HTTP [0-9]{3}|OAuth HTTP [0-9]{3})$/.test(e.message)?e.message:'UNAVAILABLE'};}
}
export async function cpuStatus(api,registry,runId){
 if(!registry||!id(runId))throw Error('CPU run denied');
 const plan=await registry.lookup(runId);
 if(plan?.grant?.kind!=='neural-cpu'||plan.grant.commit!==CPU.commit||plan.run_id!==runId)throw Error('CPU run denied');
 const r=await api.getRun(runId),t=r.tasks?.[0],g=r.git_source;
 if(r.run_id!==runId||r.run_name!==plan.grant.run_name||(g?.git_snapshot?.used_commit??g?.git_commit)!==CPU.commit||g.git_url!==REPO||r.tasks?.length!==1||t?.task_key!=='acquire'||t.notebook_task?.notebook_path!==CPU.notebook||!exact(t.notebook_task?.base_parameters,Object.keys(PARAMS))||!Object.entries(PARAMS).every(([k,v])=>t.notebook_task.base_parameters[k]===v))throw Error('CPU run identity mismatch');
 const s=r.state?.life_cycle_state,ts=t.state?.life_cycle_state;
 if(!active.has(s)&&!terminal.has(s))throw Error('Unknown CPU state');
 if(terminal.has(s)&&terminal.has(ts))await registry.finish(plan.id,runId);
 return {run_id:runId,state:s,result:r.state?.result_state,task_state:ts,weights_verified:null,receipt_verification:'requires volume receipt review'};
}
