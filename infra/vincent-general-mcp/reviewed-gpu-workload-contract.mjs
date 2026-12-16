// Staged generic GPU workload admission contract. No live submission endpoint.
// Registry and approval records MUST come from trusted server configuration;
// never accept them from caller requests. Existing live gates remain unchanged.
import {A10_REPO,A10_RUNNER} from './general-native-a10-contract.mjs';

const hex=(s,n)=>typeof s==='string'&&s.length===n&&/^[0-9a-f]+$/.test(s);
const key=s=>typeof s==='string'&&/^[a-z0-9][a-z0-9-]{2,63}$/.test(s);
const positive=n=>Number.isSafeInteger(n)&&n>0;
const exact=(o,keys)=>o&&typeof o==='object'&&!Array.isArray(o)&&Object.keys(o).sort().join('|')===keys.slice().sort().join('|');
const safePath=p=>typeof p==='string'&&p.length<=240&&p.split('/').every(s=>/^[A-Za-z0-9][A-Za-z0-9_.-]*$/.test(s)&&s!=='.'&&s!=='..');
// Owner-authorized single retry of the exact zero-execution timed-out run.
// This is a revised timeout on the same saved job, not a quota workaround.
export function timeoutRetry(p){
 return p?.workload_id==='native-context-bridge-device-v1'&&p.commit==='75b41de92529874d19dade3abed18e8ce1a7a964'&&p.source_sha256==='6c7a1ecb7e1df4e060fb07b838734653c09e4a46dea41129b5b263a0aa06c381'&&p.review_digest==='e164396992a3bcde22cbee0f6855d7ef9d3b05e6c5c0f9140c47050f64ed1c44'&&p.ci_run===49300588502&&p.notebook_path==='notebooks/research/vincent_context_bridge_device_validation'&&p.accelerator==='GPU_1xA10'&&p.timeout_seconds===1800&&p.persistent_storage===false&&p.paid_compute===false&&p.approved===true;
}
export const TIMEOUT_RETRY_JOB=578936930578625,TIMEOUT_RETRY_RUN=1090302996783326;
export function admitReviewedWorkload(request,registry,readiness){
 if(!exact(request,['workload_id'])||!key(request.workload_id))throw Error('invalid workload selector');
 if(!Array.isArray(registry))throw Error('trusted registry missing');
 const matches=registry.filter(x=>x?.workload_id===request.workload_id);
 if(matches.length!==1)throw Error('workload not uniquely approved');
 const p=matches[0];
 if(!exact(p,['workload_id','repo','commit','notebook_path','source_sha256','review_digest','ci_run','ci_success','accelerator','timeout_seconds','memory_bound_verified','persistent_storage','approved','paid_compute'])||
 p.approved!==true||p.paid_compute!==false||p.ci_success!==true||p.repo!==A10_REPO||!hex(p.commit,40)||!hex(p.source_sha256,64)||!hex(p.review_digest,64)||!positive(p.ci_run)||!safePath(p.notebook_path)||
 !['GPU_1xA10','GPU_1xRTX6000'].includes(p.accelerator)||!positive(p.timeout_seconds)||p.timeout_seconds>1800||
 typeof p.persistent_storage!=='boolean'||typeof p.memory_bound_verified!=='boolean'||(p.accelerator==='GPU_1xRTX6000'&&!p.memory_bound_verified))throw Error('reviewed workload invalid');
 // The trusted runtime must obtain these independently from live evidence,
 // not assert them based on standing approval or the caller's request.
 if(readiness?.execute_scope!==true||readiness?.free_enrollment_verified!==true||(readiness?.shared_registry_idle!==true&&!(readiness?.same_uncertain_lease_verified===true&&p.accelerator==='GPU_1xA10'&&p.persistent_storage===false&&p.timeout_seconds<=900))||
 readiness?.source_review_verified!==true||
 !(readiness?.provider_admission_permitted===true||(readiness?.native_submission_authorized===true&&readiness?.provider_admission_permitted===false&&p.accelerator==='GPU_1xA10'&&p.persistent_storage===false&&(p.timeout_seconds<=900||timeoutRetry(p))))||
 readiness?.duplicate_or_unreconciled!==false)throw Error('runtime admission unavailable');
 if(p.persistent_storage&&(readiness.storage_verified!==true||readiness.credit_coverage_verified!==true))throw Error('persistent workload admission unavailable');
 return Object.freeze({...p});
}
export function reviewedSettings(p){
 return {name:'Vincent-Reviewed-'+p.commit.slice(0,16)+'-'+p.source_sha256.slice(0,16)+'-'+p.accelerator+(Number.isSafeInteger(p.replacement_run_id)&&p.replacement_run_id>0?'-R'+p.replacement_run_id:''),run_as:{service_principal_name:A10_RUNNER},
 git_source:{git_url:A10_REPO,git_provider:'gitHub',git_commit:p.commit},timeout_seconds:p.timeout_seconds,
 max_concurrent_runs:1,queue:{enabled:false},environments:[{environment_key:'gpu',spec:{base_environment:'databricks_ai_v6'}}],
 tasks:[{task_key:'vincent',notebook_task:{source:'GIT',notebook_path:p.notebook_path},
 compute:{hardware_accelerator:p.accelerator},environment_key:'gpu',timeout_seconds:p.timeout_seconds,
 max_retries:0,retry_on_timeout:false,disable_auto_optimization:true}]};
}
const canonical=x=>Array.isArray(x)?x.map(canonical):x&&typeof x==='object'?Object.fromEntries(Object.keys(x).sort().map(k=>[k,canonical(x[k])])):x;
export function exactReviewedSettings(actual,p){
 // The Jobs GET API adds documented inert defaults to Jobs CREATE input.
 // Strip only explicit neutral values; all other additions or changes fail.
 if(!actual||typeof actual!=='object'||Array.isArray(actual))return false;
 const s=structuredClone(actual);
 const empty=x=>!!x&&typeof x==='object'&&!Array.isArray(x)&&Object.keys(x).length===0;
 const remove=(o,k,predicate)=>{if(Object.hasOwn(o,k)&&predicate(o[k]))delete o[k];};
 for(const o of [s,...(Array.isArray(s.tasks)?s.tasks.filter(x=>x&&typeof x==='object'&&!Array.isArray(x)):[])]){
  remove(o,'email_notifications',empty);remove(o,'webhook_notifications',empty);
  remove(o,'notification_settings',empty);
 }
 remove(s,'format',x=>x==='MULTI_TASK');
 if(Array.isArray(s.tasks)&&s.tasks.length===1&&s.tasks[0]&&typeof s.tasks[0]==='object'){
  const t=s.tasks[0];
  remove(t,'run_if',x=>x==='ALL_SUCCESS');remove(t,'disabled',x=>x===false);
  remove(t,'depends_on',x=>Array.isArray(x)&&x.length===0);remove(t,'libraries',x=>Array.isArray(x)&&x.length===0);
  if(t.max_retries===0)remove(t,'min_retry_interval_millis',x=>Number.isSafeInteger(x)&&x>=0);
  if(t.notebook_task&&typeof t.notebook_task==='object')remove(t.notebook_task,'base_parameters',empty);
 }
 return JSON.stringify(canonical(s))===JSON.stringify(canonical(reviewedSettings(p)));
}
// Stable logical identity, not a provider job ID or notebook folder.
// A failed/ambiguous allocation must be reconciled separately; no retry override.
export function workloadIdentity(p){
 return ['vincent-reviewed-v1',p.repo,p.commit,p.notebook_path,p.accelerator,...(timeoutRetry(p)?['timeout-retry-1800',TIMEOUT_RETRY_RUN]:[])].join(':');
}
