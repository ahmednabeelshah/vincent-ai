import {makeDatabricks} from './worker.mjs';
import {standingConsent} from './standing-consent.mjs';
import {activeInventory} from './cpu-acquisition.mjs';
const JOB=907556278719335,COMMIT='293b19c4d75b42e476bb3f0010487dc65e4a0087',RUNNER='25bdd244-46f5-4d44-a661-d040d7624235',PATH='notebooks/34_vincent_storage_preflight';
const NAME='Vincent Storage Preflight 293b19c4';
const id=x=>Number.isSafeInteger(x)&&x>0;
const token=async()=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode('vincent-storage-preflight:'+JOB+':'+COMMIT))),b=>b.toString(16).padStart(2,'0')).join('');
const terminal=s=>['TERMINATED','SKIPPED','INTERNAL_ERROR'].includes(s?.life_cycle_state);
function validate(j){const s=j?.settings,t=s?.tasks?.[0];return j?.job_id===JOB&&j.run_as_user_name===RUNNER&&s.name===NAME&&s.git_source?.git_url==='https://github.com/ahmednabeelshah/vincent-ai'&&s.git_source?.git_commit===COMMIT&&!s.git_source?.git_branch&&!s.git_source?.git_tag&&s.tasks?.length===1&&t.task_key==='vincent'&&t.notebook_task?.source==='GIT'&&t.notebook_task?.notebook_path===PATH&&!Object.keys(t.notebook_task?.base_parameters??{}).length&&t.timeout_seconds===600&&(t.max_retries===undefined||t.max_retries===0)&&(t.retry_on_timeout===undefined||t.retry_on_timeout===false)&&!t.compute&&!t.new_cluster&&!t.existing_cluster_id&&!t.job_cluster_key&&!s.job_clusters?.length&&t.environment_key==='default'&&s.environments?.length===1&&s.environments[0].environment_key==='default'&&s.environments[0].spec?.environment_version==='6'&&!s.environments[0].spec?.dependencies?.length&&s.timeout_seconds===600&&s.max_concurrent_runs===1&&s.queue?.enabled===false&&!s.schedule&&!s.trigger&&!s.continuous;}
const authorized=env=>standingConsent(env).approved&&standingConsent(env).operations.includes('validate');
// Single owner-requested diagnostic, CPU only, 600s bound. Possible CPU charges, no claim of free credits.
// Admin workflow only; no new public endpoint, no general workload permission.
export async function runStoragePreflight(env){
 if(!authorized(env))return {status:'HOLD_OWNER_POLICY'};
 const api=makeDatabricks(env),registry=env.VINCENT_RUN_REGISTRY.getByName('vincent-secondary'),k=await token();
 const state=await registry.evaluationState(k);if(state.kind==='existing')return {status:'EXISTING',run_id:state.run_id};if(state.kind!=='available')return {status:'HOLD_REGISTRY',kind:state.kind};
 if(!validate(await api.getStoragePreflightJob()))return {status:'HOLD_JOB_IDENTITY'};
 if((await activeInventory(api)).length)return {status:'HOLD_ACTIVE_RUN'};
 const claim=await registry.claim({id:k,grant:{kind:'vincent-storage-preflight',job_id:JOB,commit:COMMIT,runner:RUNNER,path:PATH}});
 if(claim.kind!=='claimed')return {status:'HOLD_REGISTRY',kind:claim.kind,run_id:claim.run_id};
 if(!authorized(env)||!validate(await api.getStoragePreflightJob())||(await activeInventory(api)).length)return {status:'HOLD_RECONCILE'};
 const r=await api.startStoragePreflightJob(k);if(!id(r?.run_id))return {status:'HOLD_AMBIGUOUS_SUBMISSION'};
 await registry.record(k,r.run_id);return {status:'SUBMITTED',run_id:r.run_id,job_id:JOB,cpu_only:true,timeout_seconds:600,zero_cost_verified:false};
}
export async function storagePreflightStatus(env){
 const api=makeDatabricks(env),registry=env.VINCENT_RUN_REGISTRY.getByName('vincent-secondary'),k=await token();
 const state=await registry.evaluationState(k);if(state.kind!=='existing')return {status:'HOLD_REGISTRY',kind:state.kind};
 const id=state.run_id,record=await registry.lookup(id);if(record?.id!==k||record.grant?.kind!=='vincent-storage-preflight')throw Error('Preflight run ownership mismatch');
 const r=await api.getRun(id);if(r.run_id!==id||r.job_id!==JOB||(r.run_as_user_name!==undefined&&r.run_as_user_name!==RUNNER)||(r.git_source?.git_commit!==undefined&&r.git_source.git_commit!==COMMIT)||!validate(await api.getStoragePreflightJob()))throw Error('Preflight run identity mismatch');
 const tasks=r.tasks??[],t=tasks.find(x=>x.task_key==='vincent');if(tasks.length!==1||!t||t.compute?.hardware_accelerator||t.notebook_task?.notebook_path!==PATH)throw Error('Preflight task identity mismatch');
 const out={run_id:id,state:r.state?.life_cycle_state,result:r.state?.result_state,finished:terminal(r.state)&&terminal(t.state)};
 if(out.finished){if(out.result==='SUCCESS'){const o=await api.getOutput(t.run_id);if(o.notebook_output?.truncated||typeof o.notebook_output?.result!=='string'||o.notebook_output.result.length>4096)throw Error('Probe output unavailable');const q=JSON.parse(o.notebook_output.result);const hash=async x=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(x))),b=>b.toString(16).padStart(2,'0')).join('');const expected=await hash('Vincent bounded storage preflight v1\n'.repeat(4096));const runnerHash=await hash(RUNNER);out.report={status:q.status,bytes_written:q.bytes_written,sha256:q.sha256,mount_reported_total_bytes:q.mount_reported_total_bytes,mount_reported_free_bytes:q.mount_reported_free_bytes,remote_quota_verified:q.remote_quota_verified===true,cross_worker_mount_verified:q.cross_worker_mount_verified===true,training_performed:q.training_performed===true,runner_hash_matches:q.effective_runner_sha256===runnerHash,checksum_matches:q.sha256===expected};out.report_verified=q.status==='VINCENT_VOLUME_RW_VERIFIED'&&q.bytes_written===new TextEncoder().encode('Vincent bounded storage preflight v1\n'.repeat(4096)).length&&q.sha256===expected&&q.effective_runner_sha256===runnerHash&&q.training_performed===false; if(!out.report_verified)return {...out,status:'HOLD_REPORT_IDENTITY'};}await registry.finish(k,id);}
 return out;
}
export async function inspectStoragePreflight(env){const j=await makeDatabricks(env).getStoragePreflightJob(),s=j.settings,t=s.tasks?.[0];return {job_id:j.job_id,runner_matches:j.run_as_user_name===RUNNER,source:s.git_source,job_name:s.name,timeout_seconds:s.timeout_seconds,max_concurrent_runs:s.max_concurrent_runs,queue:s.queue,scheduled:!!(s.schedule||s.trigger||s.continuous),task_count:s.tasks?.length,task:{key:t.task_key,notebook:t.notebook_task,timeout:t.timeout_seconds,max_retries:t.max_retries,retry_on_timeout:t.retry_on_timeout,compute:t.compute,cluster_present:!!(t.new_cluster||t.existing_cluster_id||t.job_cluster_key),environment_key:t.environment_key},environments:s.environments,job_clusters_count:s.job_clusters?.length??0,valid:validate(j)};}
