import {runIsolatedCoordinatorSmoke} from './general-coordinator-smoke.mjs';
import {WorkflowEntrypoint} from 'cloudflare:workers';
import {makeGeneralDatabricksTransport} from './general-databricks-transport.mjs';
import {sharedJournal} from './general-journal-do.mjs';
const RUN=861318360200954,JOB=907556278719335,PATH='notebooks/34_vincent_storage_preflight',RUNNER='25bdd244-46f5-4d44-a661-d040d7624235';
const digest=async x=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(x))),b=>b.toString(16).padStart(2,'0')).join('');
export async function inspectReadiness(env,api=makeGeneralDatabricksTransport(env)){
 const out={general_executor_oauth_verified:false,run_read_verified:false,runner_verified:false,volume_read_write_verified:false,remote_quota_verified:false,compute_budget_verified:false,global_coordination_verified:false};
 try{
 const r=await api.getRun(RUN);out.general_executor_oauth_verified=true;
 const t=r.tasks?.[0];
 if(r.run_id!==RUN||r.job_id!==JOB||r.tasks?.length!==1||t?.task_key!=='vincent'||t.notebook_task?.source!=='GIT'||t.notebook_task?.notebook_path!==PATH||t.compute?.hardware_accelerator||r.state?.life_cycle_state!=='TERMINATED'||r.state?.result_state!=='SUCCESS'||t.state?.result_state!=='SUCCESS')return {...out,status:'HOLD_RUN_IDENTITY'};
 out.run_read_verified=true;
 const o=await api.getOutput(t.run_id);
 if((o.metadata?.run_id!==undefined&&o.metadata.run_id!==t.run_id)||o.notebook_output?.truncated||typeof o.notebook_output?.result!=='string'||o.notebook_output.result.length>4096)return {...out,status:'HOLD_REPORT'};
 const q=JSON.parse(o.notebook_output.result),payload='Vincent bounded storage preflight v1\n'.repeat(4096);
 out.runner_verified=q.effective_runner_sha256===await digest(RUNNER);
 out.volume_read_write_verified=q.status==='VINCENT_VOLUME_RW_VERIFIED'&&q.bytes_written===new TextEncoder().encode(payload).length&&q.sha256===await digest(payload)&&q.training_performed===false;
 const runs=await api.listActiveRuns();out.visible_active_count=runs.length;
 const lease=await sharedJournal(env).current();out.general_journal_status=lease?.status??'UNKNOWN';
 const legacy=await env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary').coordinationStatus();out.legacy_registry_status=legacy?.status??'UNKNOWN';out.both_registries_idle=out.general_journal_status==='IDLE'&&out.legacy_registry_status==='IDLE';
 return {...out,status:out.runner_verified&&out.volume_read_write_verified?'SCOPED_EVIDENCE_VERIFIED':'HOLD_REPORT_IDENTITY',run_id:RUN,job_id:JOB,bytes_written:q.bytes_written,sha256:q.sha256,execution_enabled:env.VINCENT_GENERAL_EXECUTION_ENABLED==='true'};
 }catch(e){return {...out,status:'HOLD_UPSTREAM_ACCESS',http_status:Number.isInteger(e?.httpStatus)?e.httpStatus:null};}
}
export class VincentGeneralReadinessEvidence extends WorkflowEntrypoint {
 async run(event,step){if(event.payload?.operation==='isolated-coordinator-smoke-v1'||event.payload==='{\"operation\":\"isolated-coordinator-smoke-v1\"}')return step.do('exercise isolated shared and local journals',{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},()=>runIsolatedCoordinatorSmoke(this.env));return step.do('verify exact prior CPU evidence using General executor',{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},()=>inspectReadiness(this.env));}
}
