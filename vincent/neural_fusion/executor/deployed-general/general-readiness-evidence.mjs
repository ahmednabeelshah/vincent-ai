import {verifyPreflight} from './general-preflight-registration.mjs';
import {createNativeRuntime} from './general-native-runtime.mjs';
import {createA10Runtime} from './general-native-a10-runtime.mjs';
import {makeCoordinatedJournal} from './general-coordination.mjs';
import {runIsolatedCoordinatorSmoke} from './general-coordinator-smoke.mjs';
import {WorkflowEntrypoint} from 'cloudflare:workers';
import {makeGeneralDatabricksTransport} from './general-databricks-transport.mjs';
import {sharedJournal} from './general-journal-do.mjs';
import {loadReviewedRegistry} from './reviewed-gpu-workload-runtime.mjs';
import {workloadIdentity,reviewedSettings} from './reviewed-gpu-workload-contract.mjs';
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
 async run(event,step){
  const op=typeof event.payload==='string'?JSON.parse(event.payload).operation:event.payload?.operation;
  if(['native-v10-cpu-evaluation-v1','native-v10-cpu-evaluation-status-v1'].includes(op)){
   const p=typeof event.payload==='string'?JSON.parse(event.payload):event.payload;
   const runtime=createA10Runtime(this.env,{kind:'v10cpu',journal:makeCoordinatedJournal(sharedJournal(this.env),this.env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary'))});
   const config={retries:{limit:0,delay:'1 second'},timeout:'2 minutes'};
   if(op==='native-v10-cpu-evaluation-status-v1'){
    if(Object.keys(p).length!==2)return {status:'DENIED'};
    return step.do(op,config,()=>runtime.status(p.run_id));
   }
   if(Object.keys(p).length!==1)return {status:'DENIED'};
   const registration=await step.do('register bounded CPU evaluation only',config,()=>runtime.register());
   if(registration.status!=='REGISTERED_V10_CPU')return registration;
   const launch=await step.do('submit CPU evaluation through existing coordinated journal',config,()=>runtime.submit(registration));
   return {...launch,registration};
  }
  if(op==='reviewed-a10-reconcile-readonly-v1'){
   const input=typeof event.payload==='string'?JSON.parse(event.payload):event.payload;
   if(Object.keys(input).length!==1)return {status:'DENIED'};
   return step.do('inspect exact registered A10G job and both journals',{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},async()=>{
    const p=loadReviewedRegistry(this.env).find(x=>x.workload_id==='native-context-bridge-device-v1');
    if(!p||p.approved!==true||p.paid_compute!==false||p.accelerator!=='GPU_1xA10')return {status:'DENIED'};
    const local=await sharedJournal(this.env).current();
    const shared=await this.env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary').generalCoordinationStatus();
    const approval_id=(await digest(workloadIdentity(p))).slice(0,32);
    const approval_sha256=await digest(JSON.stringify([approval_id,await digest(JSON.stringify(reviewedSettings(p))),p.review_digest]));
    const journal={local_status:local?.status,shared_status:shared?.status,local_matches:local?.approval_id===approval_id&&local?.approval_sha256===approval_sha256,shared_matches:shared?.approval_id===approval_id&&shared?.approval_sha256===approval_sha256,local_run_id:local?.run_id??null,shared_run_id:shared?.run_id??null};
    try{return {journal,...await makeGeneralDatabricksTransport(this.env).inspectReviewedSubmission(p)};}
    catch(e){return {status:'HOLD_PROVIDER_READ',journal,http_status:Number.isInteger(e?.httpStatus)?e.httpStatus:null,compute_submitted:false};}
   });
  }
  if(op==='native-v10-evaluation-recovery-readonly-v1'){
   const p=typeof event.payload==='string'?JSON.parse(event.payload):event.payload;
   if(Object.keys(p).length!==1)return {status:'DENIED'};
   return step.do('read fixed V10 jobs and exact run history',{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},async()=>({status:'V10_RECOVERY_READONLY',jobs:await makeGeneralDatabricksTransport(this.env).inspectV10Recovery(),compute_submitted:false}));
  }
  if(['native-v10-evaluation-slot2-recover-v1','native-v10-evaluation-slot2-recover-status-v1'].includes(op)){
   const p=typeof event.payload==='string'?JSON.parse(event.payload):event.payload;
   const runtime=createA10Runtime(this.env,{kind:'v10eval2recover',journal:makeCoordinatedJournal(sharedJournal(this.env),this.env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary'))});
   const config={retries:{limit:0,delay:'1 second'},timeout:'2 minutes'};
   if(op==='native-v10-evaluation-slot2-recover-status-v1'){
    if(Object.keys(p).length!==2)return {status:'DENIED'};
    return step.do(op,config,()=>runtime.status(p.run_id));
   }
   if(Object.keys(p).length!==1)return {status:'DENIED'};
   const registration=await step.do('register existing evaluation-only job for bounded recovery',config,()=>runtime.register());
   if(registration.status!=='REGISTERED_V10_EVAL2_RECOVER')return registration;
   const launch=await step.do('submit through existing coordinated journal',config,()=>runtime.submit(registration));
   return {...launch,registration};
  }
  if(['native-v10-evaluation-slot2-retry-v1','native-v10-evaluation-slot2-retry-status-v1'].includes(op)){
   const p=typeof event.payload==='string'?JSON.parse(event.payload):event.payload;
   const runtime=createA10Runtime(this.env,{kind:'v10eval2retry',journal:makeCoordinatedJournal(sharedJournal(this.env),this.env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary'))});
   const config={retries:{limit:0,delay:'1 second'},timeout:'2 minutes'};
   if(op==='native-v10-evaluation-slot2-retry-status-v1'){
    if(Object.keys(p).length!==2)return {status:'DENIED'};
    return step.do(op,config,()=>runtime.status(p.run_id));
   }
   if(Object.keys(p).length!==1)return {status:'DENIED'};
   const registration=await step.do('register fixed evaluation-only allocation retry',config,()=>runtime.register());
   if(registration.status!=='REGISTERED_V10_EVAL2_RETRY')return registration;
   const launch=await step.do('submit through existing coordinated journal',config,()=>runtime.submit(registration));
   return {...launch,registration};
  }
  if(['native-v10-evaluation-slot2-v1','native-v10-evaluation-slot2-status-v1'].includes(op)){
   const p=typeof event.payload==='string'?JSON.parse(event.payload):event.payload;
   const runtime=createA10Runtime(this.env,{kind:'v10eval2',journal:makeCoordinatedJournal(sharedJournal(this.env),this.env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary'))});
   const config={retries:{limit:0,delay:'1 second'},timeout:'2 minutes'};
   if(op==='native-v10-evaluation-slot2-status-v1'){
    if(Object.keys(p).length!==2)return {status:'DENIED'};
    return step.do(op,config,()=>runtime.status(p.run_id));
   }
   if(Object.keys(p).length!==1)return {status:'DENIED'};
   const registration=await step.do('register fixed evaluation-only slot two',config,()=>runtime.register());
   if(registration.status!=='REGISTERED_V10_EVAL2')return registration;
   const launch=await step.do('submit through existing coordinated journal',config,()=>runtime.submit(registration));
   return {...launch,registration};
  }
  if(['native-v10-evaluation-slot1-v1','native-v10-evaluation-slot1-status-v1'].includes(op)){
   const p=typeof event.payload==='string'?JSON.parse(event.payload):event.payload;
   const runtime=createA10Runtime(this.env,{kind:'v10eval1',journal:makeCoordinatedJournal(sharedJournal(this.env),this.env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary'))});
   const config={retries:{limit:0,delay:'1 second'},timeout:'2 minutes'};
   if(op==='native-v10-evaluation-slot1-status-v1'){
    if(Object.keys(p).length!==2)return {status:'DENIED'};
    return step.do(op,config,()=>runtime.status(p.run_id));
   }
   if(Object.keys(p).length!==1)return {status:'DENIED'};
   const registration=await step.do('register fixed evaluation-only slot one',config,()=>runtime.register());
   if(registration.status!=='REGISTERED_V10_EVAL1')return registration;
   const launch=await step.do('submit through existing coordinated journal',config,()=>runtime.submit(registration));
   return {...launch,registration};
  }
  if(['native-v10-continuation-slot2-v1','native-v10-continuation-slot2-status-v1'].includes(op)){
   const p=typeof event.payload==='string'?JSON.parse(event.payload):event.payload;
   const runtime=createA10Runtime(this.env,{kind:'v10continue2',journal:makeCoordinatedJournal(sharedJournal(this.env),this.env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary'))});
   const config={retries:{limit:0,delay:'1 second'},timeout:'2 minutes'};
   if(op==='native-v10-continuation-slot2-status-v1'){
    if(Object.keys(p).length!==2)return {status:'DENIED'};
    return step.do(op,config,()=>runtime.status(p.run_id));
   }
   if(Object.keys(p).length!==1)return {status:'DENIED'};
   const registration=await step.do('register fixed second training slot',config,()=>runtime.register());
   if(registration.status!=='REGISTERED_V10_CONTINUE2')return registration;
   const launch=await step.do('submit through existing coordinated journal',config,()=>runtime.submit(registration));
   return {...launch,registration};
  }
  if(['native-v10-first-slice-v1','native-v10-first-slice-status-v1'].includes(op)){
   const p=typeof event.payload==='string'?JSON.parse(event.payload):event.payload;
   const runtime=createA10Runtime(this.env,{kind:'v10first',journal:makeCoordinatedJournal(sharedJournal(this.env),this.env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary'))});
   const config={retries:{limit:0,delay:'1 second'},timeout:'2 minutes'};
   if(op==='native-v10-first-slice-status-v1'){
    if(Object.keys(p).length!==2)return {status:'DENIED'};
    return step.do(op,config,()=>runtime.status(p.run_id));
   }
   if(Object.keys(p).length!==1)return {status:'DENIED'};
   const registration=await step.do('register fixed bounded first training slice',config,()=>runtime.register());
   if(registration.status!=='REGISTERED_V10_FIRST')return registration;
   const launch=await step.do('submit through existing coordinated journal',config,()=>runtime.submit(registration));
   return {...launch,registration};
  }
  if(['native-v10-gpu-recovery-smoke-v1','native-v10-gpu-recovery-smoke-status-v1'].includes(op)){
   const p=typeof event.payload==='string'?JSON.parse(event.payload):event.payload;
   const runtime=createA10Runtime(this.env,{kind:'v10smoke',journal:makeCoordinatedJournal(sharedJournal(this.env),this.env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary'))});
   const config={retries:{limit:0,delay:'1 second'},timeout:'2 minutes'};
   if(op==='native-v10-gpu-recovery-smoke-status-v1'){
    if(Object.keys(p).length!==2)return {status:'DENIED'};
    return step.do(op,config,()=>runtime.status(p.run_id));
   }
   if(Object.keys(p).length!==1)return {status:'DENIED'};
   const registration=await step.do('register one-shot ephemeral GPU recovery smoke',config,()=>runtime.register());
   if(registration.status!=='REGISTERED_V10_SMOKE')return registration;
   const launch=await step.do('submit through existing coordinated journal',config,()=>runtime.submit(registration));
   return {...launch,registration};
  }
  if(['native-v10-inventory-v1','native-v10-inventory-status-v1'].includes(op)){
   const runtime=createA10Runtime(this.env,{kind:'v10inventory',journal:makeCoordinatedJournal(sharedJournal(this.env),this.env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary'))});
   const config={retries:{limit:0,delay:'1 second'},timeout:'2 minutes'};
   const p=typeof event.payload==='string'?JSON.parse(event.payload):event.payload;
   if(op==='native-v10-inventory-status-v1')return step.do(op,config,()=>runtime.status(p.run_id));
   if(Object.keys(p).length!==1)return {status:'DENIED'};
   const registration=await step.do('register fixed read-only CPU inventory',config,()=>runtime.register());
   if(registration.status!=='REGISTERED_V10_INVENTORY')return registration;
   const launch=await step.do('submit fixed inventory via shared journal',config,()=>runtime.submit(registration));
   return {...launch,registration};
  }
  if(['native-v10-functional-fusion-v1','native-v10-functional-fusion-status-v1'].includes(op)){
   const runtime=createA10Runtime(this.env,{kind:'v10functional',journal:makeCoordinatedJournal(sharedJournal(this.env),this.env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary'))});
   const config={retries:{limit:0,delay:'1 second'},timeout:'2 minutes'};
   if(op==='native-v10-functional-fusion-status-v1'){
    const p=typeof event.payload==='string'?JSON.parse(event.payload):event.payload;
    return step.do(op,config,()=>runtime.status(p.run_id));
   }
   const registration=await step.do('register V10 functional fusion continuation',config,()=>runtime.register());
   if(registration.status!=='REGISTERED_V10_FUNCTIONAL')return registration;
   const launch=await step.do('submit through shared journal',config,()=>runtime.submit(registration));
   return {...launch,registration};
  }
  if(['native-v9b-recovery-v1','native-v9b-recovery-status-v1'].includes(op)){
   const runtime=createA10Runtime(this.env,{kind:'v9brecovery',journal:makeCoordinatedJournal(sharedJournal(this.env),this.env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary'))});
   const config={retries:{limit:0,delay:'1 second'},timeout:'2 minutes'};
   if(op==='native-v9b-recovery-status-v1'){
    const p=typeof event.payload==='string'?JSON.parse(event.payload):event.payload;
    return step.do(op,config,()=>runtime.status(p.run_id));
   }
   const registration=await step.do('register V9B recovery continuation',config,()=>runtime.register());
   if(registration.status!=='REGISTERED_V9B_RECOVERY')return registration;
   const launch=await step.do('submit through shared journal',config,()=>runtime.submit(registration));
   return {...launch,registration};
  }
  if(['native-v9-retention-v1','native-v9-retention-status-v1'].includes(op)){
   const runtime=createA10Runtime(this.env,{kind:'v9retention',journal:makeCoordinatedJournal(sharedJournal(this.env),this.env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary'))});
   const config={retries:{limit:0,delay:'1 second'},timeout:'2 minutes'};
   if(op==='native-v9-retention-status-v1'){
    const p=typeof event.payload==='string'?JSON.parse(event.payload):event.payload;
    return step.do(op,config,()=>runtime.status(p.run_id));
   }
   const registration=await step.do('register V9 retention continuation',config,()=>runtime.register());
   if(registration.status!=='REGISTERED_V9_RETENTION')return registration;
   const launch=await step.do('submit through shared journal',config,()=>runtime.submit(registration));
   return {...launch,registration};
  }
  if(['native-v8-progressive-v1','native-v8-progressive-status-v1'].includes(op)){
   const runtime=createA10Runtime(this.env,{kind:'v8progressive',journal:makeCoordinatedJournal(sharedJournal(this.env),this.env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary'))});
   const config={retries:{limit:0,delay:'1 second'},timeout:'2 minutes'};
   if(op==='native-v8-progressive-status-v1'){
    const p=typeof event.payload==='string'?JSON.parse(event.payload):event.payload;
    return step.do(op,config,()=>runtime.status(p.run_id));
   }
   const registration=await step.do('register V8 progressive continuation',config,()=>runtime.register());
   if(registration.status!=='REGISTERED_V8_PROGRESSIVE')return registration;
   const launch=await step.do('submit through shared journal',config,()=>runtime.submit(registration));
   return {...launch,registration};
  }
  if(['native-v7-quality-v1','native-v7-quality-status-v1'].includes(op)){
   const runtime=createA10Runtime(this.env,{kind:'v7quality',journal:makeCoordinatedJournal(sharedJournal(this.env),this.env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary'))});
   const config={retries:{limit:0,delay:'1 second'},timeout:'2 minutes'};
   if(op==='native-v7-quality-status-v1'){
    const p=typeof event.payload==='string'?JSON.parse(event.payload):event.payload;
    return step.do(op,config,()=>runtime.status(p.run_id));
   }
   const registration=await step.do('register V7 paired quality',config,()=>runtime.register());
   if(registration.status!=='REGISTERED_V7_QUALITY')return registration;
   const launch=await step.do('submit through shared journal',config,()=>runtime.submit(registration));
   return {...launch,registration};
  }
  if(['native-all-peer-v2','native-all-peer-v2-status-v1'].includes(op)){
   const runtime=createA10Runtime(this.env,{kind:'allpeer2',journal:makeCoordinatedJournal(sharedJournal(this.env),this.env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary'))});
   const config={retries:{limit:0,delay:'1 second'},timeout:'2 minutes'};
   if(op==='native-all-peer-v2-status-v1'){
    const p=typeof event.payload==='string'?JSON.parse(event.payload):event.payload;
    return step.do(op,config,()=>runtime.status(p.run_id));
   }
   const registration=await step.do('register corrected all-peer continuation',config,()=>runtime.register());
   if(registration.status!=='REGISTERED_ALL_PEER_RETRY')return registration;
   const launch=await step.do('submit through shared journal',config,()=>runtime.submit(registration));
   return {...launch,registration};
  }
  if(['native-all-peer-v1','native-all-peer-status-v1'].includes(op)){
   const runtime=createA10Runtime(this.env,{kind:'allpeer',journal:makeCoordinatedJournal(sharedJournal(this.env),this.env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary'))});
   const config={retries:{limit:0,delay:'1 second'},timeout:'2 minutes'};
   if(op==='native-all-peer-status-v1'){
    const p=typeof event.payload==='string'?JSON.parse(event.payload):event.payload;
    return step.do(op,config,()=>runtime.status(p.run_id));
   }
   const registration=await step.do('register reviewed all-peer continuation',config,()=>runtime.register());
   if(registration.status!=='REGISTERED_ALL_PEER')return registration;
   const launch=await step.do('submit through shared journal',config,()=>runtime.submit(registration));
   return {...launch,registration};
  }
  if(['native-composition-v1','native-composition-status-v1'].includes(op)){
   const runtime=createA10Runtime(this.env,{kind:'composition',journal:makeCoordinatedJournal(sharedJournal(this.env),this.env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary'))});
   const config={retries:{limit:0,delay:'1 second'},timeout:'2 minutes'};
   if(op==='native-composition-status-v1'){
    const p=typeof event.payload==='string'?JSON.parse(event.payload):event.payload;
    return step.do(op,config,()=>runtime.status(p.run_id));
   }
   const registration=await step.do('register reviewed V5 numerical composition',config,()=>runtime.register());
   if(registration.status!=='REGISTERED_COMP')return registration;
   const launch=await step.do('submit through shared journal',config,()=>runtime.submit(registration));
   return {...launch,registration};
  }
  if(['native-digit-v1','native-digit-status-v1'].includes(op)){
   const runtime=createA10Runtime(this.env,{kind:'digit',journal:makeCoordinatedJournal(sharedJournal(this.env),this.env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary'))});
   const config={retries:{limit:0,delay:'1 second'},timeout:'2 minutes'};
   if(op==='native-digit-status-v1'){
    const p=typeof event.payload==='string'?JSON.parse(event.payload):event.payload;
    return step.do(op,config,()=>runtime.status(p.run_id));
   }
   const registration=await step.do('register reviewed digit component',config,()=>runtime.register());
   if(registration.status!=='REGISTERED_DIGIT')return registration;
   const launch=await step.do('submit through shared journal',config,()=>runtime.submit(registration));
   return {...launch,registration};
  }
  if(['native-structured-v1','native-structured-status-v1'].includes(op)){
   const runtime=createA10Runtime(this.env,{kind:'structured',journal:makeCoordinatedJournal(sharedJournal(this.env),this.env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary'))});
   const config={retries:{limit:0,delay:'1 second'},timeout:'2 minutes'};
   if(op==='native-structured-status-v1'){
    const p=typeof event.payload==='string'?JSON.parse(event.payload):event.payload;
    return step.do(op,config,()=>runtime.status(p.run_id));
   }
   const registration=await step.do('register reviewed structured arithmetic',config,()=>runtime.register());
   if(registration.status!=='REGISTERED_STRUCT')return registration;
   const launch=await step.do('submit through shared journal',config,()=>runtime.submit(registration));
   return {...launch,registration};
  }
  if(['native-arithmetic-v1','native-arithmetic-status-v1'].includes(op)){
   const runtime=createA10Runtime(this.env,{kind:'arith',journal:makeCoordinatedJournal(sharedJournal(this.env),this.env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary'))});
   const config={retries:{limit:0,delay:'1 second'},timeout:'2 minutes'};
   if(op==='native-arithmetic-status-v1'){
    const p=typeof event.payload==='string'?JSON.parse(event.payload):event.payload;
    return step.do(op,config,()=>runtime.status(p.run_id));
   }
   const registration=await step.do('register reviewed arithmetic continuation',config,()=>runtime.register());
   if(registration.status!=='REGISTERED_ARITH')return registration;
   const launch=await step.do('submit through shared journal',config,()=>runtime.submit(registration));
   return {...launch,registration};
  }
  if(['native-a10-pilot-v1','native-a10-pilot-status-v1'].includes(op)){
   const runtime=createA10Runtime(this.env,{kind:'pilot',journal:makeCoordinatedJournal(sharedJournal(this.env),this.env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary'))});
   const config={retries:{limit:0,delay:'1 second'},timeout:'2 minutes'};
   if(op==='native-a10-pilot-status-v1'){
    const p=typeof event.payload==='string'?JSON.parse(event.payload):event.payload;
    return step.do(op,config,()=>runtime.status(p.run_id));
   }
   const registration=await step.do('register reviewed A10G model pilot',config,()=>runtime.register());
   if(registration.status!=='REGISTERED_PILOT')return registration;
   const launch=await step.do('submit A10G model pilot through shared journal',config,()=>runtime.submit(registration));
   return {...launch,registration};
  }
  if(['native-input-stage-v1','native-input-stage-status-v1'].includes(op)){
   const runtime=createA10Runtime(this.env,{kind:'stage',journal:makeCoordinatedJournal(sharedJournal(this.env),this.env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary'))});
   const config={retries:{limit:0,delay:'1 second'},timeout:'2 minutes'};
   if(op==='native-input-stage-status-v1'){
    const p=typeof event.payload==='string'?JSON.parse(event.payload):event.payload;
    return step.do(op,config,()=>runtime.status(p.run_id));
   }
   const registration=await step.do('register reviewed CPU staging workload',config,()=>runtime.register());
   if(registration.status!=='REGISTERED_STAGE')return registration;
   const launch=await step.do('submit CPU stage through shared journal',config,()=>runtime.submit(registration));
   return {...launch,registration};
  }
  if(['native-a10-acceptance-v1','native-a10-status-v1'].includes(op)){
   const a10=createA10Runtime(this.env,{journal:makeCoordinatedJournal(sharedJournal(this.env),this.env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary'))});
   const config={retries:{limit:0,delay:'1 second'},timeout:'2 minutes'};
   if(op==='native-a10-status-v1'){
    const p=typeof event.payload==='string'?JSON.parse(event.payload):event.payload;
    return step.do(op,config,()=>a10.status(p.run_id));
   }
   const registration=await step.do('register exact unscheduled A10G preflight',config,()=>a10.register());
   if(registration.status!=='REGISTERED_A10')return registration;
   const launch=await step.do('submit through shared journal',config,()=>a10.submit(registration));
   return {...launch,registration};
  }
  if(['native-runtime-check-v1','native-first-acceptance-v1','native-preflight-status-v1'].includes(op)){
   const native=createNativeRuntime(this.env,{journal:makeCoordinatedJournal(sharedJournal(this.env),this.env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary'))});
   return step.do(op,{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},async()=>{
    if(op==='native-runtime-check-v1')return native.readiness();
    if(op==='native-first-acceptance-v1')return native.firstAcceptance();
    const p=typeof event.payload==='string'?JSON.parse(event.payload):event.payload;
    return native.status(p.run_id);
   });
  }
if(event.payload?.operation==='verify-protected-preflight-v1'||event.payload==='{"operation":"verify-protected-preflight-v1"}')return step.do('verify protected preflight registration',{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},()=>verifyPreflight(this.env));if(event.payload?.operation==='native-gpu-preflight-register-v1'||event.payload==='{\"operation\":\"native-gpu-preflight-register-v1\"}')return step.do('register exact unscheduled native GPU preflight',{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},()=>registerNativeGpuPreflight(this.env));if(event.payload?.operation==='isolated-coordinator-smoke-v1'||event.payload==='{\"operation\":\"isolated-coordinator-smoke-v1\"}')return step.do('exercise isolated shared and local journals',{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},()=>runIsolatedCoordinatorSmoke(this.env));return step.do('verify exact prior CPU evidence using General executor',{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},()=>inspectReadiness(this.env));}
}

/** Fixed administrative saved-job registration. No compute, run-now, submit, reset, or arbitrary endpoint. */
export async function registerNativeGpuPreflight(env){
 const commit='168fc27e8adf4ac7f3e3f72c9a499ea1bb1a88b9',name='Vincent-Native-GPU-Preflight-168fc27',host='https://dbc-4f65fcb3-c7e8.cloud.databricks.com';
 const cid=env.VINCENT_GENERAL_EXEC_CLIENT_ID,secret=env.VINCENT_GENERAL_EXEC_CLIENT_SECRET;
 if(env.VINCENT_GENERAL_EXECUTION_ENABLED!=='false'||cid!=='15e99066-240e-4337-9ba3-c3bfdc164ed7'||typeof secret!=='string'||!secret||secret.length>2048)return {status:'HOLD_ADMIN_IDENTITY',compute_submitted:false};
 const output={status:'HOLD',compute_submitted:false,commit,job_name:name};
 try{
  const auth=await fetch(host+'/oidc/v1/token',{method:'POST',redirect:'error',signal:AbortSignal.timeout(8000),headers:{Authorization:'Basic '+btoa(cid+':'+secret),'Content-Type':'application/x-www-form-urlencoded'},body:'grant_type=client_credentials&scope=jobs'});
  if(!auth.ok)return {...output,status:'HOLD_OAUTH',http_status:auth.status};
  const a=await auth.json();
  if(typeof a.access_token!=='string'||!a.access_token||a.access_token.length>16384||String(a.token_type).toLowerCase()!=='bearer')return {...output,status:'HOLD_OAUTH_RESPONSE'};
  async function call(path,body){
   const res=await fetch(host+'/api/2.2/jobs/'+path,{method:body?'POST':'GET',redirect:'error',signal:AbortSignal.timeout(15000),headers:{Authorization:'Bearer '+a.access_token,Accept:'application/json',...(body?{'Content-Type':'application/json'}:{})},...(body?{body:JSON.stringify(body)}:{})});
   if(!res.ok){const e=Error('Databricks job registration HTTP error');e.httpStatus=res.status;throw e;}
   return res.json();
  }
  const existing=[];let next;const seen=new Set();
  for(let k=0;k<20;k++){
   const res=await call('list?'+new URLSearchParams({name,limit:'25',...(next?{page_token:next}:{})}));
   if(!Array.isArray(res.jobs)&&!(res.jobs===undefined&&!res.next_page_token&&res.has_more!==true))throw Error('Incomplete job inventory');
   for(const j of res.jobs||[])if(j.settings?.name===name)existing.push(j.job_id);
   next=res.next_page_token;
   if(!next){if(res.has_more===true)throw Error('Incomplete job inventory');break;}
   if(seen.has(next)||k===19)throw Error('Incomplete job inventory');seen.add(next);
  }
  if(existing.length>1)return {...output,status:'HOLD_DUPLICATE_JOB'};
  const settings={name,run_as:{service_principal_name:RUNNER},git_source:{git_url:'https://github.com/ahmednabeelshah/vincent-ai',git_provider:'gitHub',git_commit:commit},timeout_seconds:600,max_concurrent_runs:1,queue:{enabled:false},environments:[{environment_key:'gpu',spec:{base_environment:'databricks_ai_v6'}}],tasks:[{task_key:'vincent',notebook_task:{notebook_path:'notebooks/36_vincent_native_gpu_preflight',source:'GIT'},compute:{hardware_accelerator:'GPU_1xRTX6000'},environment_key:'gpu',timeout_seconds:600,max_retries:0,retry_on_timeout:false,disable_auto_optimization:true}]};
  let id=existing[0];
  if(!id){
    output.status='CREATE_ATTEMPTED';
    const c=await call('create',settings);id=c.job_id;
  }
  if(!Number.isSafeInteger(id)||id<=0)return {...output,status:'HOLD_AMBIGUOUS_CREATE'};
  const j=await call('get?job_id='+id);const s=j.settings,t=s?.tasks?.[0];
  const ok=j.job_id===id&&j.run_as_user_name===RUNNER&&s.name===name&&s.git_source?.git_url===settings.git_source.git_url&&s.git_source?.git_commit===commit&&s.git_source?.git_branch===undefined&&s.tasks?.length===1&&t.task_key==='vincent'&&t.notebook_task?.source==='GIT'&&t.notebook_task?.notebook_path===settings.tasks[0].notebook_task.notebook_path&&t.compute?.hardware_accelerator==='GPU_1xRTX6000'&&t.environment_key==='gpu'&&s.environments?.length===1&&s.environments[0].spec?.base_environment==='databricks_ai_v6'&&s.max_concurrent_runs===1&&s.queue?.enabled===false&&s.timeout_seconds===600&&t.timeout_seconds===600&&t.max_retries===0&&t.retry_on_timeout!==true&&t.disable_auto_optimization===true&&!s.schedule&&!s.trigger&&!s.continuous;
  return {...output,status:ok?'SAVED_GPU_PREFLIGHT_REGISTERED':'HOLD_JOB_READBACK',job_id:id,settings_verified:ok,created:existing.length===0,settings_digest:await digest(JSON.stringify(s)),accelerator:t?.compute?.hardware_accelerator,timeout_seconds:s?.timeout_seconds,scheduled:!!(s?.schedule||s?.trigger||s?.continuous)};
 }catch(e){return {...output,status:output.status==='CREATE_ATTEMPTED'?'HOLD_CREATE_RECONCILE':'HOLD_REGISTRATION',http_status:Number.isInteger(e.httpStatus)?e.httpStatus:null};}
}

