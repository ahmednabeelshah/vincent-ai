import {runStoragePreflight,storagePreflightStatus,inspectStoragePreflight} from './storage-preflight-run.mjs';
import {diagnoseGuardedScores} from './guarded-score-diagnostics.mjs';
import { DurableObject, WorkflowEntrypoint } from 'cloudflare:workers';
import worker from './worker.mjs';
import {secondWorkspace} from './workspace-inventory.mjs';
import * as primaryV11 from './primary-v11-controller.mjs';
import { probe, recoveryProbe } from './admin-probe.mjs';
export class VincentReadOnlyProbe extends WorkflowEntrypoint {
 async run(event,step){
  // Owner-authorized fixed primary preparation. Does not change secondary jobs.
  if(event.payload?.operation==='prepare-primary-v11-round2-v1'||event.payload==='{"operation":"prepare-primary-v11-round2-v1"}'){
   const profile=secondWorkspace(this.env,PIN.host);if(!profile||profile.host!==primaryV11.DEST_HOST||PIN.host!==primaryV11.SOURCE_HOST)return {status:'HOLD_WORKSPACE_IDENTITY'};
   const source=makeDatabricks(this.env).primaryV11Files(),dest=makeDatabricks(this.env,fetch,profile).primaryV11Files();
   const receipt=await step.do('verify exact source checkpoint inventory',{retries:{limit:0,delay:'1 second'},timeout:'3 minutes'},()=>primaryV11.inspectParent(source));
   await step.do('create only private primary staging directories',{retries:{limit:0,delay:'1 second'},timeout:'1 minute'},async()=>{await dest.mkdir();return true;});
   const verified=[];
   for(const entry of receipt.files){
    for(let i=0;i<Math.ceil(entry.size/primaryV11.CHUNK);i++){
     await step.do('copy chunk '+entry.name+' '+i,{retries:{limit:0,delay:'1 second'},timeout:'3 minutes'},()=>primaryV11.copyOneChunk(source,dest,entry,i));
    }
    verified.push(await step.do('verify complete member '+entry.name,{retries:{limit:0,delay:'1 second'},timeout:'5 minutes'},()=>primaryV11.verifyChunkMember(dest,entry)));
   }
   const parent=await step.do('seal private parent after all checksums match',{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},()=>primaryV11.finishChunkParent(source,dest,receipt,verified));
   const plan=await step.do('write and verify immutable Round 2 training plan',{retries:{limit:0,delay:'1 second'},timeout:'1 minute'},()=>primaryV11.stagePlan(dest));
   return {status:'V11_PRIMARY_INPUTS_READY',parent,plan,compute_submitted:false};
  }
  if(event.payload?.operation==='verify-primary-volume-write-v1'||event.payload==='{"operation":"verify-primary-volume-write-v1"}')return step.do('verify bounded primary write readback',{retries:{limit:0,delay:'1 second'},timeout:'1 minute'},async()=>{
   const profile=secondWorkspace(this.env,PIN.host);if(!profile)return {status:'UNCONFIGURED'};
   return makeDatabricks(this.env,fetch,profile).verifyPrimaryWrite();
  });
  if(event.payload?.operation==='inspect-primary-volume-v1'||event.payload==='{"operation":"inspect-primary-volume-v1"}')return step.do('read exact primary volume',{retries:{limit:0,delay:'1 second'},timeout:'1 minute'},async()=>{
   const profile=secondWorkspace(this.env,PIN.host);if(!profile)return {status:'UNCONFIGURED'};
   return makeDatabricks(this.env,fetch,profile).probePrimaryStorage();
  });
  if((event.payload==='{"operation":"inspect-vincent-saved-jobs-v1"}'||event.payload?.operation==='inspect-vincent-saved-jobs-v1'))return step.do('read bounded Vincent saved-job inventory',{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},()=>makeDatabricks(this.env).inspectVincentSavedJobs());
  const readiness=await step.do('read two pinned GPU run states',{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},async()=>probe(this.env));
  const recovery=await step.do('read two owner-approved training run states',{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},async()=>recoveryProbe(this.env));
  return {...readiness,recovery};
 }
}
import {launchAudit,auditStatus,AUDIT_NAME} from './resume-audit.mjs';
import {coordinatedFixedApi,finishFixed} from './fixed-recovery-coordination.mjs';
const fixedApi=(env,name)=>coordinatedFixedApi(makeDatabricks(env),env.VINCENT_RUN_REGISTRY.getByName('vincent-secondary'),name);
const fixedFinish=(env,id,name)=>finishFixed(makeDatabricks(env),env.VINCENT_RUN_REGISTRY.getByName('vincent-secondary'),id,name);
export class VincentResumeAudit extends WorkflowEntrypoint {
 async run(event,step){
  const launch=await step.do('submit fixed CPU-only checkpoint audit',{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},async()=>launchAudit(this.env,fixedApi(this.env,AUDIT_NAME)));
  for(let i=0;i<60;i++){
   const status=await step.do('check audit status '+i,{retries:{limit:0,delay:'1 second'},timeout:'1 minute'},async()=>{const s=await auditStatus(this.env,launch.run_id);await fixedFinish(this.env,launch.run_id,AUDIT_NAME);return s;});
   if(['TERMINATED','SKIPPED','INTERNAL_ERROR'].includes(status.state))return {launch,status};
   await step.sleep('await audit '+i,'30 seconds');
  }
  return {launch,status:'POLL_WINDOW_EXHAUSTED'};
 }
}
import {launchRecovery,recoveryStatus,NAME,A10_NAME} from './resume-run.mjs';
export class VincentGpuRecovery extends WorkflowEntrypoint {
 async run(event,step){
  const launch=await step.do('submit one approved recovery job',{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},async()=>launchRecovery(this.env,fixedApi(this.env,NAME)));
  for(let i=0;i<370;i++){
   const status=await step.do('check recovery status '+i,{retries:{limit:0,delay:'1 second'},timeout:'1 minute'},async()=>{const s=await recoveryStatus(this.env,launch.run_id);await fixedFinish(this.env,launch.run_id,NAME);return s;});
   if(['TERMINATED','SKIPPED','INTERNAL_ERROR'].includes(status.state))return {launch,status};
   await step.sleep('await recovery '+i,'2 minutes');
  }
  return {launch,status:'POLL_WINDOW_EXHAUSTED'};
 }
}
// Read-only monitor for the already submitted recovery run; never resubmits.
export class VincentRecoveryStatus extends WorkflowEntrypoint {
 async run(event,step){
  return await step.do('read fixed recovery run 488579417272432',{retries:{limit:2,delay:'10 seconds'},timeout:'2 minutes'},async()=>recoveryStatus(this.env,488579417272432));
 }
}
import {makeDatabricks,PIN} from './worker.mjs';
// Fixed run diagnostics only: no submission or retries of compute.
export class VincentRecoveryDiagnosis extends WorkflowEntrypoint {
 async run(event,step){
  return await step.do('diagnose fixed recovery readiness',{retries:{limit:2,delay:'10 seconds'},timeout:'2 minutes'},async()=>{
   const api=makeDatabricks(this.env),id=488579417272432;
   const r=await api.getRun(id);
   if(r.run_id!==id||r.run_name!=='vincent-v8-mcp-recovery-627461729533330-r1')throw Error('Recovery identity mismatch');
   const bounded=x=>typeof x==='string'?x.slice(0,2500):null;
   const out={run_id:id,state:r.state?.life_cycle_state,result:r.state?.result_state,message:bounded(r.state?.state_message),tasks:[]};
   for(const t of r.tasks||[]){
    if(!['checkpoint_audit','readiness','train'].includes(t.task_key))continue;
    const q={key:t.task_key,run_id:t.run_id,state:t.state?.life_cycle_state,result:t.state?.result_state,message:bounded(t.state?.state_message),attempt:t.attempt_number,setup_duration:t.setup_duration,execution_duration:t.execution_duration,queue_duration:t.queue_duration,termination_details:t.termination_details?{code:t.termination_details.code,type:t.termination_details.type}:null};
    if(t.task_key==='readiness'&&['TERMINATED','INTERNAL_ERROR','SKIPPED'].includes(q.state)){
     try{const o=await api.getOutput(t.run_id);q.error=bounded(o.error);q.error_trace=bounded(o.error_trace);if(o.notebook_output?.result&&!o.notebook_output.truncated){const p=JSON.parse(o.notebook_output.result);q.report={verdict:p.verdict,first_unpassed_gate:p.first_unpassed_gate,gates:p.gates};}}catch(e){q.output_error=bounded(e.message);}
    }
    out.tasks.push(q);
   }
   return out;
  });
 }
}
import {launchA10Recovery,a10RecoveryStatus} from './resume-run.mjs';
import {pollExistingRun} from './poll-reliability.mjs';
export class VincentA10Recovery extends WorkflowEntrypoint {
 async run(event,step){
  const launch=await step.do('submit fixed approved A10 recovery',{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},async()=>launchA10Recovery(this.env,fixedApi(this.env,A10_NAME)));
  const monitor=await pollExistingRun(step,async()=>{const s=await a10RecoveryStatus(this.env,launch.run_id);await fixedFinish(this.env,launch.run_id,A10_NAME);return s;},{prefix:'A10 recovery'});
  return {launch,...monitor};
 }
}
export default worker;

import {VincentRunRegistry as Registry} from './run-registry.mjs';
export class VincentRunRegistry extends DurableObject {
 constructor(ctx,env){super(ctx,env);this.registry=new Registry(ctx);}
 coordinationStatus(){return this.registry.coordinationStatus();}
 generalCoordinationStatus(){return this.registry.generalCoordinationStatus();}
 reserveGeneral(approval){return this.registry.reserveGeneral(approval);}
 transitionGeneral(request){return this.registry.transitionGeneral(request);}
 claim(plan){return this.registry.claim(plan);}
 evaluationState(id){return this.registry.evaluationState(id);}
 claimEvaluation(plan){return this.registry.claimEvaluation(plan);}
 record(planId,runId){return this.registry.record(planId,runId);}
 lookup(runId){return this.registry.lookup(runId);}
 finish(planId,runId){return this.registry.finish(planId,runId);}
}

 // Fixed owner-requested CPU scoring entrypoint on the existing authenticated
 // Cloudflare administrative control plane. Same registry and checks as MCP.
 import {submitScore,scoreStatus} from './cpu-score-recovery.mjs';
 export class VincentStep10CpuScore extends WorkflowEntrypoint {
  async run(event,step){
   const env=this.env;
   const registry=env.VINCENT_RUN_REGISTRY.getByName('vincent-secondary');
   const launch=await step.do('submit fixed CPU score replay',{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},()=>submitScore({env,api:makeDatabricks(env),registry,clock:()=>Math.floor(Date.now()/1000)}));
   return launch;
  }
 }

 // Read-only status of the already registered Step 10 CPU scoring run.
 export class VincentStep10CpuScoreStatus extends WorkflowEntrypoint {
  async run(event,step){
   if(event.payload==='{"operation":"inspect-vincent-storage-preflight-v1"}'||event.payload?.operation==='inspect-vincent-storage-preflight-v1')return step.do('read fixed saved job configuration',{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},()=>inspectStoragePreflight(this.env));
   if(event.payload==='{"operation":"run-vincent-storage-preflight-v1"}'||event.payload?.operation==='run-vincent-storage-preflight-v1')return step.do('submit single pinned CPU storage preflight',{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},()=>runStoragePreflight(this.env));
   if(event.payload==='{"operation":"status-vincent-storage-preflight-v1"}'||event.payload?.operation==='status-vincent-storage-preflight-v1')return step.do('read registered storage preflight',{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},()=>storagePreflightStatus(this.env));
   if((event.payload==='{"operation":"inspect-vincent-saved-jobs-v1"}'||event.payload?.operation==='inspect-vincent-saved-jobs-v1'))return step.do('read bounded Vincent saved-job inventory',{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},()=>makeDatabricks(this.env).inspectVincentSavedJobs());
   if(event.payload==='{"operation":"diagnose-guarded-step10-v1"}'||event.payload?.operation==='diagnose-guarded-step10-v1')return step.do('diagnose paired funding and risk journals',{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},async()=>{
    const api=makeDatabricks(this.env),registry=this.env.VINCENT_RUN_REGISTRY.getByName('vincent-secondary'),id=1053161859047804;
    const registered=await scoreStatus(api,registry,id);
    if(registered?.result!=='SUCCESS'||registered.report?.status!=='SCORED')throw Error('Score run not verified');
    const r=await api.getRun(id),task=r.tasks.find(t=>t.task_key==='score_step10');
    const raw=(await api.getOutput(task.run_id)).notebook_output;
    if(raw?.truncated||typeof raw?.result!=='string'||raw.result.length>16000)throw Error('Bounded score output unavailable');
    const report=JSON.parse(raw.result),root=report.output_dir;
    if(report.published!==true||typeof root!=='string'||!root.startsWith('/Volumes/workspace/default/vincent_checkpoints/')||root.includes('..')||!/^\/Volumes\/[A-Za-z0-9_./-]+\/[a-f0-9]{32}$/.test(root))throw Error('Invalid published score path');
    const read=relative=>api.readEvaluationFile(root+'/'+relative);
    return diagnoseGuardedScores({manifest:JSON.parse(await read('PUBLISHED.json')),read});
   });
   return await step.do('read fixed CPU score run 1053161859047804',{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},async()=>{
    const api=makeDatabricks(this.env),registry=this.env.VINCENT_RUN_REGISTRY.getByName('vincent-secondary'),id=1053161859047804;
    const plan=await registry.lookup(id);
    if(plan?.grant?.kind!=='step10-cpu-score')throw Error('CPU score run denied');
    const r=await api.getRun(id),t=r.tasks?.[0];
    if(r.run_id!==id)throw Error('Run ID mismatch');
    const identity={name_match:r.run_name===plan.grant.name,task_count:r.tasks?.length,task_key:t?.task_key,path_match:t?.notebook_task?.notebook_path?.replace(/^\/Workspace/,'')===plan.grant.path,accelerator:t?.compute?.hardware_accelerator||null};
    let status;
    try{status=await scoreStatus(api,registry,id);}catch(e){status={run_id:id,state:r.state?.life_cycle_state,result:r.state?.result_state,monitor_error:e.message,identity};}
    const details=[];
    const exports=[];
    for(const task of r.tasks||[]){
     if(![950951221786377,372695037672338].includes(task.run_id)||task.task_key!=='score_step10'||task.state?.result_state!=='FAILED')continue;
     try{
      const x=await api.exportScoreAttempt(task.run_id);
      for(const v of x.views||[]){
       const html=v.content||'';
       const match=html.match(/__DATABRICKS_NOTEBOOK_MODEL\s*=\s*'([^']+)'/);
       if(!match){exports.push({run_id:task.run_id,view_type:v.type,html_length:html.length,model_present:false});continue;}
       const model=JSON.parse(decodeURIComponent(atob(match[1])));
       const resultFields=(model.commands||[]).map(c=>({results:c.results,error:c.error,errors:c.errors,output:c.output,outputs:c.outputs}));
       const found=[];
       function scan(v){
        if(typeof v==='string'){
         const clean=v.replace(/\x1b\[[0-9;]*m/g,'').replace(/<[^>]{1,100}>/g,'');
         for(const line of clean.split('\n'))if(/^(?:ModuleNotFoundError|ImportError|FileNotFoundError|PermissionError|RuntimeError|ValueError|TypeError|AttributeError|KeyError|OSError|SyntaxError|UnicodeDecodeError|CalledProcessError):/.test(line.trim())||/^File ["'].*(?:\.py|<string>)["'], line \d+/.test(line.trim()))found.push(line.trim().slice(0,500));
        }else if(Array.isArray(v))v.forEach(scan);else if(v&&typeof v==='object')Object.values(v).forEach(scan);
       }
       scan(resultFields);exports.push({run_id:task.run_id,view_type:v.type,model_present:true,exceptions:[...new Set(found)].slice(-35),command_keys:Object.keys(model.commands?.[0]||{}),result_keys:Object.keys(model.commands?.[0]?.results||{})});
      }
     }catch(e){exports.push({run_id:task.run_id,export_error:e.message});}
    }
    for(const task of r.tasks||[]){
     if(task.task_key!=='score_step10'||!['TERMINATED','INTERNAL_ERROR','SKIPPED'].includes(task.state?.life_cycle_state))continue;
     try{const o=await api.getOutput(task.run_id);const raw=o.notebook_output?.result;const log=typeof o.logs==='string'?o.logs:'';const plain=log.replace(/\x1b\[[0-9;]*m/g,'');const lines=plain.split('\n');const diagnostic=lines.filter(l=>/^(?:ModuleNotFoundError|ImportError|FileNotFoundError|PermissionError|RuntimeError|ValueError|TypeError|AttributeError|KeyError|OSError|SyntaxError|UnicodeDecodeError|CalledProcessError):/.test(l.trim())).map(l=>l.trim().slice(0,500)).slice(-8);details.push({run_id:task.run_id,log_available:!!log,logs_truncated:o.logs_truncated??null,output_keys:Object.keys(o),child_errors:diagnostic});details.push({run_id:task.run_id,error:o.error?.slice(0,2000)||null,error_trace:o.error_trace?.slice(-4000)||null,report:!o.notebook_output?.truncated&&typeof raw==='string'&&raw.length<16000?JSON.parse(raw):null});}catch(e){details.push({run_id:task.run_id,output_error:e.message});}
    }
    return {...status,details,exports,run_page_url:r.run_page_url||null,message:r.state?.state_message?.slice(0,1000)||null,tasks:r.tasks?.map(t=>({key:t.task_key,state:t.state?.life_cycle_state,result:t.state?.result_state,accelerator:t.compute?.hardware_accelerator||null,run_id:t.run_id})),registry_id_match:plan.run_id===id};
   });
  }
 }

import {submitFrontierProbe,frontierProbeStatus} from './frontier-runtime-probe.mjs';
export class VincentGLM5RuntimeProbe extends WorkflowEntrypoint {
 async run(event,step){
  const env=this.env,registry=env.VINCENT_RUN_REGISTRY.getByName('vincent-secondary'),api=makeDatabricks(env);
  const launch=await step.do('submit fixed five-minute GLM-5 runtime probe',{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},()=>submitFrontierProbe({env,api,registry}));
  if(!['SUBMITTED','EXISTING'].includes(launch.status))return {launch};
  for(let i=0;i<20;i++){
   const status=await step.do('read registered frontier probe '+i,{retries:{limit:0,delay:'1 second'},timeout:'1 minute'},()=>frontierProbeStatus(api,registry,launch.run_id));
   if(status.finished)return {launch,status};
   await step.sleep('probe poll '+i,'20 seconds');
  }
  return {launch,status:'POLL_WINDOW_EXHAUSTED'};
 }
}

import {submitPilot,pilotStatus,verifiedGpu} from './glm5-frontier-pilot.mjs';
export class VincentGLM5FrontierPilot extends WorkflowEntrypoint {
 async run(event,step){
  const env=this.env,registry=env.VINCENT_RUN_REGISTRY.getByName('vincent-secondary'),api=makeDatabricks(env);
  const gpu=await step.do('submit fixed GLM5 GPU readiness',{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},()=>submitPilot({env,api,registry,kind:'gpu'}));
  if(!['SUBMITTED','EXISTING'].includes(gpu.status))return {gpu};
  let gpuResult;
  for(let i=0;i<25;i++){
   gpuResult=await step.do('read GPU readiness '+i,{retries:{limit:0,delay:'1 second'},timeout:'1 minute'},()=>pilotStatus(api,registry,'gpu',gpu.run_id));
   if(gpuResult.finished)break;
   await step.sleep('gpu poll '+i,'20 seconds');
  }
  if(!verifiedGpu(gpuResult))return {gpu,gpuResult,status:'HOLD_GPU_READINESS'};
  const cpu=await step.do('submit fixed GLM5 first shard',{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},()=>submitPilot({env,api,registry,kind:'cpu',gpuResult}));
  if(!['SUBMITTED','EXISTING'].includes(cpu.status))return {gpu,gpuResult,cpu};
  let cpuResult;
  for(let i=0;i<45;i++){
   cpuResult=await step.do('read first shard status '+i,{retries:{limit:0,delay:'1 second'},timeout:'1 minute'},()=>pilotStatus(api,registry,'cpu',cpu.run_id));
   if(cpuResult.finished)break;
   await step.sleep('cpu poll '+i,'30 seconds');
  }
  return {gpu,gpuResult,cpu,cpuResult};
 }
}

export class VincentGLM5ShardStream extends WorkflowEntrypoint {
 async run(event,step){
  const env=this.env,registry=env.VINCENT_RUN_REGISTRY.getByName('vincent-secondary'),api=makeDatabricks(env);
  const evidence=await step.do('verify completed original shard receipt',{retries:{limit:0,delay:'1 second'},timeout:'1 minute'},()=>pilotStatus(api,registry,'cpu',559194293992002));
  if(evidence.result!=='SUCCESS'||evidence.report?.status!=='SHARD_VERIFIED'||evidence.report?.bytes!==1962582048||evidence.report?.sha256!=='c1178850422a694ae634d7aab74184f083f738b0307bec6c248d60b33b6eaec1')return {status:'HOLD_SHARD_EVIDENCE'};
  const launch=await step.do('submit fixed real shard GPU benchmark',{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},()=>submitPilot({env,api,registry,kind:'stream'}));
  if(!['SUBMITTED','EXISTING'].includes(launch.status))return {launch};
  for(let i=0;i<35;i++){
   const result=await step.do('read registered shard benchmark '+i,{retries:{limit:0,delay:'1 second'},timeout:'1 minute'},()=>pilotStatus(api,registry,'stream',launch.run_id));
   if(result.finished)return {launch,result};
   await step.sleep('stream poll '+i,'20 seconds');
  }
  return {launch,status:'POLL_WINDOW_EXHAUSTED'};
 }
}
