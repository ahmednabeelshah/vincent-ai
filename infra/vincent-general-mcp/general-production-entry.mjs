import {createOpenCPUStatus} from './opencode-cpu-status.mjs';
import {createOpenCPUAdmission,parseOpenCPUPlan} from './opencode-cpu-admission.mjs';
import {authorityConfigured,createOpenCPUEvidence} from './opencode-cpu-evidence.mjs';
import {reviewedProfile} from './research-runtime.mjs';
import {permitCpuMutation} from './cpu-group-runtime.mjs';
import {standalone} from './standalone.mjs';
import {handleBridge} from './interactive-notebook-bridge.mjs';
import {handleNotebookTelemetry} from './interactive-notebook-monitor.mjs';
// Candidate deployment entrypoint. No deployment or migration is applied here.
import {createWorker} from './general-worker.mjs';
import {createNativeRuntime,freeEditionEnrollment} from './general-native-runtime.mjs';
import {createReviewedRuntime} from './reviewed-gpu-workload-runtime.mjs';
import {verifyReviewedSource} from './reviewed-gpu-source-review.mjs';
import {makeGeneralDatabricksTransport} from './general-databricks-transport.mjs';
import {inspectReadiness} from './general-readiness-evidence.mjs';
import {digestHex} from './file-admission.mjs';
import {createProductionRuntime} from './general-production-runtime.mjs';
import {sharedJournal} from './general-journal-do.mjs';
import {makeCoordinatedJournal} from './general-coordination.mjs';
const coordinatedJournal=env=>makeCoordinatedJournal(sharedJournal(env),env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary'));
import {connectionProbe} from './general-connection-probe.mjs';
import {createStandingRuntime} from './general-standing-runtime.mjs';
import {monitorRun,monitorConfigured} from './general-owner-monitor.mjs';
export {VincentGpuJournal} from './general-journal-do.mjs';
const reviewedFreeEnrollment=env=>freeEditionEnrollment(env)!==null;
const reviewedFactory=env=>createReviewedRuntime(env,{api:makeGeneralDatabricksTransport(env,{freeEnrollment:reviewedFreeEnrollment}),journal:coordinatedJournal(env),freeEnrollment:reviewedFreeEnrollment,inspect:inspectReadiness,verifySource:verifyReviewedSource,digest:x=>digestHex('SHA-256',x)});
const researchFactory=env=>{
 const stub=sharedJournal(env),shared=env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary');
 const group={view:()=>stub.cpuView(),plan:x=>stub.cpuPlan(x),begin:x=>stub.cpuBegin(x),
  join:x=>stub.cpuJoin(x),permit:x=>stub.cpuPermit(x),mark:x=>stub.cpuMark(x),
  record:x=>stub.cpuRecord(x),verify:x=>stub.cpuVerify(x),arm:id=>stub.cpuArm(id)};
 const api=makeGeneralDatabricksTransport(env,{cpuPermit:(profile,stage,runs)=>permitCpuMutation(profile,stage,runs,{group,shared})});
 const journal={...coordinatedJournal(env),reconcileCpuGroup:()=>stub.reconcileCpuGroup(true)};
 return {api,journal,inspect:inspectReadiness,parallel:{group,shared},registered:()=>stub.researchIds(),
  arm:id=>stub.armResearch(id),poll:id=>stub.researchStatus(id)};
};
const openCPUAdmission=createOpenCPUAdmission({
 runtimeFactory:env=>({...researchFactory(env),verify:reviewedProfile}),
 observe:createOpenCPUEvidence({
  apiFactory:makeGeneralDatabricksTransport,
  leaseFactory:env=>{
   const local=sharedJournal(env),shared=env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary');
   return {local:()=>local.current(),shared:()=>shared.generalCoordinationStatus(),group:()=>local.cpuView()};
  },
 }),
});
const openCPU={
 statusConfigured:env=>authorityConfigured(env)&&!!parseOpenCPUPlan(env,undefined,{allowExpired:true}),
 status:createOpenCPUStatus({apiFactory:makeGeneralDatabricksTransport,journalFactory:sharedJournal}),
 configured:env=>authorityConfigured(env)&&openCPUAdmission.configured(env),
 async call(env,args,authorized){
  const result=await openCPUAdmission.call(env,args,authorized);
  if(['SUBMITTED','HOLD_MONITOR'].includes(result.status)&&Number.isSafeInteger(result.run_id)){
   try{return {...result,monitor_armed:await sharedJournal(env).armResearch(result.run_id)};}
   catch{return {...result,monitor_armed:false};}
  }
  return result;
 },
};
const existingWorker=createWorker({openCPU,standaloneFactory:standalone,researchFactory,reviewedFactory,nativeFactory:env=>createNativeRuntime(env,{journal:coordinatedJournal(env)}),connectionProbe,monitor:monitorRun,monitorReady:monitorConfigured,standingFactory:(env,opts)=>createStandingRuntime(env,{...opts,journalFactory:coordinatedJournal}),runtimeFactory:(env,opts)=>createProductionRuntime(env,{...opts,journalFactory:coordinatedJournal})});

export {VincentGeneralReadinessEvidence} from './general-readiness-evidence.mjs';

export default {async fetch(req,env,ctx){if(new URL(req.url).pathname==='/v1/standalone'){
 try{return await standalone(env).receive(req);}catch{return new Response(null,{status:400});}
}if(new URL(req.url).pathname==='/v1/notebook-bridge')return handleBridge(req,env);if(new URL(req.url).pathname==='/v1/notebook-telemetry')return handleNotebookTelemetry(req,env);return existingWorker.fetch(req,env,ctx);}};
