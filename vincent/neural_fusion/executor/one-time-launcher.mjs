// Reviewed, immutable one-time runs/submit adapter. No jobs/create or saved job mutation.
import {admitBundle,digestHex} from './file-admission.mjs';
const hex=/^[a-f0-9]{64}$/;
const reqid=/^[a-f0-9]{32}$/;
const id=n=>Number.isSafeInteger(n)&&n>0;
const accelerators=Object.freeze({a10g:'GPU_1xA10',rtx6000:'GPU_1xRTX6000'});
const deny=()=>{throw Error('One-time run outside reviewed standing policy');};
const ordered=v=>Array.isArray(v)?v.map(ordered):v&&typeof v==='object'?Object.fromEntries(Object.keys(v).sort().map(k=>[k,ordered(v[k])])):v;
export async function buildOneTimePayload(admission,registration,requestId,token) {
 const e=admission.entry;
 if(registration.account!=='secondary'||!registration.runner||registration.repository!==e.repository||
   registration.commit!==e.commit||registration.bundleDigest!==admission.bundleDigest||
   !reqid.test(requestId)||!hex.test(token)||!['cpu','a10g','rtx6000'].includes(admission.platform)||
   !['python','notebook'].includes(e.kind)||!Number.isSafeInteger(admission.timeoutSeconds)||
   admission.timeoutSeconds<60||admission.timeoutSeconds>14400)deny();
 // Runtime and task parameters come only from the reviewed server-side registration.
 const env=admission.platform==='cpu'?{environment_version:registration.cpuEnvironmentVersion}:{base_environment:registration.gpuBaseEnvironment};
 if(admission.platform==='cpu'?!/^[0-9]+$/.test(env.environment_version??''):env.base_environment!=='databricks_ai_v6')deny();
 const t={task_key:'vincent',environment_key:'vincent',timeout_seconds:admission.timeoutSeconds,max_retries:0,retry_on_timeout:false};
 if(admission.platform!=='cpu')t.compute={hardware_accelerator:accelerators[admission.platform]};
 if(e.kind==='notebook')t.notebook_task={source:'GIT',notebook_path:e.path,base_parameters:registration.notebookParameters??{}};
 else t.spark_python_task={source:'GIT',python_file:e.path,parameters:registration.scriptParameters??[]};
 return {run_name:'vincent-general-'+requestId,idempotency_token:token,timeout_seconds:admission.timeoutSeconds,
   run_as:{service_principal_name:registration.runner},git_source:{git_url:'https://github.com/'+e.repository,git_provider:'gitHub',git_commit:e.commit},
   environments:[{environment_key:'vincent',spec:env}],tasks:[t]};
}
export function createOneTimeLauncher({policy,inspectReadiness,api,journal,verifyExecuteScope,clock=()=>Math.floor(Date.now()/1000)}) {
 async function registrationFor(registration,auth) {
   if(!await verifyExecuteScope(auth)||!policy.oneTimeRegistrations?.includes(registration))deny();
 }
 async function owned(runId,registration,auth) {
   await registrationFor(registration,auth);
   if(!id(runId))deny();
   const row=await journal.lookupRun({run_id:runId}),r=await api.getRun(runId);
   if(row?.run_id!==runId||!reqid.test(row.approval_id??'')||r?.run_id!==runId||
      r.run_name!=='vincent-general-'+row.approval_id||r.run_as_user_name!==registration.runner||
      r.git_source?.git_commit!==registration.commit||r.git_source?.git_url!=='https://github.com/'+registration.repository)deny();
   return {row,r};
 }
 return Object.freeze({
  async submit({bundle,request,registration},auth) {
   await registrationFor(registration,auth);
   if(!reqid.test(request.id??'')||registration.bundleDigest!==bundle.digest)deny();
   const readiness=await inspectReadiness(registration,request),now=clock();
   if(!Number.isSafeInteger(readiness?.observedAt)||readiness.observedAt>now||now-readiness.observedAt>120)deny();
   // No storage, ACL, compute, budget or lease attestation may come from the caller.
   const a=await admitBundle({policy,bundle,request,readiness,ownerAuthorized:true});
   const token=await digestHex('SHA-256',JSON.stringify(ordered([bundle.digest,registration,request])));
   const payload=await buildOneTimePayload(a,registration,request.id,token);
   const claim={approval_id:request.id,approval_sha256:token,expires:now+a.timeoutSeconds+120,verified:true};
   const lease=await journal.reserve({approval:claim,inventory:readiness.inventory,now});
   if(lease.status!=='RESERVED')return {status:lease.status};
   const sent=await journal.markSubmissionUncertain({approval_id:request.id,now:clock()});
   if(sent.status!=='RECONCILE_SUBMISSION')return {status:'HOLD'};
   try {
    const run=await api.submitRun(payload);
    if(!id(run?.run_id))return {status:'RECONCILE_SUBMISSION'};
    const receipt=await journal.registerObservedRun({approval_id:request.id,approval_sha256:token,run_id:run.run_id});
    return receipt.status==='TRACKING'?{status:'SUBMITTED',run_id:run.run_id}:{status:'RECONCILE_SUBMISSION'};
   }catch{return {status:'RECONCILE_SUBMISSION'};}
  },
  async status(runId,registration,auth) {
   const {r}=await owned(runId,registration,auth);
   return {run_id:runId,life_cycle_state:r.state?.life_cycle_state,result_state:r.state?.result_state??null};
  },
  async cancel(runId,registration,auth) {
   const {row,r}=await owned(runId,registration,auth);
   if(registration.cancelAllowed!==true)deny();
   if(['TERMINATED','SKIPPED','INTERNAL_ERROR'].includes(r.state?.life_cycle_state))return {status:'ALREADY_TERMINAL'};
   const c=await journal.markCancellationUncertain({approval_id:row.approval_id,run_id:runId});
   if(c.status!=='RECONCILE_CANCELLATION')return {status:'HOLD'};
   try{await api.cancelRun(runId);}catch{}
   return {status:'RECONCILE_CANCELLATION'};
  }
 });
}
