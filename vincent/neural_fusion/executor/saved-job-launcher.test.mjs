import test from 'node:test';
import assert from 'node:assert/strict';
import {reviewBundle} from './file-admission.mjs';
import {createSavedJobLauncher,settingsDigest,validateSavedJob} from './saved-job-launcher.mjs';

const repository='owner/project',commit='a'.repeat(40), path='work/probe.py';
const policy={repositories:{[repository]:['work']}};
const bundle=await reviewBundle({policy,entry:{repository,commit,path},
 readBlob:async()=>({type:'file',mode:'100644',commit,bytes:new TextEncoder().encode('print(1)')})});
const runner='runner',jobId=100;
const task={task_key:'vincent',environment_key:'default',timeout_seconds:600,max_retries:0,retry_on_timeout:false,spark_python_task:{python_file:path,source:'GIT'}};
const settings={git_source:{git_url:'https://github.com/'+repository,git_commit:commit},tasks:[task],queue:{enabled:false},
 max_concurrent_runs:1,timeout_seconds:600,environments:[{environment_key:'default',spec:{environment_version:'6'}}]};
const registration={jobId,runner,repository,commit,bundleDigest:bundle.digest,settingsSha:await settingsDigest(settings),cancelAllowed:true};
const job={job_id:jobId,run_as_user_name:runner,settings};
policy.registrations=[registration];
policy.approvals=[{digest:bundle.digest,platform:'cpu',operation:'validate',maxSeconds:600}];
const request={id:'1'.repeat(32),operation:'validate',platform:'cpu',timeoutSeconds:600};

test('pinned CPU job rejects settings drift and CPU-to-GPU substitution',async()=>{
 const admission={entry:bundle.files[0],platform:'cpu',timeoutSeconds:600};
 assert.equal(await validateSavedJob(job,registration,admission),job);
 await assert.rejects(()=>validateSavedJob({...job,settings:{...settings,tasks:[{...task,compute:{hardware_accelerator:'GPU_1xA10'}}]}},registration,admission),/reviewed/);
 await assert.rejects(()=>validateSavedJob({...job,settings:{...settings,timeout_seconds:601}},registration,admission),/reviewed/);
 await assert.rejects(()=>validateSavedJob({...job,settings:{...settings,tasks:[{...task,retry_on_timeout:true}]}},registration,admission),/reviewed/);
 const gpuSettings={...settings,tasks:[{...task,compute:{hardware_accelerator:'GPU_1xRTX6000'}}]};
 const gpuRegistration={...registration,settingsSha:await settingsDigest(gpuSettings)};
 await validateSavedJob({...job,settings:gpuSettings},gpuRegistration,{...admission,platform:'rtx6000'});
 await assert.rejects(()=>validateSavedJob({...job,settings:gpuSettings},gpuRegistration,{...admission,platform:'a10g'}),/reviewed/);
});

test('ambiguous submission remains held and cancellation requires journal ownership',async()=>{
 let attempts=0,cancelled=0,state='idle',eligible=false,jobMatches=true;
 const run={run_id:321,job_id:jobId,run_as_user_name:runner,git_source:settings.git_source,state:{life_cycle_state:'RUNNING'}};
 const runtime=createSavedJobLauncher({policy,clock:()=>1000,verifyExecuteScope:async auth=>auth==='owner',
 inspectReadiness:async()=>({observedAt:1000,platform:'cpu',storageVerified:true,runnerVerified:true,resourceVerified:true,zeroCostVerified:true,sharedLeaseVerified:true}),
 api:{getJob:async()=>job,runNow:async({idempotency_token})=>{attempts++;assert.match(idempotency_token,/^[a-f0-9]{64}$/);throw Error('timeout');},
 getRun:async()=>jobMatches?run:{...run,job_id:0},cancelRun:async()=>{cancelled++;}},
 journal:{reserve:async()=>{if(state!=='idle')return {status:'HOLD_LEASE'};state='reserved';return {status:'RESERVED'};},
 markSubmissionUncertain:async()=>({status:'RECONCILE_SUBMISSION'}),
 lookupRun:async()=>eligible?{run_id:321,approval_id:request.id}:{},markCancellationUncertain:async()=>({status:'RECONCILE_CANCELLATION'})}});
 const params={bundle,request,registration};
 assert.deepEqual(await runtime.submit(params,'owner'),{status:'RECONCILE_SUBMISSION'});
 assert.deepEqual(await runtime.submit(params,'owner'),{status:'HOLD_LEASE'});
 assert.equal(attempts,1);
 await assert.rejects(()=>runtime.cancel(321,registration,'owner'),/reviewed/);
 eligible=true;jobMatches=false;
 await assert.rejects(()=>runtime.cancel(321,registration,'owner'),/reviewed/);
 jobMatches=true;
 assert.deepEqual(await runtime.cancel(321,registration,'owner'),{status:'RECONCILE_CANCELLATION'});
 assert.equal(cancelled,1);
});
