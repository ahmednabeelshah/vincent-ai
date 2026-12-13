import {makeJournal} from './general-lifecycle-journal.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import {reviewBundle} from './file-admission.mjs';
import {settingsDigest} from './saved-job-launcher.mjs';
import {createRegisteredWorkloadExecutor,validateWorkloadRegistration} from './registered-workloads.mjs';
import {savedJobToolDefinitions,isSavedJobTool,validSavedJobToolArguments,dispatchSavedJobTool} from './general-saved-job-tools.mjs';

const repository='ahmednabeelshah/vincent-ai';
const commit='a'.repeat(40);
const runner='25bdd244-46f5-4d44-a661-d040d7624235';
const workspace='secondary-vincent';
const volume='/Volumes/workspace/default/vincent_checkpoints';
const digest='b'.repeat(64);
const notebookPath='notebooks/preflight.ipynb';
const notebookBytes=new TextEncoder().encode(JSON.stringify({nbformat:4,nbformat_minor:5,metadata:{},cells:[
 {cell_type:'code',execution_count:null,metadata:{},outputs:[],source:['print("bounded preflight")']}
]}));
const root={repositories:{[repository]:['notebooks']}};
const bundle=await reviewBundle({policy:root,entry:{repository,commit,path:notebookPath},
 readBlob:async()=>({type:'file',mode:'100644',commit,bytes:notebookBytes})});
const timeout=600,jobId=721781345840708;
const task={task_key:'vincent',environment_key:'gpu',timeout_seconds:timeout,max_retries:0,
 retry_on_timeout:false,compute:{hardware_accelerator:'GPU_1xRTX6000'},
 notebook_task:{source:'GIT',notebook_path:notebookPath}};
const settings={git_source:{git_url:'https://github.com/'+repository,git_commit:commit},
 tasks:[task],queue:{enabled:false},max_concurrent_runs:1,timeout_seconds:timeout,
 environments:[{environment_key:'gpu',spec:{base_environment:'databricks_ai_v6'}}]};
const registration={
 workloadId:'native-gpu-preflight',workloadClass:'gpu_preflight',account:'secondary',
 workspace,volume,jobId,runner,repository,commit,path:notebookPath,dependencies:[],
 settingsSha:await settingsDigest(settings),bundleDigest:bundle.digest,platform:'rtx6000',
 operation:'validate',maxTimeoutSeconds:timeout,minFreeBytes:151552,artifactBytes:0,
 checkpointDigest:null,paidCompute:false,currency:'USD',maxCostMicros:0,cancelAllowed:false
};
const job={job_id:jobId,run_as_user_name:runner,settings};

function provider({storageSource='bounded-probe',zeroCostVerified=true,canRun=true,complete=true,activeRuns=0,sharedLeaseVerified=true}={}) {
 const now=1000;
 const scope={account:'secondary',workspace,volume,observedAt:now};
 return {
  storage:async()=>({...scope,runner,readbackVerified:true,capacitySource:storageSource,
   availableBytes:151552,checkpointDigest:null}),
  jobPermission:async()=>({...scope,jobId,runner,canRun,runAsVerified:true}),
  compute:async(_r,platform)=>({...scope,platform,available:true,noFallback:true,zeroCostVerified,
   paidBudgetEnforced:false}),
  inventory:async()=>({account:'secondary',project:'vincent',workspace,observedAt:now,
   complete,unresolved_submission:false,unresolved_cancellation:false,runs:Array.from({length:activeRuns},(_,i)=>({run_id:i+1})),sharedLeaseVerified})
 };
}
function build({registrationOverrides={},readinessOptions={},actualJournal}={}) {
 let runNowCount=0;
 const journal={reserve:async()=>({status:'RESERVED'}),
  markSubmissionUncertain:async()=>({status:'RECONCILE_SUBMISSION'}),
  registerObservedRun:async()=>({status:'TRACKING'}),
  lookupRun:async({run_id})=>({run_id,approval_id:'1'.repeat(32)}),
  markCancellationUncertain:async()=>({status:'RECONCILE_CANCELLATION'})};
 const api={getJob:async()=>job,runNow:async()=>{runNowCount++;return {run_id:987654321}},
  getRun:async id=>({run_id:id,job_id:jobId,run_as_user_name:runner,git_source:settings.git_source,
   state:{life_cycle_state:'RUNNING'}}),cancelRun:async()=>{}};
 const executor=createRegisteredWorkloadExecutor({registrations:[{...registration,...registrationOverrides}],
  provider:provider(readinessOptions),api,journal:actualJournal??journal,verifyExecuteScope:async x=>x==='authorized',
  readBundle:async()=>bundle,clock:()=>1000});
 return {executor,getRunNowCount:()=>runNowCount};
}

test('preflight workload lists sanitized pins and submits only the registered saved job',async()=>{
 const {executor,getRunNowCount}=build();
 const listed=executor.listWorkloads();
 assert.equal(listed[0].workload_class,'gpu_preflight');
 assert.equal(listed[0].job_id,jobId);
 assert.equal('settingsSha' in listed[0],false);
 const result=await executor.submit({workloadId:'native-gpu-preflight',requestId:'1'.repeat(32),timeoutSeconds:600},'authorized');
 assert.deepEqual(result,{status:'SUBMITTED',run_id:987654321});
 assert.equal(getRunNowCount(),1);
});

test('preflight refuses paid compute and ACL failure before saved-job submission',async()=>{
 const paid=build({registrationOverrides:{paidCompute:true,maxCostMicros:1},readinessOptions:{zeroCostVerified:false}});
 await assert.rejects(()=>paid.executor.submit({workloadId:'native-gpu-preflight',requestId:'2'.repeat(32),timeoutSeconds:600},'authorized'),/Paid compute budget not verified/);
 assert.equal(paid.getRunNowCount(),0);
 const acl=build({readinessOptions:{canRun:false}});
 await assert.rejects(()=>acl.executor.submit({workloadId:'native-gpu-preflight',requestId:'3'.repeat(32),timeoutSeconds:600},'authorized'),/Live readiness evidence missing/);
 assert.equal(acl.getRunNowCount(),0);
 const overlap=build({readinessOptions:{activeRuns:1}});
 await assert.rejects(()=>overlap.executor.submit({workloadId:'native-gpu-preflight',requestId:'5'.repeat(32),timeoutSeconds:600},'authorized'),/Live readiness evidence missing/);
 assert.equal(overlap.getRunNowCount(),0);
});

test('model-training requires a provider quota and checkpoint while preflight stays bounded',async()=>{
 const training={...registration,workloadId:'native-model-training',workloadClass:'model_training',
  operation:'train',maxTimeoutSeconds:3600,minFreeBytes:1000,artifactBytes:1000,
  checkpointDigest:digest,paidCompute:false,cancelAllowed:true};
 assert.equal(validateWorkloadRegistration(training).workloadClass,'model_training');
 assert.throws(()=>validateWorkloadRegistration({...training,minFreeBytes:999}),/reviewed registry/);
 assert.throws(()=>validateWorkloadRegistration({...registration,artifactBytes:1}),/reviewed registry/);
 const now=1000;
 const src=provider({storageSource:'bounded-probe'});
 src.storage=async()=>({account:'secondary',workspace,volume,observedAt:now,runner,
  readbackVerified:true,capacitySource:'bounded-probe',availableBytes:9999,checkpointDigest:digest});
 const readiness=await (await import('./trusted-readiness.mjs')).createTrustedReadiness({provider:src,clock:()=>now})(training,{platform:'rtx6000'});
 assert.equal(readiness.storageVerified,false);
});

test('registration is exact, approval gated, and rejects widened preflight shape',()=>{
 assert.throws(()=>validateWorkloadRegistration({...registration,extra:'x'}),/reviewed registry/);
 assert.throws(()=>validateWorkloadRegistration({...registration,maxTimeoutSeconds:601}),/reviewed registry/);
 assert.throws(()=>validateWorkloadRegistration({...registration,paidCompute:true}),/reviewed registry/);
});

test('General MCP saved-job surface is bounded and dispatches only registered fields',async()=>{
 assert.equal(savedJobToolDefinitions().length,4);
 assert.equal(isSavedJobTool('vincent_general_saved_job_submit'),true);
 assert.equal(validSavedJobToolArguments('vincent_general_saved_job_submit',{
  request_id:'4'.repeat(32),workload_id:'native-gpu-preflight',timeout_seconds:600}),true);
 assert.equal(validSavedJobToolArguments('vincent_general_saved_job_submit',{
  request_id:'4'.repeat(32),workload_id:'native-gpu-preflight',timeout_seconds:600,notebook_path:'evil'}),false);
 const calls=[];
 const result=await dispatchSavedJobTool({submit:async(...args)=>{calls.push(args);return {status:'SUBMITTED'};}},
  'vincent_general_saved_job_submit',{request_id:'4'.repeat(32),workload_id:'native-gpu-preflight',timeout_seconds:600},'auth');
 assert.deepEqual(result,{status:'SUBMITTED'});
 assert.deepEqual(calls,[[{workloadId:'native-gpu-preflight',requestId:'4'.repeat(32),timeoutSeconds:600},'auth']]);
});

test('authenticated concurrent duplicates pass the real lifecycle journal only once',async()=>{
 const values=new Map();
 let tail=Promise.resolve();
 const journal=makeJournal({transaction(fn){
  const next=tail.then(()=>fn({get:async key=>structuredClone(values.get(key)),
   put:async(key,value)=>values.set(key,structuredClone(value))}));
  tail=next.catch(()=>{});
  return next;
 }});
 const {executor,getRunNowCount}=build({actualJournal:journal});
 const args={workloadId:'native-gpu-preflight',requestId:'a'.repeat(32),timeoutSeconds:600};
 await assert.rejects(()=>executor.submit(args,'unauthorized'));
 const results=await Promise.all([executor.submit(args,'authorized'),executor.submit(args,'authorized')]);
 assert.deepEqual(results.map(r=>r.status).sort(),['ALREADY_CONSUMED','SUBMITTED']);
 assert.equal(getRunNowCount(),1);
});
