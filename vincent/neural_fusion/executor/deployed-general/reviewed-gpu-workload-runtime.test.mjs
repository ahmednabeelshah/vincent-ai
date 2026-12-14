import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {A10_REPO,A10_RUNNER} from './general-native-a10-contract.mjs';
import {reviewedSettings,workloadIdentity} from './reviewed-gpu-workload-contract.mjs';
import {createReviewedRuntime,loadReviewedRegistry,admissionEvidence} from './reviewed-gpu-workload-runtime.mjs';
const digest=async s=>createHash('sha256').update(s).digest('hex');
const now=1800000000;
const p={workload_id:'context-native-pilot',repo:A10_REPO,commit:'a'.repeat(40),notebook_path:'research/native/pilot',source_sha256:'b'.repeat(64),review_digest:'c'.repeat(64),ci_run:101,ci_success:true,accelerator:'GPU_1xA10',timeout_seconds:900,memory_bound_verified:false,persistent_storage:false,approved:true,paid_compute:false};
const evidence={workload_id:p.workload_id,commit:p.commit,review_digest:p.review_digest,accelerator:p.accelerator,observed_at:now-10,expires:now+1800,evidence_sha256:'e'.repeat(64),provider_admission_permitted:true,storage_verified:false,credit_coverage_verified:false,duplicate_or_unreconciled:false};
const request={workload_id:p.workload_id};
function fixture({envPatch={},plan=p,admission=evidence,apiPatch={},journalPatch={},source=true,free=true,ready=true}={}){
 const env={VINCENT_GENERAL_EXECUTION_ENABLED:'true',VINCENT_GENERAL_REVIEWED_GPU_ENABLED:'true',VINCENT_GENERAL_REVIEWED_GPU_REGISTRY:JSON.stringify([plan]),VINCENT_GENERAL_REVIEWED_GPU_ADMISSION:JSON.stringify([admission]),...envPatch};
 const calls=[];let current={status:'IDLE'},record;
 const job={job_id:17,run_as_user_name:A10_RUNNER,settings:reviewedSettings(plan)};
 const api={findReviewedJob:async()=>{calls.push('find');return job},ensureReviewedJob:async()=>{calls.push('ensure');return {job,created:false}},listReviewedRuns:async()=>[],listActiveRuns:async()=>[],
 runReviewedJob:async(payload)=>{calls.push('run');assert.equal(payload.job_id,17);assert.match(payload.idempotency_token,/^[a-f0-9]{64}$/);return {run_id:19}},
 getRun:async()=>({run_id:19,job_id:17,run_type:'JOB_RUN',state:{life_cycle_state:'TERMINATED',result_state:'SUCCESS'},tasks:[{task_key:'vincent',notebook_task:{source:'GIT',notebook_path:plan.notebook_path}}]}),...apiPatch};
 const journal={current:async()=>current,lookupRun:async()=>record??{status:'DENIED'},reserve:async({approval})=>{calls.push('reserve');current={status:'RESERVED',...approval};return current},
 markSubmissionUncertain:async()=>{calls.push('uncertain');current.status='SUBMISSION_UNCERTAIN';return {status:'RECONCILE_SUBMISSION'}},
 registerObservedRun:async({approval_id,run_id})=>{calls.push('register');current={...current,status:'TRACKING',run_id};record={approval_id,run_id};return current},
 observeTerminal:async()=>{calls.push('terminal');current={status:'IDLE'};return {status:'TERMINAL'}},...journalPatch};
 const runtime=createReviewedRuntime(env,{api,journal,freeEnrollment:()=>free,inspect:async()=>ready?{status:'SCOPED_EVIDENCE_VERIFIED',runner_verified:true,general_executor_oauth_verified:true,both_registries_idle:true,visible_active_count:0}:{status:'HOLD'},verifySource:async()=>source,digest,clock:()=>now});
 return {runtime,env,calls,job};
}
test('separate reviewed paths and accelerators supported without caller overrides',()=>{
 const q={...p,workload_id:'another-pilot',notebook_path:'experiments/new/gpu',commit:'d'.repeat(40),source_sha256:'f'.repeat(64)};
 assert.notEqual(workloadIdentity(p),workloadIdentity(q));assert.equal(workloadIdentity({...p,workload_id:'renamed-pilot'}),workloadIdentity(p));
 assert.equal(reviewedSettings({...p,workload_id:'renamed-pilot'}).name,reviewedSettings(p).name);
 assert.throws(()=>loadReviewedRegistry({VINCENT_GENERAL_REVIEWED_GPU_REGISTRY:JSON.stringify([p,{...p,workload_id:'renamed-pilot'}])}));
});
test('no mutation when execute scope, enable, free admission, source or inventory fails',async()=>{
 for(const [opts,auth,args,expected] of [
 [{},false,request,'DENIED'],[{envPatch:{VINCENT_GENERAL_REVIEWED_GPU_ENABLED:'false'}},true,request,'DENIED'],
 [{free:false},true,request,'DENIED'],[{},true,{...request,job_id:2},'DENIED'],
 [{envPatch:{VINCENT_GENERAL_REVIEWED_GPU_REGISTRY:'[]'}},true,request,'HOLD_WORKLOAD_NOT_REGISTERED'],
 [{envPatch:{VINCENT_GENERAL_REVIEWED_GPU_ADMISSION:'[]'}},true,request,'HOLD_PROVIDER_ADMISSION'],
 [{admission:{...evidence,expires:now+5}},true,request,'HOLD_PROVIDER_ADMISSION'],
 [{admission:{...evidence,provider_admission_permitted:false}},true,request,'HOLD_PROVIDER_ADMISSION'],
 [{source:false},true,request,'HOLD_SOURCE_REVIEW'],[{ready:false},true,request,'HOLD_MANAGED_INVENTORY']]){
  const {runtime,calls}=fixture(opts);assert.equal((await runtime.submit(args,auth)).status,expected);assert.deepEqual(calls,[]);
 }
});
test('server-controlled review requires fresh admission and persistent storage evidence',async()=>{
 const f=fixture({plan:{...p,persistent_storage:true}});await assert.rejects(f.runtime.submit(request,true));assert.deepEqual(f.calls,[]);
 const a=fixture({admission:{...evidence,observed_at:now-3601}});assert.equal(admissionEvidence(a.env,p,now),null);
});
test('atomic lease precedes creation and run; exact registered terminal identity reconciles',async()=>{
 const {runtime,calls}=fixture();
 const r=await runtime.submit(request,true);assert.equal(r.status,'SUBMITTED');assert.equal(r.run_id,19);
 assert.deepEqual(calls,['find','reserve','uncertain','ensure','run','register']);
 assert.equal((await runtime.status({workload_id:p.workload_id,run_id:19},false)).status,'DENIED');
 const status=await runtime.status({workload_id:p.workload_id,run_id:19},true);
 assert.equal(status.status,'REGISTERED_REVIEWED_RUN');assert.equal(status.result,'SUCCESS');assert.equal(status.quality_accepted,false);assert.equal(status.journal_status,'TERMINAL');
});
test('existing run and busy journal never submit',async()=>{
 const f=fixture({apiPatch:{listReviewedRuns:async()=>[{run_id:19,state:'INTERNAL_ERROR'}]}});
 assert.equal((await f.runtime.submit(request,true)).status,'EXISTING_REVIEWED_RUN');assert.deepEqual(f.calls,['find']);
 const g=fixture({journalPatch:{reserve:async()=>({status:'HOLD_LEASE'})}});assert.equal((await g.runtime.submit(request,true)).status,'HOLD_LEASE');assert.deepEqual(g.calls,['find']);
});
test('ambiguous creation or run stays unresolved; no automatic retry',async()=>{
 for(const apiPatch of [{ensureReviewedJob:async()=>{throw Error('ambiguous')}},{runReviewedJob:async()=>{throw Error('ambiguous')}}]){
 const f=fixture({apiPatch});assert.equal((await f.runtime.submit(request,true)).status,'RECONCILE_SUBMISSION');assert.equal((await f.runtime.submit(request,true)).status,'HOLD_JOURNAL');
 assert.equal(f.calls.filter(x=>x==='reserve').length,1);
 }
});

test('registered pending review stays visible and cannot launch even with admission evidence',async()=>{
 const f=fixture({plan:{...p,approved:false}});
 assert.equal(f.runtime.list().workloads[0].registration_state,'PENDING_INDEPENDENT_REVIEW');
 assert.equal((await f.runtime.submit(request,true)).status,'HOLD_INDEPENDENT_REVIEW');
 assert.deepEqual(f.calls,[]);
 const g=fixture({envPatch:{VINCENT_GENERAL_REVIEWED_GPU_ADMISSION:'[]'}});
 assert.equal(g.runtime.list().workloads[0].registration_state,'PENDING_PROVIDER_ADMISSION');
});
