import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {A10_REPO,A10_RUNNER} from './general-native-a10-contract.mjs';
import {reviewedSettings,workloadIdentity} from './reviewed-gpu-workload-contract.mjs';
import {createReviewedRuntime,loadReviewedRegistry,admissionEvidence,submissionAuthority} from './reviewed-gpu-workload-runtime.mjs';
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

const nativePolicy={schema:'vincent-native-free-a10-submission-v1',workloads:[{workload_id:p.workload_id,commit:p.commit,review_digest:p.review_digest,source_sha256:p.source_sha256,timeout_seconds:p.timeout_seconds}]};
const nativeEnv={VINCENT_GENERAL_REVIEWED_GPU_ADMISSION:'[]',VINCENT_GENERAL_NATIVE_ADMISSION_POLICY:JSON.stringify(nativePolicy)};
test('explicit bounded native admission policy can request allocation without pretending quota evidence exists',async()=>{
 const f=fixture({envPatch:nativeEnv});
 const a=submissionAuthority(f.env,p,now,true);
 assert.equal(a.mode,'NATIVE_FREE_EDITION_REQUEST');assert.equal(a.provider_admission_permitted,false);
 const r=await f.runtime.submit(request,true);
 assert.equal(r.status,'SUBMITTED');assert.equal(r.submission_policy,'NATIVE_FREE_EDITION_REQUEST');assert.equal(r.provider_capacity_verified,false);
 assert.deepEqual(f.calls,['find','reserve','uncertain','ensure','run','register']);
});
test('native policy does not override expired, denied, malformed or duplicate admission, independent review or provider refusal',async()=>{
 for(const opts of [
  {envPatch:{...nativeEnv,VINCENT_GENERAL_REVIEWED_GPU_ADMISSION:JSON.stringify([{...evidence,provider_admission_permitted:false}])}},
  {envPatch:{...nativeEnv,VINCENT_GENERAL_REVIEWED_GPU_ADMISSION:JSON.stringify([{...evidence,expires:now}])}},
  {envPatch:{...nativeEnv,VINCENT_GENERAL_REVIEWED_GPU_ADMISSION:'not-json'}},
  {envPatch:{...nativeEnv,VINCENT_GENERAL_NATIVE_ADMISSION_POLICY:JSON.stringify({...nativePolicy,workloads:[nativePolicy.workloads[0],nativePolicy.workloads[0]]})}},
  {envPatch:nativeEnv,plan:{...p,persistent_storage:true}},{envPatch:nativeEnv,plan:{...p,timeout_seconds:901}},
  {envPatch:nativeEnv,plan:{...p,accelerator:'GPU_1xRTX6000',memory_bound_verified:true}},
  {envPatch:nativeEnv,plan:{...p,approved:false}},{envPatch:nativeEnv,source:false},{envPatch:nativeEnv,free:false}
 ]){
  const f=fixture(opts);assert.notEqual((await f.runtime.submit(request,true)).status,'SUBMITTED');assert.deepEqual(f.calls,[]);
 }
 const g=fixture({envPatch:nativeEnv,apiPatch:{runReviewedJob:async()=>{const e=Error('native quota denied');e.httpStatus=429;throw e}}});
 const denied=await g.runtime.submit(request,true);
 assert.equal(denied.status,'RECONCILE_SUBMISSION');assert.equal(denied.provider_http_status,429);
 assert.equal((await g.runtime.submit(request,true)).status,'HOLD_JOURNAL');assert.equal(g.calls.filter(x=>x==='reserve').length,1);
});

import {makeGeneralDatabricksTransport} from './general-databricks-transport.mjs';
test('native transport independently rejects unauthorized mutation and uses only approved exact provider endpoints and settings',async()=>{
 const f=fixture({envPatch:nativeEnv});
 const env={...f.env,VINCENT_GENERAL_EXEC_CLIENT_ID:'15e99066-240e-4337-9ba3-c3bfdc164ed7',VINCENT_GENERAL_EXEC_CLIENT_SECRET:'fixture-only-not-a-real-secret'};
 const calls=[];const settings=reviewedSettings(p);
 const fetcher=async(url,opts)=>{
  const u=new URL(url);calls.push([u.pathname,opts.method]);assert.equal(u.hostname,'dbc-4f65fcb3-c7e8.cloud.databricks.com');assert.equal(opts.redirect,'error');
  if(u.pathname==='/oidc/v1/token')return Response.json({access_token:'fixture-token',token_type:'bearer',expires_in:3600,scope:'jobs'});
  if(u.pathname==='/api/2.2/jobs/list')return Response.json({jobs:[]});
  if(u.pathname==='/api/2.2/jobs/create'){assert.deepEqual(JSON.parse(opts.body),settings);return Response.json({job_id:17});}
  if(u.pathname==='/api/2.2/jobs/get'){assert.equal(u.searchParams.get('job_id'),'17');return Response.json({job_id:17,run_as_user_name:A10_RUNNER,settings});}
  if(u.pathname==='/api/2.2/jobs/runs/list')return Response.json({runs:[]});
  if(u.pathname==='/api/2.2/jobs/run-now'){assert.deepEqual(JSON.parse(opts.body),{job_id:17,idempotency_token:'d'.repeat(64)});return Response.json({run_id:19});}
  throw Error('unexpected endpoint');
 };
 for(const [e,free,plan] of [[env,()=>false,p],[env,()=>true,{...p,timeout_seconds:60}],[{...env,VINCENT_GENERAL_NATIVE_ADMISSION_POLICY:''},()=>true,p]]){
  const api=makeGeneralDatabricksTransport(e,{clock:()=>now,fetcher,freeEnrollment:free});
  await assert.rejects(api.ensureReviewedJob(plan));assert.deepEqual(calls,[]);
 }
 const api=makeGeneralDatabricksTransport(env,{clock:()=>now,fetcher,freeEnrollment:()=>true});
 assert.equal(f.runtime.list().workloads[0].registration_state,'NATIVE_REQUEST_AUTHORIZED');
 assert.equal((await api.ensureReviewedJob(p)).job.job_id,17);
 assert.deepEqual(await api.runReviewedJob({job_id:17,idempotency_token:'d'.repeat(64)},p),{run_id:19});
 assert.equal(calls.filter(([path])=>path==='/api/2.2/jobs/run-now').length,1);
});


test('malformed admission remains visible as a hold, with no native fallback or mutation',async()=>{
 const f=fixture({envPatch:{...nativeEnv,VINCENT_GENERAL_REVIEWED_GPU_ADMISSION:'not-json'}});
 assert.equal(admissionEvidence(f.env,p,now),null);
 assert.equal(f.runtime.list().workloads[0].registration_state,'PENDING_PROVIDER_ADMISSION');
 assert.equal((await f.runtime.submit(request,true)).status,'HOLD_PROVIDER_ADMISSION');
 assert.deepEqual(f.calls,[]);
});
test('only literal true constitutes verified Free Edition enrollment',async()=>{
 for(const free of ['false','true',1,{},[]]){
  const f=fixture({envPatch:nativeEnv,free});
  assert.equal(f.runtime.list().workloads[0].registration_state,'PENDING_PROVIDER_ADMISSION');
  assert.equal((await f.runtime.submit(request,true)).status,'DENIED');
  assert.deepEqual(f.calls,[]);
  const env={...f.env,VINCENT_GENERAL_EXEC_CLIENT_ID:'15e99066-240e-4337-9ba3-c3bfdc164ed7',VINCENT_GENERAL_EXEC_CLIENT_SECRET:'fixture-only-not-a-real-secret'};
  const api=makeGeneralDatabricksTransport(env,{clock:()=>now,freeEnrollment:()=>free,fetcher:async()=>{assert.fail('unexpected provider call')}});
  await assert.rejects(api.ensureReviewedJob(p));
 }
});

test('read-only submission diagnosis reports mismatched settings without creating or running jobs',async()=>{
 const f=fixture({envPatch:nativeEnv});
 const env={...f.env,VINCENT_GENERAL_EXEC_CLIENT_ID:'15e99066-240e-4337-9ba3-c3bfdc164ed7',VINCENT_GENERAL_EXEC_CLIENT_SECRET:'fixture-only-not-a-real-secret'};
 const calls=[];const s=reviewedSettings(p);
 const fetcher=async(url,opts)=>{
  const u=new URL(url);calls.push([u.pathname,opts.method]);
  if(u.pathname==='/oidc/v1/token')return Response.json({access_token:'fixture-token',token_type:'bearer',expires_in:3600,scope:'jobs'});
  assert.equal(opts.method,'GET');
  if(u.pathname==='/api/2.2/jobs/list')return Response.json({jobs:[{job_id:17,settings:{name:s.name}}]});
  if(u.pathname==='/api/2.2/jobs/get')return Response.json({job_id:17,run_as_user_name:A10_RUNNER,settings:{...s,description:'provider metadata'}});
  if(u.pathname==='/api/2.2/jobs/runs/list')return Response.json({runs:[]});
  assert.fail('unexpected provider operation');
 };
 const api=makeGeneralDatabricksTransport(env,{fetcher,clock:()=>now});
 const out=await api.inspectReviewedSubmission(p);
 assert.equal(out.status,'MATCHING_JOB_OBSERVED');assert.equal(out.job_id,17);
 assert.equal(out.settings_verified,false);assert.deepEqual(out.extra_settings_keys,['description']);
 assert.equal(out.history_complete,true);assert.equal(out.compute_submitted,false);
 assert.equal(calls.filter(([path,method])=>method==='POST'&&path!=='/oidc/v1/token').length,0);
});

test('explicit retry resumes only the matching uncertain approval with full empty history and original token',async()=>{
 const approval_id=(await digest(workloadIdentity(p))).slice(0,32);
 const token=await digest(JSON.stringify([approval_id,await digest(JSON.stringify(reviewedSettings(p))),p.review_digest]));
 let claim=0,launch=0;
 const proof={status:'MATCHING_JOB_OBSERVED',job_id:17,settings_verified:true,runner_verified:true,history_complete:true,runs:[],visible_active_count:0};
 const {env}=fixture({envPatch:nativeEnv});
 const api={inspectReviewedSubmission:async()=>proof,runReviewedJob:async x=>{assert.deepEqual(x,{job_id:17,idempotency_token:token});launch++;return {run_id:19}}};
 const journal={inspectUncertain:async x=>x.approval_id===approval_id&&x.approval_sha256===token,claimUncertainRecovery:async()=>({status:++claim===1?'RECOVERY_CLAIMED':'HOLD_RECONCILE'}),registerObservedRun:async x=>{assert.equal(x.approval_sha256,token);return {status:'TRACKING'}}};
 const runtime=createReviewedRuntime(env,{api,journal,freeEnrollment:()=>true,inspect:async()=>({status:'SCOPED_EVIDENCE_VERIFIED',runner_verified:true,general_executor_oauth_verified:true,both_registries_idle:false,visible_active_count:0}),verifySource:async()=>true,digest,clock:()=>now});
 assert.equal((await runtime.submit(request,false)).status,'DENIED');
 proof.history_complete=false;assert.equal((await runtime.submit(request,true)).status,'HOLD_RECOVERY_EVIDENCE');proof.history_complete=true;
 proof.runs=[{run_id:19}];assert.equal((await runtime.submit(request,true)).status,'HOLD_RECOVERY_EVIDENCE');proof.runs=[];
 assert.equal((await runtime.submit(request,true)).status,'SUBMITTED');
 assert.equal((await runtime.submit(request,true)).status,'HOLD_RECONCILE');assert.equal(launch,1);
});

import {makeJournal} from '../general-lifecycle-journal.mjs';
test('one-shot recovery preserves original lease and refuses second claim',async()=>{
 let value;const storage={transaction:async fn=>fn({get:async()=>structuredClone(value),put:async(_k,v)=>{value=structuredClone(v)}})};
 const j=makeJournal(storage),approval={approval_id:'a'.repeat(32),approval_sha256:'b'.repeat(64),expires:now+1000,verified:true};
 const inventory={account:'secondary',project:'vincent',complete:true,observed_at:now,unresolved_submission:false,unresolved_cancellation:false,runs:[]};
 assert.equal((await j.reserve({approval,inventory,now})).status,'RESERVED');assert.equal((await j.markSubmissionUncertain({approval_id:approval.approval_id,now})).status,'RECONCILE_SUBMISSION');
 assert.equal((await j.claimUncertainRecovery({approval_id:approval.approval_id,approval_sha256:'f'.repeat(64),now})).status,'HOLD_RECONCILE');
 assert.equal((await j.claimUncertainRecovery({...approval,now})).status,'RECOVERY_CLAIMED');assert.equal((await j.claimUncertainRecovery({...approval,now})).status,'HOLD_RECONCILE');
 assert.equal((await j.current()).status,'SUBMISSION_UNCERTAIN');assert.equal((await j.registerObservedRun({...approval,run_id:19})).status,'TRACKING');
});

import {timeoutRetry,TIMEOUT_RETRY_JOB,TIMEOUT_RETRY_RUN} from './reviewed-gpu-workload-contract.mjs';
const retryPlan={...p,workload_id:'native-context-bridge-device-v1',commit:'75b41de92529874d19dade3abed18e8ce1a7a964',source_sha256:'6c7a1ecb7e1df4e060fb07b838734653c09e4a46dea41129b5b263a0aa06c381',review_digest:'e164396992a3bcde22cbee0f6855d7ef9d3b05e6c5c0f9140c47050f64ed1c44',ci_run:49300588502,notebook_path:'notebooks/research/vincent_context_bridge_device_validation',timeout_seconds:1800};
test('only exact owner-authorized 1800s retry uses existing job, new token and a fresh lease',async()=>{
 assert.equal(timeoutRetry(retryPlan),true);assert.equal(timeoutRetry({...retryPlan,commit:'d'.repeat(40)}),false);
 assert.notEqual(workloadIdentity(retryPlan),workloadIdentity({...retryPlan,timeout_seconds:900}));
 const envPatch={VINCENT_GENERAL_REVIEWED_GPU_ADMISSION:'[]',VINCENT_GENERAL_NATIVE_ADMISSION_POLICY:JSON.stringify({schema:'vincent-native-free-a10-submission-v1',workloads:[{workload_id:retryPlan.workload_id,commit:retryPlan.commit,review_digest:retryPlan.review_digest,source_sha256:retryPlan.source_sha256,timeout_seconds:1800}]})};
 const calls=[];const f=fixture({plan:retryPlan,envPatch,apiPatch:{prepareTimeoutRetry:async(p,mutate)=>{calls.push(mutate);return {job_id:TIMEOUT_RETRY_JOB,settings:reviewedSettings({...p,timeout_seconds:mutate?1800:900})}},ensureReviewedJob:async()=>assert.fail('no new job'),runReviewedJob:async x=>{assert.equal(x.job_id,TIMEOUT_RETRY_JOB);assert.equal(x.idempotency_token.length,64);return {run_id:19}}}});
 assert.equal((await f.runtime.submit({workload_id:retryPlan.workload_id},true)).status,'SUBMITTED');assert.deepEqual(calls,[false,true]);
});
test('retry transport updates only timeout settings after exact prior zero-compute timeout',async()=>{
 const env={VINCENT_GENERAL_EXEC_CLIENT_ID:'15e99066-240e-4337-9ba3-c3bfdc164ed7',VINCENT_GENERAL_EXEC_CLIENT_SECRET:'fixture-only',VINCENT_GENERAL_EXECUTION_ENABLED:'true',VINCENT_GENERAL_REVIEWED_GPU_ENABLED:'true',VINCENT_GENERAL_REVIEWED_GPU_REGISTRY:JSON.stringify([retryPlan]),VINCENT_GENERAL_REVIEWED_GPU_ADMISSION:'[]',VINCENT_GENERAL_NATIVE_ADMISSION_POLICY:JSON.stringify({schema:'vincent-native-free-a10-submission-v1',workloads:[{workload_id:retryPlan.workload_id,commit:retryPlan.commit,review_digest:retryPlan.review_digest,source_sha256:retryPlan.source_sha256,timeout_seconds:1800}]})};
 let settings=reviewedSettings({...retryPlan,timeout_seconds:900}),duration=0,updates=0;
 const fetcher=async(url,opts)=>{
 const u=new URL(url);if(u.pathname==='/oidc/v1/token')return Response.json({access_token:'fixture-token',token_type:'bearer',expires_in:3600,scope:'jobs'});
 if(u.pathname.endsWith('/jobs/list'))return Response.json({jobs:[{job_id:TIMEOUT_RETRY_JOB,settings:{name:settings.name}}]});
 if(u.pathname.endsWith('/jobs/get'))return Response.json({job_id:TIMEOUT_RETRY_JOB,run_as_user_name:A10_RUNNER,settings});
 if(u.pathname.endsWith('/runs/list'))return Response.json({runs:u.searchParams.has('active_only')?[]:[{run_id:TIMEOUT_RETRY_RUN,job_id:TIMEOUT_RETRY_JOB}]});
 if(u.pathname.endsWith('/runs/get'))return Response.json({run_id:TIMEOUT_RETRY_RUN,job_id:TIMEOUT_RETRY_JOB,run_type:'JOB_RUN',state:{life_cycle_state:'INTERNAL_ERROR',result_state:'TIMEDOUT'},execution_duration:duration,tasks:[{task_key:'vincent',notebook_task:{source:'GIT',notebook_path:retryPlan.notebook_path}}]});
 if(u.pathname.endsWith('/jobs/update')){const b=JSON.parse(opts.body);assert.deepEqual(b,{job_id:TIMEOUT_RETRY_JOB,new_settings:{timeout_seconds:1800,tasks:reviewedSettings(retryPlan).tasks}});settings={...settings,...b.new_settings};updates++;return Response.json({});}
 assert.fail('unexpected mutation '+u.pathname);
 };
 const api=makeGeneralDatabricksTransport(env,{fetcher,freeEnrollment:()=>true,clock:()=>now});
 duration=1;await assert.rejects(api.prepareTimeoutRetry(retryPlan,true));assert.equal(updates,0);
 duration=0;assert.equal((await api.prepareTimeoutRetry(retryPlan,true)).settings.timeout_seconds,1800);assert.equal(updates,1);
});
