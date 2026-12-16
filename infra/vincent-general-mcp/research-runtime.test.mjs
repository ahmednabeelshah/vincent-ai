import './node-cloudflare.test-helper.js';
import test from 'node:test';
import assert from 'node:assert/strict';
const {createWorker}=await import('./general-worker.mjs');
const {executeResearch,researchPolicy,validRequest,verifyJob,reconcileResearch,reviewedProfile}=await import('./research-runtime.mjs');
const {reviewedSettings}=await import('./reviewed-gpu-workload-contract.mjs');
const {A10_RUNNER}=await import('./general-native-a10-contract.mjs');
const {makeJournal}=await import('./general-lifecycle-journal.mjs');
const profile={commit:'a'.repeat(40),source_sha256:'b'.repeat(64),accelerator:'GPU_1xA10',timeout_seconds:0,notebook_path:'vincent/other/entry'};
const request={workload_id:'research-v1',timeout_seconds:0,request_id:'c'.repeat(32),
 parameters:{action:'submit',commit:profile.commit,digest:'c'.repeat(64),ci_run:123,path:profile.notebook_path+'.py'}};
const job=()=>({job_id:12,run_as_user_name:A10_RUNNER,settings:reviewedSettings(profile)});
function fixture(){
 let state,assigned=null,starts=0;
 const journal=makeJournal({transaction:f=>f({get:async()=>structuredClone(state),put:async(k,v)=>{state=structuredClone(v)}})});
 const api={findResearch:async()=>assigned,researchUnused:async()=>true,listActiveRuns:async()=>[],
   createResearch:async p=>{assigned=job();return assigned.job_id;},
   startResearch:async (id,p,key)=>{starts++;assert.equal(key.length,64);return 42;},
   getRun:async()=>({run_id:42,job_id:12,state:{life_cycle_state:'RUNNING'},tasks:[{task_key:'vincent',notebook_task:{notebook_path:profile.notebook_path}}]})};
 return {api,journal,ids:[],starts:()=>starts,enabled:()=>true,verify:async()=>profile,
   inspect:async()=>({status:'SCOPED_EVIDENCE_VERIFIED',runner_verified:true,volume_read_write_verified:true,
     general_executor_oauth_verified:true,visible_active_count:0,both_registries_idle:true})};
}
test('different entry and job are created and registered exactly once',async()=>{
 const f=fixture(),go=()=>executeResearch({},request,f);
 assert.equal((await go()).status,'SUBMITTED');
 assert.deepEqual(await f.journal.researchIds(),[42]);
 assert.equal((await go()).status,'HOLD_LEASE');
 assert.equal((await reconcileResearch(f.api,f.journal,[42])).status,'TRACKING');
 f.api.getRun=async()=>({run_id:42,state:{life_cycle_state:'TERMINATED'}});
 assert.equal((await reconcileResearch(f.api,f.journal,[42])).status,'TERMINAL');
 assert.equal((await go()).status,'HOLD_RESERVATION');
 assert.equal(f.starts(),1);
});
test('zero timeout is required on both levels, mutation and schedule rejected',()=>{
 assert.ok(verifyJob(job(),profile));
 for(const change of [s=>s.timeout_seconds=1,s=>s.tasks[0].timeout_seconds=null,s=>s.tasks[0].compute.hardware_accelerator='GPU_1xRTX6000',s=>s.schedule={},s=>s.git_source.git_commit='main',s=>s.tasks[0].max_retries=1]){
  const j=job();change(j.settings);assert.equal(verifyJob(j,profile),false);
 }
 const j=job();delete j.settings.timeout_seconds;delete j.settings.tasks[0].timeout_seconds;assert.ok(verifyJob(j,profile));
 j.run_as_user_name='other';assert.equal(verifyJob(j,profile),false);
});
test('strict envelope rejects injected settings, arbitrary paths and unregistered prior runs',()=>{
 assert.ok(validRequest(request,[]));
 for(const x of [{path:'../a.py'},{path:'a/../b.py'},{ci_run:0},{action:'retry'},{digest:'d'.repeat(64)},{job_id:5},{prior_run_id:4},{host:'x'}])
  assert.equal(validRequest({...request,parameters:{...request.parameters,...x}},[]),false);
 assert.equal(validRequest({...request,timeout_seconds:600},[]),false);
});
test('free enrollment and source integrity cannot be asserted by caller',async()=>{
 assert.equal(researchPolicy({VINCENT_GENERAL_EXECUTION_ENABLED:'true',VINCENT_GENERAL_REVIEWED_GPU_ENABLED:'true',VINCENT_GENERAL_SOURCE_AUTHORIZATION_MODE:'single-owner-v1',VINCENT_GENERAL_AUTHORIZATION_MODE:'owner-standing-v1'}),false);
 await assert.rejects(reviewedProfile({},request.parameters,async()=>assert.fail(),async()=>({files:[{}]})),/source/);
});
test('no reserve or submit on active or unverified inventory, CI failure, or preparation',async()=>{
 for(const patch of [{inspect:async()=>({})},{verify:async()=>{throw Error('CI')}},{enabled:()=>false},{api:{...fixture().api,listActiveRuns:async()=>[{}]}}]){
  const f=Object.assign(fixture(),patch);await executeResearch({},request,f);
  assert.equal((await f.journal.current()).status,'IDLE');assert.equal(f.starts(),0);
 }
 const f=fixture();assert.equal((await executeResearch({},{...request,parameters:{...request.parameters,action:'prepare'}},f)).status,'READY');
 assert.equal((await f.journal.current()).status,'IDLE');
});
test('lost receipt holds lease without resubmission',async()=>{
 const f=fixture();let calls=0;f.api.startResearch=async()=>{calls++;throw Error('network')};
 assert.equal((await executeResearch({},request,f)).status,'HOLD_SUBMISSION');
 assert.equal((await executeResearch({},request,f)).status,'HOLD_LEASE');assert.equal(calls,1);
});
test('connector rejects missing read scope and read-only execution',async()=>{
 const url='https://vincent-general-mcp.shahnabeel9210.workers.dev/mcp';
 const env={MCP_PUBLIC_URL:url,AUTH0_ISSUER:'https://example.auth0.com/',AUTH0_ALLOWED_SUB:'owner',AUTH0_CLIENT_ID:'test'};
 let calls=0;
 const w=createWorker({authenticate:async (h,c,s)=>h==='Bearer read'&&s==='vincent:read',standingFactory:()=>null,
  researchFactory:()=>{calls++;throw Error('unexpected')}});
 const rpc=h=>w.fetch(new Request(url,{method:'POST',headers:{'Content-Type':'application/json',Authorization:h},
  body:JSON.stringify({jsonrpc:'2.0',id:1,method:'tools/call',params:{name:'vincent_general_execute_job',arguments:request}})}),env);
 assert.equal((await rpc('')).status,401);
 assert.equal(JSON.parse((await (await rpc('Bearer read')).json()).result.content[0].text).status,'DENIED');
 assert.equal(calls,0);
});
test('unresolved, quota and stale prior receipts hold before reserve',async()=>{
 for(const proof of [null,{}, {ok:false,reason:'QUOTA_SIGNAL'},{ok:false,reason:'HISTORY_MISMATCH'}]){
  const f=fixture();f.ids=[12];f.api.researchPrior=async()=>proof;
  const result=await executeResearch({},{...request,parameters:{...request.parameters,prior_run_id:12}},f);
  assert.equal(result.status,'HOLD_PRIOR');assert.equal(f.starts(),0);
  assert.equal((await f.journal.current()).status,'IDLE');
 }
});
test('only a user-canceled, terminal A10G attempt with zero execution is eligible for owner recovery',async()=>{
 const {priorEvidence}=await import('./research-runtime.mjs');
 const r={run_id:1,job_id:2,execution_duration:0,state:{life_cycle_state:'TERMINATED',result_state:'CANCELED',state_message:'Canceled by user'},
  tasks:[{task_key:'x',notebook_task:{notebook_path:'/Workspace/Users/test'},execution_duration:0,state:{life_cycle_state:'INTERNAL_ERROR',result_state:'CANCELED',state_message:'gpu-quota-denied'},compute:{hardware_accelerator:'GPU_1xA10'}}]};
 const saved={job_id:2,settings:{tasks:[structuredClone(r.tasks[0])]}};
 assert.ok(priorEvidence(r,[r],saved).ok);
 const omitted=structuredClone(r);delete omitted.tasks[0].compute;
 assert.ok(priorEvidence(omitted,[r],saved).ok);
 assert.equal(priorEvidence(omitted,[r],{...saved,job_id:9}).ok,false);
 assert.equal(priorEvidence(omitted,[r]).ok,false);
 assert.equal(priorEvidence(r,[r]).provider_capacity_verified,false);
 for(const change of [x=>x.execution_duration=1,x=>x.tasks[0].execution_duration=1,x=>x.state.result_state='FAILED',
  x=>x.tasks[0].compute={hardware_accelerator:'GPU_1xRTX6000'},x=>x.state.state_message='billing',x=>x.state.life_cycle_state='RUNNING']){
  const b=structuredClone(r);change(b);assert.equal(priorEvidence(b,[r],saved).ok,false);
 }
 assert.equal(priorEvidence(r,[]).ok,false);
});
test('quota recovery requires exactly one failed Git task and complete zero-execution evidence',async()=>{
 const {quotaFailureEvidence}=await import('./research-runtime.mjs');
 const j=job();
 const prior={run_id:42,job_id:12,run_type:'JOB_RUN',state:{life_cycle_state:'INTERNAL_ERROR',result_state:'FAILED'},
  execution_duration:0,tasks:[{...j.settings.tasks[0],execution_duration:0,
  state:{life_cycle_state:'INTERNAL_ERROR',result_state:'FAILED',state_message:'gpu-quota-denied'}}]};
 const check=(x,h={runs:[x]})=>quotaFailureEvidence(x,h,j).ok;
 assert.equal(check(prior),true);
 for(const change of [x=>x.execution_duration=1,x=>x.tasks[0].execution_duration=1,
  x=>x.tasks[0].state.state_message='other',x=>x.state.result_state='SUCCESS',
  x=>x.tasks[0].notebook_task.source='WORKSPACE',x=>x.git_source={git_commit:'bad'},
  x=>x.tasks[0].compute.hardware_accelerator='other',x=>x.job_id=8]){
  const p=structuredClone(prior);change(p);assert.equal(check(p),false);
 }
 assert.equal(check(prior,{runs:[prior,prior]}),false);
 assert.equal(check(prior,{runs:[prior],next_page_token:'another'}),false);
});
test('explicit recovery reuses only the exact original job and cannot run twice',async()=>{
 const f=fixture();
 const retry={...request,parameters:{...request.parameters,prior_run_id:42,action:'submit_retry'}};
 f.ids=[42];
 assert.equal((await executeResearch({},retry,f)).status,'HOLD_ORIGINAL_RECEIPT');
 assert.equal((await executeResearch({},request,f)).run_id,42);
 const read=f.api.getRun;
 f.api.getRun=async id=>({...await read(),run_id:id,state:{life_cycle_state:'INTERNAL_ERROR'}});
 await reconcileResearch(f.api,f.journal,[42]);
 f.api.researchPrior=async(id,recover)=>({ok:recover,run_id:id,job_id:12});
 f.api.researchUnused=async()=>false;
 f.api.createResearch=async()=>assert.fail('must reuse the original job');
 const find=f.api.findResearch;
 f.api.findResearch=async()=>null;
 assert.equal((await executeResearch({},retry,f)).status,'HOLD_JOB_IDENTITY');
 f.api.findResearch=find;
 let starts=0;
 f.api.startResearch=async(jobId,p,key,prior)=>{assert.equal(jobId,12);assert.equal(prior,42);starts++;return 43};
 assert.equal((await executeResearch({},retry,f)).run_id,43);
 await reconcileResearch(f.api,f.journal,[42,43]);
 assert.equal((await executeResearch({},retry,f)).status,'HOLD_RESERVATION');
 assert.equal(starts,1);
});

test('legacy client 600 maps only reviewed research to provider zero',async()=>{
 const {normalizeResearchEnvelope}=await import('./research-runtime.mjs');
 const legacy={...request,timeout_seconds:600};
 assert.equal(normalizeResearchEnvelope(legacy).timeout_seconds,0);
 assert.equal(normalizeResearchEnvelope({...legacy,workload_id:'other'}).timeout_seconds,600);
 assert.equal(normalizeResearchEnvelope({...legacy,timeout_seconds:601}).timeout_seconds,601);
 const f=fixture();
 const ready=await executeResearch({},normalizeResearchEnvelope({...legacy,parameters:{...legacy.parameters,action:'prepare'}}),f);
 assert.equal(ready.status,'READY');assert.equal(ready.job_timeout_seconds,0);
 assert.equal(ready.task_timeout_seconds,0);assert.equal(f.starts(),0);
});
test('fresh cancellation recovery requires complete terminal history, exact source and zero execution',async()=>{
 const {ownerCancellationEvidence}=await import('./research-runtime.mjs');
 const j=job();
 const r={run_id:43,job_id:12,run_type:'JOB_RUN',execution_duration:0,
  state:{life_cycle_state:'TERMINATED',result_state:'CANCELED',state_message:'Canceled by user'},
  tasks:[{...j.settings.tasks[0],execution_duration:0,state:{life_cycle_state:'INTERNAL_ERROR',result_state:'CANCELED'}}]};
 const prev={run_id:42,job_id:12,state:{life_cycle_state:'TERMINATED',result_state:'FAILED'}};
 assert.equal(ownerCancellationEvidence(r,{runs:[r,prev]},j).ok,true);
 assert.equal(ownerCancellationEvidence(r,{runs:[r,prev]},j).preceding_run_id,42);
 for(const history of [{runs:[r,prev],next_page_token:'x'},{runs:[r,r]},
  {runs:[r,{...prev,state:{life_cycle_state:'RUNNING'}}]},{runs:[r,{...prev,state:{life_cycle_state:'TERMINATED',result_state:'SUCCESS'}}]}])
  assert.equal(ownerCancellationEvidence(r,history,j).ok,false);
 const changed=structuredClone(r);changed.tasks[0].execution_duration=1;
 assert.equal(ownerCancellationEvidence(changed,{runs:[changed,prev]},j).ok,false);
});
test('owner can prepare another exact cancellation recovery after an earlier recovery, without auto submit',async()=>{
 const f=fixture();
 assert.equal((await executeResearch({},request,f)).run_id,42);
 const read=f.api.getRun;
 f.api.getRun=async id=>({...await read(),run_id:id,state:{life_cycle_state:'TERMINATED'}});
 await reconcileResearch(f.api,f.journal,[42]);f.ids=[42];
 f.api.researchPrior=async id=>({ok:true,run_id:id,job_id:12});
 f.api.researchUnused=async()=>false;
 f.api.startResearch=async()=>43;
 const retry={...request,parameters:{...request.parameters,prior_run_id:42,action:'submit_retry'}};
 assert.equal((await executeResearch({},retry,f)).run_id,43);
 await reconcileResearch(f.api,f.journal,[42,43]);f.ids=[42,43];
 f.api.researchPrior=async id=>({ok:true,run_id:id,job_id:12,preceding_run_id:42});
 const fresh={...request,parameters:{...request.parameters,prior_run_id:43,action:'prepare_retry'}};
 assert.equal((await executeResearch({},fresh,f)).status,'READY');
 assert.equal((await f.journal.current()).status,'IDLE');
 f.api.researchPrior=async id=>({ok:true,run_id:id,job_id:12,preceding_run_id:999});
 assert.equal((await executeResearch({},fresh,f)).status,'HOLD_ORIGINAL_RECEIPT');
});

test('new-job mode creates a distinct job for same reviewed research after terminal cancellation',async()=>{
 const f=fixture();
 assert.equal((await executeResearch({},request,f)).run_id,42);
 const read=f.api.getRun;
 f.api.getRun=async id=>({...await read(),run_id:id,state:{life_cycle_state:'TERMINATED'}});
 await reconcileResearch(f.api,f.journal,[42]);f.ids=[42];
 const old=job(),oldName=old.settings.name;
 const freshProfile={...profile,replacement_run_id:42};
 const freshJob={...job(),job_id:13,settings:reviewedSettings(freshProfile)};
 let created=false,started=0;
 f.api.researchPrior=async id=>({ok:true,run_id:id,job_id:12,job_name:oldName});
 f.api.findResearch=async name=>name===oldName?old:created&&name===freshJob.settings.name?freshJob:null;
 f.api.researchUnused=async id=>id===13;
 f.api.createResearch=async p=>{assert.equal(p.replacement_run_id,42);created=true;return 13};
 f.api.startResearch=async (id,p,key,prior)=>{assert.equal(id,13);assert.equal(prior,42);started++;return 43};
 const q={...request,parameters:{...request.parameters,prior_run_id:42,action:'prepare_new'}};
 const prepared=await executeResearch({},q,f);
 assert.equal(prepared.status,'READY');assert.equal(prepared.existing_job_id,null);assert.equal(prepared.retired_job_id,12);assert.equal(created,false);
 f.api.getRun=async id=>({...await read(),run_id:id,job_id:13,state:{life_cycle_state:'RUNNING'}});
 const out=await executeResearch({},{...q,parameters:{...q.parameters,action:'submit_new'}},f);
 assert.equal(out.status,'SUBMITTED');assert.equal(out.job_id,13);assert.equal(started,1);
 assert.equal((await executeResearch({},{...q,parameters:{...q.parameters,action:'submit_retry'}},f)).status,'HOLD_LEASE');
});
