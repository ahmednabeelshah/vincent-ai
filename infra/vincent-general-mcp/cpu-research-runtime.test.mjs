import './node-cloudflare.test-helper.js';
import test from 'node:test';
import assert from 'node:assert/strict';
const {cpuResearchPolicy,validCPURequest,cpuSettings,verifyCPUJob,executeCPUResearch}=await import('./cpu-research-runtime.mjs');
const {makeJournal}=await import('./general-lifecycle-journal.mjs');
const {A10_RUNNER}=await import('./general-native-a10-contract.mjs');
const profile={commit:'a'.repeat(40),source_sha256:'b'.repeat(64),review_digest:'c'.repeat(64),accelerator:'CPU',timeout_seconds:0,notebook_path:'notebooks/research/cpu_example'};
const req={workload_id:'research-cpu-v1',timeout_seconds:600,request_id:'c'.repeat(32),parameters:{action:'submit',commit:profile.commit,digest:profile.review_digest,ci_run:123,path:profile.notebook_path+'.py'}};
const job=()=>({job_id:12,run_as_user_name:A10_RUNNER,settings:cpuSettings(profile)});
function fixture(){
 let state,assigned=null,starts=0,creates=0;
 const journal=makeJournal({transaction:f=>f({get:async()=>structuredClone(state),put:async(k,v)=>{state=structuredClone(v)}})});
 const api={findCPUResearch:async()=>assigned,researchUnused:async()=>true,listActiveRuns:async()=>[],
 createCPUResearch:async()=>{creates++;assigned=job();return 12;},
 startCPUResearch:async(id,p,key)=>{starts++;assert.equal(p.accelerator,'CPU');assert.equal(key.length,64);return 42;},
 getRun:async()=>({run_id:42,job_id:12,state:{life_cycle_state:'RUNNING'},tasks:[{run_id:43,task_key:'vincent',notebook_task:{notebook_path:profile.notebook_path}}]})};
 return {api,journal,enabled:()=>true,verify:async()=>({...profile,accelerator:'GPU_1xA10'}),
 inspect:async()=>({status:'SCOPED_EVIDENCE_VERIFIED',runner_verified:true,volume_read_write_verified:true,general_executor_oauth_verified:true,visible_active_count:0,both_registries_idle:true}),
 starts:()=>starts,creates:()=>creates};
}
test('CPU admission rejects unsafe paths, caller settings and GPU workload',()=>{
 assert.equal(cpuResearchPolicy({}),false);assert.ok(validCPURequest(req));
 for(const patch of [{path:'notebooks/research/v9b_gpu.py'},{path:'notebooks/research/cpu_../bad.py'},{accelerator:'GPU_1xA10'},{action:'submit_retry'},{job_id:12},{ci_run:0}]){
  assert.equal(validCPURequest({...req,parameters:{...req.parameters,...patch}}),false);
 }
 assert.equal(validCPURequest({...req,workload_id:'research-v1'}),false);
});
test('exact CPU settings omit compute and clusters, reject GPU or changed settings',()=>{
 assert.ok(verifyCPUJob(job(),profile));assert.equal(job().settings.tasks[0].compute,undefined);
 for(const change of [s=>s.tasks[0].compute={hardware_accelerator:'GPU_1xA10'},s=>s.tasks[0].new_cluster={},s=>s.schedule={},s=>s.tasks[0].max_retries=1,s=>s.environments[0].spec.environment_version='5',s=>s.timeout_seconds=1]){
  const j=job();change(j.settings);assert.equal(verifyCPUJob(j,profile),false);
 }
 const j=job();delete j.settings.timeout_seconds;delete j.settings.tasks[0].timeout_seconds;assert.ok(verifyCPUJob(j,profile));
});
test('prepare read-only; submit creates independent CPU job and prevents duplicate',async()=>{
 const f=fixture();
 assert.equal((await executeCPUResearch({},{...req,parameters:{...req.parameters,action:'prepare'}},f)).status,'READY');
 assert.equal(f.creates(),0);assert.equal(f.starts(),0);
 const result=await executeCPUResearch({},req,f);
 assert.equal(result.status,'SUBMITTED');assert.equal(result.job_id,12);assert.equal(result.task_run_id,43);
 assert.deepEqual(await f.journal.researchIds(),[42]);
 assert.equal((await executeCPUResearch({},req,f)).status,'HOLD_LEASE');assert.equal(f.starts(),1);
});
test('failed review or readiness never launches; ambiguous receipt holds lease',async()=>{
 for(const patch of [{verify:async()=>{throw Error('CI')}},{inspect:async()=>({})},{enabled:()=>false}]){
  const f=Object.assign(fixture(),patch);await executeCPUResearch({},req,f);assert.equal(f.creates(),0);assert.equal(f.starts(),0);
 }
 const f=fixture();f.api.startCPUResearch=async()=>{throw Error('network')};
 assert.equal((await executeCPUResearch({},req,f)).status,'HOLD_SUBMISSION');
 assert.equal((await executeCPUResearch({},req,f)).status,'HOLD_LEASE');
});

test('CPU failures expose only bounded categories, never raw upstream errors',async()=>{
 const {summarizeCPUFailure}=await import('./general-owner-monitor.mjs');
 const t={notebook_task:{notebook_path:'notebooks/research/cpu_example'}};
 const r=summarizeCPUFailure({error:"ModuleNotFoundError: No module named 'torch' private-secret"},t);
 assert.deepEqual(r,{category:'DEPENDENCY_OR_IMPORT',error_class:'ModuleNotFoundError',missing_module:'torch'});
 assert.equal(summarizeCPUFailure({error:'StopIteration'},t).category,'SOURCE_ROOT_NOT_FOUND');
 assert.equal(summarizeCPUFailure({error:'PermissionError: permission denied'},t).category,'ACCESS_DENIED');
 assert.equal(summarizeCPUFailure({error:'FileNotFoundError: native_sampled_recovery_v9b'},t).category,'PRIVATE_ARTIFACT_NOT_FOUND');
 assert.equal(summarizeCPUFailure({error:'RuntimeError: anything'}, {...t,compute:{hardware_accelerator:'GPU_1xA10'}}),null);
 assert.equal(summarizeCPUFailure({error:'private-secret'},{notebook_task:{notebook_path:'notebooks/research/gpu_example'}}),null);
});
