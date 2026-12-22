import './node-cloudflare.test-helper.js';
import test from 'node:test';
import assert from 'node:assert/strict';
const {createOpenCPUAdmission,parseOpenCPUPlan,evidenceOK,REQUIRED}=await import('./opencode-cpu-admission.mjs');
import {A10_RUNNER} from './general-native-a10-contract.mjs';
const {cpuSettings}=await import('./cpu-research-runtime.mjs');
import {digestHex} from './file-admission.mjs';
const now=1700000000, h='a'.repeat(64), commit='b'.repeat(40);
const request={workload_id:'research-cpu-v1',request_id:h.slice(0,32),timeout_seconds:0,parameters:{action:'submit',commit,path:'notebooks/research/cpu_test.py',ci_run:123,digest:h}};
const p={request,source_sha256:h,runner:A10_RUNNER,parent_checkpoint:'/Volumes/test/test/frozen/parent',parent_manifest_sha256:h,output_checkpoint:'/Volumes/test/test/isolated/output',expires:now+3600,receipts:Object.fromEntries(REQUIRED.map(k=>[k,h]))};
const env={VINCENT_OPENCODE_CPU_ENABLED:'true',VINCENT_OPENCODE_CPU_PLAN:JSON.stringify(p),VINCENT_GENERAL_EXECUTION_ENABLED:'true',VINCENT_GENERAL_SOURCE_AUTHORIZATION_MODE:'single-owner-v1',VINCENT_GENERAL_AUTHORIZATION_MODE:'owner-standing-v1',VINCENT_GENERAL_EXEC_CLIENT_ID:'15e99066-240e-4337-9ba3-c3bfdc164ed7',VINCENT_GENERAL_FREE_EDITION_POLICY:JSON.stringify({schema:'vincent-free-edition-enrollment-v1',host:'https://dbc-4f65fcb3-c7e8.cloud.databricks.com',workspace_id:'7474647262437809',account_id:'2183cafe-3540-4737-ac93-de3eb0d59d2b',edition:'FREE_EDITION',paid_compute:false,native_quota:true,authorization:'owner-standing',edition_evidence_sha256:'a739d20c8a958cca9b83763e0e11a81fb6b845075ebc635562c0d6192a7f5fcf',ownership_evidence_sha256:'7bb0d2a9200b6509e9722883c0542e95d1bc454d3d627b99eb139f835ab1173e'})};
const args={action:'submit',request_id:request.request_id};
const approval=(await digestHex('SHA-256','vincent-research-cpu-v1:'+h)).slice(0,32);
const proof=phase=>({observed_at:now,plan_digest:h,source_sha256:h,runner:A10_RUNNER,receipts:p.receipts,complete_inventory:true,active_count:0,other_unresolved_submission:false,unresolved_cancellation:false,all_launch_paths_coordinated:true,lease:phase==='admit'?'IDLE':phase==='start'?'OWN_UNCERTAIN':'OWN_RESERVATION',lease_approval_id:phase==='admit'?null:approval,free_only:true,paid_fallback:false,quota_verified:true,quota_sufficient:true,parent_checkpoint:p.parent_checkpoint,parent_manifest_sha256:h,parent_read_verified:true,parent_write_denied:true,output_checkpoint:p.output_checkpoint,output_write_verified:true,output_empty:true,atomic_checkpoints_verified:true});
test('disabled, missing verifier, bad request or no authorization never routes',async()=>{
 let count=0;const g=createOpenCPUAdmission({clock:()=>now,runtimeFactory:()=>{count++;throw Error()},observe:async()=>proof('admit')});
 assert.equal(parseOpenCPUPlan({...env,VINCENT_OPENCODE_CPU_ENABLED:'false'},now),null);
 assert.equal((await g.call(env,args,false)).status,'DENIED');
 assert.equal((await g.call(env,{...args,commit},true)).status,'DENIED');
 assert.equal((await g.call(env,{...args,request_id:'x'},true)).status,'HOLD_OPENCODE_CONFIGURATION');
 assert.equal((await createOpenCPUAdmission({clock:()=>now,runtimeFactory:()=>{count++}}).call(env,args,true)).status,'HOLD_OPENCODE_CONFIGURATION');
 assert.equal(count,0);
});
test('all six receipts and all runtime safety checks are mandatory',()=>{
 assert.ok(parseOpenCPUPlan(env,now));assert.ok(evidenceOK(proof('admit'),p,'admit',now));
 for(const k of REQUIRED){const r={...p.receipts};delete r[k];assert.equal(parseOpenCPUPlan({...env,VINCENT_OPENCODE_CPU_PLAN:JSON.stringify({...p,receipts:r})},now),null);}
 for(const k of ['complete_inventory','all_launch_paths_coordinated','free_only','quota_verified','quota_sufficient','parent_read_verified','parent_write_denied','output_write_verified','output_empty','atomic_checkpoints_verified'])assert.equal(evidenceOK({...proof('admit'),[k]:false},p,'admit',now),false,k);
 for(const [k,v] of [['active_count',1],['lease','BUSY'],['other_unresolved_submission',true],['unresolved_cancellation',true],['paid_fallback',true],['observed_at',now-31],['source_sha256','wrong'],['parent_manifest_sha256','wrong']])assert.equal(evidenceOK({...proof('admit'),[k]:v},p,'admit',now),false,k);
 assert.equal(evidenceOK({...proof('start'),lease_approval_id:'other'},p,'start',now,approval),false);
});
function fixture(change=()=>({})){
 let mutations=[],job=null,state='IDLE';
 const profile={commit,notebook_path:request.parameters.path.slice(0,-3),review_digest:h,source_sha256:h,accelerator:'CPU',timeout_seconds:0};
 const runtime={verify:async()=>profile,inspect:async()=>({status:'SCOPED_EVIDENCE_VERIFIED',runner_verified:true,volume_read_write_verified:true,general_executor_oauth_verified:true,visible_active_count:0,both_registries_idle:true}),journal:{current:async()=>({status:state}),reserve:async()=>{mutations.push('reserve');state='RESERVED';return {status:'RESERVED'}},markSubmissionUncertain:async()=>{mutations.push('mark');state='UNCERTAIN';return {status:'RECONCILE_SUBMISSION'}},registerObservedRun:async()=>{mutations.push('register');return {status:'TRACKING'}}},api:{findCPUResearch:async()=>job,researchUnused:async()=>true,listActiveRuns:async()=>[],createCPUResearch:async()=>{mutations.push('create');job={job_id:1,run_as_user_name:A10_RUNNER,settings:cpuSettings(profile)};return 1},startCPUResearch:async()=>{mutations.push('start');return 2},getRun:async()=>({run_id:2,job_id:1,tasks:[{task_key:'vincent',notebook_task:{notebook_path:profile.notebook_path}}]})}};
 const gate=createOpenCPUAdmission({clock:()=>now,runtimeFactory:()=>runtime,observe:async(_e,_p,phase)=>({...proof(phase),...change(phase,state)})});
 return {gate,mutations};
}
test('active inventory blocks before mutation; prepare is read only',async()=>{
 let f=fixture(()=>({active_count:1}));assert.equal((await f.gate.call(env,args,true)).status,'HOLD_OPENCODE_EVIDENCE');assert.deepEqual(f.mutations,[]);
 f=fixture();assert.equal((await f.gate.call(env,{...args,action:'prepare'},true)).status,'READY');assert.deepEqual(f.mutations,[]);
});
test('simulated valid path uses shared reservation; quota loss prevents start',async()=>{
 let f=fixture();assert.equal((await f.gate.call(env,args,true)).status,'SUBMITTED');assert.deepEqual(f.mutations,['reserve','create','mark','start','register']);
 f=fixture(phase=>phase==='start'?{quota_sufficient:false}:{});assert.equal((await f.gate.call(env,args,true)).status,'HOLD_SUBMISSION');assert.deepEqual(f.mutations,['reserve','create','mark']);
});
