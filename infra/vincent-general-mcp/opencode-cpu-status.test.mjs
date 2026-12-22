import './node-cloudflare.test-helper.js';
import test from 'node:test';
import assert from 'node:assert/strict';
import {A10_REPO,A10_RUNNER} from './general-native-a10-contract.mjs';
import {digestHex} from './file-admission.mjs';
const {createOpenCPUStatus}=await import('./opencode-cpu-status.mjs');
const {REQUIRED}=await import('./opencode-cpu-admission.mjs');

const now=1700000000,h='a'.repeat(64),commit='b'.repeat(40);
const plan={request:{workload_id:'research-cpu-v1',request_id:h.slice(0,32),timeout_seconds:0,
 parameters:{action:'submit',commit,path:'notebooks/research/cpu_test.py',ci_run:123,digest:h}},
 source_sha256:h,runner:A10_RUNNER,parent_checkpoint:'/Volumes/test/test/frozen/parent',
 parent_manifest_sha256:h,output_checkpoint:'/Volumes/test/test/output/unique',expires:now-1,
 receipts:Object.fromEntries(REQUIRED.map(k=>[k,h]))};
const args={request_id:plan.request.request_id,run_id:4};
const approval=(await digestHex('SHA-256','vincent-research-cpu-v1:'+h)).slice(0,32);

function fixture(){
 const report={schema:'vincent-opencode-cpu-session-v1',validation:'PASS',parent_manifest:h,
  output_checkpoint:plan.output_checkpoint,output_manifest:'f'.repeat(64),protocol:'e'.repeat(64),
  start_step:10,end_step:20};
 const archive={status:'TERMINAL',approval_id:approval,run_id:4};
 const run={run_id:4,run_as_user_name:A10_RUNNER,git_source:{git_url:A10_REPO,git_commit:commit},
  state:{life_cycle_state:'TERMINATED',result_state:'SUCCESS'},tasks:[{run_id:5,task_key:'vincent',
  notebook_task:{notebook_path:'notebooks/research/cpu_test'},state:{result_state:'SUCCESS'}}]};
 const checkpoint={immutable:true,bytes_verified:true,retention_verified:true,optimizer_verified:true};
 const env={VINCENT_OPENCODE_CPU_ENABLED:'true',VINCENT_OPENCODE_CPU_PLAN:JSON.stringify(plan),
  VINCENT_GENERAL_EXECUTION_ENABLED:'true',VINCENT_GENERAL_SOURCE_AUTHORIZATION_MODE:'single-owner-v1',
  VINCENT_GENERAL_AUTHORIZATION_MODE:'owner-standing-v1',
  VINCENT_GENERAL_EXEC_CLIENT_ID:'15e99066-240e-4337-9ba3-c3bfdc164ed7',
  VINCENT_GENERAL_FREE_EDITION_POLICY:JSON.stringify({schema:'vincent-free-edition-enrollment-v1',
   host:'https://dbc-4f65fcb3-c7e8.cloud.databricks.com',workspace_id:'7474647262437809',
   account_id:'2183cafe-3540-4737-ac93-de3eb0d59d2b',edition:'FREE_EDITION',paid_compute:false,
   native_quota:true,authorization:'owner-standing',
   edition_evidence_sha256:'a739d20c8a958cca9b83763e0e11a81fb6b845075ebc635562c0d6192a7f5fcf',
   ownership_evidence_sha256:'7bb0d2a9200b6509e9722883c0542e95d1bc454d3d627b99eb139f835ab1173e'}),
  VINCENT_OPENCODE_CPU_EVIDENCE:{fetch:async request=>{
   const {identity,challenge,run_id,manifest}=await request.json();
   return Response.json({schema:'vincent-opencode-cpu-checkpoint-v1',observed_at:now,
    identity,challenge,run_id,manifest,...checkpoint});
  }},
 };
 const status=createOpenCPUStatus({clock:()=>now,journalFactory:()=>({lookupRun:async()=>archive}),
  apiFactory:()=>({getRun:async()=>run,getOutput:async()=>({metadata:{run_id:5},
   notebook_output:{truncated:false,result:JSON.stringify(report)}})})});
 return {env,status,report,archive,run,checkpoint};
}

test('read-only result remains accessible after admission expiry and requires verified checkpoint custody',async()=>{
 const f=fixture();
 assert.equal((await f.status(f.env,args,false)).status,'DENIED');
 assert.equal((await f.status(f.env,{...args,run_id:123},true)).status,'DENIED');
 assert.equal((await f.status(f.env,args,true)).status,'REVIEW_EXACT_CONTINUATION');
 f.checkpoint.bytes_verified=false;
 assert.equal((await f.status(f.env,args,true)).status,'HOLD_CHECKPOINT_VERIFICATION');
 f.report.validation='FAIL';
 assert.equal((await f.status(f.env,args,true)).status,'HOLD_APPLICATION_RESULT');
 f.archive.status='TRACKING';
 assert.equal((await f.status(f.env,args,true)).status,'HOLD_RECONCILIATION');
 f.run.state.life_cycle_state='RUNNING';
 assert.equal((await f.status(f.env,args,true)).status,'RUNNING');
});
