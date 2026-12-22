import './node-cloudflare.test-helper.js';
import test from 'node:test';
import assert from 'node:assert/strict';
const {createOpenCPUEvidence,evidencePlanIdentity}=await import('./opencode-cpu-evidence.mjs');
const {evidenceOK}=await import('./opencode-cpu-admission.mjs');
import {digestHex} from './file-admission.mjs';

const now=1797959000;
const sort=x=>Array.isArray(x)?x.map(sort):x&&typeof x==='object'
 ?Object.fromEntries(Object.keys(x).sort().map(k=>[k,sort(x[k])])):x;

async function fixture(){
 const p={source_sha256:'1'.repeat(64),runner:'runner',expires:now+60,
  parent_checkpoint:'/Volumes/c/s/parent/fixed',parent_manifest_sha256:'2'.repeat(64),
  output_checkpoint:'/Volumes/c/s/output/candidate',
  request:{parameters:{commit:'a'.repeat(40),digest:'b'.repeat(64),ci_run:123,path:'notebooks/research/cpu_fixture.py'}},
  receipts:{}};
 const identity=await evidencePlanIdentity(p);
 const coordinator='vincent-secondary';
 const acl={runner:p.runner,parent_checkpoint:p.parent_checkpoint,parent_manifest_sha256:p.parent_manifest_sha256,
  output_checkpoint:p.output_checkpoint,parent_read_verified:true,parent_write_denied:true,
  output_write_verified:true,atomic_checkpoints_verified:true};
 const claims={
  reviewed:{owner_approval_id:'c'.repeat(32),commit:p.request.parameters.commit,source_sha256:p.source_sha256,
   review_digest:p.request.parameters.digest},
  cpu_tests_passed:{ci_run:123,commit:p.request.parameters.commit,workflow:'.github/workflows/vincent-reviewed-research.yml',conclusion:'success'},
  runner_acl_verified:acl,
  free_compute_verified:{workspace:'secondary',edition:'free',accelerator:'CPU',paid_fallback:false,quota_source:'fixture'},
  legacy_launches_retired:{workspace:'secondary',coordinator,all_launch_paths_coordinated:true,path_inventory_revision:'fixture'},
  inventory_scope_attested:{workspace:'secondary',coordinator,includes_jobs:true,includes_interactive:true,includes_external_launchers:true},
 };
 const receipts={};
 for(const [kind,claim] of Object.entries(claims)){
  const receipt={kind,plan:identity,issued:now-1,expires:now+60,proof:'fixture-'+kind,claims:claim};
  receipts[kind]=receipt;
  p.receipts[kind]=await digestHex('SHA-256',JSON.stringify(sort(receipt)));
 }
 const live={workspace:'secondary',runner:p.runner,free_only:true,paid_fallback:false,quota_source:'fixture',quota_sufficient:true,
  complete_inventory:true,active_count:0,other_unresolved_submission:false,unresolved_cancellation:false,
  path_inventory_revision:'fixture',parent_manifest_sha256:p.parent_manifest_sha256,checkpoint_acl_current:true,output_empty:true};
 const approval=await digestHex('SHA-256','vincent-research-cpu-v1:'+p.source_sha256);
 const config={local:{status:'IDLE'},shared:{status:'NONE'},group:{status:'NO_CPU_GROUP'},runs:[],proof:{}};
 const env={VINCENT_OPENCODE_CPU_EVIDENCE:{fetch:async request=>{
  const {phase,challenge}=await request.json();
  return Response.json({schema:'vincent-opencode-cpu-evidence-v1',phase,challenge,identity,
   observed_at:now,receipts,live,...config.proof});
 }}};
 const observe=createOpenCPUEvidence({
  apiFactory:()=>({listActiveRuns:async()=>config.runs}),
  leaseFactory:()=>({local:async()=>config.local,shared:async()=>config.shared,group:async()=>config.group}),
  verify:async()=>({source_sha256:p.source_sha256,commit:p.request.parameters.commit,
   review_digest:p.request.parameters.digest,notebook_path:p.request.parameters.path.slice(0,-3)}),
  clock:()=>now,
 });
 return {observe,env,p,config,receipts,live,approval};
}

test('fresh independent receipts and dual journal proof are required for each admission phase',async()=>{
 const f=await fixture(),id=f.approval.slice(0,32);
 assert.equal(await f.observe({},f.p,'admit'),null);
 assert.ok(evidenceOK(await f.observe(f.env,f.p,'admit'),f.p,'admit',now));
 assert.equal(await f.observe(f.env,f.p,'reserved'),null);
 const owner={status:'RESERVED',approval_id:id,approval_sha256:f.approval};
 f.config.local=owner;
 f.config.shared={...owner};
 assert.ok(evidenceOK(await f.observe(f.env,f.p,'reserved'),f.p,'reserved',now,id));
 f.config.local.status='SUBMISSION_UNCERTAIN';
 assert.equal(await f.observe(f.env,f.p,'start'),null);
 f.config.shared.status='SUBMISSION_UNCERTAIN';
 assert.ok(evidenceOK(await f.observe(f.env,f.p,'start'),f.p,'start',now,id));
 f.config.group={status:'CPU_GROUP'};
 assert.equal(await f.observe(f.env,f.p,'start'),null);
});

test('receipt tamper, replay, quota loss, active inventory and caller plan changes hold',async()=>{
 for(const mutate of [
  f=>{f.receipts.reviewed.proof='forged';},
  f=>{f.config.proof={challenge:'replayed'};},
  f=>{f.config.proof={observed_at:now-31};},
  f=>{f.live.quota_sufficient=false;},
  f=>{f.live.checkpoint_acl_current=false;},
  f=>{f.config.runs=[{run_id:9,state:'RUNNING'}];},
  f=>{f.p.output_checkpoint='/Volumes/c/s/other/new';},
 ]){
  const f=await fixture();
  mutate(f);
  assert.equal(await f.observe(f.env,f.p,'admit'),null);
 }
});
