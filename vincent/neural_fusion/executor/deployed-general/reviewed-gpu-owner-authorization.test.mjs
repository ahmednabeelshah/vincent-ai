import test from 'node:test';
import assert from 'node:assert/strict';
import {sourceAuthorization,verifyReviewedSource} from './reviewed-gpu-source-review.mjs';
import {digestHex} from './file-admission.mjs';
const p={workload_id:'context-pilot',commit:'a'.repeat(40),source_sha256:'b'.repeat(64),review_digest:'c'.repeat(64),ci_run:123,approved:true,paid_compute:false,accelerator:'GPU_1xA10',persistent_storage:false,timeout_seconds:900,notebook_path:'research/pilot'};
const env={VINCENT_GENERAL_SOURCE_AUTHORIZATION_MODE:'single-owner-v1'};
const common={workload_id:p.workload_id,commit:p.commit,entry:'research/pilot.py',dependencies:[],review_digest:p.review_digest,ci_run:p.ci_run};
const owner={owner:'ahmednabeelshah',owner_id:'264768073',workload_id:p.workload_id,commit:p.commit,review_digest:p.review_digest,source_sha256:p.source_sha256,ci_run:p.ci_run,timeout_seconds:p.timeout_seconds};
const record={...common,owner_authorization:owner};
test('owner authorization requires explicit protected mode; independent records remain supported',()=>{
 assert.equal(sourceAuthorization(env,p,record),'SINGLE_OWNER_AUTHORIZATION');
 assert.equal(sourceAuthorization({},p,record),null);
 assert.equal(sourceAuthorization({},p,{...common,independent_review_verified:true}),'INDEPENDENT_REVIEW');
 assert.equal(sourceAuthorization(env,p,{...record,independent_review_verified:true}),null);
});
test('owner authorization rejects mismatched identity, source, CI, timeout and restricted workloads',()=>{
 for(const [k,v] of Object.entries({owner:'other',owner_id:'0',workload_id:'other',commit:'d'.repeat(40),review_digest:'e'.repeat(64),source_sha256:'f'.repeat(64),ci_run:999,timeout_seconds:901}))
  assert.equal(sourceAuthorization(env,p,{...record,owner_authorization:{...owner,[k]:v}}),null);
 for(const patch of [{approved:false},{paid_compute:true},{accelerator:'GPU_1xRTX6000'},{persistent_storage:true},{timeout_seconds:901}])
  assert.equal(sourceAuthorization(env,{...p,...patch},record),null);
});
test('owner authorization still requires exact immutable bundle and successful pinned CI',async()=>{
 const files=[{repository:'ahmednabeelshah/vincent-ai',commit:p.commit,path:common.entry,kind:'python',sha256:p.source_sha256}];
 const digest=await digestHex('SHA-256',JSON.stringify(files));
 const plan={...p,review_digest:digest};
 const row={...record,review_digest:digest,owner_authorization:{...owner,review_digest:digest}};
 const e={...env,VINCENT_GENERAL_REVIEWED_GPU_SOURCE_REVIEWS:JSON.stringify([row]),VINCENT_GITHUB_READ_TOKEN:''};
 const ci={id:p.ci_run,head_sha:p.commit,status:'completed',conclusion:'success',repository:{full_name:'ahmednabeelshah/vincent-ai'}};
 const deps={review:async()=>({files,digest}),readSource:()=>async()=>{},fetcher:async()=>Response.json(ci)};
 assert.equal(await verifyReviewedSource(e,plan,deps),true);
 assert.equal(await verifyReviewedSource(e,plan,{...deps,fetcher:async()=>Response.json({...ci,conclusion:'failure'})}),false);
 assert.equal(await verifyReviewedSource(e,plan,{...deps,review:async()=>({files,digest:'f'.repeat(64)})}),false);
});


// Production wiring must adapt the verified policy object (or null) to the strict boolean contract.
test('production reviewed factory wires explicit boolean enrollment into runtime and transport',async()=>{
 const {readFile}=await import('node:fs/promises');
 const source=await readFile(new URL('./general-production-entry.mjs',import.meta.url),'utf8');
 assert.match(source,/const reviewedFreeEnrollment=env=>freeEditionEnrollment\(env\)!==null;/);
 assert.equal((source.match(/freeEnrollment:reviewedFreeEnrollment/g)||[]).length,2);
});
