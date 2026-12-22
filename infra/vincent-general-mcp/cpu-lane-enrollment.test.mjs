import './node-cloudflare.test-helper.js';
import test from 'node:test';
import assert from 'node:assert/strict';
import {proposeEnrollment,routingClassification,verifyPriorRegistry} from './cpu-lane-enrollment.mjs';
const mk=(lineage,c)=>({lineage,commit:c.repeat(40),source_sha256:c.repeat(64),
 notebook_path:'notebooks/research/cpu_'+lineage,scratch_bytes:3*1024**3,memory_bytes:6*1024**3,
 read_only_parent:true,job_local_scratch:true,persistent_writes:false,threads:4,tasks:1});
const old={schema:1,cap:5,entries:[mk('A','a'),mk('B','b')]};
const evidence=e=>({reviewed:{commit:e.commit,source_sha256:e.source_sha256,notebook_path:e.notebook_path,review_digest:'d'.repeat(64)},entry:e,
 receipt:{commit:e.commit,source_sha256:e.source_sha256,digest:'d'.repeat(64),ci_run:12,reviewed_ci:'success',owner_review_verified:true,source_already_consumed:false},
 audit:{parent_read_only:true,unique_job_scratch:true,no_remote_writes:true,free_only:true,reporting_complete:true,resource_budget_reviewed:true,data_admission_verified:true}});
test('unregistered reviewed source falls back to serial even with five slots',()=>{
 const x=routingClassification(old,evidence(mk('C','c')).reviewed,{serial_active:true});
 assert.deepEqual(x,{route:'serial-cpu',lineage:null,cap:5,hold:'EXISTING_SERIAL_RUN',execution_authorized:false,compute_submitted:false});
});
test('append only, preserves cap and old lineages, classifies new source parallel',async()=>{
 const before=structuredClone(old),e=evidence(mk('D','d'));
 const p=await proposeEnrollment(old,e);
 assert.equal(p.status,'PROPOSED_APPEND_ONLY');assert.deepEqual(old,before);
 assert.deepEqual(p.registry.entries.slice(0,2),old.entries);assert.equal(p.registry.cap,5);
 assert.equal(routingClassification(p.registry,e.reviewed).route,'parallel-cpu');
 assert.equal(routingClassification(p.registry,e.reviewed,{serial_active:true}).hold,'EXISTING_SERIAL_RUN');
 assert.equal(p.execution_authorized,false);assert.equal(p.deployed,false);
 assert.equal(await verifyPriorRegistry(old,p),true);
 assert.equal(await verifyPriorRegistry({...old,entries:[...old.entries,mk('E','e')]},p),false);
 const again=await proposeEnrollment(p.registry,e);assert.equal(again.status,'ALREADY_ENROLLED');
});
test('reject stale source hash, consumed run, missing report or data evidence',async()=>{
 for(const mutation of [
  x=>x.receipt.source_sha256='f'.repeat(64),x=>x.receipt.reviewed_ci='failure',
  x=>x.receipt.source_already_consumed=true,x=>x.audit.reporting_complete=false,
  x=>x.audit.data_admission_verified=false,x=>x.audit.resource_budget_reviewed=false,
  x=>x.entry.persistent_writes=true,x=>x.entry.threads=8]){
   const x=evidence(mk('C','c'));mutation(x);await assert.rejects(proposeEnrollment(old,x));
 }
});
test('never implicitly reassign existing digest, cap, live lease or history',async()=>{
 const x=evidence(mk('A','a'));x.entry.lineage='D';
 await assert.rejects(proposeEnrollment(old,x));
 await assert.rejects(proposeEnrollment({...old,cap:6},evidence(mk('C','c'))));
});
