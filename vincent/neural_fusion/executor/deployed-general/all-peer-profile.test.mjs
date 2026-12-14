import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {nativeProfile,A10_RUNNER} from './general-native-a10-contract.mjs';
const review=JSON.parse(readFileSync(new URL('../ALL_PEER_REVIEW_RECEIPT.json',import.meta.url),'utf8'));
const p=nativeProfile('allpeer');
test('immutable all-peer profile and review identity',()=>{
 assert.equal(p.commit,review.commit);
 assert.equal(p.bundle,review.digest);
 assert.equal(createHash('sha256').update(JSON.stringify(review.files)).digest('hex'),p.bundle);
 assert.equal(p.timeout,1800);
 assert.equal(p.accelerator,'GPU_1xA10');
 assert.equal(review.ci_conclusion,'success');
 assert.equal(review.cpu_run_id,49184897485);
 assert.equal(review.files.length,10);
 assert.throws(()=>nativeProfile('arbitrary'));
});
test('exact job settings and negative tests',()=>{
 const valid={job_id:1,run_as_user_name:A10_RUNNER,settings:p.settings()};
 assert.equal(p.jobOK(valid),true);
 for(const edit of [j=>j.settings.git_source.git_commit='a'.repeat(40),j=>j.settings.tasks[0].compute.hardware_accelerator='GPU_1xRTX6000',j=>j.settings.tasks[0].notebook_task.notebook_path='notebooks/other',j=>j.settings.tasks[0].notebook_task.base_parameters={override:'x'},j=>j.settings.timeout_seconds=7200,j=>j.settings.schedule={},j=>j.run_as_user_name='other',j=>j.settings.tasks[0].max_retries=2,j=>j.settings.queue.enabled=true]){
  const j=structuredClone(valid);edit(j);assert.equal(p.jobOK(j),false);
 }
});
test('prior fixed profiles unchanged',()=>{
 assert.equal(nativeProfile('composition').commit,'d1745717811febdcc1762373dce6679b89a12f8b');
 assert.equal(nativeProfile('structured').commit,'abe6e8d409b04f37c2d8ac66b9a58b8921d0ebc4');
 assert.equal(nativeProfile('stage').accelerator,null);
 assert.notEqual(nativeProfile('composition').request,p.request);
});

test('corrected all-peer V2 is separately pinned; historical V1 retained',()=>{
 const v2=nativeProfile('allpeer2');
 const r=JSON.parse(readFileSync(new URL('../ALL_PEER_RETRY_REVIEW_RECEIPT.json',import.meta.url),'utf8'));
 assert.equal(v2.commit,r.commit);
 assert.equal(v2.bundle,r.digest);
 assert.equal(createHash('sha256').update(JSON.stringify(r.files)).digest('hex'),v2.bundle);
 assert.equal(r.failed_run_id,785693913359816);
 assert.notEqual(v2.request,p.request);
 assert.notEqual(v2.name,p.name);
 assert.equal(v2.timeout,1800);
 const j={job_id:2,run_as_user_name:A10_RUNNER,settings:v2.settings()};
 assert.equal(v2.jobOK(j),true);
 assert.equal(p.jobOK(j),false);
 assert.equal(v2.jobOK({job_id:1,run_as_user_name:A10_RUNNER,settings:p.settings()}),false);
});

test('V7 read-only quality job pins verified parent and exact source',()=>{
 const q=nativeProfile('v7quality');
 const r=JSON.parse(readFileSync(new URL('../V7_QUALITY_REVIEW_RECEIPT.json',import.meta.url),'utf8'));
 assert.equal(q.commit,r.commit);assert.equal(q.bundle,r.digest);
 assert.equal(createHash('sha256').update(JSON.stringify(r.files)).digest('hex'),q.bundle);
 assert.equal(r.parent_run_id,906575135843923);assert.equal(r.files.length,13);
 assert.equal(q.timeout,1800);assert.equal(q.accelerator,'GPU_1xA10');
 assert.notEqual(q.request,nativeProfile('allpeer2').request);
 const j={job_id:3,run_as_user_name:A10_RUNNER,settings:q.settings()};
 assert.equal(q.jobOK(j),true);assert.equal(nativeProfile('allpeer2').jobOK(j),false);
 j.settings.tasks[0].notebook_task.base_parameters={train:'true'};
 assert.equal(q.jobOK(j),false);
});

test('V8 progressive workload pins parent and quality receipts with unchanged job safeguards',()=>{
 const q=nativeProfile('v8progressive');
 const r=JSON.parse(readFileSync(new URL('../V8_PROGRESSIVE_REVIEW_RECEIPT.json',import.meta.url),'utf8'));
 assert.equal(q.commit,r.commit);assert.equal(q.bundle,r.digest);
 assert.equal(createHash('sha256').update(JSON.stringify(r.files)).digest('hex'),q.bundle);
 assert.equal(r.parent_run_id,906575135843923);assert.equal(r.quality_run_id,523821585112837);assert.equal(r.files.length,13);
 assert.equal(q.timeout,1800);assert.equal(q.accelerator,'GPU_1xA10');
 assert.notEqual(q.request,nativeProfile('v7quality').request);
 const j={job_id:4,run_as_user_name:A10_RUNNER,settings:q.settings()};
 assert.equal(q.jobOK(j),true);assert.equal(nativeProfile('v7quality').jobOK(j),false);
 j.settings.tasks[0].notebook_task.base_parameters={override:'true'};
 assert.equal(q.jobOK(j),false);
});


test('V9 retention workload pins parent and quality receipts with unchanged job safeguards',()=>{
 const q=nativeProfile('v9retention');
 const r=JSON.parse(readFileSync(new URL('../V9_RETENTION_REVIEW_RECEIPT.json',import.meta.url),'utf8'));
 assert.equal(q.commit,r.commit);assert.equal(q.bundle,r.digest);
 assert.equal(createHash('sha256').update(JSON.stringify(r.files)).digest('hex'),q.bundle);
 assert.equal(r.parent_run_id,326076677643233);assert.equal(r.quality_run_id,523821585112837);assert.equal(r.files.length,16);
 assert.equal(q.timeout,1800);assert.equal(q.accelerator,'GPU_1xA10');
 assert.notEqual(q.request,nativeProfile('v8progressive').request);
 const j={job_id:4,run_as_user_name:A10_RUNNER,settings:q.settings()};
 assert.equal(q.jobOK(j),true);assert.equal(nativeProfile('v8progressive').jobOK(j),false);
 j.settings.tasks[0].notebook_task.base_parameters={override:'true'};
 assert.equal(q.jobOK(j),false);
});


test('V9B recovery workload pins parent and quality receipts with unchanged job safeguards',()=>{
 const q=nativeProfile('v9brecovery');
 const r=JSON.parse(readFileSync(new URL('../V9B_RECOVERY_REVIEW_RECEIPT.json',import.meta.url),'utf8'));
 assert.equal(q.commit,r.commit);assert.equal(q.bundle,r.digest);
 assert.equal(createHash('sha256').update(JSON.stringify(r.files)).digest('hex'),q.bundle);
 assert.equal(r.parent_run_id,1053047541403595);assert.equal(r.quality_run_id,523821585112837);assert.equal(r.files.length,17);
 assert.equal(q.timeout,1800);assert.equal(q.accelerator,'GPU_1xA10');
 assert.notEqual(q.request,nativeProfile('v9retention').request);
 const j={job_id:4,run_as_user_name:A10_RUNNER,settings:q.settings()};
 assert.equal(q.jobOK(j),true);assert.equal(nativeProfile('v9retention').jobOK(j),false);
 j.settings.tasks[0].notebook_task.base_parameters={override:'true'};
 assert.equal(q.jobOK(j),false);
});


test('V9B cannot redirect its source, compute, scope, or replay identity',()=>{
 const p=nativeProfile('v9brecovery');
 const prior=nativeProfile('v9retention');
 const receipt=JSON.parse(readFileSync(new URL('../V9B_RECOVERY_REVIEW_RECEIPT.json',import.meta.url),'utf8'));
 assert.equal(receipt.parent_review_digest,prior.bundle);
 assert.equal(receipt.files[0].path,p.path+'.py');
 assert.ok(receipt.files.some(f=>f.path.endsWith('/V9_RETENTION_LIVE_RECEIPT.json')));
 assert.equal(new Set(receipt.files.map(f=>f.path)).size,receipt.files.length);
 assert.ok(receipt.files.every(f=>f.commit===p.commit&&/^[a-f0-9]{64}$/.test(f.sha256)));
 for(const mutate of [
  s=>s.git_source.git_commit=prior.commit,
  s=>s.git_source.git_branch='main',
  s=>s.tasks[0].notebook_task.notebook_path=prior.path,
  s=>s.tasks[0].compute.hardware_accelerator='GPU_1xH100',
  s=>s.tasks[0].max_retries=1,
  s=>s.tasks[0].libraries=[{pypi:{package:'unexpected'}}],
  s=>s.tasks.push({...s.tasks[0]}),
  s=>s.timeout_seconds++,
  s=>s.schedule={}
 ]){
  const settings=p.settings();mutate(settings);
  assert.equal(p.jobOK({job_id:9,run_as_user_name:A10_RUNNER,settings}),false);
 }
});
