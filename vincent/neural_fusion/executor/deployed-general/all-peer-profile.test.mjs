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
