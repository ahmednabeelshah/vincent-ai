import test from 'node:test';
import assert from 'node:assert/strict';
import {A10_REPO} from './general-native-a10-contract.mjs';
import {admitReviewedWorkload,reviewedSettings,exactReviewedSettings,workloadIdentity} from './reviewed-gpu-workload-contract.mjs';
const p={workload_id:'native-context-pilot',repo:A10_REPO,commit:'a'.repeat(40),notebook_path:'research/context/pilot',source_sha256:'b'.repeat(64),review_digest:'c'.repeat(64),ci_run:42,ci_success:true,accelerator:'GPU_1xA10',timeout_seconds:900,memory_bound_verified:false,persistent_storage:false,approved:true,paid_compute:false};
const ready={execute_scope:true,free_enrollment_verified:true,shared_registry_idle:true,source_review_verified:true,provider_admission_permitted:true,duplicate_or_unreconciled:false};
const request={workload_id:p.workload_id};
test('different reviewed paths and commits, no fixed job ID',()=>{
 const a=admitReviewedWorkload(request,[p],ready);
 const b=admitReviewedWorkload(request,[{...p,commit:'d'.repeat(40),notebook_path:'experiments/another/entry'}],ready);
 assert.equal(reviewedSettings(a).tasks[0].notebook_task.notebook_path,p.notebook_path);
 assert.notEqual(workloadIdentity(a),workloadIdentity(b));
 assert.equal(exactReviewedSettings(reviewedSettings(b),b),true);
 assert.equal(exactReviewedSettings({...reviewedSettings(b),schedule:{}},b),false);
});
test('caller cannot select a path, arbitrary settings or a different registry ID',()=>{
 for(const q of [{...request,notebook_path:'other/path'},{...request,job_id:1},{workload_id:'unapproved'}])assert.throws(()=>admitReviewedWorkload(q,[p],ready));
 assert.throws(()=>admitReviewedWorkload(request,[p,p],ready));
});
test('reject unsafe source and invalid approval',()=>{
 for(const patch of [{repo:'https://other.example/repo'},{commit:'main'},{notebook_path:'a/../b'},{notebook_path:'/workspace/x'},{notebook_path:'a/%2e%2e/b'},{approved:false},{ci_success:false},{paid_compute:true},{source_sha256:'bad'},{timeout_seconds:1801},{accelerator:'GPU_1xRTX6000'}])assert.throws(()=>admitReviewedWorkload(request,[{...p,...patch}],ready));
});
test('provider quota, unknown credits, concurrent or unresolved work fail closed',()=>{
 for(const patch of [{execute_scope:false},{free_enrollment_verified:false},{source_review_verified:false},{provider_admission_permitted:false},{shared_registry_idle:false},{duplicate_or_unreconciled:true}])assert.throws(()=>admitReviewedWorkload(request,[p],{...ready,...patch}));
 assert.throws(()=>admitReviewedWorkload(request,[{...p,persistent_storage:true}],ready));
 assert.doesNotThrow(()=>admitReviewedWorkload(request,[{...p,persistent_storage:true}],{...ready,storage_verified:true,credit_coverage_verified:true}));
});
test('exact readback rejects modified GPU, parameters, runner, retry and commit',()=>{
 const a=admitReviewedWorkload(request,[p],ready);
 for(const mutate of [s=>s.tasks[0].compute.hardware_accelerator='GPU_1xRTX6000',s=>s.tasks[0].notebook_task.base_parameters={path:'x'},s=>s.run_as.service_principal_name='other',s=>s.tasks[0].max_retries=1,s=>s.git_source.git_commit='e'.repeat(40)]){const s=reviewedSettings(a);mutate(s);assert.equal(exactReviewedSettings(s,a),false)}
});

test('native request authorization is not capacity verification and is restricted to nonpersistent A10 under 900 seconds',()=>{
 const native={...ready,provider_admission_permitted:false,native_submission_authorized:true};
 assert.doesNotThrow(()=>admitReviewedWorkload(request,[p],native));
 for(const patch of [{persistent_storage:true},{timeout_seconds:901},{accelerator:'GPU_1xRTX6000',memory_bound_verified:true},{approved:false},{paid_compute:true}]){
  assert.throws(()=>admitReviewedWorkload(request,[{...p,...patch}],native));
 }
 assert.throws(()=>admitReviewedWorkload(request,[p],{...native,source_review_verified:false}));
});

test('documented neutral provider readback defaults are accepted, material changes remain denied',()=>{
 const s=reviewedSettings(p);s.format='MULTI_TASK';s.email_notifications={};s.webhook_notifications={};
 Object.assign(s.tasks[0],{run_if:'ALL_SUCCESS',email_notifications:{},webhook_notifications:{},min_retry_interval_millis:0,disabled:false});s.tasks[0].notebook_task.base_parameters={};
 assert.equal(exactReviewedSettings(s,p),true);
 for(const mutate of [s=>s.tasks[0].notebook_task.base_parameters={x:'1'},s=>s.tasks[0].email_notifications={on_failure:['someone']},s=>s.tasks[0].run_if='ALL_DONE',s=>s.tasks[0].max_retries=1,s=>s.format='SINGLE_TASK',s=>s.schedule={},s=>s.tasks[0].compute.hardware_accelerator='GPU_1xRTX6000']){const x=structuredClone(s);mutate(x);assert.equal(exactReviewedSettings(x,p),false);}
});
