import test from 'node:test';
import assert from 'node:assert/strict';
import {grant, preparePolicyHold} from './worker.mjs';
const now=1000;
const flags={VINCENT_GPU_EXECUTION_ENABLED:'true',VINCENT_GPU_ACL_ATTESTED:'true',VINCENT_GPU_BUDGET_ATTESTED:'true'};
const plan={stage:'readiness',platform:'rtx6000',mode:'conservative',timeout_seconds:600,not_before:900,expires:2000,validation_run_id:null,license_ack:''};
const env=p=>({...flags,VINCENT_GPU_GRANT:JSON.stringify(p)});
test('valid grant remains valid',()=>{
 assert.equal(preparePolicyHold(env(plan),now),null);
 assert.deepEqual(grant(env(plan),now),plan);
});
for(const [reason,fixture] of [
 ['GPU_EVALUATION_PLAN_UNSUPPORTED',env({...plan,stage:'eval_resume'})],
 ['GPU_PLAN_EXPIRED',env({...plan,expires:now})],
 ['GPU_PLAN_NOT_ACTIVE',env({...plan,not_before:now+1})],
 ['GPU_PLAN_INVALID',env({...plan,timeout_seconds:1})],
 ['GPU_PLAN_MISSING',flags],
])test(reason+' does not authorize submission',()=>{
 assert.equal(preparePolicyHold(fixture,now),reason);
 assert.throws(()=>grant(fixture,now),/GPU policy denied/);
});
test('all execution attestations remain required',()=>{
 assert.equal(preparePolicyHold({...env(plan),VINCENT_GPU_BUDGET_ATTESTED:'false'},now),'GPU_EXECUTION_OR_ATTESTATION_DISABLED');
});
