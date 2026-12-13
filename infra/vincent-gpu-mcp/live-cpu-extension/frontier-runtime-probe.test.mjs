import test from 'node:test';
import assert from 'node:assert/strict';
import {PROBE_SOURCE,PROBE_TIMEOUT,submitFrontierProbe,frontierProbeStatus} from './frontier-runtime-probe.mjs';
test('probe is bounded and does not download weights',()=>{
 assert.equal(PROBE_TIMEOUT,300);
 assert.match(PROBE_SOURCE,/zai-org\/GLM-5/);
 assert.match(PROBE_SOURCE,/volume_capacity_verified":False/);
 assert.doesNotMatch(PROBE_SOURCE,/snapshot_download|hf_hub_download|from_pretrained/);
});
test('probe requires existing authorization',async()=>{
 assert.deepEqual(await submitFrontierProbe({env:{},api:{},registry:{}}),{status:'HOLD_OWNER'});
});
test('probe status rejects unrelated registered jobs',async()=>{
 await assert.rejects(frontierProbeStatus({}, {lookup:async()=>({grant:{kind:'step10-cpu-score'},run_id:42})},42),/denied/);
});
