import test from 'node:test';
import assert from 'node:assert/strict';
import {probe,projectReport} from './admin-probe.mjs';
import {PIN} from './worker.mjs';
test('probe performs only reads on two pinned runs, retrieves terminal outputs',async()=>{
 const seen=[];
 const r=await probe({}, {getRun:async id=>{seen.push(id);return {run_id:id,state:{life_cycle_state:'TERMINATED',result_state:'SUCCESS'},tasks:[{run_id:id+1,task_key:'readiness',state:{life_cycle_state:'TERMINATED',result_state:'SUCCESS'}}]}},getOutput:async id=>({notebook_output:{result:JSON.stringify({verdict:'READY',repo_commit:PIN.commit,ready_profiles:['rtx6000_optimized'],secret:'never expose'})}})});
 assert.deepEqual(seen,PIN.known_runs);assert.equal(r.read_only,true);assert.equal(r.runs[1].report.verdict,'READY');assert.ok(!JSON.stringify(r).includes('never expose'));
});
test('unexpected API errors are sanitized and status is not guessed',async()=>{
 const r=await probe({}, {getRun:async()=>{throw Error('private token')}});
 assert.ok(r.runs.every(x=>x.error==='PROBE_DENIED'&&!x.state));
 assert.ok(!JSON.stringify(r).includes('private token'));
});
test('report only projects bounded known fields',()=>{
 const r=projectReport({verdict:'untrusted',ready_profiles:['bad','rtx6000_optimized'],gates:{1:{name:'hardware',status:'PASS',error:'sensitive'}},fingerprint:{class:'rtx_pro_6000_blackwell',total_gib:95},measured:{baseline_stress:{passed:true,tokens_per_second:131}}});
 assert.equal(r.verdict,'UNKNOWN');assert.deepEqual(r.ready_profiles,['rtx6000_optimized']);assert.deepEqual(r.gates[1],{name:'hardware',status:'PASS'});assert.equal(r.measured.baseline_stress.tokens_per_second,131);
});
