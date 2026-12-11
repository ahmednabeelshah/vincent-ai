import test from 'node:test';
import assert from 'node:assert/strict';
import {probe,projectReport,recoveryProbe,RECOVERY_RUNS} from './admin-probe.mjs';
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

test('recovery diagnosis only reads fixed IDs and does not expose unverified output',async()=>{
 const ids=[];let outputs=0;
 const r=await recoveryProbe({}, {getRun:async id=>{ids.push(id);return {run_id:id,run_name:'wrong',state:{life_cycle_state:'TERMINATED',result_state:'CANCELED'},tasks:[{run_id:12,task_key:'train',state:{life_cycle_state:'TERMINATED',result_state:'CANCELED'}}]}},getOutput:async()=>{outputs++;throw Error('must not call')}});
 assert.deepEqual(ids,RECOVERY_RUNS.map(x=>x.id));assert.equal(outputs,0);
 assert.ok(r.runs.every(x=>x.identity_verified===false&&x.pin_checks.hash==='MISSING'&&x.state.result_state==='CANCELED'));
});
test('verified recovery report exposes only known progress fields',async()=>{
 const r=await recoveryProbe({}, {getRun:async id=>{
  const mode=RECOVERY_RUNS.find(x=>x.id===id).mode;
  return {run_id:id,run_name:'vincent-v8-mcp-train-rtx6000-'+mode+'-'+PIN.commit.slice(0,7),state:{life_cycle_state:'TERMINATED',result_state:'FAILED'},tasks:[{run_id:id+1,task_key:'train',state:{life_cycle_state:'TERMINATED',result_state:'FAILED'},notebook_task:{notebook_path:PIN.root+'/notebooks/vincent_quant_32b_dual_v8',base_parameters:{REPO_COMMIT:PIN.commit,MODE:mode,REQUEST:'rtx6000',EXPECT_NOTEBOOK_SHA256:PIN.train_sha,CKPT_DEST:PIN.ckpt+'/quant_v8'}}}]};
 },getOutput:async()=>({notebook_output:{result:JSON.stringify({verdict:'FAIL',secret:'private',stages:{lr_grid:{'1e-05':{},'2e-05':{}},candidates:{'5e-05':{next_step:250}}}})}})});
 assert.ok(r.runs.every(x=>x.identity_verified&&x.report_status==='JSON'&&x.report.candidates['5e-05'].next_step===250));assert.ok(!JSON.stringify(r).includes('private'));
});
