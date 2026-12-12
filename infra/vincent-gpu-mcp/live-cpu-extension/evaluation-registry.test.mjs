import test from 'node:test';
import assert from 'node:assert/strict';
import {VincentRunRegistry} from './run-registry.mjs';

const plan={id:'stable-databricks-token',grant:{kind:'step10-evaluation',name:'step10',path:'/notebook',checkpoint:'/checkpoint'}};
function fixture(entries=[]){
 const data=new Map(entries);
 return new VincentRunRegistry({storage:{get:async k=>data.get(k),transaction:async fn=>fn({
  get:async k=>data.get(k),put:async(k,v)=>data.set(k,v),delete:async k=>data.delete(k)
 })}});
}
test('preexisting pending lease gets one replay and keeps the exact token',async()=>{
 const registry=fixture([['active',plan.id],['plan:'+plan.id,plan]]);
 assert.deepEqual(await registry.evaluationState(plan.id),{kind:'pending'});
 assert.deepEqual(await registry.claimEvaluation(plan),{kind:'replay'});
 assert.deepEqual(await registry.claimEvaluation(plan),{kind:'pending'});
 await registry.record(plan.id,42);
 assert.deepEqual(await registry.evaluationState(plan.id),{kind:'existing',run_id:42});
 assert.deepEqual(await registry.claimEvaluation(plan),{kind:'existing',run_id:42});
});
test('busy foreign lease, changed plan and fresh in-flight attempt cannot be replayed',async()=>{
 const busy=fixture([['active','other'],['plan:other',{run_id:7}]]);
 assert.deepEqual(await busy.evaluationState(plan.id),{kind:'busy',run_id:7});
 assert.deepEqual(await busy.claimEvaluation(plan),{kind:'busy'});
 const registry=fixture();
 assert.deepEqual(await registry.claimEvaluation(plan),{kind:'claimed'});
 assert.deepEqual(await registry.claimEvaluation(plan),{kind:'pending'});
 assert.deepEqual(await registry.claimEvaluation({...plan,grant:{...plan.grant,checkpoint:'/different'}}),{kind:'mismatch'});
});

import {QUEUE,queueSettings,queueStatus} from './sequential-queue.mjs';
test('only a fully terminal, unpaginated pinned canceled queue releases a lease with repeated attempts',async()=>{
 const root='/queue';
 const run_id=874538530242099;
 const tasks=queueSettings(root).tasks.map((t,i)=>({task_key:t.task_key,run_id:i+1,state:{life_cycle_state:'SKIPPED'}}));
 tasks.push({...tasks[2],run_id:9000});
 const run={run_id,job_id:182888777585188,tasks,state:{life_cycle_state:'TERMINATED',result_state:'CANCELED'}};
 let releases=0;
 const registry={lookup:async()=>({id:'queue',run_id,grant:{kind:'neural-queue',commit:QUEUE.commit,workspace_path:root}}),
  finish:async()=>{releases++;}};
 await queueStatus({getRun:async()=>({...run,next_page_token:'page2'})},registry,run_id);
 await queueStatus({getRun:async()=>({...run,job_id:99})},registry,run_id);
 assert.equal(releases,0);
 await queueStatus({getRun:async()=>run},registry,run_id);
 assert.equal(releases,1);
});
