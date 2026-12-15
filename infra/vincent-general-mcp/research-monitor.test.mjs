import {researchMonitor} from './research-monitor.mjs';
import assert from 'node:assert/strict';
import test from 'node:test';
function setup(){
 let record,alarm=null;
 const storage={get:async()=>record,put:async(k,v)=>record=v,getAlarm:async()=>alarm,
  setAlarm:async n=>alarm=n,transaction:f=>f(storage)};
 const f={state:'RUNNING',reads:0,closed:0,lease:9};
 const journal={current:async()=>({status:'TRACKING',run_id:f.lease}),researchIds:async()=>[9]};
 const read=async id=>{f.reads++;return {run_id:id,state:{life_cycle_state:f.state},tasks:[{task_key:'vincent',state:{life_cycle_state:'PENDING'}}]}};
 const close=async()=>{f.closed++;return {status:'TERMINAL'}};
 f.m=researchMonitor(storage,journal,read,close,()=>123);
 f.tick=()=>{alarm=null;return f.m.tick()};
 return f;
}
test('scope is exact and stale alarms do not poll later leases',async()=>{
 const f=setup();assert.equal(await f.m.arm(10),false);
 await f.m.arm(9);assert.equal(await f.m.status(10),null);
 f.lease=10;await f.tick();assert.equal(f.reads,0);assert.equal(f.closed,0);
});
test('one polling chain per parent ends at verified reconciliation',async()=>{
 const f=setup();await f.m.arm(9);await f.m.arm(9);await f.tick();
 const status=await f.m.status(9);assert.equal(status.checks,1);assert.equal(status.next_check_ms,300123);
 assert.equal(f.closed,0);f.state='TERMINATED';await f.tick();assert.equal(f.closed,1);
 assert.equal((await f.m.status(9)).next_check_ms,null);
});
test('unknown upstream states never clear the lease and polls back off',async()=>{
 const f=setup();await f.m.arm(9);f.state='UNKNOWN';await f.tick();await f.tick();await f.tick();
 assert.equal(f.closed,0);assert.equal((await f.m.status(9)).next_check_ms,null);
});
