import test from 'node:test';
import assert from 'node:assert/strict';
import {VincentRunRegistry} from './run-registry.mjs';
import {makeCoordinatedJournal} from '../general-coordination.mjs';
import {coordinatedFixedApi,finishFixed} from './fixed-recovery-coordination.mjs';
function storage(){const m=new Map();let tail=Promise.resolve();return {async get(k){return m.get(k)},transaction(f){const p=tail.then(()=>f({get:async k=>m.get(k),put:async(k,v)=>m.set(k,v),delete:async k=>m.delete(k)}));tail=p.catch(()=>{});return p;}}}
const a={approval_id:'a'.repeat(32),approval_sha256:'b'.repeat(64),verified:true,expires:Math.floor(Date.now()/1000)+600};
const local=()=>({reserve:async()=>({status:'RESERVED'}),markSubmissionUncertain:async()=>({status:'RECONCILE_SUBMISSION'}),registerObservedRun:async()=>({status:'TRACKING'}),observeTerminal:async()=>({status:'TERMINAL'}),abandonUnsubmitted:async()=>({status:'ABANDONED'})});
test('atomic cross-MCP claim excludes legacy job; uncertain lease cannot expire or be abandoned',async()=>{
 const reg=new VincentRunRegistry({storage:storage()}),g=makeCoordinatedJournal(local(),reg);
 const [x,y]=await Promise.all([g.reserve({approval:a}),reg.claim({id:'legacy',grant:{kind:'old'}})]);
 assert.equal(x.status,'RESERVED');assert.equal(y.kind,'busy');
 assert.equal((await g.markSubmissionUncertain({approval_id:a.approval_id})).status,'RECONCILE_SUBMISSION');
 assert.equal((await reg.transitionGeneral({approval_id:a.approval_id,action:'abandon'})).status,'HOLD_RECONCILE');
 assert.equal((await reg.claim({id:'new-legacy'})).kind,'busy');
 assert.equal((await g.registerObservedRun({approval_id:a.approval_id,approval_sha256:a.approval_sha256,run_id:1})).status,'TRACKING');
 await reg.finish('general-v1:'+a.approval_id,1);assert.equal((await reg.coordinationStatus()).status,'TRACKING');
 assert.equal((await g.observeTerminal({approval_id:a.approval_id,run_id:1})).status,'TERMINAL');
 assert.equal((await reg.coordinationStatus()).status,'IDLE');assert.equal((await g.reserve({approval:a})).status,'ALREADY_CONSUMED');
});
test('legacy first blocks General; deterministic local denial releases unsubmitted shared claim',async()=>{
 const reg=new VincentRunRegistry({storage:storage()});await reg.claim({id:'old'});await reg.record('old',7);
 const g=makeCoordinatedJournal({...local(),reserve:async()=>({status:'DENIED'})},reg);
 assert.equal((await g.reserve({approval:a})).status,'HOLD_LEASE');await reg.finish('old',7);
 assert.equal((await g.reserve({approval:a})).status,'DENIED');assert.equal((await reg.coordinationStatus()).status,'IDLE');
});
test('transport exception after marking submission holds global lease',async()=>{
 const reg=new VincentRunRegistry({storage:storage()});const g=makeCoordinatedJournal({...local(),markSubmissionUncertain:async()=>{throw Error('transport failure')}},reg);
 await g.reserve({approval:a});await assert.rejects(()=>g.markSubmissionUncertain({approval_id:a.approval_id}));
 assert.equal((await reg.claim({id:'legacy'})).kind,'busy');
});
test('fixed workflow uses same registry, no duplicate submit, only verified terminal release',async()=>{
 const reg=new VincentRunRegistry({storage:storage()});let sends=0,done=false;const name='fixed-review';const api={listCpuActive:async()=>({runs:[]}),submit:async()=>{sends++;return {run_id:99}},getRun:async()=>({run_id:99,run_name:name,state:{life_cycle_state:done?'TERMINATED':'RUNNING'},tasks:[{state:{life_cycle_state:done?'TERMINATED':'RUNNING'}}]})};
 const c=coordinatedFixedApi(api,reg,name),body={run_name:name,idempotency_token:'f'.repeat(64),timeout_seconds:600};
 assert.equal((await c.submit(body)).run_id,99);assert.equal((await c.submit(body)).run_id,99);assert.equal(sends,1);
 assert.equal((await reg.reserveGeneral(a)).status,'HOLD_LEASE');assert.equal(await finishFixed(api,reg,99,name),false);done=true;assert.equal(await finishFixed(api,reg,99,name),true);assert.equal((await reg.reserveGeneral(a)).status,'RESERVED');
});

import {makeJournal} from '../general-lifecycle-journal.mjs';
const actual=()=>makeJournal(storage());
const fresh=()=>Math.floor(Date.now()/1000);
const inventory=(runs,now)=>({account:'secondary',project:'vincent',complete:true,observed_at:now,unresolved_submission:false,unresolved_cancellation:false,runs});
function setupShared(reg,failTerminal){
 return {reserveGeneral:x=>reg.reserveGeneral(x),generalCoordinationStatus:()=>reg.generalCoordinationStatus(),transitionGeneral:x=>{if(x.action==='terminal'&&failTerminal())throw Error('network lost');return reg.transitionGeneral(x);}};
}
async function begin(g,now){
 const a2={...a,expires:now+600};
 assert.equal((await g.reserve({approval:a2,inventory:inventory([],now),now})).status,'RESERVED');
 assert.equal((await g.markSubmissionUncertain({approval_id:a.approval_id,now})).status,'RECONCILE_SUBMISSION');
}
test('partial terminal write remains locked; exact fresh terminal evidence can retry release',async()=>{
 const reg=new VincentRunRegistry({storage:storage()}),l=actual();let outage=true;
 const g=makeCoordinatedJournal(l,setupShared(reg,()=>outage)),now=fresh();
 await begin(g,now);
 assert.equal((await g.registerObservedRun({approval_id:a.approval_id,approval_sha256:a.approval_sha256,run_id:21})).status,'TRACKING');
 const x={approval_id:a.approval_id,run_id:21,now,inventory:inventory([{run_id:21,state:'TERMINATED'}],now)};
 assert.equal((await g.observeTerminal(x)).status,'HOLD_RECONCILE');
 assert.equal((await l.current()).status,'IDLE');assert.equal((await reg.claim({id:'other'})).kind,'busy');
 assert.equal((await g.current()).status,'TRACKING');
 outage=false;
 assert.notEqual((await g.observeTerminal({...x,inventory:inventory([{run_id:21,state:'RUNNING'}],now)})).status,'TERMINAL');
 assert.notEqual((await g.observeTerminal({...x,now:now+121})).status,'TERMINAL');
 assert.equal((await g.observeTerminal(x)).status,'TERMINAL');
 assert.equal((await g.current()).status,'IDLE');assert.equal((await reg.coordinationStatus()).status,'IDLE');
});
test('partial run registration recovers only the exact shared run and digest after upstream terminal evidence',async()=>{
 const reg=new VincentRunRegistry({storage:storage()}),l=actual();let outage=true;
 const g=makeCoordinatedJournal({...l,registerObservedRun:x=>{if(outage)throw Error('local write lost');return l.registerObservedRun(x)}},reg),now=fresh();
 await begin(g,now);
 await assert.rejects(()=>g.registerObservedRun({approval_id:a.approval_id,approval_sha256:a.approval_sha256,run_id:22}));
 assert.equal((await g.current()).run_id,22);assert.equal((await reg.claim({id:'other'})).kind,'busy');
 outage=false;
 assert.notEqual((await g.observeTerminal({approval_id:a.approval_id,run_id:23,now,inventory:inventory([{run_id:23,state:'TERMINATED'}],now)})).status,'TERMINAL');
 assert.equal((await g.observeTerminal({approval_id:a.approval_id,run_id:22,now,inventory:inventory([{run_id:22,state:'TERMINATED'}],now)})).status,'TERMINAL');
 assert.equal((await g.current()).status,'IDLE');
});
