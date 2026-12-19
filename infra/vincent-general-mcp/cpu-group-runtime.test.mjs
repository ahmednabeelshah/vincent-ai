import './node-cloudflare.test-helper.js';
import test from 'node:test';
import assert from 'node:assert/strict';
import {makeCpuGroupJournal} from './cpu-group-journal.mjs';
import {makeJournal} from './general-lifecycle-journal.mjs';
import {makeCoordinatedJournal} from './general-coordination.mjs';
const {executeCPUResearch,cpuSettings}=await import('./cpu-research-runtime.mjs');
const {pollCpuGroup,permitCpuMutation,isolatedProfile}=await import('./cpu-group-runtime.mjs');
const {A10_RUNNER}=await import('./general-native-a10-contract.mjs');
function storage(){
 let state,tail=Promise.resolve();
 return {transaction(fn){const work=tail.then(async()=>{let next=structuredClone(state);const result=await fn({get:async()=>structuredClone(next),put:async(k,v)=>{next=structuredClone(v)}});state=next;return result;});tail=work.catch(()=>{});return work;},snapshot:()=>structuredClone(state)};
}
const meta=(lineage,n)=>({lineage,commit:n.repeat(40),source_sha256:n.repeat(64),
 notebook_path:'notebooks/research/cpu_'+lineage,read_only_parent:true,job_local_scratch:true,
 persistent_writes:false,threads:4,tasks:1,scratch_bytes:3*1024**3,memory_bytes:6*1024**3});
const entries=[meta('A','a'),meta('B','b'),meta('C','c'),meta('D','d'),meta('E','e')];
const reviewed=e=>({commit:e.commit,source_sha256:e.source_sha256,notebook_path:e.notebook_path,
 accelerator:'GPU_1xA10',timeout_seconds:0,review_digest:'d'.repeat(64)});
const request=(e,action='submit')=>({workload_id:'research-cpu-v1',request_id:'d'.repeat(32),timeout_seconds:0,
 parameters:{action,commit:e.commit,path:e.notebook_path+'.py',ci_run:77,digest:'d'.repeat(64)}});
function fixture(cap=3){
 const st=storage(),old=makeJournal(st),group=makeCpuGroupJournal(st),env={VINCENT_GENERAL_PARALLEL_CPU_REGISTRY:JSON.stringify({schema:1,cap,entries})};
 let legacy={status:'NONE'},serial=0,starts=0,breakStart=false,breakRecord=false;
 const shared={
  generalCoordinationStatus:async()=>structuredClone(legacy),
  reserveGeneral:async a=>{if(legacy.status!=='NONE')return {status:'HOLD_LEASE'};legacy={...a,status:'RESERVED'};return {status:'RESERVED'};},
  transitionGeneral:async x=>{
   if(legacy.approval_id!==x.approval_id)return {status:'DENIED'};
   if(x.action==='mark'&&legacy.status==='RESERVED'){legacy.status='SUBMISSION_UNCERTAIN';return {status:'RECONCILE_SUBMISSION'};}
   if(x.action==='record'&&legacy.status==='SUBMISSION_UNCERTAIN'){
    if(breakRecord)throw Error('network');legacy.status='TRACKING';legacy.run_id=x.run_id;return {status:'TRACKING'};
   }
   if(x.action==='terminal'&&legacy.status==='TRACKING'&&legacy.run_id===x.run_id){legacy={status:'NONE'};return {status:'TERMINAL'};}
   return {status:'DENIED'};
  }
 };
 const jobs=new Map(),runs=new Map(),extra=[];
 const active=()=>[...Array.from(runs.values()).filter(r=>r.state.life_cycle_state==='RUNNING').map(r=>({run_id:r.run_id,state:'RUNNING'})),...extra];
 const api={
  listActiveRuns:async()=>active(),
  findCPUResearch:async name=>jobs.get(name)??null,
  researchUnused:async job=>![...runs.values()].some(r=>r.job_id===job),
  createCPUResearch:async p=>{
   assert.equal(await permitCpuMutation(p,'CREATE',active(),{group,shared}),true);
   const job={job_id:++serial,run_as_user_name:A10_RUNNER,settings:cpuSettings(p)};
   jobs.set(job.settings.name,job);return job.job_id;
  },
  startCPUResearch:async(job,p,key)=>{
   assert.equal(await permitCpuMutation(p,'START',active(),{group,shared}),true);
   starts++;const run_id=100+serial;
   runs.set(run_id,{run_id,job_id:job,state:{life_cycle_state:'RUNNING'},git_source:{git_commit:p.commit},
    tasks:[{run_id:run_id+1000,task_key:'vincent',notebook_task:{notebook_path:p.notebook_path},state:{life_cycle_state:'RUNNING'}}]});
   if(breakStart)throw Error('lost response');return run_id;
  },
  getRun:async id=>structuredClone(runs.get(id))
 };
 const deps=e=>({api,journal:makeCoordinatedJournal(old,shared),parallel:{group:{...group,arm:async()=>true},shared},
  enabled:()=>true,verify:async()=>reviewed(e),inspect:async()=>({status:'SCOPED_EVIDENCE_VERIFIED',runner_verified:true,
   volume_read_write_verified:true,general_executor_oauth_verified:true,visible_active_count:active().length,
   both_registries_idle:legacy.status==='NONE'&&(await old.current()).status==='IDLE'})});
 return {group,old,st,api,shared,env,runs,extra,starts:()=>starts,
  launch:(e,action='submit')=>executeCPUResearch(env,request(e,action),deps(e)),
  end:id=>{runs.get(id).state.life_cycle_state='TERMINATED';runs.get(id).tasks[0].state.life_cycle_state='TERMINATED';},
  poll:()=>pollCpuGroup({group:makeCpuGroupJournal(st),shared,api,force:true}),
  breakStart:v=>breakStart=v,breakRecord:v=>breakRecord=v};
}
test('prepare is read only; three independently tracked lanes, legacy umbrella and terminal drain',async()=>{
 const f=fixture(),[a,b,c]=entries;
 assert.equal((await f.launch(a,'prepare')).status,'READY');assert.equal(f.starts(),0);
 const A=await f.launch(a),B=await f.launch(b),C=await f.launch(c);
 assert.equal(A.status,'SUBMITTED');assert.equal(B.status,'SUBMITTED');assert.equal(C.status,'SUBMITTED');
 assert.equal(f.starts(),3);assert.deepEqual((await f.old.researchIds()).sort(),[101,102,103]);
 assert.equal((await f.old.current()).run_id,A.run_id);
 assert.equal((await f.shared.generalCoordinationStatus()).run_id,A.run_id);
 f.end(A.run_id);const p=await f.poll();assert.equal(p.status,'CPU_GROUP_TRACKING');
 assert.equal((await f.group.status(A.run_id)).reconciled,true);
 assert.equal((await f.old.current()).status,'TRACKING');
 const n=Math.floor(Date.now()/1000);
 const oldRelease=await f.old.observeTerminal({approval_id:(await f.old.current()).approval_id,run_id:A.run_id,now:n,
  inventory:{account:'secondary',project:'vincent',complete:true,observed_at:n,unresolved_submission:false,unresolved_cancellation:false,runs:[{run_id:A.run_id,state:'TERMINATED'}]}});
 assert.equal(oldRelease.status,'HOLD_CPU_GROUP');assert.equal((await f.shared.generalCoordinationStatus()).status,'TRACKING');
 f.end(B.run_id);assert.equal((await f.poll()).status,'CPU_GROUP_TRACKING');
 f.end(C.run_id);assert.equal((await f.poll()).status,'CPU_GROUP_TERMINAL');
 assert.equal((await f.old.current()).status,'IDLE');assert.equal((await f.shared.generalCoordinationStatus()).status,'NONE');
 assert.deepEqual((await f.old.researchIds()).sort(),[101,102,103]);
 assert.equal((await f.launch(a)).status,'ALREADY_CONSUMED');assert.equal(f.starts(),3);
});
test('initial cap two; unknown active provider run is not silently admitted',async()=>{
 const f=fixture(2);assert.equal((await f.launch(entries[0])).status,'SUBMITTED');
 f.extra.push({run_id:888,state:'RUNNING'});
 assert.equal((await f.launch(entries[1],'prepare')).status,'HOLD_RECONCILE');
 f.extra.pop();assert.equal((await f.launch(entries[1])).status,'SUBMITTED');
 assert.equal((await f.launch(entries[2])).status,'HOLD_LANE_CAPACITY');assert.equal(f.starts(),2);
});
test('an ambiguous provider response consumes its slot and source; no retry or next lane',async()=>{
 const f=fixture();f.breakStart(true);const A=await f.launch(entries[0]);
 assert.equal(A.status,'HOLD_SUBMISSION');assert.equal(f.starts(),1);
 assert.equal((await f.launch(entries[0])).status,'ALREADY_CONSUMED');
 assert.equal((await f.launch(entries[1])).status,'HOLD_RECONCILE');
 assert.equal((await f.old.current()).status,'SUBMISSION_UNCERTAIN');
});
test('recorded provider receipt survives legacy registration failure and monitor recovers it',async()=>{
 const f=fixture();f.breakRecord(true);const A=await f.launch(entries[0]);
 assert.equal(A.status,'HOLD_RECORD');
 assert.ok(A.run_id);assert.equal(f.starts(),1);assert.ok((await f.old.researchIds()).includes(A.run_id));
 f.breakRecord(false);assert.equal((await f.poll()).status,'CPU_GROUP_TRACKING');
 assert.equal((await f.group.view()).lanes[0].state,'TRACKING');
 assert.equal((await f.launch(entries[1])).status,'SUBMITTED');
});
test('registry absent is legacy-only and malformed or unsafe isolation entry fails closed',()=>{
 assert.equal(isolatedProfile({},reviewed(entries[0])),null);
 for(const patch of [{persistent_writes:true},{threads:8},{read_only_parent:false},{job_local_scratch:false}]){
  assert.throws(()=>isolatedProfile({VINCENT_GENERAL_PARALLEL_CPU_REGISTRY:JSON.stringify({schema:1,cap:2,entries:[{...entries[0],...patch}]})},reviewed(entries[0])));
 }
 assert.equal(isolatedProfile({VINCENT_GENERAL_PARALLEL_CPU_REGISTRY:JSON.stringify({schema:1,cap:2,entries:[entries[0]]})},reviewed(entries[1])),null);
});
test('preexisting active v1 journal is preserved and cannot be adopted implicitly',async()=>{
 const f=fixture(),n=Math.floor(Date.now()/1000),a={approval_id:'f'.repeat(32),approval_sha256:'f'.repeat(64),verified:true,expires:n+300};
 await f.shared.reserveGeneral(a);
 const x=await f.old.reserve({approval:a,now:n,research:true,inventory:{account:'secondary',project:'vincent',complete:true,observed_at:n,unresolved_submission:false,unresolved_cancellation:false,runs:[]}});
 assert.equal(x.status,'RESERVED');
 assert.equal((await f.launch(entries[0],'prepare')).status,'HOLD_EXCLUSIVE');
 assert.equal((await f.old.current()).approval_id,a.approval_id);
 assert.equal((await f.group.view()).status,'NO_CPU_GROUP');
});

test('five reviewed independent CPU lanes can coexist and terminal ordering keeps shared lease',async()=>{
 const f=fixture(5); const submitted=[];
 for(const e of entries){
  const p=await f.launch(e,'prepare');assert.equal(p.status,'READY');
  assert.equal(p.paid_compute,false);assert.equal(p.accelerator,'CPU');
  const r=await f.launch(e);assert.equal(r.status,'SUBMITTED');submitted.push(r);
 }
 assert.equal(f.starts(),5);
 assert.equal((await f.group.view()).lanes.length,5);
 assert.equal((await f.old.current()).run_id,submitted[0].run_id);
 assert.equal((await f.launch(entries[4])).status,'ALREADY_CONSUMED');
 f.extra.push({run_id:888,state:'RUNNING'});
 assert.notEqual((await f.launch(entries[0],'prepare')).status,'READY');
 f.extra.pop();
 f.end(submitted[0].run_id);
 assert.equal((await f.poll()).status,'CPU_GROUP_TRACKING');
 assert.equal((await f.old.current()).status,'TRACKING');
 for(let i=4;i>=1;i--){
  f.end(submitted[i].run_id); const p=await f.poll();
  assert.equal(p.status,i===1?'CPU_GROUP_TERMINAL':'CPU_GROUP_TRACKING');
 }
 assert.equal((await f.old.current()).status,'IDLE');
 assert.equal((await f.shared.generalCoordinationStatus()).status,'NONE');
 assert.deepEqual((await f.old.researchIds()).sort((a,b)=>a-b),submitted.map(x=>x.run_id));
});
test('rejects sixth lane, capacity six and unsafe unregistered source',async()=>{
 const f=fixture(5);
 for(const e of entries)assert.equal((await f.launch(e)).status,'SUBMITTED');
 const e={...meta('F','f')};
 const env6={VINCENT_GENERAL_PARALLEL_CPU_REGISTRY:JSON.stringify({schema:1,cap:6,entries})};
 assert.throws(()=>isolatedProfile(env6,reviewed(entries[0])));
 const envBad={VINCENT_GENERAL_PARALLEL_CPU_REGISTRY:JSON.stringify({schema:1,cap:5,entries:[...entries,e]})};
 assert.throws(()=>isolatedProfile(envBad,reviewed(entries[0])));
 assert.equal(f.starts(),5);
});
