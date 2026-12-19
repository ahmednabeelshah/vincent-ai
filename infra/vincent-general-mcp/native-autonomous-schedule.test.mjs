import test from 'node:test';
import assert from 'node:assert/strict';
import {nativeAutonomous,ownerPolicy,qualifying,sanitizeTerminal,readPublic} from './native-autonomous-schedule.mjs';
const now=1700000000000;
const spec={commit:'a'.repeat(40),digest:'b'.repeat(64),ci_run:1,path:'notebooks/research/cpu_durable_curriculum.py',storage_admission_verified:true};
const policy=JSON.stringify({schema:'vincent-native-autonomous-v1',enabled:true,paid_compute:false,accelerator:'CPU',
 owner_reviewed:true,private_acl_verified:true,durable_checkpoint_verified:true,single_writer_verified:true,inventory_scope_attested:true,
 not_before:now-100,expires:now+100000,translations:{curriculum:spec}});
const publicState={schema:3,scope:'PUBLIC_SYNTHETIC_ONLY',total:6,stats:{curriculum:{n:6,mechanism_wins:3,mechanism_dev_sum:.3,mechanism_test_sum:.3}}};
function fixture(opts={}){
 const state=new Map();let submits=0,prepares=0,result=null;
 const storage={async get(k){return structuredClone(state.get(k))},async put(k,v){state.set(k,structuredClone(v))},async transaction(fn){return fn(this);}};
 const runtime=nativeAutonomous(storage,{clock:()=>now,publicRead:async()=>opts.state??publicState,
  lookup:async()=>result,processCPU:async a=>{
   if(a.parameters.action==='prepare'){prepares++;return {status:'READY',paid_compute:false,accelerator:'CPU',commit:a.parameters.commit,digest:a.parameters.digest};}
   submits++;return opts.uncertain?{status:'HOLD_SUBMISSION'}:{status:'SUBMITTED',run_id:122+submits,registered:true,settings_verified:true,paid_compute:false,accelerator:'CPU'};
  }});
 return {runtime,counts:()=>({submits,prepares}),terminal:r=>result=r,storage};
}
test('missing or expired protected policy never submits',async()=>{
 let f=fixture();assert.equal(ownerPolicy('{}',now),null);assert.equal(ownerPolicy(policy,now+200000),null);
 assert.equal((await f.runtime.tick(null)).state,'AUTONOMOUS_POLICY_HOLD');assert.equal(f.counts().submits,0);
});
test('insufficient evidence stays local',async()=>{
 const f=fixture({state:{...publicState,stats:{curriculum:{n:6,mechanism_wins:1,mechanism_dev_sum:.3,mechanism_test_sum:.3}}}});
 assert.equal((await f.runtime.tick(policy)).state,'NO_QUALIFIED_REVIEWED_TRANSLATION');assert.equal(f.counts().submits,0);
});
test('single durable request; terminal rejected; no duplicate across later ticks',async()=>{
 const f=fixture();assert.equal(qualifying(publicState).length,1);
 assert.equal((await f.runtime.tick(policy)).state,'SUBMITTED');
 assert.equal((await f.runtime.tick(policy)).state,'RUNNING_OR_UNKNOWN');
 f.terminal({run_id:123,terminal:true,result:'SUCCESS',metrics:{actual_model:true,full_parameters:617426443,optimizer_steps:40,correct:40,tested:64,pair_both:8,pairs:32,checkpoint_committed:false,parent_unchanged:true,candidate_eligible:true}});
 assert.equal((await f.runtime.tick(policy)).eligible_research,false);
 assert.equal((await f.runtime.tick(policy)).state,'NO_QUALIFIED_REVIEWED_TRANSLATION');
 assert.equal(f.counts().submits,1);
});
test('unknown receipt never resubmits',async()=>{
 const f=fixture({uncertain:true});assert.equal((await f.runtime.tick(policy)).state,'SUBMISSION_UNCERTAIN');
 assert.equal((await f.runtime.tick(policy)).state,'SUBMISSION_UNCERTAIN');assert.equal(f.counts().submits,1);
});
test('four prior attempts never impose an artificial quota; terminal checkpoint evidence',async()=>{
 const f=fixture();await f.storage.put('native-autonomous-v1',{version:1,attempts:[now-1000,now-900,now-800,now-700],pending:null,done:{},holdUntil:0,last:null});
 assert.equal((await f.runtime.tick(policy)).state,'SUBMITTED');assert.equal(f.counts().submits,1);
 assert.equal((await f.runtime.publicFeedback()).attempts_24h,5);
 assert.equal(sanitizeTerminal({run_id:1,terminal:true,result:'SUCCESS',metrics:{actual_model:true,full_parameters:617426443,optimizer_steps:32,correct:48,tested:64,pair_both:20,pairs:32,checkpoint_committed:true,parent_unchanged:true,candidate_eligible:true}},1).eligible_research,true);
});

test('public heartbeat exposes only safe numeric receipt and state',async()=>{
 const f=fixture();
 assert.equal((await f.runtime.publicFeedback()).state,'AWAITING_FIRST_TICK');
 await f.runtime.tick(policy);
 const q=await f.runtime.publicFeedback();
 assert.equal(q.state,'SUBMITTED');assert.equal(q.attempts_24h,1);
 assert.equal(q.native_parameters,617426443);assert.equal(q.paid_compute,false);
 assert(!('pending' in q));assert(!('policy' in q));assert(!('digest' in q));
 f.terminal({run_id:123,terminal:true,result:'SUCCESS',metrics:{actual_model:true,full_parameters:617426443,optimizer_steps:32,correct:48,tested:64,pair_both:20,pairs:32,checkpoint_committed:true,parent_unchanged:true,candidate_eligible:true,secret:'DO_NOT_PUBLISH'}});
 await f.runtime.tick(policy);await f.runtime.tick(policy);
 const t=await f.runtime.publicFeedback();assert.equal(t.last_terminal.eligible_research,true);assert.equal(t.last_terminal.optimizer_steps,32);assert(!JSON.stringify(t).includes('DO_NOT_PUBLISH'));
});

test('next distinct eligible review starts only after terminal reconciliation',async()=>{
 const alt={...spec,commit:'c'.repeat(40),digest:'d'.repeat(64)};
 const p=JSON.stringify({...JSON.parse(policy),translations:{curriculum:spec,rank:alt}});
 const f=fixture({state:{...publicState,total:12,stats:{...publicState.stats,rank:{n:6,mechanism_wins:3,mechanism_dev_sum:.18,mechanism_test_sum:.18}}}});
 assert.equal((await f.runtime.tick(p)).state,'SUBMITTED');
 assert.equal((await f.runtime.tick(p)).state,'RUNNING_OR_UNKNOWN');assert.equal(f.counts().submits,1);
 f.terminal({run_id:123,terminal:true,result:'FAILED'});
 assert.equal((await f.runtime.tick(p)).state,'TERMINAL');
 assert.equal((await f.runtime.tick(p)).state,'SUBMITTED');assert.equal(f.counts().submits,2);
 assert.equal((await f.runtime.tick(p)).state,'RUNNING_OR_UNKNOWN');assert.equal(f.counts().submits,2);
});
test('protected hold, missing policy and free-only guards remain',async()=>{
 const f=fixture();await f.storage.put('native-autonomous-v1',{version:1,attempts:[],pending:null,done:{},holdUntil:now+1,last:null});
 assert.equal((await f.runtime.tick(policy)).state,'QUOTA_HOLD');
 assert.equal(ownerPolicy(JSON.stringify({...JSON.parse(policy),paid_compute:true}),now),null);
 assert.equal(f.counts().submits,0);
});
test('public evidence uses authenticated fixed GitHub path and verified blob digest',async()=>{
 const raw=JSON.stringify(publicState),bytes=new TextEncoder().encode(raw),head=new TextEncoder().encode('blob '+bytes.length+String.fromCharCode(0));
 const combined=new Uint8Array(head.length+bytes.length);combined.set(head);combined.set(bytes,head.length);
 const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-1',combined)),b=>b.toString(16).padStart(2,'0')).join('');
 const state=await readPublic(async (url,opt)=>{assert.equal(new URL(url).host,'api.github.com');assert.equal(new URL(url).searchParams.get('ref'),'research/vincent-public-evolution-state');assert.equal(opt.redirect,'error');assert.equal(opt.headers.Authorization,'Bearer github_pat_fixture');return Response.json({content:btoa(raw),size:bytes.length,sha:digest});},'github_pat_fixture');
 assert.deepEqual(state,publicState);
});
