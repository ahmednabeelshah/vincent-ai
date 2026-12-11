import test from 'node:test';
import assert from 'node:assert/strict';
import {PIN,grant,payload,ownRun,readinessOK,createWorker,makeDatabricks,VincentRunRegistry} from './worker.mjs';
const now=1800000000;
const g={stage:'train',platform:'rtx6000',mode:'optimized',timeout_seconds:14400,not_before:now-60,expires:now+3600,validation_run_id:905205669370426,license_ack:'Owner verified license acknowledgment'};
const env={MCP_PUBLIC_URL:'https://test.example/mcp',AUTH0_ISSUER:'https://tenant.example/',AUTH0_ALLOWED_SUB:'auth0|owner',AUTH0_CLIENT_ID:'client',VINCENT_GPU_GRANT:JSON.stringify(g)};
const run=(id=PIN.known_runs[0],state='TERMINATED')=>({run_id:id,state:{life_cycle_state:state,result_state:'SUCCESS'},tasks:[{run_id:99,task_key:'readiness',state:{life_cycle_state:state,result_state:'SUCCESS'}}]});
const report={verdict:'READY',repo_commit:PIN.commit,first_unpassed_gate:null,ready_profiles:['rtx6000_optimized'],fingerprint:{class:'rtx_pro_6000_blackwell'},gates:Object.fromEntries(Array.from({length:15},(_,i)=>[i+1,{status:'PASS'}]))};
const req=(name,args={},header='Bearer read')=>new Request('https://test.example/mcp',{method:'POST',headers:{Authorization:header,'Content-Type':'application/json'},body:JSON.stringify({jsonrpc:'2.0',id:1,method:'tools/call',params:{name,arguments:args}})});
const auth=async(h,c,s='vincent:read')=>h==='Bearer execute'||(h==='Bearer read'&&s==='vincent:read');
function memoryRegistry(){
 const entries=new Map();
 const storage={get:key=>entries.get(key),put:(key,value)=>entries.set(key,value),delete:key=>entries.delete(key)};
 storage.transaction=async operation=>operation(storage);
 return new VincentRunRegistry({storage});
}
const enable={VINCENT_RUN_REGISTRY:{getByName:()=>memoryRegistry()},...env,VINCENT_GPU_EXECUTION_ENABLED:'true',VINCENT_GPU_ACL_ATTESTED:'true',VINCENT_GPU_BUDGET_ATTESTED:'true'};
const mock=(over={})=>({getRun:async id=>run(id),getOutput:async()=>({notebook_output:{result:JSON.stringify(report)}}),getRepo:async()=>({url:PIN.repository,path:PIN.root,head_commit_id:PIN.commit}),getNotebook:async()=>({object_type:'NOTEBOOK'}),submit:async()=>({run_id:1234}),...over});
const body=async r=>(await r.json()).result;
const call=async(w,n,a={},e=env,h='Bearer read')=>body(await w.fetch(req(n,a,h),e));
test('grant rejects expiration, extra keys, oversize timeout, unapproved validation ID, A10 optimized',()=>{
 assert.deepEqual(grant(env,now),g);
 for(const patch of [{expires:now},{extra:true},{timeout_seconds:43201},{validation_run_id:123},{platform:'a10g'},{license_ack:''}])assert.throws(()=>grant({...env,VINCENT_GPU_GRANT:JSON.stringify({...g,...patch})},now));
});
test('plan pins exact notebook, GPU, commit, no fallback, no retries; idempotency remains stable',async()=>{
 const p=await payload(g,now),q=await payload(g,now+60);assert.equal(p.idempotency_token,q.idempotency_token);
 assert.equal(p.tasks.length,1);assert.equal(p.tasks[0].compute.hardware_accelerator,'GPU_1xRTX6000');assert.equal(p.tasks[0].max_retries,0);
 const b=p.tasks[0].notebook_task.base_parameters;assert.equal(b.REPO_COMMIT,PIN.commit);assert.equal(b.EXPECT_NOTEBOOK_SHA256,PIN.train_sha);assert.equal(b.ALLOW_A10G_FALLBACK,'no');assert.equal(b.STAGES,'all');assert.equal(b.RECEIPT_DIR,PIN.ckpt+'/receipts');assert.equal(b.AUTH_EXPIRES_UNIX,String(g.expires));
});
test('readiness must be real expected profile, commit, hardware and complete gate evidence',()=>{
 assert.equal(readinessOK(report,g),true);
 for(const patch of [{verdict:'SIMULATED_READY'},{repo_commit:'bad'},{ready_profiles:['rtx6000_conservative']},{fingerprint:{class:'a10g'}},{gates:{...report.gates,12:{status:'NOT_APPLICABLE'}}}])assert.equal(readinessOK({...report,...patch},g),false);
});
test('arbitrary run IDs and unexpected task rejected',()=>{assert.equal(ownRun(run(),PIN.known_runs[0]).run_id,PIN.known_runs[0]);assert.throws(()=>ownRun(run(42),42));assert.throws(()=>ownRun({...run(),tasks:[{run_id:99,task_key:'other'}]},PIN.known_runs[0]));});
test('unconfigured worker and unauthorized client fail closed',async()=>{
 const w=createWorker({authenticate:auth,apiFactory:()=>{throw Error('must not call');},now:()=>now});
 assert.equal((await w.fetch(req('vincent_gpu_capabilities'),{})).status,503);
 assert.equal((await w.fetch(req('vincent_gpu_capabilities',{},'bad'),env)).status,401);
});
test('read scope sees known run but cannot submit; disabled flags deny execution',async()=>{
 let submits=0;const w=createWorker({authenticate:auth,apiFactory:()=>mock({submit:async()=>{submits++;return {run_id:1234}}}),now:()=>now});
 const s=await call(w,'vincent_gpu_status',{run_id:PIN.known_runs[0]});assert.equal(JSON.parse(s.content[0].text).report.verdict,'READY');
 const prep=JSON.parse((await call(w,'vincent_gpu_prepare')).content[0].text);
 assert.equal(prep.enabled,false);assert.ok(prep.plan_id);
 assert.equal((await call(w,'vincent_gpu_submit',{plan_id:prep.plan_id},enable)).isError,true);
 assert.equal((await call(w,'vincent_gpu_submit',{plan_id:prep.plan_id},env,'Bearer execute')).isError,true);
 assert.equal(submits,0);
});
test('successful mocked submission requires execution scope, flags, exact grant and passed baseline',async()=>{
 let sent;const w=createWorker({authenticate:auth,apiFactory:()=>mock({submit:async p=>{sent=p;return {run_id:1234}}}),now:()=>now});
 const p=JSON.parse((await call(w,'vincent_gpu_prepare',{},enable)).content[0].text);
 const r=await call(w,'vincent_gpu_submit',{plan_id:p.plan_id},enable,'Bearer execute');
 assert.equal(JSON.parse(r.content[0].text).run_id,1234);assert.equal(sent.tasks[0].task_key,'train');
});
test('active run, bad report, wrong repo and invalid plan prevent submission',async()=>{
 let submits=0;
 for(const overrides of [{getRun:async id=>run(id,'RUNNING')},{getOutput:async()=>({notebook_output:{result:'{}'}})},{getRepo:async()=>({url:PIN.repository,path:PIN.root,head_commit_id:'wrong'})}]){
  const w=createWorker({authenticate:auth,apiFactory:()=>mock({...overrides,submit:async()=>{submits++;return {run_id:123}}}),now:()=>now});
  assert.equal((await call(w,'vincent_gpu_submit',{plan_id:'vincent-v8-mcp-train-rtx6000-optimized-68ce556'},enable,'Bearer execute')).isError,true);
 }
 assert.equal(submits,0);
});
test('OAuth requests only jobs workspace, fixed host, no redirects; credentials not returned',async()=>{
 const calls=[];const api=makeDatabricks({VINCENT_GPU_CLIENT_ID:'00000000-0000-0000-0000-000000000001',VINCENT_GPU_CLIENT_SECRET:'testsecret'},async(u,o)=>{calls.push([u,o]);return new Response(JSON.stringify(u.endsWith('/token')?{access_token:'test-access-token',token_type:'Bearer',expires_in:3600,scope:'jobs workspace'}:run()),{status:200});});
 assert.equal((await api.getRun(PIN.known_runs[0])).run_id,PIN.known_runs[0]);
 assert.equal(calls.length,2);assert.equal(calls[0][1].body,'grant_type=client_credentials&scope=jobs%20workspace');assert.ok(calls.every(([u,o])=>u.startsWith(PIN.host+'/')&&o.redirect==='error'));
});

const a10=PIN.a10_recovery;
const a10Env={...env,VINCENT_GPU_GRANT:'',VINCENT_GPU_A10_STATUS_RUN_ID:String(a10.run_id)};
const recoveryRun={
 run_id:a10.run_id,job_id:a10.job_id,run_name:a10.name,
 state:{life_cycle_state:'TERMINATED',result_state:'SUCCESS',state_message:'private'},
 tasks:Object.entries(a10.tasks).map(([task_key,run_id])=>({
  task_key,run_id,state:{life_cycle_state:'TERMINATED',result_state:'SUCCESS'},notebook_task:{private:true}
 }))
};
test('owner-configured A10 status survives the training grant and exposes only structured state',async()=>{
 const reads=[];
 const w=createWorker({authenticate:auth,apiFactory:()=>mock({
  getRun:async id=>{reads.push(id);return recoveryRun;},
  getOutput:async()=>assert.fail('status-only registration must not fetch notebook output'),
  submit:async()=>assert.fail('status-only registration must not submit')
 }),now:()=>now});
 const res=await call(w,'vincent_gpu_status',{run_id:a10.run_id},a10Env);
 assert.deepEqual(JSON.parse(res.content[0].text),{
  run_id:a10.run_id,state:{life_cycle_state:'TERMINATED',result_state:'SUCCESS'},
  tasks:Object.entries(a10.tasks).map(([key,run_id])=>({key,run_id,life_cycle_state:'TERMINATED',result_state:'SUCCESS'}))
 });
 assert.deepEqual(reads,[a10.run_id]);
 for(const id of [a10.tasks.train,555]){
  assert.equal((await call(w,'vincent_gpu_status',{run_id:id},a10Env)).isError,true);
 }
 assert.equal((await call(w,'vincent_gpu_status',{run_id:a10.run_id},{...a10Env,VINCENT_GPU_A10_STATUS_RUN_ID:''})).isError,true);
 assert.equal((await w.fetch(req('vincent_gpu_status',{run_id:a10.run_id},'invalid'),a10Env)).status,401);
 assert.equal((await call(w,'vincent_gpu_submit',{plan_id:a10.name},a10Env,'Bearer execute')).isError,true);
 assert.deepEqual(reads,[a10.run_id]);
});

test('A10 status fails closed for wrong job, plan, or task identity',async()=>{
 const mutations=[
  {job_id:123},{run_id:456},{run_name:'different'},
  {tasks:recoveryRun.tasks.slice(0,1)},
  {tasks:[recoveryRun.tasks[0],{...recoveryRun.tasks[1],run_id:123}]}
 ];
 for(const patch of mutations){
  const w=createWorker({authenticate:auth,apiFactory:()=>mock({
   getRun:async()=>({...recoveryRun,...patch})
  }),now:()=>now});
  assert.equal((await call(w,'vincent_gpu_status',{run_id:a10.run_id},a10Env)).isError,true);
 }
});

test('registry retains run ownership and blocks other submissions until verified terminal reconciliation',async()=>{
 const registry=memoryRegistry();
 const first={id:'first',grant:{stage:'train',platform:'a10g',mode:'conservative'}};
 assert.deepEqual(await registry.claim(first),{kind:'claimed'});
 assert.equal((await registry.claim(first)).kind,'pending');
 assert.equal((await registry.claim({id:'second'})).kind,'busy');
 await registry.record('first',42);
 assert.equal((await registry.lookup(42)).id,'first');
 assert.deepEqual(await registry.claim(first),{kind:'existing',run_id:42});
 await registry.finish('first',100);
 assert.equal((await registry.claim({id:'second'})).kind,'busy');
 await registry.finish('first',42);
 assert.equal((await registry.claim({id:'second'})).kind,'claimed');
 assert.equal((await registry.lookup(42)).id,'first');
});
