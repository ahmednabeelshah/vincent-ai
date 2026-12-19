import './node-cloudflare.test-helper.js';
import test from 'node:test';
import assert from 'node:assert/strict';
const variants=['./general-worker.mjs','./general-worker.deployed.mjs'];
const url='https://vincent-general-mcp.shahnabeel9210.workers.dev/mcp';
const env={MCP_PUBLIC_URL:url,AUTH0_ISSUER:'https://test.example/',AUTH0_ALLOWED_SUB:'fixture-owner',AUTH0_CLIENT_ID:'fixture-client',
 VINCENT_GENERAL_EXECUTION_ENABLED:'true',VINCENT_GENERAL_SOURCE_AUTHORIZATION_MODE:'single-owner-v1',VINCENT_GENERAL_AUTHORIZATION_MODE:'owner-standing-v1',
 VINCENT_GENERAL_EXEC_CLIENT_ID:'15e99066-240e-4337-9ba3-c3bfdc164ed7',
 VINCENT_GENERAL_FREE_EDITION_POLICY:JSON.stringify({schema:'vincent-free-edition-enrollment-v1',host:'https://dbc-4f65fcb3-c7e8.cloud.databricks.com',workspace_id:'7474647262437809',account_id:'2183cafe-3540-4737-ac93-de3eb0d59d2b',edition:'FREE_EDITION',paid_compute:false,native_quota:true,authorization:'owner-standing',edition_evidence_sha256:'a739d20c8a958cca9b83763e0e11a81fb6b845075ebc635562c0d6192a7f5fcf',ownership_evidence_sha256:'7bb0d2a9200b6509e9722883c0542e95d1bc454d3d627b99eb139f835ab1173e'})};
const args={commit:'a'.repeat(40),path:'notebooks/research/cpu_example.py',ci_run:123,digest:'c'.repeat(64)};
const profile={commit:args.commit,source_sha256:'b'.repeat(64),review_digest:args.digest,notebook_path:args.path.slice(0,-3),accelerator:'CPU',timeout_seconds:0};
const ready={status:'SCOPED_EVIDENCE_VERIFIED',runner_verified:true,volume_read_write_verified:true,general_executor_oauth_verified:true,visible_active_count:0,both_registries_idle:true};
for(const variant of variants){
 const {createWorker}=await import(variant);
 function fixture({exec=true,active=0,envPatch={}}={}){
  let mutations=0,verified=0;
  const api={findCPUResearch:async()=>null,listActiveRuns:async()=>[],createCPUResearch:async()=>{mutations++;throw Error('must not create')},startCPUResearch:async()=>{mutations++;throw Error('must not start')}};
  const journal={current:async()=>({status:'IDLE'}),reserve:async()=>{mutations++;throw Error('must not reserve')}};
  const worker=createWorker({authenticate:async(_h,_cfg,scope)=>scope==='vincent:read'||(exec&&scope==='vincent:execute'),standingFactory:()=>null,researchFactory:()=>({api,journal,inspect:async()=>({...ready,visible_active_count:active}),verify:async(_env,p)=>{verified++;assert.equal(p.action,'prepare');assert.equal(p.digest,args.digest);return profile;}})});
  async function call(method,params={}){
   const r=await worker.fetch(new Request(url,{method:'POST',headers:{'Content-Type':'application/json','Authorization':'Bearer fixture'},body:JSON.stringify({jsonrpc:'2.0',id:1,method,params})}),{...env,...envPatch});
   return r.json();
  }
  return {call,mutations:()=>mutations,verified:()=>verified};
 }
 const cpu=(f,a=args)=>f.call('tools/call',{name:'vincent_general_cpu_prepare',arguments:a});
 const payload=r=>JSON.parse(r.result.content[0].text);
 test(variant+' discovers explicit read-only CPU preflight and existing submit',async()=>{
  const f=fixture(),r=await f.call('tools/list');
  const def=r.result.tools.find(x=>x.name==='vincent_general_cpu_prepare');
  assert.equal(def.annotations.readOnlyHint,true);
  assert.equal(def.inputSchema.additionalProperties,false);
  assert.match(r.result.tools.find(x=>x.name==='vincent_general_execute_job').description,/research-cpu-v1/);
  assert.equal(f.mutations(),0);
  assert.equal(f.verified(),0);
 });
 test(variant+' PREPARE reaches exact existing CPU broker without any mutations',async()=>{
  const f=fixture(),r=payload(await cpu(f));
  assert.equal(r.status,'READY');assert.equal(r.compute_submitted,false);assert.equal(r.paid_compute,false);assert.equal(r.accelerator,'CPU');assert.equal(f.mutations(),0);assert.equal(f.verified(),1);
  const previous=payload(await f.call('tools/call',{name:'vincent_general_execute_job',arguments:{workload_id:'research-cpu-v1',request_id:args.digest.slice(0,32),timeout_seconds:0,parameters:{...args,action:'prepare'}}}));
  assert.deepEqual(previous,r);
 });
 test(variant+' rejects action injection, GPU paths, malformed review, disabled route and missing execute scope',async()=>{
  const f=fixture();
  for(const a of [{...args,action:'submit'},{...args,workload_id:'research-v1'},{...args,timeout_seconds:600},{...args,path:'notebooks/research/gpu_example.py'},{...args,digest:'bad'},{...args,ci_run:0}]){
   assert.equal((await cpu(f,a)).error.code,-32602);
  }
  assert.equal(f.verified(),0);assert.equal(f.mutations(),0);
  const denied=fixture({exec:false});assert.equal(payload(await cpu(denied)).status,'DENIED');assert.equal(denied.verified(),0);
  const disabled=fixture({envPatch:{VINCENT_GENERAL_EXECUTION_ENABLED:'false'}});assert.equal(payload(await cpu(disabled)).status,'DENIED');assert.ok(!(await disabled.call('tools/list')).result.tools.some(x=>x.name==='vincent_general_cpu_prepare'));
 });
 test(variant+' active provider job stays on HOLD',async()=>{
  const f=fixture({active:1});assert.equal(payload(await cpu(f)).status,'HOLD_READINESS');assert.equal(f.mutations(),0);
 });
}
