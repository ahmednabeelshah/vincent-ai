import './node-cloudflare.test-helper.js';
import test from 'node:test';
import assert from 'node:assert/strict';
const {makeGeneralDatabricksTransport,watcherViewACL}=await import('./general-databricks-transport.mjs');
const {cpuSettings}=await import('./cpu-research-runtime.mjs');

const EXECUTOR='15e99066-240e-4337-9ba3-c3bfdc164ed7',RUNNER='25bdd244-46f5-4d44-a661-d040d7624235';
const WATCHER='11111111-2222-3333-4444-555555555555';
const profile={commit:'a'.repeat(40),source_sha256:'b'.repeat(64),review_digest:'c'.repeat(64),accelerator:'CPU',timeout_seconds:0,notebook_path:'notebooks/research/cpu_example'};
const env=extra=>({VINCENT_GENERAL_EXEC_CLIENT_ID:EXECUTOR,VINCENT_GENERAL_EXEC_CLIENT_SECRET:'test-secret',
 VINCENT_GENERAL_EXECUTION_ENABLED:'true',VINCENT_GENERAL_SOURCE_AUTHORIZATION_MODE:'single-owner-v1',VINCENT_GENERAL_AUTHORIZATION_MODE:'owner-standing-v1',
 VINCENT_GENERAL_FREE_EDITION_POLICY:JSON.stringify({schema:'vincent-free-edition-enrollment-v1',host:'https://dbc-4f65fcb3-c7e8.cloud.databricks.com',
  workspace_id:'7474647262437809',account_id:'2183cafe-3540-4737-ac93-de3eb0d59d2b',edition:'FREE_EDITION',paid_compute:false,native_quota:true,authorization:'owner-standing',
  edition_evidence_sha256:'a739d20c8a958cca9b83763e0e11a81fb6b845075ebc635562c0d6192a7f5fcf',ownership_evidence_sha256:'7bb0d2a9200b6509e9722883c0542e95d1bc454d3d627b99eb139f835ab1173e'}),...extra});

// Records every request; `statuses` is consumed by jobs/create, one per call.
function workspace(extra,statuses=[]){
 const creates=[],paths=[];
 const reply=(body,status=200)=>new Response(JSON.stringify(body),{status});
 const fetcher=async(url,init)=>{
  const path=new URL(url).pathname;paths.push(path);
  if(path==='/oidc/v1/token')return reply({access_token:'t',token_type:'Bearer',expires_in:3600,scope:'jobs'});
  if(path==='/api/2.2/jobs/create'){creates.push(JSON.parse(init.body));const status=statuses.shift()??200;return reply(status===200?{job_id:7}:{},status);}
  return reply({});
 };
 return {creates,paths,api:makeGeneralDatabricksTransport(env(extra),{fetcher})};
}

test('a new CPU research job grants the watcher view only and changes nothing else',async()=>{
 const w=workspace({VINCENT_WATCHER_SP_ID:WATCHER});
 assert.equal(await w.api.createCPUResearch(profile),7);
 assert.equal(w.creates.length,1);
 const {access_control_list,...settings}=w.creates[0];
 assert.deepEqual(access_control_list,[{service_principal_name:WATCHER,permission_level:'CAN_VIEW'}]);
 assert.deepEqual(settings,cpuSettings(profile));
 assert.ok(w.paths.every(p=>['/oidc/v1/token','/api/2.2/jobs/list','/api/2.2/jobs/runs/list','/api/2.2/jobs/create'].includes(p)));
});

test('without a valid separate watcher identity no grant is sent',async()=>{
 for(const id of [undefined,'','all-users','users',EXECUTOR,RUNNER,WATCHER+' ']){
  assert.deepEqual(watcherViewACL({VINCENT_WATCHER_SP_ID:id}),{});
  const w=workspace({VINCENT_WATCHER_SP_ID:id});await w.api.createCPUResearch(profile);
  assert.deepEqual(w.creates,[cpuSettings(profile)]);
 }
});

test('a refused grant falls back to one create without it, so research is not blocked',async()=>{
 for(const status of [400,403,404]){
  const w=workspace({VINCENT_WATCHER_SP_ID:WATCHER},[status]);
  assert.equal(await w.api.createCPUResearch(profile),7);
  assert.equal(w.creates.length,2);assert.deepEqual(w.creates[1],cpuSettings(profile));
 }
});

test('ambiguous failures and failures without a grant are never retried',async()=>{
 for(const status of [429,500,503]){
  const w=workspace({VINCENT_WATCHER_SP_ID:WATCHER},[status]);
  await assert.rejects(w.api.createCPUResearch(profile));assert.equal(w.creates.length,1);
 }
 const w=workspace({},[400]);
 await assert.rejects(w.api.createCPUResearch(profile));assert.equal(w.creates.length,1);
});
