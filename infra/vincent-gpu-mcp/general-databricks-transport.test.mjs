import test from 'node:test';
import assert from 'node:assert/strict';
import {makeGeneralDatabricksTransport,validSubmitPayload} from './general-databricks-transport.mjs';
import {buildJobPayload} from './general-execution-controller.mjs';
const now=1797000000,host='https://dbc-4f65fcb3-c7e8.cloud.databricks.com';
const env={VINCENT_GENERAL_EXEC_CLIENT_ID:'15e99066-240e-4337-9ba3-c3bfdc164ed7',VINCENT_GENERAL_EXEC_CLIENT_SECRET:'test',VINCENT_GENERAL_EXECUTION_ENABLED:'true'};
const payload=()=>buildJobPayload({approval_sha256:'a'.repeat(64),manifest:{notebook_path:'notebooks/test.ipynb',config_path:'configs/test.yaml',base_parameters:{},plan:{approval_id:'b'.repeat(32),repo_commit:'c'.repeat(40),notebook_sha256:'d'.repeat(64),config_sha256:'e'.repeat(64),timeout_seconds:1800,operation:'validate',platform:'a10g',expires:now+3600}}});
function setup({overrides={},list=[],submit={run_id:4},tokenScope='jobs'}={}){
 const calls=[];let pages=0;
 const api=makeGeneralDatabricksTransport({...env,...overrides},{clock:()=>now,fetcher:async(u,o)=>{
  calls.push({url:u,method:o.method,body:o.body,redirect:o.redirect});
  if(u===host+'/oidc/v1/token')return Response.json({access_token:'test-token',token_type:'Bearer',expires_in:300,scope:tokenScope});
  if(u.startsWith(host+'/api/2.2/jobs/runs/list?'))return Response.json(list[pages++]||{runs:[]});
  if(u===host+'/api/2.2/jobs/runs/submit')return Response.json(submit);
  if(u.includes('/get?'))return Response.json({run_id:4});
  throw Error('Unexpected endpoint');
 }});return {api,calls};
}
test('secondary executor only, credential is required',()=>{assert.throws(()=>makeGeneralDatabricksTransport({}));assert.throws(()=>makeGeneralDatabricksTransport({...env,VINCENT_GENERAL_EXEC_CLIENT_ID:'00000000-0000-0000-0000-000000000000'}));});
test('exact single bounded GPU payload',()=>{assert.equal(validSubmitPayload(payload()),true);for(const p of [{...payload(),timeout_seconds:1},{...payload(),run_as:{service_principal_name:'other'}},{...payload(),tasks:[]},{...payload(),git_source:{git_url:'https://other.example',git_provider:'gitHub',git_commit:'a'.repeat(40)}}])assert.equal(validSubmitPayload(p),false);});
test('execution disabled or expired before any network requests',async()=>{const a=setup({overrides:{VINCENT_GENERAL_EXECUTION_ENABLED:'false'}});await assert.rejects(()=>a.api.submitApprovedPayload(payload()));assert.equal(a.calls.length,0);const b=setup();const p=payload();p.tasks[0].notebook_task.base_parameters.AUTH_EXPIRES_UNIX=String(now);await assert.rejects(()=>b.api.submitApprovedPayload(p));assert.equal(b.calls.length,0);});
test('active inventory paginated; active job prevents write',async()=>{const x=setup({list:[{runs:[],next_page_token:'page2'},{runs:[{run_id:8,state:{life_cycle_state:'RUNNING'}}]}]});await assert.rejects(()=>x.api.submitApprovedPayload(payload()));assert.equal(x.calls.filter(c=>c.url.includes('/submit')).length,0);assert.ok(x.calls.some(c=>c.url.includes('page_token=page2')));});
test('ambiguous pagination denied',async()=>{const x=setup({list:[{runs:[],has_more:true}]});await assert.rejects(()=>x.api.submitApprovedPayload(payload()));assert.equal(x.calls.filter(c=>c.url.includes('/submit')).length,0);});
test('exact documented submit path with no redirects',async()=>{const x=setup();assert.deepEqual(await x.api.submitApprovedPayload(payload()),{run_id:4});const c=x.calls.filter(c=>c.url.includes('/submit'));assert.equal(c.length,1);assert.equal(c[0].method,'POST');assert.deepEqual(JSON.parse(c[0].body),payload());assert.ok(x.calls.every(c=>c.redirect==='error'));});
test('ambiguous submit result fails without repeat',async()=>{const x=setup({submit:{run_id:null}});await assert.rejects(()=>x.api.submitApprovedPayload(payload()));assert.equal(x.calls.filter(c=>c.url.includes('/submit')).length,1);});
test('broad token rejected before submit',async()=>{const x=setup({tokenScope:'all-apis'});await assert.rejects(()=>x.api.submitApprovedPayload(payload()));assert.equal(x.calls.length,1);});

test('HTTP status diagnostic does not include upstream body',async()=>{const api=makeGeneralDatabricksTransport(env,{fetcher:async(u)=>u.endsWith('/token')?Response.json({access_token:'test-token',token_type:'Bearer',expires_in:300,scope:'jobs'}):new Response('private output',{status:403})});await assert.rejects(()=>api.getOutput(123),e=>e.httpStatus===403&&!e.message.includes('private'));});
