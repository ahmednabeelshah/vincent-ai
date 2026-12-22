import test from 'node:test';
import assert from 'node:assert/strict';
import {registerHooks} from 'node:module';
// Only Cloudflare's runtime base classes are stubbed; the actual production
// transport and all authorization dependencies are imported unchanged.
registerHooks({resolve(specifier,context,next){
 if(specifier==='cloudflare:workers')return {shortCircuit:true,url:'data:text/javascript,export class WorkflowEntrypoint {}; export class DurableObject {}; export class WorkerEntrypoint {};'};
 return next(specifier,context);
}});
const {makeGeneralDatabricksTransport,validSubmitPayload}=await import('./general-databricks-transport.mjs');

const env={VINCENT_GENERAL_EXEC_CLIENT_ID:'15e99066-240e-4337-9ba3-c3bfdc164ed7',VINCENT_GENERAL_EXEC_CLIENT_SECRET:'fixture-only',VINCENT_GENERAL_EXECUTION_ENABLED:'true'};
const clock=()=>1000;
function fixture(responses) {
 const calls=[];let grants=0;
 const api=makeGeneralDatabricksTransport(env,{clock,fetcher:async(url,opts)=>{
  const u=new URL(url);
  assert.equal(u.origin,'https://dbc-4f65fcb3-c7e8.cloud.databricks.com');
  assert.equal(opts.redirect,'error');
  if(u.pathname==='/oidc/v1/token'){
   assert.equal(opts.body,'grant_type=client_credentials&scope=jobs');
   grants++;
   return Response.json({access_token:'fixture-'+grants,token_type:'Bearer',expires_in:3600,scope:'jobs'});
  }
  calls.push({method:opts.method,route:u.pathname,auth:opts.headers.Authorization});
  const next=responses.shift();
  if(next instanceof Error)throw next;
  if(typeof next==='number')return new Response('',{status:next});
  return Response.json(next);
 }});
 return {api,calls,grants:()=>grants};
}
const run={run_id:42,state:{life_cycle_state:'TERMINATED'}};
test('401 on an authorized GET renews same grant once',async()=>{
 const f=fixture([401,run]);
 assert.deepEqual(await f.api.getRun(42),run);
 assert.equal(f.grants(),2);
 assert.deepEqual(f.calls.map(x=>x.auth),['Bearer fixture-1','Bearer fixture-2']);
});
test('persistent 401 does not loop or expand scope',async()=>{
 const f=fixture([401,401,run]);
 await assert.rejects(f.api.getRun(42),e=>e.httpStatus===401);
 assert.equal(f.grants(),2);assert.equal(f.calls.length,2);
});
test('transient read recovers, bounded to three attempts',async()=>{
 const f=fixture([503,new TypeError('network'),run]);
 assert.deepEqual(await f.api.getRun(42),run);
 assert.equal(f.grants(),1);assert.equal(f.calls.length,3);
 const g=fixture([503,503,503,run]);
 await assert.rejects(g.api.getRun(42),e=>e.httpStatus===503);
 assert.equal(g.calls.length,3);
});
test('403, 429, 404 and invalid reply remain holds',async()=>{
 for(const status of [403,429,404]){
  const f=fixture([status,run]);
  await assert.rejects(f.api.getRun(42),e=>e.httpStatus===status);
  assert.equal(f.calls.length,1);assert.equal(f.grants(),1);
 }
 const f=fixture([{run_id:43},run]);
 await assert.rejects(f.api.getRun(42));assert.equal(f.calls.length,1);
});
test('failed job mutation is never retried or renewed',async()=>{
 const sha='a'.repeat(40),digest='b'.repeat(64);
 const payload={run_name:'vincent-general-'+'a'.repeat(32),idempotency_token:digest,timeout_seconds:600,run_as:{service_principal_name:'25bdd244-46f5-4d44-a661-d040d7624235'},git_source:{git_url:'https://github.com/ahmednabeelshah/vincent-ai',git_provider:'gitHub',git_commit:sha},environments:[{environment_key:'gpu',spec:{base_environment:'databricks_ai_v6'}}],tasks:[{task_key:'validate',timeout_seconds:600,max_retries:0,disable_auto_optimization:true,compute:{hardware_accelerator:'GPU_1xA10'},environment_key:'gpu',notebook_task:{source:'GIT',notebook_path:'notebooks/research/fixture.py',base_parameters:{REPO_COMMIT:sha,EXPECT_NOTEBOOK_SHA256:digest,EXPECT_CONFIG_SHA256:digest,VINCENT_CONFIG_PATH:'configs/fixture.json',ALLOW_A10G_FALLBACK:'no',RUN:'yes',DRY_RUN:'no',CONFIRM_GPU:'I-AUTHORIZE-GPU-VALIDATION',AUTH_EXPIRES_UNIX:'9999'}}}]};
 assert.equal(validSubmitPayload(payload),true);
 for(const failure of [401,503,new TypeError('uncertain')]){
  const f=fixture([{runs:[]},failure,{run_id:123}]);
  await assert.rejects(f.api.submitApprovedPayload(payload));
  assert.deepEqual(f.calls.map(x=>x.method),['GET','POST']);
  assert.equal(f.grants(),1);
 }
});
