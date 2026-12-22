import './node-cloudflare.test-helper.js';
import test from 'node:test';
import assert from 'node:assert/strict';
import {generateKeyPairSync,sign} from 'node:crypto';
const {createWorker,makeAuthenticator}=await import('./general-worker.mjs');
const resource='https://vincent-general-mcp.shahnabeel9210.workers.dev/mcp';
const issuer='https://example.auth0.com/';
const env={MCP_PUBLIC_URL:resource,AUTH0_ISSUER:issuer,AUTH0_ALLOWED_SUB:'owner',AUTH0_CLIENT_ID:'chatgpt',AUTH0_CLAUDE_CLIENT_ID:'claude',AUTH0_OPENCODE_CLIENT_ID:'opencode'};
const time=1700000000000;
const {privateKey,publicKey}=generateKeyPairSync('rsa',{modulusLength:2048});
const jwk={...publicKey.export({format:'jwk'}),kid:'test',alg:'RS256',use:'sig'};
const authenticate=makeAuthenticator(async()=>Response.json({keys:[jwk]}),()=>time);
function token(azp,overrides={}){
 const head=Buffer.from(JSON.stringify({alg:'RS256',kid:'test'})).toString('base64url');
 const payload=Buffer.from(JSON.stringify({iss:issuer,sub:'owner',aud:resource,azp,iat:time/1000-1,exp:time/1000+60,scope:'vincent:read vincent:execute vincent:checkpoint:read',...overrides})).toString('base64url');
 return 'Bearer '+head+'.'+payload+'.'+sign('RSA-SHA256',Buffer.from(head+'.'+payload),privateKey).toString('base64url');
}
let probes=0;
const worker=createWorker({authenticate,connectionProbe:async()=>{probes++;return {databricks_oauth_verified:true}}});
async function call(t,method,params={},e=env){return worker.fetch(new Request(resource,{method:'POST',headers:{Authorization:t,'Content-Type':'application/json'},body:JSON.stringify({jsonrpc:'2.0',id:1,method,params})}),e)}
test('dedicated client discovers only probe; executes read only',async()=>{
 const t=token('opencode');
 assert.equal((await (await call(t,'initialize',{protocolVersion:'2025-11-25'})).json()).result.serverInfo.name,'vincent-general-mcp');
 assert.deepEqual((await (await call(t,'tools/list')).json()).result.tools.map(x=>x.name),['vincent_general_connection_probe']);
 const probe=await (await call(t,'tools/call',{name:'vincent_general_connection_probe',arguments:{}})).json();
 assert.equal(JSON.parse(probe.result.content[0].text).databricks_oauth_verified,true);
 for(const name of ['vincent_general_execute','vincent_general_execute_job','vincent_general_reconcile','vincent_general_checkpoint_authorize','vincent_general_run_status','vincent_general_cpu_prepare'])assert.ok((await (await call(t,'tools/call',{name,arguments:{}})).json()).error);
 assert.equal(probes,1);
});
test('unknown, wrong subject, audience, scope, expired and disabled clients rejected',async()=>{
 for(const t of [token('unknown'),token('opencode',{sub:'other'}),token('opencode',{aud:'other'}),token('opencode',{scope:'vincent:execute'}),token('opencode',{exp:time/1000})])assert.equal((await call(t,'tools/list')).status,401);
 assert.equal((await call(token('opencode'),'tools/list',{}, {...env,AUTH0_OPENCODE_CLIENT_ID:''})).status,401);
});
test('legacy client discovery preserved even duplicate optional binding',async()=>{
 for(const id of ['chatgpt','claude']){
  const old=await (await call(token(id),'tools/list',{}, {...env,AUTH0_OPENCODE_CLIENT_ID:''})).json();
  const next=await (await call(token(id),'tools/list',{}, {...env,AUTH0_OPENCODE_CLIENT_ID:id})).json();
  assert.deepEqual(next,old);assert.ok(old.result.tools.length>1);
 }
});

test('candidate CPU tool requires dedicated client, read, CPU scope and configured gate',async()=>{
 let calls=0;
 const candidate=createWorker({authenticate,connectionProbe:async()=>({}),openCPU:{configured:e=>e.TEST_GATE===true,call:async()=>{calls++;return {status:'TEST_ONLY'}}}});
 const rpc=async(t,e,method,params={})=>(await candidate.fetch(new Request(resource,{method:'POST',headers:{Authorization:t,'Content-Type':'application/json'},body:JSON.stringify({jsonrpc:'2.0',id:1,method,params})}),e)).json();
 const cfg={...env,TEST_GATE:true},params={name:'vincent_opencode_cpu',arguments:{action:'submit',request_id:'a'.repeat(32)}};
 const scopes='vincent:read vincent:cpu:execute';
 const t=token('opencode',{scope:scopes});
 assert.equal((await rpc(t,cfg,'tools/list')).result.tools.at(-1).name,'vincent_opencode_cpu');
 await rpc(t,env,'tools/call',params);
 await rpc(token('opencode'),cfg,'tools/call',params);
 await rpc(token('opencode',{scope:'vincent:cpu:execute'}),cfg,'tools/call',params);
 for(const id of ['chatgpt','claude'])await rpc(token(id,{scope:scopes}),cfg,'tools/call',params);
 assert.equal(calls,0);
 await rpc(t,cfg,'tools/call',params);assert.equal(calls,1);
});
