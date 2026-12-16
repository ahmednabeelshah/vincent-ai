import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import './node-cloudflare.test-helper.js';
const {createWorker} = await import('./general-worker.mjs');
const origin='https://vincent-general-mcp.shahnabeel9210.workers.dev';
const transport=readFileSync(new URL('./general-databricks-transport.mjs',import.meta.url),'utf8');
const runner=/const RUNNER='([^']+)'/.exec(transport)[1];
const cp='native_sampled_recovery_v9b/', inputs='native_unification_inputs_v2/', manifest=cp+'provenance_manifest.json';
const names=[manifest,cp+'VINCent_COMPLETE.json',cp+'config.json',cp+'tokenizer.json',cp+'model.safetensors.index.json',cp+'model-00001.safetensors',inputs+'corpus/reference-structured-clean.jsonl',inputs+'corpus/receipt.json',inputs+'validation/data/quant/corpus_v1/validation.jsonl',inputs+'validation/data/quant/real_v2/validation.jsonl'];
const inv=Object.fromEntries(names.map(n=>[n,{size:4,sha256:'a'.repeat(64)}]));
inv[manifest].sha256='bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661';inv[names[5]].size=839101642;
const env={MCP_PUBLIC_URL:origin+'/mcp',AUTH0_ISSUER:'https://example.invalid/',AUTH0_ALLOWED_SUB:'fixture',AUTH0_CLIENT_ID:'fixture',VINCENT_CHECKPOINT_EXPORT_CLIENT_ID:runner,VINCENT_CHECKPOINT_EXPORT_CLIENT_SECRET:'fixture-secret',VINCENT_CHECKPOINT_FREE_TRANSFER_VERIFIED:'true',VINCENT_CHECKPOINT_EXPORT_INVENTORY:JSON.stringify(inv)};
const authorize=async (header,cfg,scope)=>header==='Bearer fixture-full'||header==='Bearer fixture-read'&&scope==='vincent:read';
const worker=createWorker({authenticate:authorize});
function rpc(method,params,token='fixture-full',e=env){return worker.fetch(new Request(origin+'/mcp',{method:'POST',headers:{Authorization:'Bearer '+token,'Content-Type':'application/json'},body:JSON.stringify({jsonrpc:'2.0',id:1,method,params})}),e);}
const live={...env,VINCENT_CHECKPOINT_EXPORT_ENABLED:'true'};
const route=origin+'/v1/checkpoint-export/'+manifest;
const lm='Wed, 16 Dec 2026 00:00:00 GMT';
test('disabled default preserves legacy tool discovery and rejects export',async()=>{
 const legacy=(await (await rpc('tools/list',{})).json()).result.tools.map(t=>t.name);
 const enabledRead=(await (await rpc('tools/list',{},'fixture-read',live)).json()).result.tools.map(t=>t.name);
 assert.deepEqual(legacy,enabledRead);assert(legacy.includes('vincent_general_run_status'));assert(!legacy.includes('vincent_general_checkpoint_probe'));
 assert.equal((await worker.fetch(new Request(route,{method:'HEAD',headers:{Authorization:'Bearer fixture-full'}}),env)).status,503);
});
test('owner authorization, raw binary and metadata probe without real network',async()=>{
 const old=globalThis.fetch;let calls=[];
 globalThis.fetch=async(url,opts)=>{calls.push({url,opts});if(url.endsWith('/oidc/v1/token'))return new Response(JSON.stringify({access_token:'fixture-token',token_type:'Bearer',expires_in:300,scope:'files'}));if(opts.method==='HEAD')return new Response(null,{status:200,headers:{'Last-Modified':lm,'Content-Length':'4'}});return new Response(new Uint8Array([1,2,3,4]),{status:206,headers:{'Last-Modified':lm,'Content-Length':'4','Content-Range':'bytes 0-3/4'}});};
 try{
  assert.equal((await worker.fetch(new Request(route,{method:'HEAD',headers:{Authorization:'Bearer fixture-read'}}),live)).status,401);
  assert.equal((await worker.fetch(new Request(route+'?bad=1',{method:'HEAD',headers:{Authorization:'Bearer fixture-full'}}),live)).status,403);
  assert.equal(calls.length,0);
  const tools=(await(await rpc('tools/list',{},'fixture-full',live)).json()).result.tools;
  assert(tools.some(t=>t.name==='vincent_general_checkpoint_probe'));
  let result=await rpc('tools/call',{name:'vincent_general_checkpoint_probe',arguments:{probe:true}},'fixture-full',live);
  const data=JSON.parse((await result.json()).result.content[0].text);assert(data.live_file_read_verified);
  const b=await worker.fetch(new Request(route,{headers:{Authorization:'Bearer fixture-full',Range:'bytes=0-3','If-Unmodified-Since':lm}}),live);
  assert.equal(b.status,206);assert.deepEqual([...new Uint8Array(await b.arrayBuffer())],[1,2,3,4]);assert.match(b.headers.get('Cache-Control'),/no-store/);assert(calls.every(c=>c.opts.redirect==='error'));
 }finally{globalThis.fetch=old;}
});
