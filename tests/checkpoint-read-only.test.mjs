import test from 'node:test';
import assert from 'node:assert/strict';
import { createCheckpointReadOnly, CHECKPOINT_VOLUME, CHECKPOINT_VOLUMES } from '../cloudflare/worker-patches/checkpoint-read-only.mjs';

const enc = new TextEncoder();
function response(body, status=200, headers={}) {
  const bytes = typeof body === 'string' ? enc.encode(body) : body;
  return new Response(bytes, { status, headers });
}
const env = {
  VINCENT_CHECKPOINT_EXPORT_CLIENT_ID: '12345678-1234-1234-1234-123456789012',
  VINCENT_CHECKPOINT_EXPORT_CLIENT_SECRET: 'test-secret-not-real'
};

test('reader is pinned to the dedicated Volume and uses M2M files:read token', async () => {
  const calls=[];
  const reader=createCheckpointReadOnly(env,{fetcher:async(url,init)=>{
    calls.push({url,init});
    if(url.endsWith('/oidc/v1/token'))return response(JSON.stringify({access_token:'opaque-test-token',token_type:'Bearer',expires_in:3600,scope:'files:read'}));
    return response(JSON.stringify({contents:[]}));
  }});
  assert.deepEqual(await reader.listRoot(),[]);
  assert.equal(calls.length,2);
  assert.equal(calls[0].init.method,'POST');
  assert.equal(calls[0].init.body,'grant_type=client_credentials&scope=files:read');
  assert.equal(calls[1].init.method,'GET');
  assert.ok(calls[1].url.includes('/api/2.0/fs/directories'+CHECKPOINT_VOLUME+'?page_size=1000'));
});

test('manifest read returns digest and whitelisted metadata, never raw manifest payload', async () => {
  const calls=[];
  const reader=createCheckpointReadOnly(env,{fetcher:async(url,init)=>{
    calls.push({url,init});
    if(url.endsWith('/oidc/v1/token'))return response(JSON.stringify({access_token:'opaque-test-token',token_type:'Bearer',expires_in:3600,scope:'files:read'}));
    return response(JSON.stringify({schema:'checkpoint-v2',parent_manifest_sha256:'a'.repeat(64),private_note:'do-not-return',tensor_count:3}));
  }});
  const result=await reader.readManifest('manifest.json');
  assert.equal(result.path,'manifest.json');
  assert.ok(result.sha256.match(/^[a-f0-9]{64}$/));
  assert.equal(result.manifest.schema,'checkpoint-v2');
  assert.equal(result.manifest.parent_manifest_sha256,'a'.repeat(64));
  assert.equal(result.manifest.tensor_count,3);
  assert.equal('private_note' in result.manifest,false);
  assert.equal(calls[1].init.method,'GET');
  assert.ok(calls[1].url.endsWith('/api/2.0/fs/files'+CHECKPOINT_VOLUME+'/manifest.json'));
});

test('rejects traversal, absolute paths, non-JSON files and backslashes before network access', async () => {
  let calls=0;
  const reader=createCheckpointReadOnly(env,{fetcher:async()=>{calls++;return response('');}});
  for (const path of ['../manifest.json','/manifest.json','a/../../secret.json','checkpoint.safetensors','a\\manifest.json']) {
    await assert.rejects(reader.readManifest(path),/CHECKPOINT_MANIFEST_PATH_DENIED/);
  }
  assert.equal(calls,0);
});

test('rejects oversized manifests and non-JSON responses', async () => {
  const reader=createCheckpointReadOnly(env,{fetcher:async(url)=>{
    if(url.endsWith('/oidc/v1/token'))return response(JSON.stringify({access_token:'opaque-test-token',token_type:'Bearer',expires_in:3600,scope:'files:read'}));
    return response('x'.repeat(4*1024*1024+1));
  }});
  await assert.rejects(reader.readManifest('manifest.json'),/CHECKPOINT_READ_TOO_LARGE/);
});

import { checkpointReadTool, checkpointReadDefinition, CHECKPOINT_READ_TOOL } from '../cloudflare/worker-patches/checkpoint-read-only.mjs';

test('MCP read tool is read-only, has a dedicated scope and does not require execute', async () => {
  assert.equal(CHECKPOINT_READ_TOOL,'vincent_general_checkpoint_read');
  assert.equal(checkpointReadDefinition.annotations.readOnlyHint,true);
  assert.deepEqual(checkpointReadDefinition.securitySchemes,[{type:'oauth2',scopes:['vincent:checkpoint:read']}]);
  const calls=[];
  const auth=async(_h,_c,scope)=>{calls.push(scope);return scope==='vincent:checkpoint:read';};
  const denied=await checkpointReadTool('Bearer x',{},auth,env,{action:'list'},()=>({listRoot:async()=>[],readManifest:async()=>({})}));
  assert.equal(denied.isError,undefined);
  assert.equal(denied.content[0].text,'[]');
  assert.deepEqual(calls,['vincent:checkpoint:read']);
});

test('MCP read tool rejects unexpected arguments and missing dedicated scope', async () => {
  let fetchCalls=0;
  const auth=async()=>false;
  const denied=await checkpointReadTool('Bearer x',{},auth,env,{action:'list'},()=>{throw Error('reader must not be created')});
  assert.equal(denied.isError,true);
  assert.match(denied.content[0].text,/scope required/);
  const invalid=await checkpointReadTool('Bearer x',{},async()=>true,env,{action:'list',path:'manifest.json'},()=>{throw Error('reader must not be created')});
  assert.equal(invalid.isError,true);
  assert.equal(fetchCalls,0);
});

test('reader can select only the three explicit checkpoint roots', async () => {
  assert.deepEqual(CHECKPOINT_VOLUMES, ['checkpoint_sync', 'checkpoints', 'parent_readonly']);
  const calls = [];
  const reader = createCheckpointReadOnly(env, { volume: 'parent_readonly', fetcher: async (url, init) => {
    calls.push({url, init});
    if (url.endsWith('/oidc/v1/token')) return response(JSON.stringify({access_token:'opaque-test-token',token_type:'Bearer',expires_in:3600,scope:'files:read'}));
    return response(JSON.stringify({contents:[]}));
  }});
  assert.deepEqual(await reader.listRoot(), []);
  assert.ok(calls[1].url.includes('/api/2.0/fs/directories/Volumes/workspace/default/vincent_parent_readonly?'));
  assert.throws(() => createCheckpointReadOnly(env, { volume: 'vincent_candidates' }), /CHECKPOINT_VOLUME_DENIED/);
});

test('MCP tool passes the selected allowlisted volume to the reader factory', async () => {
  let selected = null;
  const auth = async (_h, _c, scope) => scope === 'vincent:checkpoint:read';
  const result = await checkpointReadTool('Bearer x', {}, auth, env,
    { action: 'read_manifest', path: 'manifest.json', volume: 'parent_readonly' },
    (_env, options) => {
      selected = options.volume;
      return { listRoot: async () => [], readManifest: async path => ({ path, manifest: { schema: 'v1' } }) };
    });
  assert.equal(result.isError, undefined);
  assert.equal(selected, 'parent_readonly');
  assert.deepEqual(checkpointReadDefinition.inputSchema.properties.volume.enum,
    ['checkpoint_sync', 'checkpoints', 'parent_readonly']);
});
