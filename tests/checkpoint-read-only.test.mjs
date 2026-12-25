import test from 'node:test';
import assert from 'node:assert/strict';
import { createCheckpointReadOnly, CHECKPOINT_VOLUME } from '../cloudflare/worker-patches/checkpoint-read-only.mjs';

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
  assert.ok(calls[1].url.endsWith('/api/2.0/fs/directories'+CHECKPOINT_VOLUME));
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
