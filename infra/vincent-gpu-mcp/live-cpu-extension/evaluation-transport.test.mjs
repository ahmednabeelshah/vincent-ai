import test from 'node:test';
import assert from 'node:assert/strict';
import {makeDatabricks} from './worker.mjs';
test('evaluation files use a separate files-only token without changing the Jobs token',async()=>{
 const scopes=[];
 const api=makeDatabricks({VINCENT_GPU_CLIENT_ID:'00000000-0000-0000-0000-000000000001',VINCENT_GPU_CLIENT_SECRET:'fixture'},async(url,init)=>{
  if(url.endsWith('/oidc/v1/token')){
   const scope=new URLSearchParams(init.body).get('scope');
   scopes.push(scope);
   return Response.json({access_token:scope==='files'?'file-token':'job-token',token_type:'Bearer',expires_in:3600,scope});
  }
  if(url.includes('/fs/files/')){
   assert.equal(init.headers.Authorization,'Bearer file-token');
   return new Response('fixture');
  }
  assert.equal(init.headers.Authorization,'Bearer job-token');
  return Response.json({run_id:123});
 });
 await api.getRun(123);
 assert.equal(await api.readEvaluationFile('/Volumes/workspace/default/vincent_checkpoints/file.json'),'fixture');
 await api.getRun(123);
 assert.deepEqual(scopes,['jobs workspace','files']);
});
