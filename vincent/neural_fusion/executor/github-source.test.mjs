import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {createGitHubSource} from './github-source.mjs';
const commit='a'.repeat(40), tree='b'.repeat(40), sub='c'.repeat(40), body=Buffer.from('print(1)');
const blob=createHash('sha1').update('blob '+body.length+'\0').update(body).digest('hex');
const request={repository:'owner/project',commit,path:'folder/job.py'};
function provider(mode='100644',content=body.toString('base64')) {
 const objects={
  ['commits/'+commit]:{sha:commit,tree:{sha:tree}},
  ['trees/'+tree]:{sha:tree,truncated:false,tree:[{path:'folder',mode:'040000',type:'tree',sha:sub}]},
  ['trees/'+sub]:{sha:sub,truncated:false,tree:[{path:'job.py',mode,type:'blob',sha:blob,size:body.length}]},
  ['blobs/'+blob]:{sha:blob,encoding:'base64',content},
 };
 return createGitHubSource({repositories:[request.repository],fetcher:async (url,options)=>{
   assert.equal(options.redirect,'error');
   assert.ok(url.startsWith('https://api.github.com/repos/owner/project/git/'));
   return Response.json(objects[url.split('/git/')[1]]);
 }});
}
test('traverses fixed Git objects and verifies regular blob bytes',async()=>{
 assert.deepEqual(Buffer.from((await provider()(request)).bytes),body);
 await assert.rejects(()=>provider('120000')(request),/Non-regular/);
 await assert.rejects(()=>provider('100644',Buffer.from('print(2)').toString('base64'))(request),/integrity/);
 await assert.rejects(()=>provider()({...request,repository:'other/project'}),/denied/);
});

test('default runtime fetch retains global receiver and caches immutable objects',async()=>{
 const old=globalThis.fetch;let calls=0;
 const objects={
  ['commits/'+commit]:{sha:commit,tree:{sha:tree}},
  ['trees/'+tree]:{sha:tree,truncated:false,tree:[{path:'folder',mode:'040000',type:'tree',sha:sub}]},
  ['trees/'+sub]:{sha:sub,truncated:false,tree:[{path:'job.py',mode:'100644',type:'blob',sha:blob,size:body.length}]},
  ['blobs/'+blob]:{sha:blob,encoding:'base64',content:body.toString('base64')}
 };
 try{
  globalThis.fetch=async function(url,options){assert.equal(this,globalThis);calls++;return Response.json(objects[url.split('/git/')[1]]);};
  const read=createGitHubSource({repositories:[request.repository]});
  assert.deepEqual(Buffer.from((await read(request)).bytes),body);
  assert.deepEqual(Buffer.from((await read(request)).bytes),body);
  assert.equal(calls,4);
 }finally{globalThis.fetch=old;}
});
test('upstream HTTP and network failures remain fail closed with bounded diagnostic',async()=>{
 await assert.rejects(()=>createGitHubSource({repositories:[request.repository],fetcher:async()=>new Response('rate limit',{status:403})})(request),/GitHub HTTP 403/);
 await assert.rejects(()=>createGitHubSource({repositories:[request.repository],fetcher:async()=>{throw Error('secret detail')}})(request),/^Error: GitHub network request failed$/);
});

test('optional server-only fine-grained credential is sent only on fixed-host nonredirecting reads',async()=>{
 const token='github_pat_'+ 'X'.repeat(40);
 const read=createGitHubSource({repositories:[request.repository],token,fetcher:async(url,options)=>{
   assert.ok(url.startsWith('https://api.github.com/repos/owner/project/git/'));
   assert.equal(options.redirect,'error');
   assert.equal(options.headers.Authorization,'Bearer '+token);
   return new Response('denied',{status:403});
 }});
 await assert.rejects(()=>read(request),/^Error: GitHub HTTP 403$/);
 await assert.rejects(()=>read({...request,repository:'other/project'}),/denied/);
 assert.throws(()=>createGitHubSource({repositories:[request.repository],token:'invalid'}),/credential invalid/);
});
