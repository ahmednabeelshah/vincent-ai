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
