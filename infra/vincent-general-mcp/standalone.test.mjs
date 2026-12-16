import './node-cloudflare.test-helper.js';
import test from 'node:test';
import assert from 'node:assert/strict';
import {timingSafeEqual,createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {readFileSync} from 'node:fs';
const {createWorker}=await import('./general-worker.mjs');
const {makeStandalone,standaloneStore,definition}=await import('./standalone.mjs');
const {makeCoordinatedJournal}=await import('./general-coordination.mjs');
crypto.subtle.timingSafeEqual??=timingSafeEqual;
const sha=s=>createHash('sha256').update(s).digest('hex');
const entry=new URL('../../notebooks/research/standalone_a10.py',import.meta.url);
const src=readFileSync(entry,'utf8');
const proof={program_sha256:sha(src.match(/^PROGRAM = r"""([\s\S]*?)"""$/m)[1]),source_sha256:sha(src)};
const reserve={action:'reserve',digest:'d'.repeat(64),commit:'e'.repeat(40),path:'notebooks/research/standalone_a10.py',ci_run:7};
const token='c'.repeat(64);
const session_id=sha('vincent-research-v1:'+proof.source_sha256).slice(0,32);
const submit={action:'submit',session_id,pairing_sha256:sha(token)};
const claim={action:'claim',device:'A10G',torch:'2.11.0',cuda:'13.0',program_sha256:proof.program_sha256};
const close={action:'confirm_stopped',session_id};
const finish={action:'finish',session_id,outcome:'COMPLETE',result_sha256:'b'.repeat(64),elapsed_ms:100};
function fixture(){
 let record,active,consumed=false;
 const data={get:async k=>{assert.equal(k,'standalone-v1');return structuredClone(record);},
  put:async(k,v)=>{assert.equal(k,'standalone-v1');record=structuredClone(v);},transaction:f=>f(data)};
 const db=standaloneStore(data);
 const local={readStandalone:db.read,stepStandalone:db.step,current:async()=>({status:'IDLE'})};
 const shared={coordinationStatus:async()=>({status:active?'HELD':'IDLE'}),
   generalCoordinationStatus:async()=>active??{status:'NONE'},
   reserveGeneral:async a=>{
    if(active||consumed)return {status:'HOLD'};
    consumed=true;active={...a,status:'RESERVED'};return active;
   },transitionGeneral:async x=>{
    assert.deepEqual(x,{approval_id:session_id,action:'abandon'});
    active=null;return {status:'ABANDONED'};
   }};
 const deps={local,shared,enabled:()=>true,verify:async()=>proof};
 const api=makeStandalone(deps);
 const post=(x,t=token,len)=>api.receive(new Request('https://example.test/v1/standalone',{
   method:'POST',headers:{authorization:'Bearer '+t,'content-type':'application/json','content-length':String(len??JSON.stringify(x).length)},body:JSON.stringify(x)}));
 return {...api,post,deps,record:()=>record,lock:()=>active,setLock:x=>{active=x;},async queue(){
    assert.equal((await api.command(reserve)).session_id,session_id);
    assert.equal((await api.command(submit)).status,'QUEUED');
 }};
}
test('active or uncertain Vincent lease prevents standalone and does not change the journal',async()=>{
 for(const state of ['TRACKING','SUBMISSION_UNCERTAIN','HOLD_RECONCILE','RESERVED']){
  const f=fixture();f.deps.local.current=async()=>({status:state});
  for(const action of ['prepare','reserve'])assert.equal((await f.command({...reserve,action})).status,'HOLD_SHARED_LEASE');
  assert.equal(f.record(),undefined);assert.equal(f.lock(),undefined);
 }
 const f=fixture();f.setLock({status:'TRACKING'});
 assert.equal((await f.command(reserve)).status,'HOLD_SHARED_LEASE');
 assert.equal(f.lock().status,'TRACKING');
});
test('standalone reservation excludes the existing Jobs executor, even after expiry',async()=>{
 const f=fixture();await f.queue();
 const journal=makeCoordinatedJournal(f.deps.local,f.deps.shared);
 assert.equal((await journal.current()).status,'HOLD_RECONCILE');
 f.record().expires_ms=1;
 assert.equal((await f.status()).status,'EXPIRED_HELD');
 assert.equal((await f.post(claim)).status,409);
 assert.equal((await journal.current()).status,'HOLD_RECONCILE');
 assert.equal((await f.command(close)).status,'CLOSED');
 assert.equal((await journal.current()).status,'IDLE');
 assert.equal((await f.command(reserve)).status,'HOLD_RESERVATION');
});
test('deny source, provider, credential, identity and policy overrides before reservation',async()=>{
 const f=fixture();
 for(const extra of [{job_id:1},{task_id:1},{path:'../a.py'},{code:'pass'},{workspace:'primary'},{paid:true},{token},{ci_run:0}]){
  assert.equal((await f.command({...reserve,...extra})).status,'DENIED');
 }
 for(const override of [{enabled:()=>false},{verify:async()=>null}]){
  assert.equal((await makeStandalone({...f.deps,...override}).command(reserve)).status,'DENIED');
 }
 assert.equal(f.lock(),undefined);
 const ready=await f.command({...reserve,action:'prepare'});
 assert.equal(ready.status,'READY_TO_RESERVE');assert.equal(ready.autonomous_start,false);
 assert.equal(f.record(),undefined);
});
test('authenticated one-shot pairing checks the reviewed program and actual relay fields',async()=>{
 const f=fixture();await f.queue();
 assert.equal((await f.command({...submit,pairing_sha256:sha('other')})).status,'DENIED');
 assert.equal((await f.post(claim,'d'.repeat(64))).status,401);
 assert.equal((await f.post(claim,token,1025)).status,413);
 assert.equal((await f.post(claim,token,3)).status,413);
 for(const extra of [{program_sha256:'0'.repeat(64)},{code:'pass'},{device:'CPU'},{torch:'other'},{cuda:'0'}]){
   assert.equal((await f.post({...claim,...extra})).status,409);
 }
 const response=await (await f.post(claim)).json();
 assert.deepEqual(response,{status:'CLAIMED',session_id,program_sha256:proof.program_sha256});
 assert.equal((await f.post(claim)).status,409);
 assert.equal((await f.command(close)).status,'HOLD_ACTIVE_NOTEBOOK');
 assert.equal((await f.post({...finish,elapsed_ms:900001})).status,409);
 assert.equal((await f.post({...finish,result_sha256:'unbounded output'})).status,409);
 assert.equal((await f.post(finish)).status,200);
 assert.equal((await f.post(finish)).status,401);
 assert.ok(f.lock());
 const r=await f.status();
 assert.equal(r.status,'COMPLETE');assert.equal(r.provider_verified,false);
 assert.doesNotMatch(JSON.stringify(r),new RegExp(token+'|'+sha(token)+'|job_id|task_id|run_id|approval_sha256'));
 assert.equal((await f.command(close)).status,'CLOSED');
 assert.equal((await f.command(close)).status,'CLOSED');
});
test('heartbeat replay and missing ownership fail closed, stale never auto-releases',async()=>{
 const f=fixture();await f.queue();await f.post(claim);
 const msg={action:'heartbeat',session_id,seq:1};
 f.record().last_seen-=40000;
 assert.equal((await f.post(msg)).status,200);
 f.record().last_seen-=130000;
 assert.equal((await f.post(msg)).status,409);
 assert.equal((await f.status()).status,'STALE_UNKNOWN');assert.ok(f.lock());
 f.setLock({status:'RESERVED',approval_id:'b'.repeat(32)});
 assert.equal((await f.post(finish)).status,409);
 assert.equal((await f.command(close)).status,'HOLD_SHARED_LEASE');
 assert.equal(f.lock().approval_id,'b'.repeat(32));
});
test('MCP discovery, scoped execution, compatibility transport and Jobs isolation',async()=>{
 const url='https://vincent-general-mcp.shahnabeel9210.workers.dev/mcp';
 const env={MCP_PUBLIC_URL:url,AUTH0_ISSUER:'https://example.auth0.com/',AUTH0_ALLOWED_SUB:'owner',AUTH0_CLIENT_ID:'test'};
 let calls=0;const f=fixture();
 const worker=createWorker({authenticate:async(h,c,s)=>h==='Bearer exec'||h==='Bearer read'&&s==='vincent:read',
  standaloneFactory:()=>f,standingFactory:()=>null,researchFactory:()=>{calls++;throw Error('unexpected Jobs call');}});
 const rpc=async(name,args,auth='exec')=>worker.fetch(new Request(url,{method:'POST',headers:{
  'Content-Type':'application/json',Authorization:'Bearer '+auth},body:JSON.stringify({jsonrpc:'2.0',id:1,method:name?'tools/call':'tools/list',params:{name,arguments:args}})}),env);
 const tool=definition.name;
 const call=async(...args)=>JSON.parse((await (await rpc(...args)).json()).result.content[0].text);
 assert.equal((await rpc(tool,reserve,'none')).status,401);
 assert.ok((await (await rpc()).json()).result.tools.find(t=>t.name===tool));
 assert.equal((await call(tool,reserve,'read')).status,'DENIED');
 assert.equal((await call(tool,{action:'status'},'read')).status,'NOT_PAIRED');
 const envelope={workload_id:'standalone-v1',request_id:reserve.digest.slice(0,32),timeout_seconds:0,parameters:reserve};
 const cached='vincent_general_execute_job';
 assert.equal((await call(cached,envelope,'read')).status,'DENIED');
 assert.ok((await (await rpc(cached,{...envelope,timeout_seconds:60})).json()).error);
 assert.equal((await call(cached,envelope)).status,'RESERVED');
 assert.equal((await call(tool,submit)).status,'QUEUED');assert.equal(calls,0);
});
test('notebook client simulation checks target, SHA pairing, no code download and bounded completion',()=>{
 const result=execFileSync('python',['-I','-c',`
import runpy, sys, types, hashlib, json, io
from types import SimpleNamespace as NS
path=sys.argv[1]
sdk=types.ModuleType('databricks.sdk')
sdk.WorkspaceClient=lambda:NS(config=NS(host="https://dbc-4f65fcb3-c7e8.cloud.databricks.com"))
sys.modules['databricks']=types.ModuleType('databricks')
sys.modules['databricks.sdk']=sdk
class Tensor:
    def reshape(self,*a):return self
    def remainder(self,*a):return self
    def float(self):return self
    def cuda(self):return self
    def cpu(self):return self
    def contiguous(self):return self
    def numpy(self):return self
    def tobytes(self):return b'test'
    def __matmul__(self,b):return self
    @property
    def T(self):return self
    is_cuda=True
import contextlib
torch=NS(cuda=NS(device_count=lambda:0,get_device_name=lambda i:'NVIDIA A10G',synchronize=lambda:None),
         version=NS(cuda='13.0'),__version__='2.11.0+cu130',int32=1,arange=lambda *a,**kw:Tensor(),
         inference_mode=contextlib.nullcontext,equal=lambda a,b:True)
sys.modules['torch']=torch
sent=[]
def post(base,**kw):
    assert base.endswith('/v1/standalone') and kw['allow_redirects']==False
    body=kw['json']
    sent.append(body['action'])
    class Response:
        status_code=200
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def read(self,*a,**kw):
            if body['action']=='claim':
                assert body['program_sha256']==sys.argv[2]
                return json.dumps(dict(status='CLAIMED',session_id='a'*32,program_sha256=sys.argv[2],code='raise Exception()')).encode()
            assert body['result_sha256']==hashlib.sha256(b'test').hexdigest()
            return b'{"status":"COMPLETE"}'
    r=Response()
    r.raw=r
    return r
sys.modules['requests']=NS(post=post)
try:runpy.run_path(path)
except RuntimeError as e:assert 'A10G' in str(e)
else:raise AssertionError()
assert not sent
torch.cuda.device_count=lambda:1
runpy.run_path(path)
assert sent==['claim','finish']
`,entry.pathname,proof.program_sha256],{encoding:'utf8',timeout:10000});
 assert.match(result,/COMPLETE/);assert.doesNotMatch(result,/Bearer/);
});
