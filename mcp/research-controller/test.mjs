import assert from 'node:assert/strict';
import worker from './worker.mjs';
let calls=[], ready=true;
const env={VINCENT:{async fetch(req){
 if(req.url.includes('well-known'))return Response.json({resource:'https://vincent-general-mcp.shahnabeel9210.workers.dev/mcp'});
 if(req.headers.get('Authorization')!=='Bearer test')return Response.json({error:'unauthorized'},{status:401});
 let m=await req.json();calls.push(m);
 let result={};
 if(m.method==='initialize')result={protocolVersion:'2025-03-26',serverInfo:{}};
 if(m.method==='tools/list')result={tools:[{name:'vincent_general_capabilities'},{name:'vincent_general_reviewed_gpu_submit'}]};
 if(m.method==='tools/call'){let n=m.params.name,a=m.params.arguments,v={};if(n==='vincent_general_review_file')v={digest:'a'.repeat(64)};if(n==='vincent_general_execute_job'){assert.equal(a.workload_id,'research-cpu-v1');assert.equal(a.timeout_seconds,0);assert.equal(a.request_id,'a'.repeat(32));v={status:a.parameters.action==='prepare'?(ready?'READY':'HOLD_HISTORY'):'SUBMITTED'}}result={content:[{type:'text',text:JSON.stringify(v)}]}}
 return Response.json({jsonrpc:'2.0',id:m.id,result})
}}};
const uri='https://vincent-research-controller.shahnabeel9210.workers.dev/mcp';
const req=(method,params={},auth=true)=>worker.fetch(new Request(uri,{method:'POST',headers:{'Content-Type':'application/json',...(auth?{Authorization:'Bearer test'}:{})},body:JSON.stringify({jsonrpc:'2.0',id:42,method,params})}),env);
const invoke=async(name,args)=>JSON.parse((await (await req('tools/call',{name,arguments:args})).json()).result.content[0].text);
assert.equal((await req('tools/list',{},false)).status,401);
const list=(await (await req('tools/list')).json()).result.tools;
assert.equal(list.length,8);assert.ok(!list.some(t=>t.name.includes('gpu')));
const args={commit:'b'.repeat(40),path:'notebooks/cpu_test.py',ci_run:1,action:'submit'};
ready=false;assert.equal((await invoke('research_execute_experiment',args)).prepared.status,'HOLD_HISTORY');assert.ok(!calls.some(m=>m.params?.arguments?.parameters?.action==='submit'));
ready=true;assert.equal((await invoke('research_execute_experiment',args)).submitted.status,'SUBMITTED');
assert.equal((await invoke('research_apply_package',{})).status,'HOLD');
assert.ok((await (await req('tools/call',{name:'vincent_general_reviewed_gpu_submit'})).json()).error);
assert.equal((await worker.fetch(new Request(uri.replace('/mcp','/health')),env)).status,200);
console.log('7 regression checks PASS');
