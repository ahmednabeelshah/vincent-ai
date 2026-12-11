import test from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {PIN,A10_READY,grant} from './worker.mjs';
import {NAME,AUDIT_ID,STRICT_SOURCE,authorize,auditOK,recoveryPayload,launchRecovery,A10_NAME,authorizeA10,launchA10Recovery} from './resume-run.mjs';
import {PARENT,OPTIMIZED,AUDIT_NAME} from './resume-audit.mjs';
const now=Math.floor(Date.now()/1000);
const g={stage:'train',platform:'rtx6000',mode:'conservative',timeout_seconds:43200,not_before:now-1,expires:now+7200,validation_run_id:474820182373119,license_ack:'Owner-approved Qwen license'};
const env={VINCENT_GPU_GRANT:JSON.stringify(g),VINCENT_GPU_RECOVERY_APPROVAL:NAME,VINCENT_GPU_EXECUTION_ENABLED:'true',VINCENT_GPU_ACL_ATTESTED:'true',VINCENT_GPU_BUDGET_ATTESTED:'true'};
const path='/Users/fixed/audit',strict=path+'_strict';
const cp=(id,manifest_sha256,step,optimizer_verified=false)=>({id,manifest_sha256,step,optimizer_verified});
const report={verdict:'CHECKPOINT_BYTES_VERIFIED',gpu_authorized:false,config_hash:'dc2bf73625f6f8128078d159996ff76db731f4e6ba3f50765e53d3ccc3225e0e',train_sha256:'e6de54edbcfed560dbbb9f0c46a0f97dc5cc49e80607befd432165d3d955a07d',validation_sha256:'089e8d62fed5a58da5f472d678e915cca4ea74aa96e82eaec846e4f94fe39ac8',initial:cp('ckpt-00000000-3610eed7fbed','54b33926efecf21e13b3dd0d6256d14bb2a40a8e90ab6ad70b5edaed4511eccf',0),completed:{'1e-05':cp('ckpt-00000900-de92c545612f','57d87b32fb7504cdc783a912a5688b0b3114356d0d021b02a7e268d16d06f4e4',900),'2e-05':cp('ckpt-00000300-879bcd3dd6b0','e57d7702bbb69cf074343b7a2c21b79766efbf552119b4b24aac3c48f6348a36',300)},resume:cp('ckpt-00000250-faaf42be7b1f','7be21085f07f3a461054d93215ac4cad548cbc7d415358bd6ca1e56af93460b0',250,true)};
const ready={verdict:'READY',repo_commit:PIN.commit,first_unpassed_gate:null,ready_profiles:['rtx6000_conservative'],fingerprint:{class:'rtx_pro_6000_blackwell'},gates:Object.fromEntries(Array.from({length:15},(_,i)=>[i+1,{status:i===11?'NOT_APPLICABLE':'PASS'}]))};
const success={life_cycle_state:'TERMINATED',result_state:'SUCCESS'};
const getRun=async id=>{
 if(id===AUDIT_ID)return {run_id:id,run_name:AUDIT_NAME,state:success,tasks:[{task_key:'checkpoint_audit',run_id:11,state:success,notebook_task:{notebook_path:path}}]};
 if(id===PARENT||id===OPTIMIZED)return {run_id:id,run_name:'vincent-v8-mcp-train-rtx6000-'+(id===PARENT?'conservative':'optimized')+'-'+PIN.commit.slice(0,7),state:{life_cycle_state:'TERMINATED',result_state:'CANCELED'}};
 return {run_id:id,state:success,tasks:[{task_key:'readiness',run_id:12,state:success}]};
};
const mock=(extra={})=>({getRun,recoveryAuditPath:path,strictRecoveryAuditPath:strict,strictRecoveryAuditStatus:async()=>({object_type:'NOTEBOOK',path:strict}),strictRecoveryAuditExport:async()=>({content:btoa(STRICT_SOURCE)}),getOutput:async id=>({notebook_output:{result:JSON.stringify(id===11?report:ready)}}),getRepo:async()=>({head_commit_id:PIN.commit,path:PIN.root,url:PIN.repository}),getNotebook:async()=>({object_type:'NOTEBOOK'}),submit:async()=>({run_id:42}),...extra});
test('recovery requires exact approval and unchanged bounded conservative grant',()=>{
 assert.equal(authorize(env,now).mode,'conservative');
 for(const change of [{VINCENT_GPU_RECOVERY_APPROVAL:''},{VINCENT_GPU_BUDGET_ATTESTED:'false'},{VINCENT_GPU_GRANT:JSON.stringify({...g,expires:now+1})}]){
  assert.throws(()=>authorize({...env,...change},now));
 }
});
test('audit checks exact optimizer and checkpoint evidence, strict source compiles',()=>{
 assert.ok(auditOK(report));assert.equal(auditOK({...report,resume:{...report.resume,step:249}}),false);
 assert.equal(auditOK({...report,resume:{...report.resume,optimizer_verified:false}}),false);
 assert.equal(auditOK({...report,config_hash:'other'}),false);
 const py=spawnSync('python3',['-c','import sys; compile(sys.stdin.read(), "<audit>", "exec")'],{input:STRICT_SOURCE,encoding:'utf8'});
 assert.equal(py.status,0,py.stderr);assert.ok(STRICT_SOURCE.includes('Audited checkpoint changed'));
});
test('job is sequential, stable, pinned, no retries, no fallback, max 12 hours',async()=>{
 const a=await recoveryPayload(g,strict,now),b=await recoveryPayload(g,strict,now+1);
 assert.equal(a.idempotency_token,b.idempotency_token);assert.equal(a.timeout_seconds,43200);
 assert.deepEqual(a.tasks.map(t=>t.task_key),['checkpoint_audit','readiness','train']);
 assert.equal(a.tasks[0].compute,undefined);
 assert.equal(a.tasks[1].run_if,'ALL_SUCCESS');assert.equal(a.tasks[2].run_if,'ALL_SUCCESS');
 assert.deepEqual(a.tasks[2].depends_on,[{task_key:'readiness'}]);
 assert.ok(a.tasks.every(t=>t.max_retries===0));
 for(const t of a.tasks.slice(1)){assert.equal(t.compute.hardware_accelerator,'GPU_1xRTX6000');assert.equal(t.notebook_task.base_parameters.ALLOW_A10G_FALLBACK,'no');}
 assert.equal(a.tasks[1].notebook_task.base_parameters.FAIL_ON_NOT_READY,'yes');
 assert.equal(a.tasks[2].notebook_task.base_parameters.RESUME,'auto');assert.equal(a.tasks[2].notebook_task.base_parameters.EXPECT_NOTEBOOK_SHA256,PIN.train_sha);
});
test('launch checks prior run terminal, actual audit, repo and notebook source before submission',async()=>{
 let sent=0;
 const a=await launchRecovery(env,mock({submit:async()=>{sent++;return {run_id:42}}}),now);assert.equal(a.run_id,42);assert.equal(sent,1);
 for(const extra of [{getRun:async id=>id===PARENT?{...await getRun(id),state:{life_cycle_state:'RUNNING'}}:getRun(id)},{getOutput:async()=>({notebook_output:{result:'{}'}})},{getRepo:async()=>({head_commit_id:'bad'})},{strictRecoveryAuditExport:async()=>({content:btoa('bad source')})}]){
  await assert.rejects(()=>launchRecovery(env,mock({...extra,submit:async()=>{sent++;return {run_id:42}}}),now));
 }
 assert.equal(sent,1);
});

const a10Grant={...g,platform:'a10g',validation_run_id:A10_READY,license_ack:'A10-only owner acknowledgement'};
const a10Env={...env,VINCENT_GPU_A10_RECOVERY_APPROVAL:A10_NAME,VINCENT_GPU_A10_RECOVERY_GRANT:JSON.stringify(a10Grant)};
const a10Ready={...ready,ready_profiles:['a10g_v7'],fingerprint:{class:'a10g'}};
const a10Run={run_id:A10_READY,run_name:'vincent-v8-mcp-readiness-a10g-conservative-'+PIN.commit.slice(0,7),state:success,
 tasks:[{task_key:'readiness',run_id:12,state:success,notebook_task:{notebook_path:PIN.root+'/notebooks/12_gpu_readiness',base_parameters:{
  REPO_COMMIT:PIN.commit,REQUEST:'a10g',MODE:'conservative',EXPECT_NOTEBOOK_SHA256:PIN.readiness_sha}}}]};
const rtxRun={run_id:488579417272432,run_name:NAME,state:{...success,result_state:'FAILED'},
 tasks:[{task_key:'train',state:{life_cycle_state:'SKIPPED',result_state:'UPSTREAM_FAILED'},execution_duration:0}]};
const a10Mock=(extra={})=>mock({
 getRun:async id=>id===A10_READY?a10Run:id===rtxRun.run_id?rtxRun:getRun(id),
 getOutput:async id=>({notebook_output:{result:JSON.stringify(id===11?report:a10Ready)}}),...extra
});

test('A10 administrator grant is independent, exact and bounded',()=>{
 const readiness={...a10Grant,stage:'readiness',timeout_seconds:7200,validation_run_id:null,license_ack:''};
 assert.deepEqual(authorizeA10({...a10Env,VINCENT_GPU_GRANT:JSON.stringify(readiness)},now),a10Grant);
 assert.deepEqual(authorizeA10({...a10Env,VINCENT_GPU_GRANT:undefined},now),a10Grant);
 assert.throws(()=>grant({...a10Env,VINCENT_GPU_GRANT:JSON.stringify(a10Grant)},now));
 const changes=[
  {VINCENT_GPU_A10_RECOVERY_GRANT:undefined,VINCENT_GPU_GRANT:JSON.stringify(readiness)},
  {VINCENT_GPU_A10_RECOVERY_GRANT:'{'},
  {VINCENT_GPU_A10_RECOVERY_APPROVAL:NAME},
  ...['EXECUTION_ENABLED','ACL_ATTESTED','BUDGET_ATTESTED'].map(key=>({['VINCENT_GPU_'+key]:'false'})),
  ...[readiness,{platform:'rtx6000'},{mode:'optimized'},{timeout_seconds:43201},
      {validation_run_id:474820182373119},{license_ack:''},{license_ack:'line\nbreak'},
      {not_before:now+1},{expires:now},{expires:now+3599},{expires:now+86400},{unknown:true}]
      .map(change=>({VINCENT_GPU_A10_RECOVERY_GRANT:JSON.stringify({...a10Grant,...change})}))
 ];
 for(const change of changes)assert.throws(()=>authorizeA10({...a10Env,...change},now));
});

test('A10 recovery submits only the pinned audit and training plan with a stable key',async()=>{
 const bodies=[];
 const api=a10Mock({submit:async body=>{bodies.push(body);return {run_id:42}}});
 const result=await launchA10Recovery(a10Env,api,()=>now);
 await launchA10Recovery(a10Env,api,()=>now+1);
 assert.equal(result.step,250);
 assert.equal(result.checkpoint,report.resume.id);
 const [body,repeat]=bodies;
 assert.equal(body.idempotency_token,repeat.idempotency_token);
 assert.equal(body.timeout_seconds,43200);
 const [audit,train]=body.tasks;
 assert.deepEqual(body.tasks.map(t=>t.task_key),['checkpoint_audit','train']);
 assert.equal(audit.compute,undefined);
 assert.equal(audit.timeout_seconds,1800);
 assert.equal(train.timeout_seconds,41400);
 assert.deepEqual(train.depends_on,[{task_key:'checkpoint_audit'}]);
 assert.equal(train.run_if,'ALL_SUCCESS');
 assert.ok(body.tasks.every(t=>t.max_retries===0));
 assert.equal(train.compute.hardware_accelerator,'GPU_1xA10');
 const params=train.notebook_task.base_parameters;
 assert.equal(params.RESUME,'auto');
 assert.equal(params.CKPT_DEST,PIN.ckpt+'/quant_v8');
 assert.equal(params.EXPECT_NOTEBOOK_SHA256,PIN.train_sha);
 assert.equal(params.ALLOW_A10G_FALLBACK,'no');
 assert.equal(params.LICENSE_ACK,a10Grant.license_ack);
 assert.equal(params.AUTH_EXPIRES_UNIX,String(a10Grant.expires));
});

test('A10 preflight fails closed on changed evidence or authorization expiring during checks',async()=>{
 let reads=0,sends=0;
 const submit=async()=>{sends++;return {run_id:42}};
 await assert.rejects(()=>launchA10Recovery({...a10Env,VINCENT_GPU_A10_RECOVERY_GRANT:undefined},
  a10Mock({getRun:async()=>{reads++},submit}),()=>now));
 assert.equal(reads,0);
 for(const damaged of [
  {...report,completed:{'1e-05':report.completed['1e-05']}},
  {...report,completed:{...report.completed,'2e-05':{...report.completed['2e-05'],manifest_sha256:'changed'}}},
  {...report,resume:{...report.resume,step:249}},
  {...report,resume:{...report.resume,optimizer_verified:false}}
 ]){
  await assert.rejects(()=>launchA10Recovery(a10Env,a10Mock({submit,getOutput:async id=>({
   notebook_output:{result:JSON.stringify(id===11?damaged:a10Ready)}})}),()=>now),/checkpoint audit mismatch/);
 }
 const a10GetRun=a10Mock().getRun;
 for(const extra of [
  {getRun:async id=>id===rtxRun.run_id?{...rtxRun,tasks:[{...rtxRun.tasks[0],execution_duration:1}]}:a10GetRun(id)},
  {getRun:async id=>id===A10_READY?{...a10Run,run_name:'other'}:a10GetRun(id)},
  {getOutput:async id=>id===12?{notebook_output:{truncated:true,result:JSON.stringify(a10Ready)}}:a10Mock().getOutput(id)},
  {strictRecoveryAuditExport:async()=>({content:btoa('wrong source')})}
 ]){
  await assert.rejects(()=>launchA10Recovery(a10Env,a10Mock({...extra,submit}),()=>now));
 }
 let clocks=0;
 await assert.rejects(()=>launchA10Recovery(a10Env,a10Mock({submit}),()=>++clocks<3?now:a10Grant.expires));
 assert.equal(sends,0);
});
