import test from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {PIN} from './worker.mjs';
import {NAME,AUDIT_ID,STRICT_SOURCE,authorize,auditOK,recoveryPayload,launchRecovery} from './resume-run.mjs';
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
