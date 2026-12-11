import test from 'node:test';
import assert from 'node:assert/strict';
import {PIN} from './worker.mjs';
import {AUDIT_SOURCE,AUDIT_NAME,PARENT,OPTIMIZED,launchAudit,auditStatus} from './resume-audit.mjs';
const path='/Users/00000000-0000-0000-0000-000000000001/Vincent_V8_Resume_Audit_4fd3910';
const getRun=async id=>({run_id:id,run_name:'vincent-v8-mcp-train-rtx6000-'+(id===PARENT?'conservative':'optimized')+'-'+PIN.commit.slice(0,7),state:{life_cycle_state:'TERMINATED',result_state:'CANCELED'}});
const mock=(extra={})=>({getRun,recoveryAuditPath:path,recoveryAuditStatus:async()=>({object_type:'NOTEBOOK',path}),recoveryAuditExport:async()=>({content:btoa(AUDIT_SOURCE)}),submit:async()=>({run_id:42}),...extra});
test('audit only submits one CPU notebook, fixed path and stable idempotency',async()=>{
 let body;const api=mock({submit:async b=>{body=b;return {run_id:42}}});
 const a=await launchAudit({},api);const first=body.idempotency_token;await launchAudit({},api);
 assert.equal(a.gpu_requested,false);assert.equal(body.idempotency_token,first);assert.equal(body.run_name,AUDIT_NAME);
 assert.equal(body.tasks.length,1);assert.equal(body.tasks[0].notebook_task.notebook_path,path);assert.equal(body.tasks[0].max_retries,0);
 assert.equal(body.tasks[0].compute,undefined);assert.equal(body.tasks[0].new_cluster,undefined);assert.equal(body.timeout_seconds,1800);
});
test('audit refuses active or unidentified previous runs and mismatched notebook',async()=>{
 for(const extra of [{getRun:async id=>({...await getRun(id),state:{life_cycle_state:'RUNNING'}})},{recoveryAuditExport:async()=>({content:btoa('wrong code')})}]){
  let submits=0;await assert.rejects(()=>launchAudit({},mock({...extra,submit:async()=>{submits++;return {run_id:42}}})));assert.equal(submits,0);
 }
});
test('audit creates only missing fixed notebook and never overwrites existing source',async()=>{
 let imported=0;let exists=false;
 await launchAudit({},mock({recoveryAuditStatus:async()=>{if(!exists)throw Error('Databricks HTTP 404');return {object_type:'NOTEBOOK',path}},recoveryAuditImport:async source=>{assert.equal(source,AUDIT_SOURCE);imported++;exists=true}}));
 assert.equal(imported,1);
});
test('audit result retrieval is pinned and refuses GPU tasks',async()=>{
 const row={run_id:42,run_name:AUDIT_NAME,state:{life_cycle_state:'TERMINATED',result_state:'SUCCESS'},tasks:[{task_key:'checkpoint_audit',run_id:43,notebook_task:{notebook_path:path},state:{life_cycle_state:'TERMINATED',result_state:'SUCCESS'}}]};
 const a=await auditStatus({},42,mock({getRun:async()=>row,getOutput:async()=>({notebook_output:{result:'{"verdict":"CHECKPOINT_BYTES_VERIFIED"}'}})}));
 assert.equal(a.report.verdict,'CHECKPOINT_BYTES_VERIFIED');
 await assert.rejects(()=>auditStatus({},42,mock({getRun:async()=>({...row,tasks:[{...row.tasks[0],compute:{hardware_accelerator:'GPU_1xRTX6000'}}]})})));
});
