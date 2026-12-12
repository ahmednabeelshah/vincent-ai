import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {evaluationGrant,evaluationPlan,evaluationStatus,evaluationProbe,evaluationHold,EVAL_PARENT} from './evaluation-plan.mjs';
const exportedNotebook='{"cells":[]}';
const expectedCells='7d8e4d7578e4cbe6a0ece5c2d9e03850293ac3fd793a1367ec35bd6f5b9c7eac';
const commit='e76a136f515ab381353dad4834ca48881f738e8e';
const manifestHash='57d87b32fb7504cdc783a912a5688b0b3114356d0d021b02a7e268d16d06f4e4';
const hash=s=>createHash('sha256').update(s).digest('hex');
const ck='/Volumes/workspace/default/vincent_checkpoints/vincent/quant_v8';
const root='/Workspace/Users/test/vincent';
const records=count=>Array.from({length:count},(_,i)=>JSON.stringify({item:String(i),text:'answer'})).join('\n')+'\n';
const lock=JSON.stringify({manifest_sha256:manifestHash,config_hash:'config',eval_set_dir:root+'/data/quant/eval/frozen_test_v1',checkpoint:'ckpt-00000900-abcdef123456'});
const grant={parent_task_id:123,not_before:900,expires:9000,timeout_seconds:3600,repo_root:root,checkpoint_root:ck,
 eval_set_dir:root+'/data/quant/eval/frozen_test_v1',receipt_dir:ck+'/receipts',notebook_export_sha256:hash(exportedNotebook),
 checkpoint_manifest_sha256:manifestHash,frozen_lock_sha256:hash(lock),candidate_sha256:hash(records(480)),baseline_sha256:hash(records(246)),
 candidate_rows:480,baseline_rows:246,loss_rows:0,zero_cost_coverage_reference:'admin-receipt-1',license_ack:'Admin 2026-12-12',
 recipe_parameters:{TRAIN_ROWS:'5600',VAL_ROWS:'240',MAX_STEPS:'900',GEN_MAX_NEW_TOKENS:'256',SEED:'8401'}};
test('admin registration rejects extra params, missing budget, old checkpoint and expiration',()=>{
 assert.deepEqual(evaluationGrant(JSON.stringify(grant),1000),grant);
 for(const overrides of [{zero_cost_coverage_reference:''},{expires:1500},{checkpoint_root:ck+'/../foreign'},
  {candidate_rows:481},{checkpoint_manifest_sha256:'f'.repeat(64)},{recipe_parameters:{...grant.recipe_parameters,RUN:'yes'}}])
  assert.throws(()=>evaluationGrant(JSON.stringify({...grant,...overrides}),1000),/GPU evaluation policy denied/);
});
const parent=(state='TERMINATED')=>({run_id:EVAL_PARENT,state:{life_cycle_state:state},
 tasks:[{run_id:123,state:{life_cycle_state:'TERMINATED'},notebook_task:{base_parameters:{CKPT_DEST:ck}}}]});
test('active parent and wrong checkout stop before notebook/file reads',async()=>{
 await assert.rejects(evaluationPlan(grant,{getRun:async()=>parent('RUNNING')},'test'),/policy denied/);
 await assert.rejects(evaluationPlan(grant,{getRun:async()=>parent(),getEvaluationRepo:async()=>({head_commit_id:'wrong'})},'test'),/policy denied/);
});
test('registered plan checks the exported notebook before accessing evaluation files',async()=>{
 await assert.rejects(evaluationPlan(grant,{getRun:async()=>parent(),
 getEvaluationRepo:async()=>({head_commit_id:commit,url:'https://github.com/ahmednabeelshah/vincent-ai'}),
 exportEvaluationNotebook:async()=>({content:btoa('modified')})},'test'),/policy denied/);
});
test('registered status rejects foreign evaluation runs',async()=>{
 await assert.rejects(evaluationStatus({getRun:async()=>({run_id:22,run_name:'foreign'})},22,{name:'expected'}),/policy denied/);
});

test('verified inputs produce one RTX-only evaluation task with fixed idempotency', async context=>{
 const manifest='{"step":900}';
 const real=crypto.subtle.digest.bind(crypto.subtle);
 context.mock.method(crypto.subtle,'digest',async (algorithm,bytes)=>
  new TextDecoder().decode(bytes)===manifest?Uint8Array.from(Buffer.from(manifestHash,'hex')).buffer:
  new TextDecoder().decode(bytes)==='[]'?Uint8Array.from(Buffer.from(expectedCells,'hex')).buffer:real(algorithm,bytes));
 const values={
  'grid_state.json':JSON.stringify({config_hash:'config',completed:{
   '1e-05':{lr:1e-5,best_validation_loss:0.1,best_step:900,best_store:'lr_1e-05'},
   '2e-05':{lr:2e-5,best_validation_loss:0.2,best_step:800},
   '5e-05':{lr:5e-5,best_validation_loss:0.3,best_step:700}}}),
  'test_evaluation_lock.json':lock,'candidate_replies.jsonl':records(480),'base_replies.jsonl':records(246),
  'manifest.json':manifest,COMMITTED:manifestHash,'candidate_losses.jsonl':'','base_losses.jsonl':''
 };
 const api={getRun:async()=>parent(),getEvaluationRepo:async()=>({head_commit_id:commit,url:'https://github.com/ahmednabeelshah/vincent-ai'}),
  exportEvaluationNotebook:async()=>({content:btoa(exportedNotebook)}),readEvaluationFile:async path=>values[path.split('/').at(-1)]};
 const {body,planId}=await evaluationPlan(grant,api,'profile');
 assert.equal(body.idempotency_token,hash(planId));
 assert.equal(body.tasks.length,1);
 assert.equal(body.tasks[0].task_key,'evaluate_step10');
 assert.equal(body.tasks[0].max_retries,0);
 assert.equal(body.tasks[0].compute.hardware_accelerator,'GPU_1xRTX6000');
 assert.equal(body.tasks[0].notebook_task.base_parameters.RESUME,'yes');
 assert.equal(body.tasks[0].notebook_task.base_parameters.ALLOW_A10G_FALLBACK,'no');
 values['base_replies.jsonl']=records(245);
 await assert.rejects(evaluationPlan(grant,api,'profile'),/policy denied/);
});

test('permission diagnostics distinguish parent visibility from OAuth scope failures',async()=>{
 for(const [stage,error,source] of [['ORIGINAL_RUN','Databricks HTTP 403','api'],['CHECKPOINT_GRID','Databricks OAuth HTTP 403','oauth']]){
  await assert.rejects(evaluationProbe(stage,async()=>{throw Error(error)}),err=>{
   assert.deepEqual(evaluationHold(err),{status:'HOLD_DATABRICKS_PREFLIGHT',stage,http_status:403,source});
   return true;
  });
 }
 await assert.rejects(evaluationProbe('REPOSITORY_READ',()=>evaluationProbe('GIT_FOLDER_STATUS',async()=>{throw Error('Databricks HTTP 403')})),err=>{
  assert.equal(evaluationHold(err).stage,'GIT_FOLDER_STATUS');return true;
 });
});

test('scalar recovery registration only accepts the pinned predecessor',()=>{
 assert.equal(evaluationGrant(JSON.stringify({...grant,recovery_of:649730659008018}),1000).recovery_of,649730659008018);
 assert.throws(()=>evaluationGrant(JSON.stringify({...grant,recovery_of:123}),1000),/policy denied/);
});
