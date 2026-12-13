import test from 'node:test';
import assert from 'node:assert/strict';
import {reviewBundle} from './file-admission.mjs';
import {createOneTimeLauncher,buildOneTimePayload} from './one-time-launcher.mjs';
const repository='owner/project',commit='a'.repeat(40),path='work/probe.py';
const policy={repositories:{[repository]:['work']}};
const bundle=await reviewBundle({policy,entry:{repository,commit,path},readBlob:async()=>({type:'file',mode:'100644',commit,bytes:new TextEncoder().encode('print(1)')})});
const registration={account:'secondary',repository,commit,bundleDigest:bundle.digest,runner:'reviewed-runner',cpuEnvironmentVersion:'6',gpuBaseEnvironment:'databricks_ai_v6',cancelAllowed:true};
policy.oneTimeRegistrations=[registration];
policy.approvals=[{digest:bundle.digest,operation:'validate',platform:'cpu',maxSeconds:600}];
const request={id:'1'.repeat(32),operation:'validate',platform:'cpu',timeoutSeconds:600};
const params={bundle,request,registration};
const ready={observedAt:1000,platform:'cpu',runnerVerified:true,resourceVerified:true,storageVerified:true,sharedLeaseVerified:true,zeroCostVerified:true};
test('one-time submission pins source and server-selected resources, no saved job creation',async()=>{
 const a={entry:bundle.files[0],bundleDigest:bundle.digest,platform:'cpu',timeoutSeconds:600};
 const p=await buildOneTimePayload(a,registration,request.id,'f'.repeat(64));
 assert.equal(p.git_source.git_commit,commit);assert.equal(p.tasks[0].spark_python_task.python_file,path);assert.equal(p.tasks[0].compute,undefined);assert.equal(p.job_id,undefined);
 await assert.rejects(()=>buildOneTimePayload(a,{...registration,commit:'b'.repeat(40)},request.id,'f'.repeat(64)),/reviewed/);
 const gpu=await buildOneTimePayload({...a,platform:'rtx6000'},registration,request.id,'f'.repeat(64));
 assert.equal(gpu.tasks[0].compute.hardware_accelerator,'GPU_1xRTX6000');
});
test('fail closed on missing readiness, unauthorized actor or unknown registration; no duplicate submit on ambiguity',async()=>{
 let calls=0,leased=false,storage=false;
 const launcher=createOneTimeLauncher({policy,clock:()=>1000,verifyExecuteScope:async x=>x==='owner',inspectReadiness:async()=>({...ready,storageVerified:storage}),
 api:{submitRun:async()=>{calls++;throw Error('ambiguous transport failure');}},
 journal:{reserve:async()=>{if(leased)return {status:'HOLD_LEASE'};leased=true;return {status:'RESERVED'};},markSubmissionUncertain:async()=>({status:'RECONCILE_SUBMISSION'})}});
 await assert.rejects(()=>launcher.submit(params,'other'),/reviewed/);
 await assert.rejects(()=>launcher.submit({...params,registration:{...registration}},'owner'),/reviewed/);
 await assert.rejects(()=>launcher.submit(params,'owner'),/readiness/);
 assert.equal(calls,0);storage=true;
 assert.deepEqual(await launcher.submit(params,'owner'),{status:'RECONCILE_SUBMISSION'});
 assert.deepEqual(await launcher.submit(params,'owner'),{status:'HOLD_LEASE'});assert.equal(calls,1);
});
