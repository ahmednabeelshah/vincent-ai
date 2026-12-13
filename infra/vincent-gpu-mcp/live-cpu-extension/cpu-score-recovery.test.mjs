import test from 'node:test';
import assert from 'node:assert/strict';
import {scoreCoverage,scoreCostPolicy,scorePreflight,submitScore,reconcileFailedScore,FAILED_SCORE_RUN,SCORE_RUN,SCORE_SOURCE} from './cpu-score-recovery.mjs';
test('CPU recovery requires its own bounded coverage evidence',()=>{
 const now=1000,p={run_id:SCORE_RUN,scope:'step10-cpu-score',zero_cost_verified:true,expires:now+1800,reference:'reviewed-cost-001'};
 const env=x=>({VINCENT_CPU_SCORE_COVERAGE:JSON.stringify(x)});
 assert.equal(scoreCoverage({},now),false);
 assert.equal(scoreCoverage(env(p),now),true);
 for(const patch of [{run_id:1},{scope:'gpu'},{expires:now+1799},{zero_cost_verified:false},{reference:''}])assert.equal(scoreCoverage(env({...p,...patch}),now),false);
});
test('missing original registry cannot import a notebook or submit compute',async()=>{
 const registry={lookup:async()=>null};
 const api={ensureScoreNotebook:()=>{throw Error('unexpected import')},submitEvaluation:()=>{throw Error('unexpected submission')}};
 assert.deepEqual(await scorePreflight({env:{},api,registry,now:1000}),{status:'HOLD_ORIGINAL_RUN'});
 assert.equal((await submitScore({env:{},api,registry,clock:()=>1000})).status,'HOLD_POLICY');
});
test('notebook pinned to CPU replay and separate output',()=>{
 assert.match(SCORE_SOURCE,/CUDA_VISIBLE_DEVICES/);
 assert.match(SCORE_SOURCE,/step10_cpu_score_recovery_87470d5/);
 assert.match(SCORE_SOURCE,/453ea2fa12756f00f5e40b0d58a2216a8e20d9a2/);
 assert.match(SCORE_SOURCE,/gzip.open/);
});

test('owner waiver is limited to the fixed CPU recovery and does not claim free credits',()=>{
 const owner={schema:'vincent-owner-standing-v1',account:'secondary',approved:true,no_repeated_consent:true,existing_infrastructure_only:true,protect_checkpoints:true,retain_runtime_authorization:true,retain_budget_and_acl_checks:true,operations:['download_weights','train','validate','resume','retry_reconciled']};
 const env={VINCENT_OWNER_STANDING_POLICY:JSON.stringify(owner)};
 assert.equal(scoreCostPolicy({},1000).allowed,false);
 assert.deepEqual(scoreCostPolicy(env,1000),{allowed:true,zero_cost_verified:false,zero_cost_required:false,cost_mode:'OWNER_AUTHORIZED_POSSIBLE_CHARGES',timeout_seconds:1800});
});

test('retry only releases the exact failed registered CPU scoring run',async()=>{
 const old={id:'old',run_id:FAILED_SCORE_RUN,grant:{kind:'step10-cpu-score',name:'vincent-step10-cpu-score-87470d5-r3',path:'/Users/owner/old'}};
 let released=0;
 const registry={lookup:async()=>old,finish:async(id,run)=>{assert.equal(id,'old');assert.equal(run,FAILED_SCORE_RUN);released++}};
 const task={task_key:'score_step10',run_id:950951221786377,state:{life_cycle_state:'TERMINATED',result_state:'FAILED'},notebook_task:{notebook_path:'/Workspace/Users/owner/old'}};
 const run={run_id:FAILED_SCORE_RUN,run_name:old.grant.name,state:{life_cycle_state:'INTERNAL_ERROR',result_state:'FAILED'},tasks:[task,{...task,run_id:372695037672338}]};
 assert.equal(await reconcileFailedScore({getRun:async()=>({...run,state:{life_cycle_state:'RUNNING'}})},registry),false);
 assert.equal(await reconcileFailedScore({getRun:async()=>({...run,tasks:[task,{task_key:'system',state:{life_cycle_state:'RUNNING'}}]})},registry),false);
 assert.equal(await reconcileFailedScore({getRun:async()=>run},registry),true);
 assert.equal(released,1);
 assert.match(SCORE_SOURCE,/CPU scoring subprocess failed:/);
 assert.match(SCORE_SOURCE,/87470d5_r4/);
 assert.match(SCORE_SOURCE,/expected,"vincent","scripts"/);
 assert.match(SCORE_SOURCE,/out=Path\(temp\)\/"scored"/);
 assert.match(SCORE_SOURCE,/Published artifact checksum mismatch/);
 assert.match(SCORE_SOURCE,/PUBLISHED\.json/);
});
