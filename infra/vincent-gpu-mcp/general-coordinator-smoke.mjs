// Test only. Separate randomly named DO instances, no Databricks calls.
// Never use either production object name or real provider run IDs.
import {makeCoordinatedJournal} from './general-coordination.mjs';
const assert=(x,m)=>{if(!x)throw Error(m);};
export async function runIsolatedCoordinatorSmoke(env){
 assert(env.VINCENT_GENERAL_EXECUTION_ENABLED==='false','Execution must be disabled for diagnostic');
 const name='vincent-coordinator-test-v1-'+crypto.randomUUID();
 const shared=env.VINCENT_LEGACY_REGISTRY.getByName(name);
 const local=env.VINCENT_GPU_JOURNAL.getByName(name);
 const g=makeCoordinatedJournal(local,shared);
 const now=Math.floor(Date.now()/1000),a={approval_id:'a'.repeat(32),approval_sha256:'b'.repeat(64),expires:now+600,verified:true};
 const inv=(runs=[])=>({account:'secondary',project:'vincent',complete:true,observed_at:now,unresolved_submission:false,unresolved_cancellation:false,runs});
 const x={approval:a,inventory:inv(),now};
 assert((await local.current()).status==='IDLE'&&(await shared.coordinationStatus()).status==='IDLE','Isolated objects not empty');
 const [general,legacy]=await Promise.all([g.reserve(x),shared.claim({id:'synthetic-legacy',grant:{kind:'test-only'}})]);
 assert((general.status==='RESERVED')!==(legacy.kind==='claimed'),'Atomic race granted both or neither');
 if(legacy.kind==='claimed'){
  assert(general.status==='HOLD_LEASE','General should wait');
  await shared.record('synthetic-legacy',1);await shared.finish('synthetic-legacy',1);
  assert((await g.reserve(x)).status==='RESERVED','General cannot acquire after terminal legacy');
 }else assert(legacy.kind==='busy','Legacy should wait');
 assert((await g.markSubmissionUncertain({approval_id:a.approval_id,now})).status==='RECONCILE_SUBMISSION','Uncertain transition failed');
 assert((await shared.transitionGeneral({approval_id:a.approval_id,action:'abandon'})).status==='HOLD_RECONCILE','Uncertain lease released');
 assert((await shared.claim({id:'synthetic-second'})).kind==='busy','Concurrent legacy allowed');
 assert((await g.registerObservedRun({approval_id:a.approval_id,approval_sha256:'c'.repeat(64),run_id:2})).status==='HOLD_RECONCILE','Wrong digest accepted');
 assert((await g.registerObservedRun({approval_id:a.approval_id,approval_sha256:a.approval_sha256,run_id:2})).status==='TRACKING','Tracking failed');
 await shared.finish('general-v1:'+a.approval_id,2);
 assert((await shared.coordinationStatus()).status==='TRACKING','Legacy finish released General lease');
 assert((await g.markCancellationUncertain({approval_id:a.approval_id,run_id:2})).status==='RECONCILE_CANCELLATION','Cancellation journal failed');
 assert((await g.observeTerminal({approval_id:a.approval_id,run_id:2,now,inventory:inv([{run_id:2,state:'RUNNING'}])})).status==='HOLD_RECONCILE','Nonterminal release');
 assert((await g.observeTerminal({approval_id:a.approval_id,run_id:2,now,inventory:inv([{run_id:2,state:'TERMINATED'}])})).status==='TERMINAL','Terminal reconciliation failed');
 assert((await local.current()).status==='IDLE'&&(await shared.coordinationStatus()).status==='IDLE','Lease not released');
 assert((await g.reserve(x)).status==='ALREADY_CONSUMED','Duplicate approval accepted');
 return {status:'ISOLATED_COORDINATOR_SMOKE_PASS',atomic_race_verified:true,uncertain_hold_verified:true,digest_guard_verified:true,duplicate_protection_verified:true,cancellation_journal_verified:true,terminal_reconciliation_verified:true,synthetic_run_ids_only:true,production_lease_touched:false,provider_compute_submitted:false};
}
