// Read-only diagnostics, no privilege escalation or launch authorization.
import {makeGeneralDatabricksTransport} from './general-databricks-transport.mjs';
import {parseStandingPolicy} from './general-standing-runtime.mjs';
const RUN_ID=685738115387835;
const states=new Set(['QUEUED','PENDING','RUNNING','TERMINATING','TERMINATED','SKIPPED','INTERNAL_ERROR','BLOCKED','WAITING_FOR_RETRY']);
const results=new Set(['SUCCESS','FAILED','TIMEDOUT','CANCELED','MAXIMUM_CONCURRENT_RUNS_REACHED','UPSTREAM_CANCELED','UPSTREAM_FAILED','EXCLUDED','DISABLED']);
const evidence=['reviewed','cpu_tests_passed','runner_acl_verified','free_compute_verified','legacy_launches_retired','inventory_scope_attested'];
function policyDiagnostic(env,now){
 let p=null;
 try{p=JSON.parse(env.VINCENT_GENERAL_STANDING_POLICY||'null');}catch{}
 const configured=!!parseStandingPolicy(env.VINCENT_GENERAL_STANDING_POLICY,now);
 const missing=evidence.filter(k=>p?.[k]!==true);
 return {execution_switch:env.VINCENT_GENERAL_EXECUTION_ENABLED==='true',
   standing_policy_valid:configured,missing_attestations:missing,
   workload_count:p?.workloads&&typeof p.workloads==='object'&&!Array.isArray(p.workloads)?Object.keys(p.workloads).length:0,
   requires_valid_policy:!configured};
}
export async function connectionProbe(env,apiFactory=makeGeneralDatabricksTransport,clock=()=>Math.floor(Date.now()/1000)){
 const api=apiFactory(env);
 const r=await api.getRun(RUN_ID);
 if(r?.run_id!==RUN_ID||!states.has(r.state?.life_cycle_state))throw Error('Invalid probe response');
 const out={databricks_oauth_verified:true,secondary_run_read_verified:true,run_id:RUN_ID,state:r.state.life_cycle_state,
   authorization:policyDiagnostic(env,clock()),inventory:{visible_active_count:null,verified:false,global_visibility_attested:false}};
 if(results.has(r.state?.result_state))out.result_state=r.state.result_state;
 for(const k of ['start_time','end_time','run_duration'])if(Number.isSafeInteger(r[k])&&r[k]>=0)out[k]=r[k];
 try{
  const active=await api.listActiveRuns();
  if(!Array.isArray(active)||active.length>1024||!active.every(x=>Number.isSafeInteger(x.run_id)&&states.has(x.state)))throw Error('invalid inventory');
  out.inventory.visible_active_count=active.length;
  out.inventory.verified=true;
  // A scoped list is not proof that every workspace launch is visible.
  // Never set global_visibility_attested from this endpoint.
 }catch{}
 return out;
}
