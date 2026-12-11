// Read-only Cloudflare administrator diagnostic. No HTTP route or MCP auth bypass.
// Invoked exclusively through Cloudflare's authenticated Workflows control plane.
import {PIN,makeDatabricks,ownRun} from './worker.mjs';
const states=new Set(['PENDING','RUNNING','TERMINATING','TERMINATED','SKIPPED','INTERNAL_ERROR','BLOCKED','WAITING_FOR_RETRY','QUEUED']);
const results=new Set(['SUCCESS','FAILED','TIMEDOUT','CANCELED','MAXIMUM_CONCURRENT_RUNS_REACHED','EXCLUDED','SUCCESS_WITH_FAILURES','UPSTREAM_FAILED','UPSTREAM_CANCELED','DISABLED']);
const gateStates=new Set(['PASS','FAIL','NOT_APPLICABLE','BLOCKED','SKIPPED','ERROR','PENDING']);
const profiles=new Set(['a10g_v7','rtx6000_conservative','rtx6000_optimized']);
const state=x=>({life_cycle_state:states.has(x?.life_cycle_state)?x.life_cycle_state:null,result_state:results.has(x?.result_state)?x.result_state:null});
const num=x=>typeof x==='number'&&Number.isFinite(x)?x:null;
const short=(x,re)=>typeof x==='string'&&re.test(x)?x:null;
const verdicts=new Set(['READY','NOT_READY','FAIL','FAILED','BLOCKED','SIMULATED_READY','PARTIAL']);
function metrics(x){
 if(!x||typeof x!=='object')return null;
 return {passed:x.passed===true,peak_reserved_gib:num(x.peak_reserved_gib),peak_reserved_fraction:num(x.peak_reserved_fraction),tokens_per_second:num(x.tokens_per_second),update_seconds:Array.isArray(x.update_seconds)?x.update_seconds.slice(0,8).map(num):[],limit_gib:num(x.limit_gib)};
}
export function projectReport(r){
 if(!r||typeof r!=='object')return null;
 const gates={};
 for(let i=1;i<=15;i++){const g=r.gates?.[String(i)];if(g)gates[i]={name:short(g.name,/^[a-z_]{1,64}$/),status:gateStates.has(g.status)?g.status:'UNKNOWN'};}
 const f=r.fingerprint||{};
 return {verdict:verdicts.has(r.verdict)?r.verdict:'UNKNOWN',repo_commit:short(r.repo_commit,/^[a-f0-9]{40}$/),first_unpassed_gate:num(r.first_unpassed_gate),ready_profiles:Array.isArray(r.ready_profiles)?r.ready_profiles.filter(x=>profiles.has(x)):[],
 fingerprint:{class:short(f.class,/^[a-z0-9_]{1,64}$/),total_gib:num(f.total_gib),driver_major:short(f.driver_major,/^[0-9]{1,5}$/),torch:short(f.torch,/^[0-9a-zA-Z.+_-]{1,40}$/),torch_cuda:short(f.torch_cuda,/^[0-9.]{1,16}$/)},
 gates,measured:{baseline_stress:metrics(r.measured?.baseline_stress),optimized_stress:metrics(r.measured?.optimized_stress)}};
}
export async function probe(env,api=makeDatabricks(env)){
 const runs=[];
 for(const id of PIN.known_runs){
  const record={run_id:id};
  try{
   const r=ownRun(await api.getRun(id),id);
   record.state=state(r.state);record.task=state(r.tasks[0].state);
   if(record.state.life_cycle_state==='TERMINATED'&&record.task.life_cycle_state==='TERMINATED'){
    try{
     const o=await api.getOutput(r.tasks[0].run_id);
     if(o.notebook_output?.truncated===true)record.report_status='TRUNCATED';
     else if(typeof o.notebook_output?.result==='string'&&o.notebook_output.result.length<=900000)record.report=projectReport(JSON.parse(o.notebook_output.result));
     else record.report_status='NO_JSON_OUTPUT';
    }catch(e){record.report_status=/^Databricks HTTP [0-9]{3}$/.test(String(e.message))?e.message:'OUTPUT_UNAVAILABLE';}
   }
  }catch(e){const m=String(e.message);record.error=/^(Databricks (?:HTTP [0-9]{3}|OAuth HTTP [0-9]{3}|OAuth transport failed|OAuth invalid response|transport ambiguous; reconcile before retry)|GPU credential not configured|GPU policy denied)$/.test(m)?m:'PROBE_DENIED';}
  runs.push(record);
 }
 return {checked_at:new Date().toISOString(),read_only:true,runs};
}

/** Owner-approved fixed-ID recovery diagnosis. Read-only. No arbitrary IDs, paths, credentials or raw logs. */
export const RECOVERY_RUNS=Object.freeze([
 {id:99030978833817,mode:'optimized'},
 {id:627461729533330,mode:'conservative'}
]);
export async function recoveryProbe(env,api=makeDatabricks(env)){
 const runs=[];
 for(const pin of RECOVERY_RUNS){
  const record={run_id:pin.id,mode:pin.mode};
  try{
   const r=await api.getRun(pin.id);
   if(r?.run_id!==pin.id){record.error='RUN_ID_MISMATCH';runs.push(record);continue;}
   record.state=state(r.state);
   record.run_name_matches=r.run_name===`vincent-v8-mcp-train-rtx6000-${pin.mode}-${PIN.commit.slice(0,7)}`;
   record.task_count=Array.isArray(r.tasks)?r.tasks.length:null;
   if(record.task_count===1){
    const t=r.tasks[0],p=t.notebook_task?.base_parameters||{};
    record.task=state(t.state);
    record.task_key_matches=t.task_key==='train';
    record.task_run_id=Number.isSafeInteger(t.run_id)&&t.run_id>0?t.run_id:null;
    const checks={path:t.notebook_task?.notebook_path,commit:p.REPO_COMMIT,mode:p.MODE,platform:p.REQUEST,hash:p.EXPECT_NOTEBOOK_SHA256,dest:p.CKPT_DEST};
    const expected={path:PIN.root+'/notebooks/vincent_quant_32b_dual_v8',commit:PIN.commit,mode:pin.mode,platform:'rtx6000',hash:PIN.train_sha,dest:PIN.ckpt+'/quant_v8'};
    record.pin_checks=Object.fromEntries(Object.entries(checks).map(([k,v])=>[k,v===undefined?'MISSING':(k==='path'?v.replace(/^\/Workspace/,'')===expected[k].replace(/^\/Workspace/,''):v===expected[k])?'MATCH':'MISMATCH']));
    record.identity_verified=record.run_name_matches&&record.task_key_matches&&!!record.task_run_id&&Object.values(record.pin_checks).every(x=>x==='MATCH');
    if(record.identity_verified&&record.state.life_cycle_state==='TERMINATED'&&record.task.life_cycle_state==='TERMINATED'){
     try{
      const o=await api.getOutput(record.task_run_id);
      if(o.notebook_output?.truncated===true)record.report_status='TRUNCATED';
      else if(typeof o.notebook_output?.result==='string'&&o.notebook_output.result.length<=900000){
       const p=JSON.parse(o.notebook_output.result);
       record.report_status='JSON';
       record.report={verdict:short(p.verdict,/^[A-Z_]{1,40}$/),elapsed_minutes:num(p.elapsed_minutes),resumable:p.resumable===true,
        config_hash:short(p.config_hash,/^[a-f0-9]{64}$/),
        completed:Object.keys(p.stages?.lr_grid||{}).filter(k=>['1e-05','2e-05','5e-05'].includes(k)),
        candidates:Object.fromEntries(Object.entries(p.stages?.candidates||{}).filter(([k])=>['1e-05','2e-05','5e-05'].includes(k)).map(([k,v])=>[k,{finished:v.finished===true,next_step:num(v.next_step)}]))};
      }else record.report_status='NO_JSON_OUTPUT';
     }catch{record.report_status='OUTPUT_UNAVAILABLE';}
    }
   }
  }catch(e){record.error=/^Databricks HTTP [0-9]{3}$/.test(String(e.message))?String(e.message):'PROBE_DENIED';}
  runs.push(record);
 }
 return {read_only:true,runs};
}
