// Read-only monitoring of administrator-registered owner-submitted Vincent jobs.
import {makeGeneralDatabricksTransport} from './general-databricks-transport.mjs';
import {registeredRuns,sanitizeRun} from './general-worker.mjs';
const terminal=new Set(['TERMINATED','SKIPPED','INTERNAL_ERROR']);
const id=x=>Number.isSafeInteger(x)&&x>0;
const num=x=>typeof x==='number'&&Number.isFinite(x)?x:null;
const bool=x=>typeof x==='boolean'?x:null;
const hash=x=>typeof x==='string'&&/^[a-f0-9]{64}$/.test(x)?x:null;
const code=x=>typeof x==='string'&&/^[A-Za-z0-9_.:-]{1,96}$/.test(x)?x:null;
const states=new Set(['GATE_EVALUATED','INCOMPLETE_RESUMABLE','FAIL','DRY_RUN','STRESS_PASSED','READY','PASS','SUCCESS','FAILED','VALIDATED','BLOCKED']);
const knownStatus=x=>states.has(x)?x:null;
export function monitorConfigured(env){return registeredRuns(env).length>0&&env.VINCENT_GENERAL_EXEC_CLIENT_ID==='15e99066-240e-4337-9ba3-c3bfdc164ed7'&&typeof env.VINCENT_GENERAL_EXEC_CLIENT_SECRET==='string'&&env.VINCENT_GENERAL_EXEC_CLIENT_SECRET.length>0;}
function metricTree(x,depth=0){
 if(depth>5)return null;
 if(typeof x==='boolean'||typeof x==='number')return typeof x==='number'?num(x):x;
 if(Array.isArray(x))return x.slice(0,40).map(y=>metricTree(y,depth+1));
 if(!x||typeof x!=='object')return null;
 const out=Object.create(null);
 for(const [k,v] of Object.entries(x).slice(0,100)){
  if(!/^[A-Za-z][A-Za-z0-9_.-]{0,63}$/.test(k)||/secret|token|password|credential|authorization|prompt|reply|text|message|trace|path|url|key/i.test(k))continue;
  if(typeof v!=='string')out[k]=metricTree(v,depth+1);
 }
 return out;
}
export function summarizeReport(raw){
 if(typeof raw!=='string'||raw.length>1000000)throw Error('Report unavailable or too large');
 const r=JSON.parse(raw);if(!r||Array.isArray(r)||typeof r!=='object')throw Error('Invalid report');
 const q=r.quality_gate||{},g=q.result||{},s=r.stages||{},sel=s.selection||{},data=s.data||{},p=r.params||{};
 const reason=typeof r.stopped_reason==='string'&&/time budget/i.test(r.stopped_reason)?'TIME_BUDGET':r.stopped_reason?'OTHER_STOP':null;
 return {verdict:knownStatus(r.verdict),report_status:code(r.status),stopped_reason:reason,elapsed_minutes:num(r.elapsed_minutes),config_hash:hash(r.config_hash),profile:code(r.profile),platform:code(r.platform),
  quality_claim_allowed:bool(r.quality_claim_allowed),promotion_allowed:bool(r.promotion_allowed),
  completed_candidates:Array.isArray(r.resume_plan?.completed)?r.resume_plan.completed.slice(0,16).map(Number).filter(Number.isFinite):[],
  selection:{lr:num(sel.lr),step:num(sel.step),validation_loss:num(sel.validation_loss),validation_loss_step0:num(sel.validation_loss_step0),manifest_sha256:hash(sel.manifest_sha256),training_helped_on_validation:bool(sel.training_helped_on_validation)},
  quality_gate:{status:code(q.status),promotable:bool(g.promotable),failed:Array.isArray(g.failed)?g.failed.slice(0,40).map(code).filter(Boolean):[],metrics:metricTree(g),recorded_candidate_replies:num(q.candidate?.n),recorded_base_replies:num(q.base?.n)},
  data:{train_rows:num(data.sizes?.train),test_rows:num(data.sizes?.test),supervised_tokens:num(data.train_tokens?.assistant_tokens),trainable_params:num(data.small_data?.trainable_params)},
  sequence_length:num(p.SEQ_LEN),generation_limit:num(p.GEN_MAX_NEW_TOKENS),source_integrity:bool(r.pinned_sources?.ok),dependency_lock_ok:bool(data.run_manifest?.lockfile?.ok)};
}
export async function monitorRun(env,runId,apiFactory=makeGeneralDatabricksTransport){
 if(!id(runId)||!registeredRuns(env).includes(runId)||!monitorConfigured(env))throw Error('Monitoring not authorized');
 const api=apiFactory(env),r=await api.getRun(runId),out=sanitizeRun(r,runId);
 for(const k of ['start_time','end_time','run_duration'])if(Number.isSafeInteger(r[k])&&r[k]>=0)out[k]=r[k];
 const tasks=Array.isArray(r.tasks)?r.tasks:[];
 out.tasks=out.tasks.map((t,i)=>({...t,task_key:code(tasks[i]?.task_key)}));
 if(!terminal.has(r.state?.life_cycle_state))return out;
 // Never request caller-specified output IDs: only notebook tasks returned by authorized parent.
 const selected=tasks.filter(t=>id(t.run_id)&&t.notebook_task&&terminal.has(t.state?.life_cycle_state)).slice(0,8);
 if(!tasks.length&&r.notebook_task)selected.push(r);
 out.reports=[];
 for(const t of selected){
  let o;
  try{o=await api.getOutput(t.run_id);}catch(e){out.reports.push({run_id:t.run_id,status:'UNAVAILABLE',reason:'UPSTREAM_OUTPUT_REQUEST_FAILED',http_status:Number.isInteger(e?.httpStatus)&&e.httpStatus>=400&&e.httpStatus<=599?e.httpStatus:null});continue;}
  try{
   if(o.metadata?.run_id!==t.run_id){out.reports.push({run_id:t.run_id,status:'UNAVAILABLE',reason:'OUTPUT_IDENTITY_MISMATCH'});continue;}
   if(typeof o.notebook_output?.result!=='string'){out.reports.push({run_id:t.run_id,status:'UNAVAILABLE',reason:'NO_NOTEBOOK_RESULT'});continue;}
   if(o.notebook_output?.truncated===true){out.reports.push({run_id:t.run_id,status:'TRUNCATED'});continue;}
   out.reports.push({run_id:t.run_id,task_key:code(t.task_key),status:'RETRIEVED',report:summarizeReport(o.notebook_output?.result)});
  }catch{out.reports.push({run_id:t.run_id,status:'UNAVAILABLE',reason:'REPORT_PARSE_OR_SIZE_LIMIT'});}
 }
 return out;
}
