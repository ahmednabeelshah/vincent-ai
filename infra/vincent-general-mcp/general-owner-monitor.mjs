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
function repairMetrics(r){
 const out=Object.create(null);
 const numbers=(x,keys)=>{const o=Object.create(null);if(!x||typeof x!=='object'||Array.isArray(x))return o;for(const k of keys)if(typeof x[k]==='number'&&Number.isFinite(x[k]))o[k]=x[k];return o;};
 const flags=(x,keys,o)=>{for(const k of keys)if(typeof x?.[k]==='boolean')o[k]=x[k];return o;};
 const fields=['planned','missing','tested','candidate_correct','candidate_parsed','single_line_correct','answer_line_count_not_one','stopped_before_limit','v7_correct','wins_vs_v7','regressions_vs_v7','token_limit_hits','invalid_utf8_replies','early_stop_first_token'];
 const families=['overall','scanner','funding','margin','microstructure','pnl','research','risk','sizing','add','subtract','multiply','divide','reasoning','coding','math','financial','all','fixed'];
 const score=x=>{const o=flags(x,['complete','single_batch_exact_parity'],numbers(x,fields));if(x?.counts&&typeof x.counts==='object'){o.counts=Object.create(null);for(const f of families)if(Object.hasOwn(x.counts,f))o.counts[f]=numbers(x.counts[f],fields);}return o;};
 Object.assign(out,numbers(r,['planned','completed_questions','remaining_questions','resumed_questions','optimizer_steps','substituted_tensors']));
 flags(r,['quality_acceptance','batch_parity','exact_logit_reversion'],out);
 for(const k of ['original_v10','repaired_v10','baseline','repaired_decode'])if(r[k]&&typeof r[k]==='object')out[k]=score(r[k]);
 for(const k of ['paired_vs_v10','paired_vs_v7','paired_vs_v9b'])if(r[k]&&typeof r[k]==='object')out[k]=numbers(r[k],['wins','losses','n','mcnemar_exact_p']);
 if(r.teacher_forced&&typeof r.teacher_forced==='object'){out.teacher_forced=Object.create(null);for(const f of families)if(Object.hasOwn(r.teacher_forced,f))out.teacher_forced[f]=numbers(r.teacher_forced[f],['n','nll','nll_delta','token_accuracy','token_accuracy_delta','first_stop_probability','first_stop_probability_delta']);}
 if(typeof r.interrupted_stage==='string'&&/^fixed-[0-9]{4}$/.test(r.interrupted_stage))out.interrupted_stage=r.interrupted_stage;
 return out;
}
function cpuResearchReport(r){
 if(r.execution_device!=='cpu'||!['V9B_FROZEN_DIAGNOSTIC_COMPLETE','ACTUAL_V9B_CPU_HEAD_RESEARCH'].includes(r.status))return null;
 const fields=['historical','development','development_correct','development_criteria','historical_regression','shuffled_hidden','routing_weights'];
 const evidence=Object.create(null);
 for(const k of fields)if(r[k]!==undefined)evidence[k]=metricTree(r[k]);
 const ablations=x=>Object.entries(x??{}).slice(0,56).filter(([k,v])=>/^[A-Za-z0-9_.:/-]{1,160}$/.test(k)&&v&&typeof v==='object').map(([name,v])=>({name,metrics:metricTree(v)}));
 return {status:r.status,execution_device:'cpu',parent_manifest:hash(r.parent_manifest),historical_panel:hash(r.historical_panel),
 tokenizer_sha256:hash(r.tokenizer_sha256),development_digest:hash(r.development_digest),train_corpus:hash(r.train_corpus),head_sha256:hash(r.head_sha256),
 elapsed_seconds:num(r.elapsed_seconds),optimizer_steps:num(r.optimizer_steps),optimizer_steps_per_arm:num(r.optimizer_steps_per_arm),
 checkpoint_readback:bool(r.checkpoint_readback),restoration_verified:bool(r.restoration_verified),parent_restored:bool(r.parent_restored),
 semantic_exclusion_verified:bool(r.semantic_exclusion_verified),independent_evaluation_completed:bool(r.independent_evaluation_completed),
 promotion_allowed:bool(r.promotion_allowed),selected_for_regression:['ce_only','ce_replay_kl'].includes(r.selected_for_regression)?r.selected_for_regression:null,
 conditional_baseline:Array.isArray(r.conditional_baseline)?r.conditional_baseline.slice(0,9).map(v=>({family:code(v.family),metrics:metricTree(v)})):[],
 peer_omissions:ablations(r.peer_omissions),block_omissions:ablations(r.block_omissions),evidence};
}
export function summarizeReport(raw){
 if(typeof raw!=='string'||raw.length>1000000)throw Error('Report unavailable or too large');
 const r=JSON.parse(raw);if(!r||Array.isArray(r)||typeof r!=='object')throw Error('Invalid report');
 const q=r.quality_gate||{},g=q.result||{},s=r.stages||{},sel=s.selection||{},data=s.data||{},p=r.params||{};
 const reason=typeof r.stopped_reason==='string'&&/time budget/i.test(r.stopped_reason)?'TIME_BUDGET':r.stopped_reason?'OTHER_STOP':null;
 const cpu=cpuResearchReport(r);
 return {...(cpu?{cpu_research:cpu}:{}),diagnostic_metrics:repairMetrics(r),verdict:knownStatus(r.verdict),report_status:code(r.status),stopped_reason:reason,elapsed_minutes:num(r.elapsed_minutes),config_hash:hash(r.config_hash),profile:code(r.profile),platform:code(r.platform),
  quality_claim_allowed:bool(r.quality_claim_allowed),promotion_allowed:bool(r.promotion_allowed),
  completed_candidates:Array.isArray(r.resume_plan?.completed)?r.resume_plan.completed.slice(0,16).map(Number).filter(Number.isFinite):[],
  selection:{lr:num(sel.lr),step:num(sel.step),validation_loss:num(sel.validation_loss),validation_loss_step0:num(sel.validation_loss_step0),manifest_sha256:hash(sel.manifest_sha256),training_helped_on_validation:bool(sel.training_helped_on_validation)},
  quality_gate:{status:code(q.status),promotable:bool(g.promotable),failed:Array.isArray(g.failed)?g.failed.slice(0,40).map(code).filter(Boolean):[],metrics:metricTree(g),recorded_candidate_replies:num(q.candidate?.n),recorded_base_replies:num(q.base?.n)},
  data:{train_rows:num(data.sizes?.train),test_rows:num(data.sizes?.test),supervised_tokens:num(data.train_tokens?.assistant_tokens),trainable_params:num(data.small_data?.trainable_params)},
  sequence_length:num(p.SEQ_LEN),generation_limit:num(p.GEN_MAX_NEW_TOKENS),source_integrity:bool(r.pinned_sources?.ok),dependency_lock_ok:bool(data.run_manifest?.lockfile?.ok)};
}
// Never emit raw upstream errors, paths, stack traces or notebook output.
export function summarizeCPUFailure(o,t){
 if(t?.compute?.hardware_accelerator||!/^notebooks\/research\/cpu_[A-Za-z0-9_-]+(?:\.py)?$/.test(t?.notebook_task?.notebook_path??''))return null;
 const raw=[o?.error,o?.error_trace,t?.state?.state_message,o?.metadata?.state?.state_message].filter(x=>typeof x==='string').map(x=>x.slice(0,120000)).join('\n');
 const types=['ModuleNotFoundError','ImportError','FileNotFoundError','PermissionError','StopIteration','MemoryError','OSError','RuntimeError','ValueError','TypeError','AttributeError','NameError','AssertionError','SyntaxError','KeyError','IndexError'];
 const hits=Array.from(raw.matchAll(new RegExp('\\b('+types.join('|')+')\\b','g')));
 const error_class=hits.at(-1)?.[1]??null;
 const modules=['torch','numpy','vincent','experiments','safetensors','sentencepiece','transformers','tokenizers','huggingface_hub','pandas','scipy','yaml','regex','einops'];
 const missing=modules.find(m=>raw.includes("No module named '"+m+"'")||raw.includes('No module named "'+m+'"'))??null;
 let category='UNCLASSIFIED';
 if(missing||error_class==='ModuleNotFoundError'||error_class==='ImportError')category='DEPENDENCY_OR_IMPORT';
 else if(error_class==='StopIteration')category='SOURCE_ROOT_NOT_FOUND';
 else if(/manifest mismatch|checkpoint manifest|manifest hash|sha256 mismatch/i.test(raw))category='ARTIFACT_INTEGRITY';
 else if(/permission denied|permission_denied|not authorized|insufficient privileges/i.test(raw)||error_class==='PermissionError')category='ACCESS_DENIED';
 else if(/native_sampled_recovery_v9b|native_unification_inputs_v2/.test(raw)&&error_class==='FileNotFoundError')category='PRIVATE_ARTIFACT_NOT_FOUND';
 else if(error_class==='FileNotFoundError')category='FILE_NOT_FOUND';
 else if(/out of memory|oom killed/i.test(raw)||error_class==='MemoryError')category='MEMORY';
 else if(/notebook not found|failed to checkout|git credentials/i.test(raw))category='GIT_OR_NOTEBOOK_SOURCE';
 else if(/CPU-only execution required|Non-CPU parameter/.test(raw))category='DEVICE_GUARD';
 else if(/Diagnostic time bound exceeded/.test(raw))category='SCIENTIFIC_TIME_GUARD';
 else if(error_class)category='PYTHON_ERROR';
 return {category,error_class,missing_module:missing};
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
   if(typeof o.notebook_output?.result!=='string'){const failure=summarizeCPUFailure(o,t);out.reports.push({run_id:t.run_id,status:'UNAVAILABLE',reason:'NO_NOTEBOOK_RESULT',...(failure?{cpu_failure:failure}:{})});continue;}
   if(o.notebook_output?.truncated===true){out.reports.push({run_id:t.run_id,status:'TRUNCATED'});continue;}
   out.reports.push({run_id:t.run_id,task_key:code(t.task_key),status:'RETRIEVED',report:summarizeReport(o.notebook_output?.result)});
  }catch{out.reports.push({run_id:t.run_id,status:'UNAVAILABLE',reason:'REPORT_PARSE_OR_SIZE_LIMIT'});}
 }
 return out;
}
