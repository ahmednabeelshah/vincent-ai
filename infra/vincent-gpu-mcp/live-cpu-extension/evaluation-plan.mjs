// Dedicated Step 10 contract. Registration is a Worker administrator secret.
export const EVAL_PARENT = 118065602215957;
const NOTEBOOK = 'notebooks/vincent_quant_32b_rtx_eval_resume';
const NOTEBOOK_SHA = '5f6757e7bf101a6d10ab9bd499c87f7f9b809739914528367a5cb2b71f28185e';
const CELL_SHA = '7d8e4d7578e4cbe6a0ece5c2d9e03850293ac3fd793a1367ec35bd6f5b9c7eac';
const MANIFEST = '57d87b32fb7504cdc783a912a5688b0b3114356d0d021b02a7e268d16d06f4e4';
const SOURCE_COMMIT = 'e76a136f515ab381353dad4834ca48881f738e8e';
const SCALAR_RECOVERY=Object.freeze({commit:'453ea2fa12756f00f5e40b0d58a2216a8e20d9a2',
 notebook:'280350e90c396b2c4ead5c3b0877d2c425eef32babb972a23c1a591eb61a549a',
 cells:'14df22f6c0511de663eae72af430be38b073419bdf4ad458091962b1ca1fbd93'});
export const PREDECESSOR_RUN=649730659008018;
const originalPin=Object.freeze({commit:SOURCE_COMMIT,notebook:NOTEBOOK_SHA,cells:CELL_SHA});
const planNameFor=pin=>'vincent-v8-mcp-eval-step10-'+pin.commit.slice(0,8);
const HEX = /^[a-f0-9]{64}$/;
const REPOSITORY = 'https://github.com/ahmednabeelshah/vincent-ai';
const deny = () => { throw Error('GPU evaluation policy denied'); };
const safePath = p => String(p ?? '').replace(/^\/Workspace(?=\/)/, '');
const validPath = p => typeof p === 'string' && !p.includes('..') && !p.includes('//') &&
 /^[A-Za-z0-9_./@-]+$/.test(p);
const id = v => Number.isSafeInteger(v) && v > 0;
const terminal = s => ['TERMINATED','SKIPPED','INTERNAL_ERROR'].includes(s?.life_cycle_state);
const fields = (x, keys) => x && typeof x === 'object' && !Array.isArray(x) &&
 Object.keys(x).sort().join(',') === keys.slice().sort().join(',');
const sha = async bytes => Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),
 b=>b.toString(16).padStart(2,'0')).join('');
const hash = s=>sha(new TextEncoder().encode(s));

export function evaluationGrant(raw, now){
 let g;
 try{g=JSON.parse(raw);}catch{deny();}
 if(!fields(g,['parent_task_id','not_before','expires','timeout_seconds','repo_root','checkpoint_root',
    'eval_set_dir','receipt_dir','notebook_export_sha256','checkpoint_manifest_sha256','frozen_lock_sha256',
    'candidate_sha256','baseline_sha256','candidate_rows','baseline_rows','loss_rows',
    'zero_cost_coverage_reference','license_ack','recipe_parameters',...(g?.recovery_of===undefined?[]:['recovery_of'])]) ||
    (g.recovery_of!==undefined&&g.recovery_of!==PREDECESSOR_RUN)||
    !id(g.parent_task_id)||!id(g.not_before)||!id(g.expires)||!id(g.timeout_seconds)||
    g.timeout_seconds<1800||g.timeout_seconds>43200||now<g.not_before||g.expires-now<g.timeout_seconds||
    g.expires-g.not_before>86400||!validPath(g.repo_root)||!safePath(g.repo_root).startsWith('/Users/')||
    !validPath(g.checkpoint_root)||!g.checkpoint_root.startsWith('/Volumes/workspace/default/vincent_checkpoints/')||
    !validPath(g.receipt_dir)||!g.receipt_dir.startsWith('/Volumes/workspace/default/vincent_checkpoints/')||
    !validPath(g.eval_set_dir)||!safePath(g.eval_set_dir).startsWith('/Users/')||
    !g.eval_set_dir.endsWith('/data/quant/eval/frozen_test_v1')||
    ![g.frozen_lock_sha256,g.candidate_sha256,g.baseline_sha256,g.notebook_export_sha256].every(x=>typeof x==='string'&&HEX.test(x))||
    g.checkpoint_manifest_sha256!==MANIFEST||g.candidate_rows!==480||g.baseline_rows!==246||g.loss_rows!==0||
    typeof g.zero_cost_coverage_reference!=='string'||!/^[A-Za-z0-9._:-]{8,120}$/.test(g.zero_cost_coverage_reference)||
    typeof g.license_ack!=='string'||!/^[^\r\n]{1,150} \d{4}-\d{2}-\d{2}$/.test(g.license_ack)||
    !fields(g.recipe_parameters,['TRAIN_ROWS','VAL_ROWS','MAX_STEPS','GEN_MAX_NEW_TOKENS','SEED'])||
    !Object.values(g.recipe_parameters).every(v=>typeof v==='string'&&/^\d{1,7}$/.test(v)))deny();
 return g;
}

class EvaluationPreflightError extends Error {
 constructor(stage,httpStatus,source){
  super('GPU evaluation policy denied');
  this.stage=stage;
  this.httpStatus=httpStatus;
  this.source=source;
 }
}
export async function evaluationProbe(stage,read){
 try{return await read();}catch(err){
  if(err instanceof EvaluationPreflightError)throw err;
  const match=/^Databricks (OAuth )?HTTP (\d{3})$/.exec(err?.message??'');
  if(match){
   console.warn('VINCENT_EVAL_PREFLIGHT:'+stage+':'+match[2]+':'+(match[1]?'OAUTH':'API'));
   throw new EvaluationPreflightError(stage,Number(match[2]),match[1]?'oauth':'api');
  }
  throw err;
 }
}
export function evaluationHold(err){
 if(!(err instanceof EvaluationPreflightError))return null;
 return {status:'HOLD_DATABRICKS_PREFLIGHT',stage:err.stage,http_status:err.httpStatus,source:err.source};
}

export async function evaluationPlan(g, api, environment){
 const pin=g.recovery_of===PREDECESSOR_RUN?SCALAR_RECOVERY:originalPin;
 const original=await evaluationProbe('ORIGINAL_RUN',()=>api.getRun(EVAL_PARENT));
 const task=original?.tasks?.find(t=>t.run_id===g.parent_task_id);
 const previous=task?.notebook_task?.base_parameters;
 if(original?.run_id!==EVAL_PARENT||!terminal(original.state)||!terminal(task?.state)||
    previous?.CKPT_DEST!==g.checkpoint_root||
    Object.entries(g.recipe_parameters).some(([k,v])=>previous[k]!==undefined&&previous[k]!==v))deny();
 const repo=await evaluationProbe('REPOSITORY_READ',()=>api.getEvaluationRepo(safePath(g.repo_root)));
 if(repo?.head_commit_id!==pin.commit||String(repo.url).replace(/\.git$/,'')!==REPOSITORY)deny();
 const notebookPath=safePath(g.repo_root)+'/'+NOTEBOOK;
 const exported=await evaluationProbe('NOTEBOOK_EXPORT',()=>api.exportEvaluationNotebook(notebookPath));
 if(typeof exported?.content!=='string')deny();
 const exportedBytes=Uint8Array.from(atob(exported.content),c=>c.charCodeAt(0));
 if(await sha(exportedBytes)!==g.notebook_export_sha256)deny();
 const nb=JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(exportedBytes));
 if(!Array.isArray(nb.cells))deny();
 const cells=nb.cells.map(({cell_type,source})=>[cell_type,(Array.isArray(source)?source.join(''):source).replace(/\r\n/g,'\n').trimEnd()]);
 if(await hash(JSON.stringify(cells))!==pin.cells)deny();
 // Bounded runner-visible audit. The administrator verifies full adapter file hashes before registering.
 const directory=g.checkpoint_root+'/quality_gate/';
 const [grid,lock,candidate,baseline]=await Promise.all([
  evaluationProbe('CHECKPOINT_GRID',()=>api.readEvaluationFile(g.checkpoint_root+'/grid_state.json')),
  evaluationProbe('FROZEN_EVALUATION_LOCK',()=>api.readEvaluationFile(directory+'test_evaluation_lock.json')),
  evaluationProbe('CANDIDATE_RESPONSES',()=>api.readEvaluationFile(directory+'candidate_replies.jsonl')),
  evaluationProbe('BASELINE_RESPONSES',()=>api.readEvaluationFile(directory+'base_replies.jsonl'))
 ]);
 const gridState=JSON.parse(grid);
 const lockValue=JSON.parse(lock);
 if(await hash(lock)!==g.frozen_lock_sha256||await hash(candidate)!==g.candidate_sha256||
    await hash(baseline)!==g.baseline_sha256||lockValue.manifest_sha256!==MANIFEST||
    lockValue.config_hash!==gridState.config_hash||lockValue.eval_set_dir!==g.eval_set_dir||
    !fields(gridState.completed,['1e-05','2e-05','5e-05'])||
    !Object.values(gridState.completed).some(entry=>entry.best_step===900))deny();
 const winner=Object.values(gridState.completed).sort((a,b)=>a.best_validation_loss-b.best_validation_loss||a.lr-b.lr)[0];
 if(winner.best_step!==900||!/^lr_[A-Za-z0-9_.-]+$/.test(winner.best_store??'')||
    !/^ckpt-00000900-[a-f0-9]{12}$/.test(lockValue.checkpoint??''))deny();
 const checkpoint=g.checkpoint_root+'/checkpoints/'+winner.best_store+'/'+lockValue.checkpoint+'/';
 const [manifest,marker,candidateLoss,baselineLoss]=await Promise.all([
  evaluationProbe('CHECKPOINT_MANIFEST',()=>api.readEvaluationFile(checkpoint+'manifest.json')),evaluationProbe('CHECKPOINT_MARKER',()=>api.readEvaluationFile(checkpoint+'COMMITTED')),
  evaluationProbe('EVALUATION_LOSS_LEDGER',()=>api.readEvaluationFile(directory+'candidate_losses.jsonl',true)),evaluationProbe('EVALUATION_LOSS_LEDGER',()=>api.readEvaluationFile(directory+'base_losses.jsonl',true))
 ]);
 if(await hash(manifest)!==MANIFEST||marker.trim()!==MANIFEST||
    JSON.parse(manifest).step!==900||candidateLoss||baselineLoss)deny();
 for(const [contents,count] of [[candidate,480],[baseline,246]]){
  if(!contents.endsWith('\n'))deny();
  const rows=contents.trimEnd().split('\n').map(line=>JSON.parse(line));
  if(rows.length!==count||new Set(rows.map(row=>row.item)).size!==count||
     rows.some(row=>typeof row.item!=='string'||!row.item||typeof row.text!=='string'))deny();
 }
 const planId=planNameFor(pin);
 const idempotency_token=await hash(planId);
 const params={...g.recipe_parameters,RUN:'yes',DRY_RUN:'no',STAGES:'all',RESUME:'yes',
  REQUEST:'rtx6000',MODE:'conservative',ALLOW_A10G_FALLBACK:'no',LOSS_IMPL:'chunked',
  CONFIRM_GPU:'I-AUTHORIZE-GPU-TRAINING', // notebook's existing GPU guard; the pinned notebook has no training path
  REPO_ROOT:g.repo_root,REPO_COMMIT:pin.commit,EXPECT_NOTEBOOK_SHA256:pin.notebook,
  CKPT_DEST:g.checkpoint_root,EVAL_SET_DIR:g.eval_set_dir,RECEIPT_DIR:g.receipt_dir,
  LICENSE_ACK:g.license_ack,AUTH_EXPIRES_UNIX:String(g.expires),MAX_MINUTES:String(Math.floor(g.timeout_seconds/60)-5)};
 return {planId,body:{run_name:planId,idempotency_token,timeout_seconds:g.timeout_seconds,
  environments:[{environment_key:'gpu',spec:{base_environment:environment}}],
  tasks:[{task_key:'evaluate_step10',environment_key:'gpu',compute:{hardware_accelerator:'GPU_1xRTX6000'},
   max_retries:0,timeout_seconds:g.timeout_seconds,
   notebook_task:{notebook_path:notebookPath,source:'WORKSPACE',base_parameters:params}}]}};
}

// Report only bounded notebook results for the registered task. Raw traceback/logs may contain secrets.
export function evaluationReport(output){
 const n=output?.notebook_output;
 if(n?.truncated)return {status:'TRUNCATED'};
 if(typeof n?.result!=='string'||n.result.length>900000)return {status:output?.error?'TASK_ERROR':'UNAVAILABLE'};
 let r;try{r=JSON.parse(n.result);}catch{return {status:'INVALID_JSON'};}
 if(!r||typeof r!=='object'||Array.isArray(r))return {status:'INVALID_JSON'};
 const compact=(x,depth=0)=>{
  if(x===null||typeof x==='boolean'||typeof x==='number')return x;
  if(typeof x==='string')return /^[A-Za-z0-9_.:/+-]{1,100}$/.test(x)?x:undefined;
  if(!x||depth>=6)return undefined;
  if(Array.isArray(x))return x.slice(0,40).map(v=>compact(v,depth+1)).filter(v=>v!==undefined);
  return Object.fromEntries(Object.entries(x).slice(0,70).filter(([k])=>/^[A-Za-z0-9_.:+-]{1,80}$/.test(k)&&
   !/^(prompt|response|responses|replies|raw|text|token|secret|api_key|path|url|file)$/i.test(k))
   .map(([k,v])=>[k,compact(v,depth+1)]).filter(([,v])=>v!==undefined));
 };
 const stage=r.quality_gate??{}, result=stage.result;
 const failure=String(stage.reason??r.stopped_reason??'').slice(0,320);
 const failureClass=[
  ['ILLEGAL_SEEK',/illegal seek/i],['STORAGE_PERMISSIONS',/permission denied|read.only file system/i],
  ['MISSING_MODULE',/no module named|importerror/i],['OUT_OF_MEMORY',/out of memory|oom/i],
  ['CHECKPOINT_MISMATCH',/checkpoint|manifest|binding mismatch/i],['SAVED_RESPONSES',/response|record|duplicate|replies|chunk/i],
  ['ATTENTION_IMPLEMENTATION',/attention|sdpa/i],['DEVICE_MISMATCH',/same device|device mismatch|cpu.*cuda/i],
  ['PRECHECK_PARITY',/parity|validation pairs|candidate loss/i],
  ['TIME_BUDGET',/time budget|timeout/i],['SHAPE_OR_DTYPE',/shape|dtype|mat1|mat2/i]
 ].find(([,pattern])=>pattern.test(failure))?.[0];
 const exceptionType=/^([A-Za-z][A-Za-z0-9_]*(?:Error|Exception))\s*:/.exec(failure)?.[1];
 const report={status:'RETRIEVED',verdict:compact(r.verdict),elapsed_minutes:compact(r.elapsed_minutes),
  platform:compact(r.platform),profile:compact(r.profile),quality_claim_allowed:r.quality_claim_allowed===true,
  promotion_allowed:r.promotion_allowed===true,quality_gate:{status:compact(stage.status),failure_class:failureClass??(failure?'OTHER':undefined),exception_type:exceptionType,
   generation_truncated:compact(stage.generation_truncated),result:compact(result)},
  progress:compact(r.stages?.evaluation_progress)};
 if(JSON.stringify(report).length>24000){
  report.quality_gate.result=compact({promotable:result?.promotable,failed:result?.failed});
  report.projection_limited=true;
 }
 return report;
}
export async function evaluationStatus(api, idValue, registered){
 const pin=registered.name===planNameFor(SCALAR_RECOVERY)?SCALAR_RECOVERY:originalPin;
 if(registered.name!==planNameFor(pin))deny();
 const r=await api.getRun(idValue), t=r?.tasks?.[0], p=t?.notebook_task?.base_parameters;
 if(r?.run_id!==idValue||r.run_name!==registered.name||r.tasks?.length!==1||
    t?.task_key!=='evaluate_step10'||safePath(t.notebook_task?.notebook_path)!==registered.path||
    p?.REPO_COMMIT!==pin.commit||p?.EXPECT_NOTEBOOK_SHA256!==pin.notebook||
    p?.CKPT_DEST!==registered.checkpoint||p?.REQUEST!=='rtx6000'||p?.RESUME!=='yes')deny();
 const state=s=>({life_cycle_state:s?.life_cycle_state,result_state:s?.result_state});
 const result={run_id:idValue,state:state(r.state),task:state(t.state),finished:terminal(r.state)&&terminal(t.state)};
 if(result.finished&&id(t.run_id)){
  try{result.report=evaluationReport(await api.getOutput(t.run_id));}
  catch(e){result.report={status:'OUTPUT_UNAVAILABLE',reason:/^Databricks (?:OAuth )?HTTP \d{3}$/.test(e?.message??'')?e.message:'READ_FAILED'};}
 }
 return result;
}
