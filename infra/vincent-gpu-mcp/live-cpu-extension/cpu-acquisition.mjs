// Fixed CPU-only acquisition path, separate from GPU policy. No caller-selected parameters.
import {standingConsent} from './standing-consent.mjs';
export const FAILED_GIT_RUN=669649652716240;
export const CPU_NOTEBOOK_SOURCE="# Databricks notebook source\n# MAGIC %md\n# MAGIC # Vincent Neural Fusion — authorized pilot\n# MAGIC CPU only. One publisher checkpoint, pinned revision, 10 GB payload ceiling.\n# MAGIC Run only in the secondary workspace after confirming storage/credit coverage.\n# COMMAND ----------\n# MAGIC %pip install huggingface_hub\n# COMMAND ----------\nimport json, hashlib, re, time\nfrom pathlib import Path\nfrom concurrent.futures import ThreadPoolExecutor\nfrom huggingface_hub import HfApi, hf_hub_download\ndbutils.widgets.text(\"CONFIRM\", \"\")\ndbutils.widgets.text(\"FILE_WORKERS\", \"8\")\nif dbutils.widgets.get(\"CONFIRM\") != \"I-AUTHORIZE-CHECKPOINT-DOWNLOAD\":\n    raise ValueError(\"Confirm CPU/storage credit coverage and set CONFIRM\")\nroot = Path(\"/Volumes/workspace/default/vincent_checkpoints/neural_fusion\")\nif not root.is_dir():\n    raise ValueError(\"Existing authorized checkpoint volume required\")\nrepo = \"mistralai/Ministral-3-3B-Instruct-2512\"\nrevision = \"d07744a1b69c36ce86636d90ac03c7ca710d40d4\"\nmodel_id = \"mistral.ministral-3-3b-instruct\"\ninfo = HfApi().model_info(repo, revision=revision, files_metadata=True)\nif info.sha != revision or info.gated or getattr(info.card_data, \"license\", None) != \"apache-2.0\":\n    raise ValueError(\"Checkpoint identity/access/license preflight failed\")\ndef allowed(s):\n    p = Path(s.rfilename)\n    return not p.is_absolute() and \"..\" not in p.parts and (p.suffix in {\".safetensors\",\".json\",\".txt\",\".model\",\".tiktoken\",\".jinja\"} or p.name in {\"LICENSE\",\"NOTICE\",\"README.md\"})\nfiles = [s for s in info.siblings if allowed(s)]\nif not any(s.rfilename.endswith(\".safetensors\") for s in files) or not any(s.rfilename in {\"config.json\",\"params.json\"} for s in files):\n    raise ValueError(\"Missing checkpoint files\")\nif any(type(s.size) is not int or s.size < 0 for s in files):\n    raise ValueError(\"Unknown file size\")\ntotal = sum(s.size for s in files)\nif total > 10_000_000_000:\n    raise ValueError(\"10 GB payload ceiling exceeded\")\ndest = root / model_id / revision\ndest.mkdir(parents=True, exist_ok=True)\nworkers = max(1,min(8,int(dbutils.widgets.get(\"FILE_WORKERS\"))))\nstart = time.monotonic()\ndef transfer(s):\n    p = Path(hf_hub_download(repo, filename=s.rfilename, revision=revision, local_dir=dest))\n    if p.stat().st_size != s.size:\n        raise ValueError(\"Size mismatch: \"+s.rfilename)\n    h = hashlib.sha256()\n    with p.open(\"rb\") as f:\n        for b in iter(lambda:f.read(8*1024*1024),b\"\"):\n            h.update(b)\n    digest = h.hexdigest()\n    expected = getattr(getattr(s,\"lfs\",None),\"sha256\",None)\n    if expected and digest != expected:\n        raise ValueError(\"Publisher checksum mismatch: \"+s.rfilename)\n    return {\"path\":s.rfilename,\"bytes\":s.size,\"sha256\":digest,\"publisher_sha256_checked\":bool(expected)}\nwith ThreadPoolExecutor(max_workers=workers) as pool:\n    receipts = list(pool.map(transfer, files))\nreport = {\"id\":model_id,\"repo\":repo,\"revision\":revision,\"license\":\"apache-2.0\",\"status\":\"downloaded_file_verified_not_model_validated\",\"bytes\":total,\"files\":receipts,\"elapsed_seconds\":round(time.monotonic()-start,2),\"neural_fusion_completed\":False}\n(dest/\"vincent_acquisition_receipt.json\").write_text(json.dumps(report,indent=2))\nprint(json.dumps(report,indent=2))\n";
const REPO='https://github.com/ahmednabeelshah/vincent-ai';
export const CPU=Object.freeze({commit:'e0809f76299177aa9412b0273809a8a003903727',notebook:'notebooks/31_neural_fusion_pilot.py',model:'mistral.ministral-3-3b-instruct',max_bytes:10000000000,timeout_seconds:3600,workers:8});
const id=n=>Number.isSafeInteger(n)&&n>0;
const exact=(x,keys)=>!!x&&typeof x==='object'&&!Array.isArray(x)&&Object.keys(x).sort().join(',')===keys.slice().sort().join(',');
const terminal=new Set(['TERMINATED','SKIPPED','INTERNAL_ERROR']);
const active=new Set(['QUEUED','PENDING','RUNNING','TERMINATING','BLOCKED','WAITING_FOR_RETRY']);
const hex=(x,n)=>typeof x==='string'&&x.length===n&&/^[a-f0-9]+$/.test(x);
const PARAMS=Object.freeze({CONFIRM:'I-AUTHORIZE-CHECKPOINT-DOWNLOAD',FILE_WORKERS:'8'});
// Owner-approved fixed pilot; no separate manual attestation form.
 // Databricks still enforces workspace/volume access. Free-credit coverage is not asserted.
export function cpuGrant(env,now){
 const consent=standingConsent(env);
 if(env.VINCENT_CPU_ACQUISITION_ENABLED!=='true'||!Number.isSafeInteger(now)||!consent.approved||!consent.operations.includes('download_weights'))return null;
 return Object.freeze({account:'secondary',commit:CPU.commit,max_bytes:CPU.max_bytes,timeout_seconds:CPU.timeout_seconds,approval_id:CPU.commit.slice(0,32)});
}
export function cpuCapabilities(env,now){
 const g=cpuGrant(env,now);
 return {supported:true,execution_enabled:!!g&&!!env.VINCENT_RUN_REGISTRY,policy_valid:!!g,authorization:'standing_owner_approval',shared_registry_configured:!!env.VINCENT_RUN_REGISTRY,commit:CPU.commit,max_bytes:CPU.max_bytes,timeout_seconds:CPU.timeout_seconds,credit_coverage_verified:false,workspace_acl:'enforced_by_databricks',inventory_scope:'runner_visible'};
}
export async function cpuPayload(p,digest=async s=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(s))),b=>b.toString(16).padStart(2,'0')).join(''),workspacePath){
 const run_name='vincent-cpu-acquisition-'+p.approval_id+(workspacePath?'-workspace-r1':'');
 const token=await digest(run_name+':'+CPU.commit);
 if(!hex(token,64))throw Error('Invalid digest');
 return {run_name,idempotency_token:token,timeout_seconds:CPU.timeout_seconds,...(workspacePath?{}:{git_source:{git_url:REPO,git_provider:'gitHub',git_commit:CPU.commit}}),tasks:[{task_key:'acquire',max_retries:0,timeout_seconds:CPU.timeout_seconds,notebook_task:{source:workspacePath?'WORKSPACE':'GIT',notebook_path:workspacePath||CPU.notebook,base_parameters:{...PARAMS}}}]};
}
export async function activeInventory(api){
 let next;const seen=new Set(),tokens=new Set(),runs=[];
 for(let page=0;page<20;page++){
  const x=await api.listCpuActive(next);
  if(!Array.isArray(x.runs)&&!(x.runs===undefined&&!x.has_more&&!x.next_page_token))throw Error('Invalid run inventory');
  for(const r of x.runs||[]){
   if(!id(r.run_id)||seen.has(r.run_id)||!active.has(r.state?.life_cycle_state)||runs.length>=1024)throw Error('Invalid run inventory');
   seen.add(r.run_id);runs.push(r.run_id);
  }
  next=x.next_page_token;
  if(!next){if(x.has_more)throw Error('Incomplete run inventory');return runs;}
  if(typeof next!=='string'||next.length>4096||tokens.has(next))throw Error('Incomplete run inventory');
  tokens.add(next);
 }
 throw Error('Incomplete run inventory');
}
export async function cpuSubmit({env,api,registry,clock,authorized,digest}){
 if(!authorized)return {status:'DENIED'};
 const p=cpuGrant(env,clock());if(!p||!registry)return {status:'HOLD_POLICY_OR_REGISTRY'};
 let body,stage='payload';
 try{
  if(typeof api.cpuNotebookPath!=='string'||typeof api.ensureCpuNotebook!=='function')return {status:'HOLD_WORKSPACE_NOTEBOOK'};
  stage='reconcile_failed_git_run';const old=await cpuStatus(api,registry,FAILED_GIT_RUN);if(!terminal.has(old.state)||old.result==='SUCCESS')return {status:'HOLD_PREVIOUS_RUN'};
  body=await cpuPayload(p,digest,api.cpuNotebookPath);
  stage='inventory';if((await activeInventory(api)).length)return {status:'HOLD_ACTIVE_RUN'};
  if(!cpuGrant(env,clock()))return {status:'HOLD_POLICY'};
  stage='workspace_notebook';await api.ensureCpuNotebook();
  const plan={id:body.idempotency_token,grant:{kind:'neural-cpu',run_name:body.run_name,commit:CPU.commit,workspace_path:api.cpuNotebookPath}};
  stage='registry_claim';const claim=await registry.claim(plan);
  if(claim.kind==='existing')return {status:'EXISTING',run_id:claim.run_id};
  if(claim.kind!=='claimed')return {status:'HOLD_RECONCILE'};
  // Claim stays held on all uncertain outcomes; no retries or automatic release.
  stage='post_claim_inventory';if(!cpuGrant(env,clock())||(await activeInventory(api)).length)return {status:'HOLD_RECONCILE'};
 }catch(e){return {status:'HOLD_RECONCILE',stage,reason:/^Databricks (HTTP [0-9]{3}|OAuth HTTP [0-9]{3})$/.test(e.message)?e.message:'UNAVAILABLE'};}
 try{
  const x=await api.submit(body);
  if(!id(x?.run_id))return {status:'HOLD_RECONCILE'};
  await registry.record(body.idempotency_token,x.run_id);
  return {status:'SUBMITTED',run_id:x.run_id,commit:CPU.commit};
 }catch(e){return {status:'HOLD_RECONCILE',stage:'submit_or_record',reason:/^Databricks (HTTP [0-9]{3}|OAuth HTTP [0-9]{3})$/.test(e.message)?e.message:'UNAVAILABLE'};}
}
export async function cpuStatus(api,registry,runId){
 if(!registry||!id(runId))throw Error('CPU run denied');
 const plan=await registry.lookup(runId);
 if(plan?.grant?.kind!=='neural-cpu'||plan.grant.commit!==CPU.commit||plan.run_id!==runId)throw Error('CPU run denied');
 const r=await api.getRun(runId),t=r.tasks?.[0],g=r.git_source;
 if(r.run_id!==runId||(r.run_name!==undefined&&r.run_name!==plan.grant.run_name))throw Error('CPU run identity mismatch');
 const s=r.state?.life_cycle_state,ts=t?.state?.life_cycle_state,result=r.state?.result_state;
 if(!active.has(s)&&!terminal.has(s))throw Error('Unknown CPU state');
 // A registered, terminal, failed checkout may not have a git snapshot or task metadata.
 // Only the exact previous run can release the old claim in this recovery path.
 if(runId===FAILED_GIT_RUN&&!plan.grant.workspace_path&&terminal.has(s)&&['FAILED','INTERNAL_ERROR','CANCELED','TIMEDOUT','UPSTREAM_FAILED'].includes(result)){
  if(t&&active.has(ts))throw Error('Old task is still active');
  await registry.finish(plan.id,runId);
  return {run_id:runId,state:s,result,task_state:ts??null,weights_verified:false,receipt_verification:'failed prior attempt'};
 }
 const sourceOK=plan.grant.workspace_path?(!g&&t?.notebook_task?.source==='WORKSPACE'&&t.notebook_task.notebook_path===plan.grant.workspace_path):((g?.git_snapshot?.used_commit??g?.git_commit)===CPU.commit&&g.git_url===REPO&&t?.notebook_task?.notebook_path===CPU.notebook);
 if(!sourceOK||r.tasks?.length!==1||t?.task_key!=='acquire')throw Error('CPU run identity mismatch');
 if(t.notebook_task.base_parameters!==undefined&&(!exact(t.notebook_task.base_parameters,Object.keys(PARAMS))||!Object.entries(PARAMS).every(([k,v])=>t.notebook_task.base_parameters[k]===v)))throw Error('CPU run parameter mismatch');
 if(terminal.has(s)&&terminal.has(ts))await registry.finish(plan.id,runId);
 return {run_id:runId,state:s,result,task_state:ts,task_run_id:t.run_id,weights_verified:null,receipt_verification:'requires volume receipt review'};
}
