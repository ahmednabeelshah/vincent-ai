import {standingConsent} from './standing-consent.mjs';
import {activeInventory} from './cpu-acquisition.mjs';
export const PROBE_SOURCE="# Databricks notebook source\n# GLM-5 pinned runtime diagnostics. No model execution or weight download.\nimport hashlib,json,os,shutil,sys,urllib.request,uuid\nfrom pathlib import Path\nrepo=\"zai-org/GLM-5\"\nrevision=\"c183ef8c61faee82855eca1ed9bb3a9a7ce3b0b2\"\nroot=Path(\"/Volumes/workspace/default/vincent_checkpoints/neural_fusion\")\nreport={\"status\":\"DIAGNOSTICS\",\"repo\":repo,\"revision\":revision,\"cpu_only\":True,\"weights_downloaded\":False,\"gpu_shared_verified\":False,\"volume_capacity_verified\":False}\ndef fetch_json(url,limit):\n    with urllib.request.urlopen(url,timeout=20) as response:\n        raw=response.read(limit+1)\n        if len(raw)>limit: raise ValueError(\"Metadata exceeds bounded request\")\n        return json.loads(raw)\ntry:\n    meta=fetch_json(\"https://huggingface.co/api/models/\"+repo+\"/revision/\"+revision,4*1024*1024)\n    if meta.get(\"sha\")!=revision: raise ValueError(\"Revision mismatch\")\n    report[\"metadata_verified\"]=True\n    report[\"gated\"]=meta.get(\"gated\")\n    report[\"license\"]=(meta.get(\"cardData\") or {}).get(\"license\")\n    report[\"sibling_count\"]=len(meta.get(\"siblings\") or [])\n    config=fetch_json(\"https://huggingface.co/\"+repo+\"/resolve/\"+revision+\"/config.json\",1024*1024)\n    report[\"config\"]={k:config.get(k) for k in (\"model_type\",\"architectures\",\"hidden_size\",\"num_hidden_layers\",\"num_attention_heads\",\"num_key_value_heads\",\"n_routed_experts\",\"num_experts_per_tok\",\"max_position_embeddings\")}\n    report[\"config_sha256\"]=hashlib.sha256(json.dumps(config,sort_keys=True,separators=(\",\",\":\")).encode()).hexdigest()\n    report[\"config_readable\"]=True\nexcept Exception as e:\n    report[\"hf_error\"]=type(e).__name__\nreport[\"volume_visible\"]=root.is_dir()\nreport[\"volume_roundtrip_verified\"]=False\nif root.is_dir():\n    p=root/(\".runtime_probe_\"+uuid.uuid4().hex)\n    try:\n        payload=os.urandom(1024)\n        with p.open(\"xb\") as f: f.write(payload)\n        report[\"volume_roundtrip_verified\"]=p.read_bytes()==payload\n    except Exception as e: report[\"volume_error\"]=type(e).__name__\n    finally:\n        try: p.unlink(missing_ok=True)\n        except OSError: report[\"probe_cleanup_failed\"]=True\nreport[\"scratch_free_bytes\"]=shutil.disk_usage(\"/tmp\").free\nreport[\"cpu_count\"]=os.cpu_count()\nreport[\"python_version\"]=sys.version.split()[0]\ntry: report[\"memory_limit\"]=Path(\"/sys/fs/cgroup/memory.max\").read_text().strip()\nexcept OSError: pass\nreport[\"model_execution_performed\"]=False\ndbutils.notebook.exit(json.dumps(report,sort_keys=True))\n";
export const PROBE_NAME='vincent-glm5-runtime-probe-v1';
export const PROBE_TIMEOUT=300;
const digest=async s=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(s))),b=>b.toString(16).padStart(2,'0')).join('');
const terminal=s=>['TERMINATED','SKIPPED','INTERNAL_ERROR'].includes(s?.life_cycle_state);
const permitted=env=>{const c=standingConsent(env);return c.approved&&c.operations.includes('validate');};
export async function submitFrontierProbe({env,api,registry}){
 if(!permitted(env))return {status:'HOLD_OWNER'};
 const token=await digest(PROBE_NAME),lease=await registry.evaluationState(token);
 if(lease.kind==='existing')return {status:'EXISTING',run_id:lease.run_id};
 if(lease.kind!=='available'||(await activeInventory(api)).length)return {status:'HOLD_ACTIVE_OR_REGISTRY'};
 await api.ensureFrontierProbeNotebook();
 if(!permitted(env)||(await activeInventory(api)).length)return {status:'HOLD_RECHECK'};
 const claim=await registry.claim({id:token,grant:{kind:'frontier-runtime-probe',name:PROBE_NAME,path:api.frontierProbeNotebookPath}});
 if(claim.kind!=='claimed')return {status:claim.kind,run_id:claim.run_id};
 if(!permitted(env)||(await activeInventory(api)).length)return {status:'HOLD_RECONCILE'};
 const r=await api.submitEvaluation({run_name:PROBE_NAME,idempotency_token:token,timeout_seconds:PROBE_TIMEOUT,tasks:[{task_key:'frontier_probe',max_retries:0,timeout_seconds:PROBE_TIMEOUT,notebook_task:{source:'WORKSPACE',notebook_path:api.frontierProbeNotebookPath}}]});
 if(!Number.isSafeInteger(r.run_id)||r.run_id<=0)return {status:'HOLD_AMBIGUOUS'};
 await registry.record(token,r.run_id);
 return {status:'SUBMITTED',run_id:r.run_id,gpu_requested:false,timeout_seconds:PROBE_TIMEOUT};
}
export async function frontierProbeStatus(api,registry,id){
 const p=await registry.lookup(id);
 if(p?.grant?.kind!=='frontier-runtime-probe'||p.run_id!==id)throw Error('Probe run denied');
 const r=await api.getRun(id),tasks=r.tasks||[];
 if(r.run_id!==id||r.run_name!==PROBE_NAME||!tasks.length||tasks.some(t=>t.task_key!=='frontier_probe'||t.compute?.hardware_accelerator||t.notebook_task?.notebook_path?.replace(/^\/Workspace/,'')!==p.grant.path))throw Error('Probe identity mismatch');
 const finished=terminal(r.state)&&tasks.every(t=>terminal(t.state));
 const out={run_id:id,state:r.state?.life_cycle_state,result:r.state?.result_state,run_page_url:r.run_page_url,finished};
 if(finished){
  const successful=tasks.filter(t=>t.state?.result_state==='SUCCESS');
  if(successful.length===1){
   const o=await api.getOutput(successful[0].run_id),raw=o.notebook_output?.result;
   if(!o.notebook_output?.truncated&&typeof raw==='string'&&raw.length<16000)out.report=JSON.parse(raw);
  }
  await registry.finish(p.id,id);
 }
 return out;
}
