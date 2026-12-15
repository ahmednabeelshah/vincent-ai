const exact=(x,ks)=>!!x&&typeof x==="object"&&!Array.isArray(x)&&Object.keys(x).sort().join(",")===ks.slice().sort().join(",");
export function zeroTimeoutGrant(raw,workloadId,plan,now){
 try{
  if(typeof raw!=="string"||raw.length>32768||!Number.isSafeInteger(now)||!plan||plan.operation!=="validate"||plan.platform!=="a10g")return false;
  const cfg=JSON.parse(raw);
  if(!exact(cfg,["schema","grants"])||cfg.schema!=="vincent-owner-zero-timeout-v1"||!Array.isArray(cfg.grants)||cfg.grants.length>32)return false;
  const matches=cfg.grants.filter(x=>x?.workload_id===workloadId);
  if(matches.length!==1)return false;
  const g=matches[0];
  return exact(g,["workload_id","repo_commit","notebook_sha256","config_sha256","reviewed_max_seconds","not_before","expires","internal_runtime_guard_reviewed"])&&
   /^[a-f0-9]{40}$/.test(g.repo_commit)&&/^[a-f0-9]{64}$/.test(g.notebook_sha256)&&/^[a-f0-9]{64}$/.test(g.config_sha256)&&
   g.repo_commit===plan.repo_commit&&g.notebook_sha256===plan.notebook_sha256&&g.config_sha256===plan.config_sha256&&
   Number.isSafeInteger(g.reviewed_max_seconds)&&g.reviewed_max_seconds>=600&&g.reviewed_max_seconds<=14400&&
   g.reviewed_max_seconds===(plan.max_timeout_seconds??plan.timeout_seconds)&&
   Number.isSafeInteger(g.not_before)&&Number.isSafeInteger(g.expires)&&g.not_before<=now&&g.expires-now>=g.reviewed_max_seconds&&g.expires-g.not_before<=30*86400&&g.internal_runtime_guard_reviewed===true;
 }catch{return false;}
}
export function providerZeroTimeout(payload){
 if(!payload||!Number.isSafeInteger(payload.timeout_seconds)||payload.timeout_seconds<600||payload.timeout_seconds>14400||payload.tasks?.length!==1||payload.tasks[0]?.timeout_seconds!==payload.timeout_seconds||payload.tasks[0].task_key!=="validate"||payload.tasks[0].compute?.hardware_accelerator!=="GPU_1xA10"||payload.tasks[0].max_retries!==0)throw Error("Zero-timeout projection denied");
 return {...payload,timeout_seconds:0,tasks:[{...payload.tasks[0],timeout_seconds:0}]};
}
