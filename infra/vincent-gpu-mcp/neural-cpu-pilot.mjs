// Review-only CPU pilot controller. Do not expose until a trusted adapter and
// shared coordinator integration have passed independent review.
export const spec=Object.freeze({
  "schema": "vincent-neural-cpu-pilot-v1",
  "account": "secondary",
  "project": "vincent",
  "repository": "https://github.com/ahmednabeelshah/vincent-ai",
  "commit": "e0809f76299177aa9412b0273809a8a003903727",
  "notebook": "notebooks/31_neural_fusion_pilot.py",
  "runner": "25bdd244-46f5-4d44-a661-d040d7624235",
  "model": "mistral.ministral-3-3b-instruct",
  "max_bytes": 10000000000,
  "timeout_seconds": 3600,
  "workers": 8
});
const exact=(o,keys)=>!!o&&typeof o==="object"&&!Array.isArray(o)&&Object.keys(o).sort().join(",")===keys.slice().sort().join(",");
const hex=(s,n)=>typeof s==="string"&&s.length===n&&/^[a-f0-9]+$/.test(s);
export const gates=Object.freeze(["reviewed","tests_passed","runner_acl_verified","volume_acl_verified","credit_coverage_verified","storage_budget_verified","cpu_only_verified","all_launch_paths_coordinated"]);
async function realDigest(s){return Array.from(new Uint8Array(await globalThis.crypto.subtle.digest("SHA-256",new TextEncoder().encode(s))),b=>b.toString(16).padStart(2,"0")).join("");}
export function parsePolicy(raw,now){
 try {
  if(typeof raw!=="string"||raw.length>8192||!Number.isSafeInteger(now))return null;
  const p=JSON.parse(raw);
  if(!exact(p,["spec","approval_id","not_before","expires",...gates])||!exact(p.spec,Object.keys(spec))||!Object.entries(spec).every(([k,v])=>p.spec[k]===v)||!hex(p.approval_id,32)||!gates.every(k=>p[k]===true)||!Number.isSafeInteger(p.not_before)||!Number.isSafeInteger(p.expires)||p.not_before>now||p.expires-now<spec.timeout_seconds||p.expires-p.not_before>86400)return null;
  return p;
 }catch{return null;}
}
export async function buildPayload(raw,now,verifyScope,authorization,digestFn=realDigest){
 if(typeof verifyScope!=="function"||!await verifyScope(authorization))return null;
 const p=parsePolicy(raw,now);if(!p)return null;
 const digest=await digestFn(JSON.stringify({spec,approval_id:p.approval_id,not_before:p.not_before,expires:p.expires}));
 if(!hex(digest,64))return null;
 return {approval:{approval_id:p.approval_id,approval_sha256:digest,expires:p.expires,verified:true},payload:{run_name:"vincent-general-"+p.approval_id,idempotency_token:digest,timeout_seconds:spec.timeout_seconds,run_as:{service_principal_name:spec.runner},git_source:{git_url:spec.repository,git_provider:"gitHub",git_commit:spec.commit},tasks:[{task_key:"acquire",timeout_seconds:spec.timeout_seconds,max_retries:0,notebook_task:{source:"GIT",notebook_path:spec.notebook,base_parameters:{CONFIRM:"I-AUTHORIZE-CHECKPOINT-DOWNLOAD",FILE_WORKERS:String(spec.workers)}}}]}};
}
export async function executePilot({env,authorization,verifyScope,journal,api,clock,verifiedInventory,digestFn}){
 // Internal composition candidate only. Dependencies must come from trusted runtime,
 // never from MCP arguments. No live transport or dispatch is enabled here.
 if(env?.VINCENT_CPU_ACQUISITION_ENABLED!=="true")return {status:"DENIED"};
 let plan;
 try {
  plan=await buildPayload(env.VINCENT_CPU_ACQUISITION_POLICY,clock(),verifyScope,authorization,digestFn);
  if(!plan)return {status:"DENIED"};
  const inventory=await verifiedInventory();
  if(plan.approval.expires-clock()<spec.timeout_seconds)return {status:"DENIED"};
  const r=await journal.reserve({approval:plan.approval,inventory,now:clock()});
  if(r?.status!=="RESERVED")return {status:r?.status??"HOLD"};
  if(plan.approval.expires-clock()<spec.timeout_seconds)return {status:"HOLD"};
  if((await journal.markSubmissionUncertain({approval_id:plan.approval.approval_id,now:clock()}))?.status!=="RECONCILE_SUBMISSION")return {status:"HOLD"};
 }catch{return {status:"HOLD"};}
 try{
  // Adapter must separately enforce this exact payload, final active-run check,
  // administrator policy expiry and fixed secondary runner. Never retry submit.
  const r=await api.submitApprovedCpuPayload(plan.payload);
  if(!Number.isSafeInteger(r?.run_id)||r.run_id<=0)return {status:"RECONCILE_SUBMISSION"};
  const x=await journal.registerObservedRun({approval_id:plan.approval.approval_id,approval_sha256:plan.approval.approval_sha256,run_id:r.run_id});
  return x?.status==="TRACKING"?{status:"SUBMITTED",run_id:r.run_id}:{status:"RECONCILE_SUBMISSION"};
 }catch{return {status:"RECONCILE_SUBMISSION"};}
}
