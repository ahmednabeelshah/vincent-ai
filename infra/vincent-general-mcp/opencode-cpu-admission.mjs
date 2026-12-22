// Candidate only. No provider or GitHub claims are accepted from MCP callers.
import {cpuResearchPolicy,executeCPUResearch,validCPURequest} from './cpu-research-runtime.mjs';
import {A10_RUNNER} from './general-native-a10-contract.mjs';
import {digestHex} from './file-admission.mjs';
export const OPEN_CPU_SCOPE='vincent:cpu:execute';
export const REQUIRED=Object.freeze(['reviewed','cpu_tests_passed','runner_acl_verified','free_compute_verified','legacy_launches_retired','inventory_scope_attested']);
const hex=(x,n)=>typeof x==='string'&&x.length===n&&/^[a-f0-9]+$/.test(x);
const exact=(x,keys)=>!!x&&typeof x==='object'&&!Array.isArray(x)&&Object.keys(x).sort().join('|')===keys.slice().sort().join('|');
const volume=x=>typeof x==='string'&&/^\/Volumes\/[a-zA-Z0-9_-]+\/[a-zA-Z0-9_-]+\/[a-zA-Z0-9_-]+\/[a-zA-Z0-9_-]+$/.test(x);
const nowSeconds=()=>Math.floor(Date.now()/1000);
// Owner-controlled, exact, single workload. No paths or notebook parameters from the caller.
export function parseOpenCPUPlan(env,now=nowSeconds(),{allowExpired=false}={}){
 try{
  if(env.VINCENT_OPENCODE_CPU_ENABLED!=='true'||!cpuResearchPolicy(env))return null;
  const p=JSON.parse(env.VINCENT_OPENCODE_CPU_PLAN);
  if(!exact(p,['request','source_sha256','runner','parent_checkpoint','parent_manifest_sha256','output_checkpoint','expires','receipts'])||
    !validCPURequest(p.request)||p.request.parameters.action!=='submit'||!hex(p.source_sha256,64)||
    p.runner!==A10_RUNNER||!volume(p.parent_checkpoint)||!volume(p.output_checkpoint)||
    p.parent_checkpoint.split('/').slice(0,5).join('/')===p.output_checkpoint.split('/').slice(0,5).join('/')||
    !hex(p.parent_manifest_sha256,64)||!Number.isSafeInteger(p.expires)||p.expires<=(allowExpired?now-30*86400:now)||p.expires>now+86400||
    !exact(p.receipts,REQUIRED)||!REQUIRED.every(k=>hex(p.receipts[k],64)))return null;
  return p;
 }catch{return null;}
}
// 'observe' MUST be a server-side evidence adapter (not supplied by the caller).
// It must independently verify the pinned receipt hashes and fresh provider state.
// Missing adapter, incomplete inventory, unknown quota or uncertain leases always hold.
export function evidenceOK(e,p,phase,now,approval_id=null){
 return !!e&&Number.isSafeInteger(e.observed_at)&&e.observed_at<=now&&now-e.observed_at<=30&&
  e.plan_digest===p.request.parameters.digest&&e.source_sha256===p.source_sha256&&e.runner===p.runner&&
  exact(e.receipts,REQUIRED)&&REQUIRED.every(k=>e.receipts[k]===p.receipts[k])&&
  e.complete_inventory===true&&e.active_count===0&&e.other_unresolved_submission===false&&e.unresolved_cancellation===false&&
  e.all_launch_paths_coordinated===true&&e.lease===(phase==='admit'?'IDLE':phase==='start'?'OWN_UNCERTAIN':'OWN_RESERVATION')&&
  e.lease_approval_id===(phase==='admit'?null:approval_id)&&
  e.free_only===true&&e.paid_fallback===false&&e.quota_verified===true&&e.quota_sufficient===true&&
  e.parent_checkpoint===p.parent_checkpoint&&e.parent_manifest_sha256===p.parent_manifest_sha256&&
  e.parent_read_verified===true&&e.parent_write_denied===true&&e.output_checkpoint===p.output_checkpoint&&
  e.output_write_verified===true&&e.output_empty===true&&e.atomic_checkpoints_verified===true;
}
export function createOpenCPUAdmission({runtimeFactory,observe,clock=nowSeconds}={}){
 const hold=status=>({status,compute_submitted:false});
 const configured=env=>typeof runtimeFactory==='function'&&typeof observe==='function'&&!!parseOpenCPUPlan(env,clock());
 return {configured,async call(env,args,authorized){
  if(authorized!==true||!exact(args,['action','request_id'])||!['prepare','submit'].includes(args.action))return hold('DENIED');
  const p=parseOpenCPUPlan(env,clock());
  if(!configured(env)||!p||args.request_id!==p.request.request_id)return hold('HOLD_OPENCODE_CONFIGURATION');
  const approval_id=(await digestHex('SHA-256','vincent-research-cpu-v1:'+p.source_sha256)).slice(0,32);
  const check=async phase=>{
   const latest=parseOpenCPUPlan(env,clock());
   if(!latest||JSON.stringify(latest)!==JSON.stringify(p)||!evidenceOK(await observe(env,p,phase),p,phase,clock(),approval_id))throw Error('OPENCODE_EVIDENCE');
  };
  try{
   await check('admit');
   const runtime=runtimeFactory(env);
   const verify=runtime.verify;
   if(typeof verify!=='function')return hold('HOLD_OPENCODE_SOURCE_VERIFIER');
   // Recheck evidence before reservation and every mutating provider call. The
   // existing shared journal owns reservation, uncertain submission and registration.
   const api={...runtime.api},journal={...runtime.journal};
   const wrap=(target,original,key,phase)=>{target[key]=async(...a)=>{await check(phase);return original[key](...a);};};
   wrap(journal,runtime.journal,'reserve','admit');
   wrap(api,runtime.api,'createCPUResearch','reserved');
   wrap(api,runtime.api,'startCPUResearch','start');
   return await executeCPUResearch(env,{...p.request,parameters:{...p.request.parameters,action:args.action}},
    {...runtime,api,journal,parallel:null,verify:async(...a)=>{
      const v=await verify(...a);
      if(v.source_sha256!==p.source_sha256)throw Error('source mismatch');
      return v;
    }});
  }catch{return hold('HOLD_OPENCODE_EVIDENCE');}
 }};
}
