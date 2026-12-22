// Candidate server-side adapter. A private, independently operated evidence
// service must have authoritative provider access. The MCP caller cannot
// select the service, receipt hashes, provider inputs or inventory source.
import {digestHex} from './file-admission.mjs';
import {REQUIRED} from './opencode-cpu-admission.mjs';
import {reviewedProfile} from './research-runtime.mjs';

const clockNow=()=>Math.floor(Date.now()/1000);
const canonical=x=>JSON.stringify(sort(x));
const sort=x=>Array.isArray(x)?x.map(sort):x&&typeof x==='object'
 ?Object.fromEntries(Object.keys(x).sort().map(k=>[k,sort(x[k])])):x;
const hash=x=>digestHex('SHA-256',canonical(x));
const exact=(x,keys)=>!!x&&typeof x==='object'&&!Array.isArray(x)&&
 Object.keys(x).sort().join('|')===[...keys].sort().join('|');
const fresh=(at,now)=>Number.isSafeInteger(at)&&at<=now&&now-at<=30;

export async function evidencePlanIdentity(p){
 const {receipts,...identity}=p;
 return await hash({schema:'vincent-opencode-cpu-plan-v1',...identity});
}
export function authorityConfigured(env){
 return typeof env.VINCENT_OPENCODE_CPU_EVIDENCE?.fetch==='function';
}

export async function readOpenCPUEvidenceJSON(response){
 if(!response.ok||!response.body)throw Error('Protected evidence unavailable');
 const reader=response.body.getReader();
 const decoder=new TextDecoder('utf-8',{fatal:true});
 let size=0,raw='';
 try{
  for(;;){
   const {value,done}=await reader.read();
   if(done)break;
   size+=value.byteLength;
   if(size>32768)throw Error('Evidence budget');
   raw+=decoder.decode(value,{stream:true});
  }
  return JSON.parse(raw+decoder.decode());
 }finally{await reader.cancel();}
}

function leaseOK(phase,approval,local,shared,group){
 if(group?.status!=='NO_CPU_GROUP')return false;
 if(phase==='admit')return local?.status==='IDLE'&&shared?.status==='NONE';
 if(!['reserved','start'].includes(phase))return false;
 const status=phase==='start'?'SUBMISSION_UNCERTAIN':'RESERVED';
 return [local,shared].every(r=>r?.status===status&&r.approval_id===approval.slice(0,32)&&
  r.approval_sha256===approval&&r.run_id==null);
}

const claims={
 reviewed:['owner_approval_id','commit','source_sha256','review_digest'],
 cpu_tests_passed:['ci_run','commit','workflow','conclusion'],
 runner_acl_verified:['runner','parent_checkpoint','parent_manifest_sha256','output_checkpoint',
  'parent_read_verified','parent_write_denied','output_write_verified','atomic_checkpoints_verified'],
 free_compute_verified:['workspace','edition','accelerator','paid_fallback','quota_source'],
 legacy_launches_retired:['workspace','coordinator','all_launch_paths_coordinated','path_inventory_revision'],
 inventory_scope_attested:['workspace','coordinator','includes_jobs','includes_interactive','includes_external_launchers'],
};
const workflow='.github/workflows/vincent-reviewed-research.yml';

async function validateReceipts(receipts,p,identity,now){
 if(!exact(receipts,REQUIRED))return null;
 const verified={};
 for(const name of REQUIRED){
  const r=receipts[name];
  if(!exact(r,['kind','plan','issued','expires','proof','claims'])||
    r.kind!==name||r.plan!==identity||!Number.isSafeInteger(r.issued)||
    !Number.isSafeInteger(r.expires)||r.issued>now||r.expires<=now||r.expires-r.issued>86400||
    typeof r.proof!=='string'||r.proof.length<5||r.proof.length>256||
    !exact(r.claims,claims[name])||await hash(r)!==p.receipts[name])return null;
  verified[name]=r.claims;
 }
 const {reviewed:v,cpu_tests_passed:c,runner_acl_verified:a,free_compute_verified:f,
  legacy_launches_retired:l,inventory_scope_attested:i}=verified;
 const req=p.request.parameters;
 if(typeof v.owner_approval_id!=='string'||!/^[a-f0-9]{32}$/.test(v.owner_approval_id)||
   v.commit!==req.commit||v.source_sha256!==p.source_sha256||v.review_digest!==req.digest||
   c.ci_run!==req.ci_run||c.commit!==req.commit||c.workflow!==workflow||c.conclusion!=='success'||
   a.runner!==p.runner||a.parent_checkpoint!==p.parent_checkpoint||
   a.parent_manifest_sha256!==p.parent_manifest_sha256||a.output_checkpoint!==p.output_checkpoint||
   !['parent_read_verified','parent_write_denied','output_write_verified','atomic_checkpoints_verified'].every(k=>a[k]===true)||
   f.workspace!=='secondary'||f.edition!=='free'||f.accelerator!=='CPU'||f.paid_fallback!==false||
   typeof f.quota_source!=='string'||!f.quota_source||
   l.workspace!=='secondary'||l.coordinator!=='vincent-secondary'||l.all_launch_paths_coordinated!==true||
   typeof l.path_inventory_revision!=='string'||!l.path_inventory_revision||
   i.workspace!=='secondary'||i.coordinator!==l.coordinator||
   !['includes_jobs','includes_interactive','includes_external_launchers'].every(k=>i[k]===true))return null;
 return verified;
}

export function createOpenCPUEvidence({apiFactory,leaseFactory,verify=reviewedProfile,clock=clockNow}){
 return async (env,p,phase)=>{
  if(!authorityConfigured(env))return null;
  const begin=clock(),identity=await evidencePlanIdentity(p);
  const approval=await digestHex('SHA-256','vincent-research-cpu-v1:'+p.source_sha256);
  const lease=leaseFactory(env),api=apiFactory(env);
  // Phase, challenge and exact plan bind the live result to this request.
  const challenge=crypto.randomUUID();
  const response=await env.VINCENT_OPENCODE_CPU_EVIDENCE.fetch(new Request(
   'https://vincent-cpu-evidence.internal/v1/observe',{
    method:'POST',redirect:'error',signal:AbortSignal.timeout(10000),
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({schema:'vincent-opencode-cpu-evidence-v1',phase,challenge,identity,plan:p}),
   }));
  const proof=await readOpenCPUEvidenceJSON(response);
  const now=clock();
  if(!exact(proof,['schema','phase','challenge','identity','observed_at','receipts','live'])||
    proof.schema!=='vincent-opencode-cpu-evidence-v1'||proof.phase!==phase||
    proof.challenge!==challenge||proof.identity!==identity||
    !fresh(proof.observed_at,now)||proof.observed_at<begin)return null;
  const receipts=await validateReceipts(proof.receipts,p,identity,now);
  if(!receipts)return null;
  const live=proof.live;
  const liveKeys=['workspace','runner','free_only','paid_fallback','quota_source','quota_sufficient',
   'complete_inventory','active_count','other_unresolved_submission','unresolved_cancellation',
   'path_inventory_revision','parent_manifest_sha256','checkpoint_acl_current','output_empty'];
  if(!exact(live,liveKeys)||live.workspace!=='secondary'||live.runner!==p.runner||
    live.free_only!==true||live.paid_fallback!==false||
    live.quota_source!==receipts.free_compute_verified.quota_source||live.quota_sufficient!==true||
    live.complete_inventory!==true||live.active_count!==0||live.other_unresolved_submission!==false||
    live.unresolved_cancellation!==false||
    live.path_inventory_revision!==receipts.legacy_launches_retired.path_inventory_revision||
    live.parent_manifest_sha256!==p.parent_manifest_sha256||live.checkpoint_acl_current!==true||
    live.output_empty!==true)return null;
  // Use the existing exact owner-source and pinned GitHub workflow verifier.
  const reviewed=await verify(env,p.request.parameters);
  if(reviewed.source_sha256!==p.source_sha256||reviewed.commit!==p.request.parameters.commit||
    reviewed.notebook_path!==p.request.parameters.path.slice(0,-3)||
    reviewed.review_digest!==p.request.parameters.digest)return null;
  const [runs,local,shared,group]=await Promise.all([api.listActiveRuns(),lease.local(),lease.shared(),lease.group()]);
  if(!Array.isArray(runs)||runs.length||!leaseOK(phase,approval,local,shared,group)||
    !fresh(proof.observed_at,clock()))return null;
  return {
   observed_at:proof.observed_at,plan_digest:p.request.parameters.digest,source_sha256:p.source_sha256,
   runner:p.runner,receipts:p.receipts,complete_inventory:true,active_count:0,
   other_unresolved_submission:false,unresolved_cancellation:false,all_launch_paths_coordinated:true,
   lease:phase==='admit'?'IDLE':phase==='start'?'OWN_UNCERTAIN':'OWN_RESERVATION',
   lease_approval_id:phase==='admit'?null:approval.slice(0,32),
   free_only:true,paid_fallback:false,quota_verified:true,quota_sufficient:true,
   ...receipts.runner_acl_verified,
   output_empty:true,
  };
 };
}
