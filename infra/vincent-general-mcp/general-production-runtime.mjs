// Production composition for administrator-reviewed immutable manifests.
// Trust roots, registry and cutover attestations are owner-managed protected bindings.
// No self-issued authorization, arbitrary API proxy, or user-supplied evidence.
import {createExecutionController,verifyJobManifest} from './general-execution-controller.mjs';
import {makeGeneralDatabricksTransport} from './general-databricks-transport.mjs';
const priorQwen=685738115387835;
const RUNNER='25bdd244-46f5-4d44-a661-d040d7624235';
const REPO='https://github.com/ahmednabeelshah/vincent-ai';
const terminal=new Set(['TERMINATED','SKIPPED','INTERNAL_ERROR']);
const active=new Set(['QUEUED','PENDING','RUNNING','TERMINATING','BLOCKED','WAITING_FOR_RETRY']);
const hex=(x,n)=>typeof x==='string'&&x.length===n&&/^[a-f0-9]+$/.test(x);
const id=x=>Number.isSafeInteger(x)&&x>0;
const exact=(o,ks)=>!!o&&typeof o==='object'&&!Array.isArray(o)&&Object.keys(o).sort().join(',')===ks.slice().sort().join(',');
const enc=new TextEncoder();
const deny=()=>{throw Error('Production authorization or evidence unavailable');};
function decode(s,max){
 if(typeof s!=='string'||!s.length||s.length>max||!/^[A-Za-z0-9_-]+$/.test(s)||s.length%4===1)deny();
 const a=Uint8Array.from(atob(s.replace(/-/g,'+').replace(/_/g,'/')),c=>c.charCodeAt(0));
 if(btoa(String.fromCharCode(...a)).replace(/=/g,'').replace(/\+/g,'-').replace(/\//g,'_')!==s)deny();return a;
}
const hash=async s=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',enc.encode(s))),x=>x.toString(16).padStart(2,'0')).join('');
const parseEnv=(s,max)=>{if(typeof s!=='string'||s.length<2||s.length>max)deny();return JSON.parse(s);};
const keyOK=k=>k?.kty==='RSA'&&k.d===undefined&&k.p===undefined&&k.q===undefined&&decode(k.n,2048).length>=256;
export async function verifyReleaseEvidence(envelope,key,verified,now){
 try{
  if(!exact(envelope,['payload','signature'])||!keyOK(key))deny();
  const p=decode(envelope.payload,8192),sig=decode(envelope.signature,2048);
  const k=await crypto.subtle.importKey('jwk',{kty:'RSA',n:key.n,e:key.e,alg:'RS256',ext:true},{name:'RSASSA-PKCS1-v1_5',hash:'SHA-256'},false,['verify']);
  if(!await crypto.subtle.verify('RSASSA-PKCS1-v1_5',k,sig,enc.encode('vincent-general-release-v1.'+envelope.payload)))deny();
  const e=JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(p)),plan=verified.manifest.plan;
  const keys=['schema','approval_sha256','account','project','reviewed','cpu_tests_passed','runner_acl_verified','free_compute_verified','legacy_launches_retired','inventory_scope_attested','coordinator','not_before','expires','prior_run_ids','checkpoint_audit_run_id','checkpoint_audit_report_sha256'];
  if(!exact(e,keys)||e.schema!=='vincent-general-release-v1'||e.approval_sha256!==verified.approval_sha256||e.account!=='secondary'||e.project!=='vincent'||
   !['reviewed','cpu_tests_passed','runner_acl_verified','free_compute_verified','legacy_launches_retired','inventory_scope_attested'].every(k=>e[k]===true)||
   e.coordinator!=='vincent-secondary-gpu'||!Number.isSafeInteger(e.not_before)||!Number.isSafeInteger(e.expires)||e.not_before>now||e.expires<=now||
   e.expires-e.not_before>86400||e.expires<plan.expires||
   !Array.isArray(e.prior_run_ids)||e.prior_run_ids.length>128||!e.prior_run_ids.includes(priorQwen)||!e.prior_run_ids.every(id)||new Set(e.prior_run_ids).size!==e.prior_run_ids.length)deny();
  if(plan.operation==='resume'){if(!id(e.checkpoint_audit_run_id)||!hex(e.checkpoint_audit_report_sha256,64))deny();}
  else if(e.checkpoint_audit_run_id!==null||e.checkpoint_audit_report_sha256!==null)deny();
  return e;
 }catch{return null;}
}
function identityMatches(r,run_id,approval_id){
 return r?.run_id===run_id&&r.run_name==='vincent-general-'+approval_id&&r.run_as_user_name===RUNNER&&r.git_source?.git_url===REPO&&hex(r.git_source?.git_commit,40);
}
async function exactReport(api,run_id,task_key,reportHash,commit){
 const r=await api.getRun(run_id);
 if(r.state?.life_cycle_state!=='TERMINATED'||r.state?.result_state!=='SUCCESS'||r.run_as_user_name!==RUNNER||
   r.git_source?.git_url!==REPO||(r.git_source?.git_snapshot?.used_commit??r.git_source?.git_commit)!==commit||
   !Array.isArray(r.tasks)||r.has_more===true||r.next_page_token)deny();
 const tasks=r.tasks.filter(t=>t.task_key===task_key);
 if(tasks.length!==1||!id(tasks[0].run_id)||tasks[0].state?.life_cycle_state!=='TERMINATED'||tasks[0].state?.result_state!=='SUCCESS')deny();
 const o=await api.getOutput(tasks[0].run_id);
 const raw=o.notebook_output?.result;
 if(o.metadata?.run_id!==tasks[0].run_id||o.notebook_output?.truncated!==false||typeof raw!=='string'||raw.length>1024*1024||await hash(raw)!==reportHash)deny();
 return JSON.parse(raw);
}
export async function collectEvidence(api,verified,release,clock){
 const p=verified.manifest.plan;
 const observedAt=clock();
 const runs=new Map();
 // Signed complete-access/cutover attestation is required; the visible API list
 // alone is not proof that inaccessible jobs do not exist.
 for(const rid of release.prior_run_ids){
  const r=await api.getRun(rid),s=r.state?.life_cycle_state;
  if(!active.has(s)&&!terminal.has(s))deny();runs.set(rid,{run_id:rid,state:s});
 }
 const base={account:'secondary',project:'vincent',repository:p.repository,approval_sha256:verified.approval_sha256,
  repo_commit:p.repo_commit,notebook_sha256:p.notebook_sha256,config_sha256:p.config_sha256,notebook_path:verified.manifest.notebook_path,config_path:verified.manifest.config_path,
  reviewed:release.reviewed,cpu_tests_passed:release.cpu_tests_passed,runner_acl_verified:release.runner_acl_verified,free_compute_verified:release.free_compute_verified,
  all_launch_paths_coordinated:release.legacy_launches_retired&&release.inventory_scope_attested};
 if(p.operation!=='validate'){
  const r=await exactReport(api,p.readiness.run_id,'validate',p.readiness.report_sha256,p.repo_commit);
  if(r.schema!=='vincent-general-readiness-v1'||r.verdict!=='READY'||r.repo_commit!==p.repo_commit||r.config_sha256!==p.config_sha256||r.platform!==p.platform||
     r.first_unpassed_gate!==null||!Array.isArray(r.gates)||!r.gates.length||r.gates.length>256||!r.gates.every(g=>g?.status==='PASS'||g?.status==='NOT_APPLICABLE'))deny();
  base.readiness={...p.readiness,verified:true,passed:true};
 }
 if(p.operation==='resume'){
  const c=await exactReport(api,release.checkpoint_audit_run_id,'checkpoint_audit',release.checkpoint_audit_report_sha256,p.repo_commit);
  if(c.schema!=='vincent-general-checkpoint-v1'||c.verdict!=='CHECKPOINT_BYTES_VERIFIED'||c.optimizer_verified!==true||c.completed_candidates_retained!==true||
    c.manifest_sha256!==p.checkpoint.manifest_sha256||c.completed_candidates_sha256!==p.checkpoint.completed_candidates_sha256||c.step!==p.checkpoint.step||c.config_sha256!==p.config_sha256)deny();
  base.checkpoint={...p.checkpoint,verified:true,optimizer_verified:true,completed_candidates_retained:true};
 }
 for(const r of await api.listActiveRuns())runs.set(r.run_id,r);
 const now=clock();
 if(now<observedAt||now-observedAt>120||release.expires<now+p.timeout_seconds)deny();
 return {...base,observed_at:observedAt,inventory:{account:'secondary',project:'vincent',complete:true,observed_at:observedAt,unresolved_submission:false,unresolved_cancellation:false,runs:[...runs.values()]}};
}
export function createProductionRuntime(env,{verifyExecuteScope,clock=()=>Math.floor(Date.now()/1000),apiFactory=makeGeneralDatabricksTransport,journalFactory}={}){
 if(env.VINCENT_GENERAL_EXECUTION_ENABLED!=='true'||typeof verifyExecuteScope!=='function'||typeof journalFactory!=='function')return null;
 try{
  const adminKey=parseEnv(env.VINCENT_GENERAL_ADMIN_PUBLIC_JWK,8192);
  const reviewerKey=parseEnv(env.VINCENT_GENERAL_REVIEW_PUBLIC_JWK,8192);
  if(!keyOK(adminKey)||!keyOK(reviewerKey)||adminKey.n===reviewerKey.n)deny();
  const registry=parseEnv(env.VINCENT_GENERAL_APPROVAL_REGISTRY,65536);
  if(!registry||Array.isArray(registry)||typeof registry!=='object'||Object.keys(registry).length>32||!Object.keys(registry).every(k=>hex(k,32)&&exact(registry[k],['manifest','release'])))deny();
  const journal=journalFactory(env),api=apiFactory(env);
  const fetchEvidence=async v=>{
   const approval=v.manifest.plan.approval_id,release=await verifyReleaseEvidence(registry[approval]?.release,reviewerKey,v,clock());
   if(!release)deny();
   return collectEvidence(api,v,release,clock);
  };
  const controller=createExecutionController({administratorPublicKey:adminKey,loadApprovedManifest:async k=>registry[k]?.manifest,verifyExecuteScope,fetchEvidence,journal,
   submitApprovedPayload:async p=>api.submitApprovedPayload(p),now:clock});
  return Object.freeze({
   async listApproved(){
    const out=[];
    for(const [k,record] of Object.entries(registry)){
     const v=await verifyJobManifest(record.manifest,adminKey,clock());
     if(!v||v.manifest.plan.approval_id!==k||!await verifyReleaseEvidence(record.release,reviewerKey,v,clock()))continue;
     const p=v.manifest.plan;out.push({approval_id:k,operation:p.operation,platform:p.platform,repo_commit:p.repo_commit,notebook_path:v.manifest.notebook_path,expires:p.expires});
    }
    return out;
   },
   async execute(a){
    // No state mutation before verifying the actual execute scope.
    if(!await verifyExecuteScope(a?.authorization))return {status:'DENIED'};
    return controller.execute(a);
   },
   async getRegisteredRun(run_id){
    const r=await journal.lookupRun({run_id});
    if(!r?.approval_id||r.run_id!==run_id)deny();
    const actual=await api.getRun(run_id);if(!identityMatches(actual,run_id,r.approval_id))deny();
    return actual;
   },
   async reconcile(authorization){
    if(!await verifyExecuteScope(authorization))return {status:'DENIED'};
    const lease=await journal.current();
    if(lease?.status==='IDLE')return {status:'IDLE'};
    if(!['TRACKING','CANCELLATION_UNCERTAIN'].includes(lease?.status)||!id(lease.run_id))return {status:'HOLD_RECONCILE'};
    const r=await api.getRun(lease.run_id);
    if(!identityMatches(r,lease.run_id,lease.approval_id)||!terminal.has(r.state?.life_cycle_state))return {status:'HOLD'};
    const activeRuns=await api.listActiveRuns(),now=clock();
    const result=await journal.observeTerminal({approval_id:lease.approval_id,run_id:lease.run_id,now,inventory:{account:'secondary',project:'vincent',complete:true,observed_at:now,unresolved_submission:false,unresolved_cancellation:false,runs:[...activeRuns,{run_id:lease.run_id,state:r.state.life_cycle_state}]}});
    return {status:result.status};
   }
  });
 }catch{return null;}
}
