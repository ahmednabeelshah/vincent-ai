// CPU lane admission uses the existing authenticated research route, pinned
// review, owner-controlled exact-source registry and original free CPU settings.
// The issue queue never grants execution authority.
import {digestHex} from './file-admission.mjs';
import {runMatches} from './cpu-group-journal.mjs';
const clock=()=>Math.floor(Date.now()/1000);
const sha=x=>digestHex('SHA-256',x);
const hex=(x,n)=>typeof x==='string'&&x.length===n&&/^[a-f0-9]+$/.test(x);
const id=x=>Number.isSafeInteger(x)&&x>0;
const terminal=new Set(['TERMINATED','SKIPPED','INTERNAL_ERROR']);
const inventory=(runs,now=clock())=>({complete:true,observed_at:now,runs});
const grant=async(profile,now=clock())=>{
 const approval_sha256=await sha('vincent-research-cpu-v1:'+profile.source_sha256);
 return {approval_id:approval_sha256.slice(0,32),approval_sha256,verified:true,expires:now+300};
};
const exact=(x,keys)=>!!x&&typeof x==='object'&&!Array.isArray(x)&&Object.keys(x).sort().join('|')===keys.slice().sort().join('|');
export function isolatedProfile(env,reviewed){
 // Absent registry leaves the original serial executor byte-for-byte in
 // effect. A present malformed registry fails closed, never falls back.
 const raw=env.VINCENT_GENERAL_PARALLEL_CPU_REGISTRY;
 if(raw===undefined||raw===null||raw==='')return null;
 if(typeof raw!=='string'||raw.length>32768)throw Error('parallel registry');
 const x=JSON.parse(raw);
 if(!exact(x,['schema','cap','entries'])||x.schema!==1||![2,3,4,5].includes(x.cap)||
  !Array.isArray(x.entries)||x.entries.length>48)throw Error('parallel registry');
 const keys=['lineage','commit','source_sha256','notebook_path','scratch_bytes','memory_bytes',
  'read_only_parent','job_local_scratch','persistent_writes','threads','tasks'];
 const identities=new Set();
 for(const e of x.entries){
  if(!exact(e,keys)||!['A','B','C','D','E'].includes(e.lineage)||!hex(e.commit,40)||!hex(e.source_sha256,64)||
    !/^notebooks\/research\/cpu_[A-Za-z0-9_-]+$/.test(e.notebook_path)||
    e.read_only_parent!==true||e.job_local_scratch!==true||e.persistent_writes!==false||
    e.threads!==4||e.tasks!==1||!Number.isSafeInteger(e.scratch_bytes)||e.scratch_bytes<=0||
    !Number.isSafeInteger(e.memory_bytes)||e.memory_bytes<=0||identities.has(e.source_sha256))
   throw Error('parallel entry');
  identities.add(e.source_sha256);
 }
 const e=x.entries.find(e=>e.commit===reviewed.commit&&e.source_sha256===reviewed.source_sha256&&e.notebook_path===reviewed.notebook_path);
 if(!e)return null;
 return {cap:x.cap,profile:Object.freeze({...reviewed,...e,accelerator:'CPU',timeout_seconds:0,
  free_only:true,source_reviewed:true})};
}
// General runtime already verified exact owner CI, source bytes and free CPU policy.
// This function is never exposed as a separate tool or authentication path.
export async function executeParallelCPU(env,p,{api,inspect,shared,group,enabled,settings,verifyJob,cap,profile}){
 let stage='READINESS',job_id,run_id;
 try{
  const ready=await inspect(env,api);
  if(ready.status!=='SCOPED_EVIDENCE_VERIFIED'||!ready.runner_verified||!ready.volume_read_write_verified||
   !ready.general_executor_oauth_verified)return {status:'HOLD_READINESS',evidence:ready.status};
  const now=clock(),a=await grant(profile,now),view=await group.view();
  if(view.status!=='CPU_GROUP'&&view.status!=='NO_CPU_GROUP')return {status:'HOLD_GROUP'};
  if(view.status==='NO_CPU_GROUP'&&!ready.both_registries_idle)return {status:'HOLD_EXCLUSIVE',active:ready.visible_active_count};
  const state=await shared.generalCoordinationStatus();
  const i=inventory(await api.listActiveRuns(),now);
  const claim={approval:a,profile,inventory:i,now,shared:state,cap};
  const decision=await group.plan(claim);
  if(!['READY_ANCHOR','READY_LANE'].includes(decision.status))return {status:decision.status,active:i.runs.length};
  stage='LOOKUP';
  const config=settings(profile);let job=await api.findCPUResearch(config.name);
  if(job&&(!verifyJob(job,profile)||!await api.researchUnused(job.job_id)))return {status:'HOLD_HISTORY'};
  const info={commit:p.commit,digest:p.digest,accelerator:'CPU',paid_compute:false,job_timeout_seconds:0,
    task_timeout_seconds:0,lineage:profile.lineage,parallel_cpu:true,group_cap:cap};
  if(p.action==='prepare')return {status:'READY',...info,compute_submitted:false,existing_job_id:job?.job_id??null};
  if(!enabled(env))return {status:'DENIED'};
  stage='RESERVE';
  const anchor=decision.status==='READY_ANCHOR';
  const freshNow=clock(),freshInventory=inventory(await api.listActiveRuns(),freshNow);
  let reserved;
  if(anchor){
   if(freshInventory.runs.length)return {status:'HOLD_ACTIVE_RUN'};
   const l=await shared.reserveGeneral(a);
   if(l?.status!=='RESERVED')return {status:l?.status??'HOLD_SHARED'};
   reserved=await group.begin({...claim,now:freshNow,inventory:freshInventory,shared:await shared.generalCoordinationStatus()});
  }else reserved=await group.join({...claim,now:freshNow,inventory:freshInventory,shared:await shared.generalCoordinationStatus()});
  if(reserved.status!=='RESERVED')return {status:'HOLD_RESERVATION',reason:reserved.status};
  // createCPUResearch/startCPUResearch call an internal group permit themselves;
  // unchanged serial paths still require zero active runs.
  stage='CREATE';job_id=job?.job_id??await api.createCPUResearch(profile);
  stage='READBACK';job=await api.findCPUResearch(config.name);
  if(!id(job_id)||job?.job_id!==job_id||!verifyJob(job,profile)||!await api.researchUnused(job_id)||!enabled(env))
   return {status:'HOLD_READBACK',job_id};
  stage='MARK';
  if(anchor&&(await shared.transitionGeneral({approval_id:a.approval_id,action:'mark'})).status!=='RECONCILE_SUBMISSION')return {status:'HOLD_SHARED',job_id};
  const marked=await group.mark({approval_id:a.approval_id,job_id,now:clock(),shared:await shared.generalCoordinationStatus()});
  if(marked.status!=='RECONCILE_SUBMISSION')return {status:'HOLD_MARK',job_id};
  stage='SUBMISSION';run_id=await api.startCPUResearch(job_id,profile,a.approval_sha256);
  if(!id(run_id))throw Error('receipt');
  stage='RECORD';
  const receipt={approval_id:a.approval_id,approval_sha256:a.approval_sha256,run_id,job_id};
  const recorded=await group.record({...receipt,shared:await shared.generalCoordinationStatus()});
  if(recorded.status!=='RECORDED')return {status:'HOLD_RECORD',job_id,run_id};
  await group.arm(run_id);
  if(anchor&&(await shared.transitionGeneral({...receipt,action:'record'})).status!=='TRACKING')return {status:'HOLD_SHARED',job_id,run_id};
  stage='VERIFY';
  const provider=await api.getRun(run_id);
  const proof=await group.verify({approval_id:a.approval_id,provider,now:clock(),shared:await shared.generalCoordinationStatus()});
  if(proof.status!=='TRACKING')return {status:'HOLD_IDENTITY',job_id,run_id};
  return {status:'SUBMITTED',...info,job_id,run_id,task_run_id:provider.tasks[0].run_id,registered:true,settings_verified:true,state:provider.state.life_cycle_state};
 }catch(e){return {status:'HOLD_'+stage,job_id,run_id,http_status:e.httpStatus??null};}
}
// Same durable object owns the alarm. One terminal lane cannot release the
// legacy umbrella while other lanes or unresolved reservations exist.
export async function pollCpuGroup({group,shared,api,force=false,now=clock}){
 let v=await group.view();
 if(v.status!=='CPU_GROUP')return v;
 for(const r of v.lanes){
  if(!r.run_id||!force&&(r.monitor?.failures??0)>=3)continue;
  try{
   const provider=await api.getRun(r.run_id);
   if(!runMatches(r,provider))throw Error('run identity');
   let legacy=await shared.generalCoordinationStatus();
   if(r.approval_id===v.anchor&&legacy?.status==='SUBMISSION_UNCERTAIN'&&
      legacy.approval_id===r.approval_id&&legacy.approval_sha256===r.approval_sha256){
    const p=await shared.transitionGeneral({approval_id:r.approval_id,approval_sha256:r.approval_sha256,run_id:r.run_id,action:'record'});
    if(p.status!=='TRACKING')throw Error('legacy identity');
    legacy=await shared.generalCoordinationStatus();
   }
   const observed=await group.observe({approval_id:r.approval_id,provider,now:now(),shared:legacy});
   if(!['TRACKING','LANE_TERMINAL'].includes(observed.status))throw Error('journal identity');
  }catch{await group.failure({approval_id:r.approval_id,now:now()});}
 }
 v=await group.view();
 if(v.status!=='CPU_GROUP')return v;
 if(v.phase==='DRAINING'){
  const at=now(),i=inventory(await api.listActiveRuns(),at),legacy=await shared.generalCoordinationStatus();
  // Independently re-read the anchor's actual terminal state before releasing.
  const anchor=await api.getRun(v.anchor_run_id);
  if(anchor?.run_id!==v.anchor_run_id||!terminal.has(anchor.state?.life_cycle_state)||anchor.state.life_cycle_state!==v.anchor_terminal?.state)
   return {status:'HOLD_DRAIN'};
  const result=await group.finish({inventory:i,shared:legacy,now:at});
  if(result.status!=='GROUP_TERMINAL')return result;
  const closed=await shared.transitionGeneral({approval_id:result.approval_id,run_id:result.run_id,action:'terminal'});
  return {status:closed.status==='TERMINAL'?'CPU_GROUP_TERMINAL':'HOLD_RECONCILE',run_id:result.run_id};
 }
 return {status:'CPU_GROUP_TRACKING',lanes:v.lanes.map(r=>({lineage:r.lineage,run_id:r.run_id??null,state:r.state,failures:r.monitor?.failures??0})),
  needs_alarm:v.lanes.some(r=>r.run_id&&(r.monitor?.failures??0)<3)};
}
export async function permitCpuMutation(profile,stage,runs,{group,shared,now=clock}){
 const a=await grant(profile,now());
 const t=now();const x=await group.permit({approval_id:a.approval_id,profile,stage,inventory:inventory(runs,t),now:t,
  shared:await shared.generalCoordinationStatus()});
 return x.status==='PERMITTED';
}
