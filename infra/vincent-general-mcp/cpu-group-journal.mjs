// Additive CPU cohort state in the SAME deployed General lifecycle journal.
// The first real CPU run owns the existing legacy singleton umbrella until
// every enrolled lane is independently reconciled. Never use another namespace.
const KEY='vincent-secondary-gpu-journal-v1';
const ACTIVE=new Set(['QUEUED','PENDING','RUNNING','TERMINATING','BLOCKED','WAITING_FOR_RETRY']);
const TERMINAL=new Set(['TERMINATED','SKIPPED','INTERNAL_ERROR']);
const hex=(x,n)=>typeof x==='string'&&x.length===n&&/^[a-f0-9]+$/.test(x);
const id=x=>Number.isSafeInteger(x)&&x>0;
const lane=x=>['A','B','C','D','E'].includes(x);
const own=(x,k)=>Object.hasOwn(x,k);
const out=(status,details={})=>({status,...details,executable:false});
const safe=(s)=>s?.schema===1&&s.records&&s.runs&&
 (s.lease===null||hex(s.lease,32)&&own(s.records,s.lease));
const fresh=(i,now)=>Number.isSafeInteger(now)&&Number.isSafeInteger(i?.observed_at)&&
 i.observed_at<=now&&now-i.observed_at<=120&&i.complete===true&&
 Array.isArray(i.runs)&&i.runs.length<=5&&i.runs.every(x=>id(x.run_id)&&ACTIVE.has(x.state))&&
 new Set(i.runs.map(x=>x.run_id)).size===i.runs.length;
const profileOK=p=>lane(p?.lineage)&&hex(p.commit,40)&&hex(p.source_sha256,64)&&
 /^notebooks\/research\/cpu_[A-Za-z0-9_-]+$/.test(p.notebook_path)&&
 p.accelerator==='CPU'&&p.timeout_seconds===0&&p.free_only===true&&
 p.source_reviewed===true&&p.read_only_parent===true&&p.job_local_scratch===true&&
 p.persistent_writes===false&&p.threads===4&&p.tasks===1&&
 Number.isSafeInteger(p.scratch_bytes)&&p.scratch_bytes>0&&
 Number.isSafeInteger(p.memory_bytes)&&p.memory_bytes>0;
const grantOK=(a,now)=>a?.verified===true&&hex(a.approval_id,32)&&hex(a.approval_sha256,64)&&
 a.approval_sha256.startsWith(a.approval_id)&&Number.isSafeInteger(a.expires)&&a.expires>now&&a.expires-now<=300;
const canonical=x=>Array.isArray(x)?x.map(canonical):x&&typeof x==='object'?Object.fromEntries(Object.keys(x).sort().map(k=>[k,canonical(x[k])])):x;
const same=(a,b)=>JSON.stringify(canonical(a))===JSON.stringify(canonical(b));
const matches=(g,r)=>g?.status==='TRACKING'&&g.approval_id===r?.approval_id&&
 g.approval_sha256===r?.approval_sha256&&g.run_id===r?.run_id;
function groupOK(s){
 const g=s.cpu_group;
 if(!g||g.schema!==1||g.anchor!==s.lease||!['OPEN','DRAINING'].includes(g.phase)||
 ![2,3,4,5].includes(g.cap)||!g.lanes||!g.anchor_terminal&&s.records[g.anchor]?.state==='TERMINAL')return false;
 if(!hex(g.anchor,32)||!own(s.records,g.anchor)||Object.keys(g.lanes).length>g.cap||new Set(Object.values(g.lanes)).size!==Object.keys(g.lanes).length)return false;
 if(g.phase==='DRAINING'&&Object.keys(g.lanes).length!==0||g.phase==='OPEN'&&Object.keys(g.lanes).length===0)return false;
 if(!g.anchor_terminal&&!Object.values(g.lanes).includes(g.anchor))return false;
 for(const [l,k] of Object.entries(g.lanes)){
  const r=s.records[k];if(!lane(l)||!hex(k,32)||!r||r.cpu_profile?.lineage!==l||
   !profileOK(r.cpu_profile)||!['RESERVED','SUBMISSION_UNCERTAIN','TRACKING'].includes(r.state)||
   r.run_id&&s.runs[String(r.run_id)]!==k||r.state==='TRACKING'&&(!id(r.run_id)||!id(r.job_id)))return false;
 }
 if(g.anchor_terminal&&(!id(g.anchor_terminal.run_id)||!TERMINAL.has(g.anchor_terminal.state)||
   s.records[g.anchor].run_id!==g.anchor_terminal.run_id))return false;
 return true;
}
function allTracked(s){
 return Object.values(s.cpu_group.lanes).every(k=>s.records[k].state==='TRACKING'&&id(s.records[k].run_id));
}
function sameActive(s,inventory){
 const expected=Object.values(s.cpu_group.lanes).map(k=>s.records[k].run_id).sort((a,b)=>a-b);
 const got=inventory.runs.map(r=>r.run_id).sort((a,b)=>a-b);
 return expected.length===got.length&&expected.every((v,i)=>v===got[i]);
}
function anchorMatches(s,shared){
 const r=s.records[s.cpu_group.anchor];
 return matches(shared,{approval_id:s.cpu_group.anchor,approval_sha256:r.approval_sha256,run_id:r.run_id});
}
function historyOK(s){
 return Object.entries(s.runs).every(([k,v])=>id(Number(k))&&s.records[v]&&s.records[v].run_id===Number(k)&&
 s.records[v].state==='TERMINAL'&&TERMINAL.has(s.records[v].terminal_state));
}
function newRecord(a,p,now){return {state:'RESERVED',research:true,approval_sha256:a.approval_sha256,
 expires:a.expires,reserved_at:now,cpu_profile:structuredClone(p)};}
export function makeCpuGroupJournal(storage){
 if(typeof storage?.transaction!=='function')throw Error('atomic journal required');
 const mutate=fn=>storage.transaction(async tx=>{
  const s=await tx.get(KEY)??{schema:1,lease:null,records:{},runs:{}};
  if(!safe(s)||s.cpu_group&&!groupOK(s))return out('HOLD_CORRUPT');
  const r=fn(s);if(r.changed)await tx.put(KEY,s);return r.result??r;
 });
 const change=(status,details={})=>({changed:true,result:out(status,details)});
 function plan(s,{approval:a,profile:p,inventory:i,now,shared,cap=2}={}){
  if(!fresh(i,now)||!grantOK(a,now)||!profileOK(p)||![2,3,4,5].includes(cap))return out('DENIED');
  if(own(s.records,a.approval_id))return out('ALREADY_CONSUMED');
  if(Object.keys(s.records).length>=4096)return out('HOLD_CAPACITY');
  if(!s.cpu_group){
   if(s.lease!==null||i.runs.length||!historyOK(s)||shared?.status!=='NONE')return out('HOLD_EXCLUSIVE');
   return out('READY_ANCHOR');
  }
  const g=s.cpu_group;
  if(g.phase!=='OPEN'||!anchorMatches(s,shared)||!allTracked(s)||!sameActive(s,i))return out('HOLD_RECONCILE');
  if(cap!==g.cap||own(g.lanes,p.lineage)||Object.keys(g.lanes).length>=g.cap||i.runs.length+1>5)return out('HOLD_LANE_CAPACITY');
  return out('READY_LANE');
 }
 return {
  view:()=>mutate(s=>s.cpu_group?out('CPU_GROUP',{phase:s.cpu_group.phase,anchor:s.cpu_group.anchor,
   anchor_run_id:s.records[s.cpu_group.anchor].run_id??null,
   lanes:Object.entries(s.cpu_group.lanes).map(([lineage,k])=>({lineage,approval_id:k,...structuredClone(s.records[k])})),
   anchor_terminal:s.cpu_group.anchor_terminal??null,cap:s.cpu_group.cap}):out('NO_CPU_GROUP')),
  plan:x=>mutate(s=>plan(s,x)),
  // First acquire existing shared legacy reserveGeneral, then call this.
  // A partial cross-object transaction holds both systems; it never clears a lease.
  begin:({approval:a,profile:p,inventory:i,now,shared,cap=2}={})=>mutate(s=>{
   if(shared?.status!=='RESERVED'||shared.approval_id!==a?.approval_id||shared.approval_sha256!==a?.approval_sha256)return out('HOLD_SHARED');
   const verdict=plan(s,{approval:a,profile:p,inventory:i,now,shared:{status:'NONE'},cap});
   if(verdict.status!=='READY_ANCHOR')return verdict;
   s.records[a.approval_id]=newRecord(a,p,now);s.lease=a.approval_id;
   s.cpu_group={schema:1,anchor:a.approval_id,phase:'OPEN',cap,lanes:{[p.lineage]:a.approval_id}};
   return change('RESERVED',{anchor:true});
  }),
  join:x=>mutate(s=>{
   const verdict=plan(s,x);if(verdict.status!=='READY_LANE')return verdict;
   const {approval:a,profile:p,now}=x;s.records[a.approval_id]=newRecord(a,p,now);
   s.cpu_group.lanes[p.lineage]=a.approval_id;return change('RESERVED',{anchor:false});
  }),
  // The ONLY transport exception to its legacy zero-active requirement.
  // Match the exact reserved profile, phase, shared umbrella and active IDs.
  permit:({approval_id:k,profile,stage,inventory,now,shared}={})=>mutate(s=>{
   const g=s.cpu_group,r=s.records[k];
   if(!g||g.phase!=='OPEN'||!Object.values(g.lanes).includes(k)||!profileOK(profile)||
    !same(r.cpu_profile,profile)||!fresh(inventory,now)||
    !['CREATE','START'].includes(stage)||r.state!==(stage==='CREATE'?'RESERVED':'SUBMISSION_UNCERTAIN')||
    r.run_id||now>=r.expires)return out('HOLD_PERMIT');
   if(k===g.anchor){
    if(shared?.status!==(stage==='CREATE'?'RESERVED':'SUBMISSION_UNCERTAIN')||
      shared.approval_id!==k||shared.approval_sha256!==r.approval_sha256)return out('HOLD_SHARED');
   }else if(!anchorMatches(s,shared))return out('HOLD_SHARED');
   const others=Object.values(g.lanes).filter(x=>x!==k).map(x=>s.records[x]);
   if(others.some(x=>x.state!=='TRACKING'||!id(x.run_id)))return out('HOLD_RECONCILE');
   const expected=others.map(x=>x.run_id).sort((a,b)=>a-b),got=inventory.runs.map(x=>x.run_id).sort((a,b)=>a-b);
   if(expected.length!==got.length||expected.some((x,i)=>x!==got[i])||got.length+1>5)return out('HOLD_INVENTORY');
   return out('PERMITTED');
  }),
  mark:({approval_id:k,now,shared,job_id}={})=>mutate(s=>{
   const g=s.cpu_group,r=s.records[k];if(!g||!Object.values(g.lanes).includes(k)||
    r.state!=='RESERVED'||!id(job_id)||!Number.isSafeInteger(now)||now<r.reserved_at||now>=r.expires)return out('DENIED');
   if(k===g.anchor?(shared?.status!=='SUBMISSION_UNCERTAIN'||shared.approval_id!==k||shared.approval_sha256!==r.approval_sha256):!anchorMatches(s,shared))return out('HOLD_SHARED');
   r.state='SUBMISSION_UNCERTAIN';r.job_id=job_id;return change('RECONCILE_SUBMISSION');
  }),
  // Preserve provider-returned run identity even if readback is delayed.
  // No additional lane can enter until verify() confirms it.
  record:({approval_id:k,approval_sha256,run_id,job_id,shared}={})=>mutate(s=>{
   const g=s.cpu_group,r=s.records[k];
   if(!g||!Object.values(g.lanes).includes(k)||!id(run_id)||!id(job_id)||
    r.approval_sha256!==approval_sha256||r.state!=='SUBMISSION_UNCERTAIN'||r.job_id!==job_id)return out('DENIED');
   if(k===g.anchor){
    if(!matches(shared,{approval_id:k,approval_sha256,run_id})&&
      !(shared?.status==='SUBMISSION_UNCERTAIN'&&shared.approval_id===k&&shared.approval_sha256===approval_sha256))return out('HOLD_SHARED');
   }else if(!anchorMatches(s,shared))return out('HOLD_SHARED');
   if(r.run_id===run_id&&r.job_id===job_id&&s.runs[String(run_id)]===k)return out('RECORDED');
   if(r.run_id||own(s.runs,String(run_id)))return out('HOLD_IDENTITY');
   r.run_id=run_id;r.job_id=job_id;s.runs[String(run_id)]=k;
   return change('RECORDED');
  }),
  verify:({approval_id:k,provider,now,shared}={})=>mutate(s=>{
   const g=s.cpu_group,r=s.records[k];if(!g||!Object.values(g.lanes).includes(k)||
    !r.run_id||r.state!=='SUBMISSION_UNCERTAIN'||!runMatches(r,provider)||!Number.isSafeInteger(now)||!anchorMatches(s,shared))return out('HOLD_IDENTITY');
   r.state='TRACKING';r.monitor={checks:1,failures:0,checked_ms:now*1000,state:provider.state.life_cycle_state};
   return change('TRACKING',{run_id:r.run_id});
  }),
  observe:({approval_id:k,provider,now,shared}={})=>mutate(s=>{
   const g=s.cpu_group,r=s.records[k];
   if(!g||!Object.values(g.lanes).includes(k)||!['TRACKING','SUBMISSION_UNCERTAIN'].includes(r.state)||
    !runMatches(r,provider)||!Number.isSafeInteger(now)||!anchorMatches(s,shared))return out('HOLD_IDENTITY');
   const state=provider.state.life_cycle_state;
   r.state='TRACKING';r.monitor={checks:(r.monitor?.checks??0)+1,failures:0,checked_ms:now*1000,state,
    task_state:provider.tasks[0].state?.life_cycle_state??'UNKNOWN'};
   if(!TERMINAL.has(state))return change('TRACKING',{run_id:r.run_id});
   // The anchor remains TRACKING in the old journal until the whole group
   // drains, while its independent terminal receipt remains visible.
   if(k===g.anchor)g.anchor_terminal={run_id:r.run_id,state};
   else {r.state='TERMINAL';r.terminal_state=state;}
   delete g.lanes[r.cpu_profile.lineage];
   if(!Object.keys(g.lanes).length)g.phase='DRAINING';
   return change('LANE_TERMINAL',{run_id:r.run_id,draining:g.phase==='DRAINING'});
  }),
  failure:({approval_id:k,now}={})=>mutate(s=>{
   const g=s.cpu_group,r=s.records[k];if(!g||!Object.values(g.lanes).includes(k)||!r.run_id||!Number.isSafeInteger(now))return out('DENIED');
   r.monitor={...r.monitor,failures:(r.monitor?.failures??0)+1,last_error_ms:now*1000};
   return change('MONITOR_HOLD');
  }),
  status:run_id=>mutate(s=>{
   const r=s.records[s.runs[String(run_id)]];if(!r?.cpu_profile||r.run_id!==run_id)return null;
   return {...r.monitor,run_id,lineage:r.cpu_profile.lineage,reconciled:r.state==='TERMINAL'||s.cpu_group?.anchor_terminal?.run_id===run_id};
  }),
  // Only a fresh empty active inventory plus independent terminal proof for
  // the original anchor can release the umbrella. Ordinary reconcile remains
  // blocked while cpu_group exists. If legacy release fails after local commit,
  // the original confirmTerminal recovery can finish it safely.
  finish:({inventory,shared,now}={})=>mutate(s=>{
   const g=s.cpu_group;if(!g||g.phase!=='DRAINING'||Object.keys(g.lanes).length||
    !g.anchor_terminal||!fresh(inventory,now)||inventory.runs.length||!anchorMatches(s,shared))return out('HOLD_DRAIN');
   const r=s.records[g.anchor];r.state='TERMINAL';r.terminal_state=g.anchor_terminal.state;
   const details={approval_id:g.anchor,run_id:r.run_id};s.lease=null;delete s.cpu_group;
   return change('GROUP_TERMINAL',details);
  })
 };
}
export function runMatches(r,run){
 const t=run?.tasks?.[0],p=r.cpu_profile;
 return id(r.run_id)&&id(r.job_id)&&run?.run_id===r.run_id&&run.job_id===r.job_id&&
  run.tasks?.length===1&&t?.task_key==='vincent'&&t.notebook_task?.notebook_path===p.notebook_path&&
  !t.compute?.hardware_accelerator&&(!run.git_source?.git_commit||run.git_source.git_commit===p.commit)&&
  (ACTIVE.has(run.state?.life_cycle_state)||TERMINAL.has(run.state?.life_cycle_state));
}
