// Transactional lifecycle journal for a future shared Vincent coordinator.
// No Databricks requests, no MCP dispatch, no external entrypoint or authorization issuance.
// A claim is a journal reservation only; every response explicitly denies execution.
// The caller in any future integration must verify trusted administrator signature, artifact,
// receipt, ACL, budget and fresh complete inventory independently before using this journal.
// Both old and new executors must share a single durable journal before any live launch.
const id=n=>Number.isSafeInteger(n)&&n>0;
const hex=(s,n)=>typeof s==='string'&&s.length===n&&/^[a-f0-9]+$/.test(s);
const terminal=new Set(['TERMINATED','SKIPPED','INTERNAL_ERROR']);
const active=new Set(['QUEUED','PENDING','RUNNING','TERMINATING','BLOCKED','WAITING_FOR_RETRY']);
const exact=(o,keys)=>!!o&&typeof o==='object'&&!Array.isArray(o)&&Object.keys(o).sort().join(',')===keys.slice().sort().join(',');
const response=(status,details={})=>Object.freeze({status,...details,executable:false});
const invalid=()=>response('DENIED');
const key='vincent-secondary-gpu-journal-v1';
const empty=()=>({schema:1,lease:null,records:{},runs:{}});
const own=(o,k)=>Object.prototype.hasOwnProperty.call(o,k);
const validClock=n=>Number.isSafeInteger(n)&&n>=0;
function inventoryOK(i,now){
 if(!exact(i,['account','project','complete','observed_at','unresolved_submission','unresolved_cancellation','runs'])||
 i.account!=='secondary'||i.project!=='vincent'||i.complete!==true||i.unresolved_submission!==false||i.unresolved_cancellation!==false||
 !validClock(i.observed_at)||i.observed_at>now||now-i.observed_at>120||!Array.isArray(i.runs)||i.runs.length>1024)return false;
 const seen=new Set();
 for(const r of i.runs){
  if(!exact(r,['run_id','state'])||!id(r.run_id)||seen.has(r.run_id)||!(active.has(r.state)||terminal.has(r.state)))return false;
  seen.add(r.run_id);
 }
 return true;
}
export function terminalInventoryOK({run_id,inventory,now}={}){
 return id(run_id)&&validClock(now)&&inventoryOK(inventory,now)&&!inventory.runs.some(r=>active.has(r.state))&&inventory.runs.some(r=>r.run_id===run_id&&terminal.has(r.state));
}
function claimOK(a,now){
 return exact(a,['approval_id','approval_sha256','expires','verified'])&&a.verified===true&&hex(a.approval_id,32)&&hex(a.approval_sha256,64)&&validClock(a.expires)&&a.expires>now&&a.expires-now<=86400;
}
function stateOK(s){
 if(!s||s.schema!==1||!s.records||!s.runs||typeof s.records!=='object'||typeof s.runs!=='object')return false;
 if(s.lease!==null){
  const r=s.records[s.lease];
  if(!hex(s.lease,32)||!r||!['RESERVED','SUBMISSION_UNCERTAIN','TRACKING','CANCELLATION_UNCERTAIN'].includes(r.state))return false;
 }
 return true;
}
export function makeJournal(storage){
 if(typeof storage?.transaction!=='function')throw Error('Atomic storage required');
 const mutate=fn=>storage.transaction(async tx=>{
  const s=await tx.get(key)??empty();
  if(!stateOK(s))return response('HOLD_CORRUPT');
  const result=fn(s);
  if(result.changed)await tx.put(key,s);
  return result.output??result;
 });
 const change=(status,details={})=>({changed:true,output:response(status,details)});
 return {
  current:()=>mutate(s=>{if(s.lease===null)return response('IDLE');const r=s.records[s.lease];return response(r.state,{approval_id:s.lease,approval_sha256:r.approval_sha256,run_id:r.run_id??null,expires:r.expires});}),
  lookupRun:({run_id}={})=>mutate(s=>{if(!id(run_id)||!own(s.runs,String(run_id)))return invalid();const a=s.runs[String(run_id)],r=s.records[a];return r?response(r.state,{approval_id:a,run_id}):response('HOLD_CORRUPT');}),
  researchIds:()=>mutate(s=>Object.entries(s.runs).filter(([id,key])=>s.records[key]?.research===true&&s.records[key].run_id===Number(id)).map(([id])=>Number(id))),
  reserve:({approval,inventory,now,research=false}={})=>mutate(s=>{
   if(!validClock(now)||!claimOK(approval,now)||!inventoryOK(inventory,now))return invalid();
   // An existing claim remains consumed forever; a timeout never frees an ambiguous lease.
   if(own(s.records,approval.approval_id))return response('ALREADY_CONSUMED');
   if(s.lease!==null)return response('HOLD_LEASE');
   if(inventory.runs.some(r=>active.has(r.state)))return response('HOLD_ACTIVE_RUN');
   for(const [runId,recordId] of Object.entries(s.runs)){
    const record=s.records[recordId];
    if(!record||record.state!=='TERMINAL'||!terminal.has(record.terminal_state))return response('HOLD_RECONCILE');
    const observed=inventory.runs.find(r=>String(r.run_id)===runId);
    if(observed&&!terminal.has(observed.state))return response('HOLD_RECONCILE');
   }
   // Fail closed at bounded storage capacity; no pruning of consumed approvals.
   if(Object.keys(s.records).length>=4096)return response('HOLD_CAPACITY');
   s.records[approval.approval_id]={state:'RESERVED',...(research===true?{research:true}:{}),approval_sha256:approval.approval_sha256,expires:approval.expires,reserved_at:now};
   s.lease=approval.approval_id;
   return change('RESERVED',{approval_id:approval.approval_id});
  }),
  // Called before a future submission attempt, not after: a crash cannot release a lease.
  markSubmissionUncertain:({approval_id,now}={})=>mutate(s=>{
   if(s.cpu_group)return response('HOLD_CPU_GROUP');
   if(!hex(approval_id,32)||!validClock(now)||s.lease!==approval_id)return invalid();
   const r=s.records[approval_id];
   if(r.state!=='RESERVED'||now<r.reserved_at||now>=r.expires)return invalid();
   r.state='SUBMISSION_UNCERTAIN';
   return change('RECONCILE_SUBMISSION');
  }),
  // Retain the original consumed approval and active lease. Only one explicit
  // resume attempt may use its original provider idempotency token.
  claimUncertainRecovery:({approval_id,approval_sha256,now}={})=>mutate(s=>{
   if(s.cpu_group)return response('HOLD_CPU_GROUP');
   if(!hex(approval_id,32)||!hex(approval_sha256,64)||!validClock(now)||s.lease!==approval_id)return invalid();
   const r=s.records[approval_id];
   if(r.state!=='SUBMISSION_UNCERTAIN'||r.approval_sha256!==approval_sha256||r.run_id||r.recovery_attempted_at!==undefined||now<r.reserved_at)return response('HOLD_RECONCILE');
   r.recovery_attempted_at=now;
   return change('RECOVERY_CLAIMED');
  }),
  registerObservedRun:({approval_id,run_id,approval_sha256}={})=>mutate(s=>{
   if(s.cpu_group)return response('HOLD_CPU_GROUP');
   if(!hex(approval_id,32)||!id(run_id)||!hex(approval_sha256,64)||s.lease!==approval_id)return invalid();
   const r=s.records[approval_id];
   if(r.state==='TRACKING'&&r.run_id===run_id&&r.approval_sha256===approval_sha256)return response('TRACKING',{run_id});
   if(r.state!=='SUBMISSION_UNCERTAIN'||r.approval_sha256!==approval_sha256||own(s.runs,String(run_id)))return invalid();
   // This record alone is not proof of upstream ownership; external reconciliation is required.
   r.state='TRACKING';r.run_id=run_id;s.runs[String(run_id)]=approval_id;
   return change('TRACKING',{run_id});
  }),
  markCancellationUncertain:({approval_id,run_id}={})=>mutate(s=>{
   if(s.cpu_group)return response('HOLD_CPU_GROUP');
   if(!hex(approval_id,32)||!id(run_id)||s.lease!==approval_id)return invalid();
   const r=s.records[approval_id];
   if(r.state!=='TRACKING'||r.run_id!==run_id)return invalid();
   r.state='CANCELLATION_UNCERTAIN';
   return change('RECONCILE_CANCELLATION',{run_id});
  }),
  observeTerminal:({approval_id,run_id,inventory,now}={})=>mutate(s=>{
   if(s.cpu_group)return response('HOLD_CPU_GROUP');
   if(!hex(approval_id,32)||!id(run_id)||!validClock(now)||!inventoryOK(inventory,now)||s.lease!==approval_id)return invalid();
   const r=s.records[approval_id];
   if(!['TRACKING','CANCELLATION_UNCERTAIN'].includes(r.state)||r.run_id!==run_id)return invalid();
   const observed=inventory.runs.find(x=>x.run_id===run_id);
   if(!observed||!terminal.has(observed.state)||inventory.runs.some(x=>active.has(x.state)))return response('HOLD_RECONCILE');
   r.state='TERMINAL';r.terminal_state=observed.state;s.lease=null;
   return change('TERMINAL',{run_id});
  }),
  // Read-only proof for the shared journal when the local terminal write already
  // committed but the cross-object release failed. Require fresh upstream evidence.
  confirmTerminal:({approval_id,run_id,inventory,now}={})=>mutate(s=>{
   if(s.cpu_group)return response('HOLD_CPU_GROUP');
   if(!hex(approval_id,32)||!terminalInventoryOK({run_id,inventory,now})||!own(s.runs,String(run_id))||s.runs[String(run_id)]!==approval_id)return invalid();
   const r=s.records[approval_id], observed=inventory.runs.find(x=>x.run_id===run_id);
   return r?.state==='TERMINAL'&&r.run_id===run_id&&r.terminal_state===observed.state?response('TERMINAL',{run_id}):response('HOLD_RECONCILE');
  }),
  // Abandon only a reservation that never reached uncertain submission; approval stays consumed.
  abandonUnsubmitted:({approval_id,now}={})=>mutate(s=>{
   if(s.cpu_group)return response('HOLD_CPU_GROUP');
   if(!hex(approval_id,32)||!validClock(now)||s.lease!==approval_id)return invalid();
   const r=s.records[approval_id];
   if(r.state!=='RESERVED'||now<r.expires)return invalid();
   r.state='ABANDONED';s.lease=null;
   return change('ABANDONED');
  })
 };
}
