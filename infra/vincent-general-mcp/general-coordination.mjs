import {terminalInventoryOK} from './general-lifecycle-journal.mjs';
// Keep existing General journal as the immutable lifecycle receipt, but acquire
// the shared legacy registry first. Any ambiguous partial write holds the lease.
export function makeCoordinatedJournal(local,shared){
 if(!local||!shared)throw Error('Shared launch registry required');
 return {
  async current(){
   const l=await local.current();
   if(!['IDLE','SUBMISSION_UNCERTAIN'].includes(l?.status))return l;
   const s=await shared.generalCoordinationStatus();
   if(s?.status==='NONE')return l;
   if(s?.status!=='TRACKING')return {status:'HOLD_RECONCILE'};
   if(l.status==='SUBMISSION_UNCERTAIN'&&l.approval_id===s.approval_id&&l.approval_sha256===s.approval_sha256)return {...s,recovery_required:true};
   if(l.status==='IDLE'){
    const old=await local.lookupRun({run_id:s.run_id});
    if(old?.status==='TERMINAL'&&old.approval_id===s.approval_id&&old.run_id===s.run_id)return {...s,recovery_required:true};
   }
   return {status:'HOLD_RECONCILE'};
  },
  lookupRun:x=>local.lookupRun(x),
  async inspectUncertain({approval_id,approval_sha256}){
   const l=await local.current(),s=await shared.generalCoordinationStatus();
   return [l,s].every(x=>x?.status==='SUBMISSION_UNCERTAIN'&&x.approval_id===approval_id&&x.approval_sha256===approval_sha256&&x.run_id==null);
  },
  async claimUncertainRecovery(x){
   if(!await this.inspectUncertain(x))return {status:'HOLD_RECONCILE'};
   return local.claimUncertainRecovery(x);
  },
  async reserve(x){
   const a=x?.approval;
   const claim=await shared.reserveGeneral(a);
   if(claim?.status!=='RESERVED')return claim??{status:'HOLD_LEASE'};
   const r=await local.reserve(x);
   if(r?.status==='RESERVED')return r;
   if(!r?.status)return {status:'HOLD_RECONCILE'};
   // No submit is possible until both reservations return RESERVED.
   const released=await shared.transitionGeneral({approval_id:a.approval_id,action:'abandon'});
   return released?.status==='ABANDONED'?r:{status:'HOLD_RECONCILE'};
  },
  async markSubmissionUncertain(x){
   const m=await shared.transitionGeneral({approval_id:x.approval_id,action:'mark'});
   if(m?.status!=='RECONCILE_SUBMISSION')return {status:'HOLD_RECONCILE'};
   return local.markSubmissionUncertain(x);
  },
  async registerObservedRun(x){
   const r=await shared.transitionGeneral({...x,action:'record'});
   if(r?.status!=='TRACKING')return {status:'HOLD_RECONCILE'};
   return local.registerObservedRun(x);
  },
  markCancellationUncertain:x=>local.markCancellationUncertain(x),
  async observeTerminal(x){
   let r=await local.observeTerminal(x);
   if(r?.status!=='TERMINAL'){
    // Only recovery calls use this branch; require the same fresh terminal
    // inventory that the ordinary journal requires. No caller-only release.
    if(!terminalInventoryOK(x))return r;
    const s=await shared.generalCoordinationStatus();
    if(s?.status!=='TRACKING'||s.approval_id!==x.approval_id||s.run_id!==x.run_id)return {status:'HOLD_RECONCILE'};
    const l=await local.current();
    if(l?.status==='SUBMISSION_UNCERTAIN'&&l.approval_id===s.approval_id&&l.approval_sha256===s.approval_sha256){
     const record=await local.registerObservedRun({approval_id:s.approval_id,approval_sha256:s.approval_sha256,run_id:s.run_id});
     if(record?.status!=='TRACKING')return {status:'HOLD_RECONCILE'};
     r=await local.observeTerminal(x);
    }else if(l?.status==='IDLE')r=await local.confirmTerminal(x);
    if(r?.status!=='TERMINAL')return {status:'HOLD_RECONCILE'};
   }
   try{
    const s=await shared.transitionGeneral({approval_id:x.approval_id,run_id:x.run_id,action:'terminal'});
    return s?.status==='TERMINAL'?r:{status:'HOLD_RECONCILE'};
   }catch{return {status:'HOLD_RECONCILE'};}
  },
  async abandonUnsubmitted(x){
   const r=await local.abandonUnsubmitted(x);
   if(r?.status!=='ABANDONED')return r;
   const s=await shared.transitionGeneral({approval_id:x.approval_id,action:'abandon'});
   return s?.status==='ABANDONED'?r:{status:'HOLD_RECONCILE'};
  }
 };
}
