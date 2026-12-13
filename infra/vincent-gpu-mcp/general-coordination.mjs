// Keep existing General journal as the immutable lifecycle receipt, but acquire
// the shared legacy registry first. Any ambiguous partial write holds the lease.
export function makeCoordinatedJournal(local,shared){
 if(!local||!shared)throw Error('Shared launch registry required');
 return {
  current:()=>local.current(),lookupRun:x=>local.lookupRun(x),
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
   const r=await local.observeTerminal(x);
   if(r?.status!=='TERMINAL')return r;
   const s=await shared.transitionGeneral({approval_id:x.approval_id,run_id:x.run_id,action:'terminal'});
   return s?.status==='TERMINAL'?r:{status:'HOLD_RECONCILE'};
  },
  async abandonUnsubmitted(x){
   const r=await local.abandonUnsubmitted(x);
   if(r?.status!=='ABANDONED')return r;
   const s=await shared.transitionGeneral({approval_id:x.approval_id,action:'abandon'});
   return s?.status==='ABANDONED'?r:{status:'HOLD_RECONCILE'};
  }
 };
}
