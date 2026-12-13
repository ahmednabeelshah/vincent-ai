// One administrator-bound Durable Object per Databricks workspace.
export class VincentRunRegistry {
 constructor(state){this.storage=state.storage;}
 async coordinationStatus(){return this.storage.transaction(async txn=>{const active=await txn.get('active');if(!active)return {status:'IDLE'};const plan=await txn.get('plan:'+active);if(!plan)return {status:'HOLD_CORRUPT'};return {status:plan.run_id?'TRACKING':'PENDING',run_id:plan.run_id??null};});}
 // Internal view of the active General record only; no mutation or credential data.
 async generalCoordinationStatus(){
  return this.storage.transaction(async txn=>{
   const key=await txn.get('active');if(!key)return {status:'NONE'};
   const p=await txn.get('plan:'+key);if(!p)return {status:'HOLD_CORRUPT'};
   if(p.grant?.kind!=='general-coordinator-v1')return {status:'NONE'};
   const approval_id=key.slice('general-v1:'.length);
   if(key!=='general-v1:'+approval_id||!/^[a-f0-9]{32}$/.test(approval_id)||p.id!==key||!/^[a-f0-9]{64}$/.test(p.grant.approval_sha256??'')||!['RESERVED','SUBMISSION_UNCERTAIN','TRACKING'].includes(p.phase)||p.phase==='TRACKING'&&(!Number.isSafeInteger(p.run_id)||p.run_id<1))return {status:'HOLD_CORRUPT'};
   return {status:p.phase,approval_id,approval_sha256:p.grant.approval_sha256,run_id:p.run_id??null,expires:p.expires};
  });
 }
 // General requests reserve the SAME active key as all legacy registered jobs.
 async reserveGeneral(approval){
  const a=approval;
  if(!a||a.verified!==true||!/^[a-f0-9]{32}$/.test(a.approval_id??'')||!/^[a-f0-9]{64}$/.test(a.approval_sha256??'')||!Number.isSafeInteger(a.expires)||a.expires<=Math.floor(Date.now()/1000))return {status:'DENIED'};
  const k='general-v1:'+a.approval_id;
  return this.storage.transaction(async txn=>{
   if(await txn.get('plan:'+k))return {status:'ALREADY_CONSUMED'};
   if(await txn.get('active'))return {status:'HOLD_LEASE'};
   await txn.put('active',k);
   await txn.put('plan:'+k,{id:k,grant:{kind:'general-coordinator-v1',approval_sha256:a.approval_sha256},phase:'RESERVED',expires:a.expires});
   return {status:'RESERVED'};
  });
 }
 async transitionGeneral({approval_id,action,run_id,approval_sha256}={}){
  if(!/^[a-f0-9]{32}$/.test(approval_id??''))return {status:'DENIED'};
  const k='general-v1:'+approval_id;
  return this.storage.transaction(async txn=>{
   const key='plan:'+k,p=await txn.get(key);
   if(await txn.get('active')!==k||p?.grant?.kind!=='general-coordinator-v1')return {status:'DENIED'};
   if(action==='mark'&&p.phase==='RESERVED'&&p.expires>Math.floor(Date.now()/1000)){
    await txn.put(key,{...p,phase:'SUBMISSION_UNCERTAIN'});return {status:'RECONCILE_SUBMISSION'};
   }
   if(action==='record'&&Number.isSafeInteger(run_id)&&run_id>0&&p.grant.approval_sha256===approval_sha256){
    if(p.phase==='TRACKING'&&p.run_id===run_id)return {status:'TRACKING'};
    if(p.phase!=='SUBMISSION_UNCERTAIN'||await txn.get('run:'+run_id))return {status:'DENIED'};
    await txn.put(key,{...p,phase:'TRACKING',run_id});await txn.put('run:'+run_id,k);return {status:'TRACKING'};
   }
   if(action==='terminal'&&p.phase==='TRACKING'&&p.run_id===run_id&&Number.isSafeInteger(run_id)&&run_id>0){
    await txn.put(key,{...p,phase:'TERMINAL'});await txn.delete('active');return {status:'TERMINAL'};
   }
   // Never expire or release an uncertain submission. Abandon only before mark.
   if(action==='abandon'&&p.phase==='RESERVED'&&!p.run_id){
    await txn.put(key,{...p,phase:'ABANDONED'});await txn.delete('active');return {status:'ABANDONED'};
   }
   return {status:'HOLD_RECONCILE'};
  });
 }
 async claim(plan){
  return this.storage.transaction(async txn=>{
   const saved=await txn.get('plan:'+plan.id);
   if(saved)return {kind:saved.run_id?'existing':'pending',run_id:saved.run_id};
   if(await txn.get('active'))return {kind:'busy'};
   await txn.put('active',plan.id);
   await txn.put('plan:'+plan.id,plan);
   return {kind:'claimed'};
  });
 }
 async evaluationState(planId){
  return this.storage.transaction(async txn=>{
   const active=await txn.get('active'), own=await txn.get('plan:'+planId);
   if(own?.run_id)return {kind:'existing',run_id:own.run_id};
   if(active===planId&&own?.grant?.kind==='step10-evaluation')return {kind:'pending'};
   if(!active)return own?{kind:'orphaned'}:{kind:'available'};
   const other=await txn.get('plan:'+active);
   return {kind:'busy',run_id:other?.run_id};
  });
 }
 async claimEvaluation(plan){
  return this.storage.transaction(async txn=>{
   const key='plan:'+plan.id;
   const saved=await txn.get(key), active=await txn.get('active');
   if(plan.grant?.kind!=='step10-evaluation')return {kind:'mismatch'};
   if(saved){
    if(JSON.stringify(saved.grant)!==JSON.stringify(plan.grant))return {kind:'mismatch'};
    if(saved.run_id)return {kind:'existing',run_id:saved.run_id};
    if(active!==plan.id)return {kind:'mismatch'};
    if((saved.attempts??1)>=2||Date.now()-(saved.attempted_at??0)<120000)return {kind:'pending'};
    await txn.put(key,{...saved,attempts:2,attempted_at:Date.now()});
    return {kind:'replay'};
   }
   if(active)return {kind:'busy'};
   await txn.put('active',plan.id);
   await txn.put(key,{...plan,attempts:1,attempted_at:Date.now()});
   return {kind:'claimed'};
  });
 }
 async record(planId,runId){
  await this.storage.transaction(async txn=>{
   const plan=await txn.get('plan:'+planId);
   if(!plan||plan.grant?.kind==='general-coordinator-v1'||await txn.get('active')!==planId||plan.run_id&&plan.run_id!==runId)
    throw Error('GPU policy denied');
   await txn.put('plan:'+planId,{...plan,run_id:runId});
   await txn.put('run:'+runId,planId);
  });
 }
 async lookup(runId){
  const key=await this.storage.get('run:'+runId);
  return key?await this.storage.get('plan:'+key):null;
 }
 async finish(planId,runId){
  await this.storage.transaction(async txn=>{
   const plan=await txn.get('plan:'+planId);
   if(plan?.grant?.kind!=='general-coordinator-v1'&&plan?.run_id===runId&&await txn.get('active')===planId)await txn.delete('active');
  });
 }
}
