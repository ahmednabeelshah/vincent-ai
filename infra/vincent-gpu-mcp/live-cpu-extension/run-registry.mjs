// One administrator-bound Durable Object per Databricks workspace.
export class VincentRunRegistry {
 constructor(state){this.storage=state.storage;}
 async coordinationStatus(){return this.storage.transaction(async txn=>{const active=await txn.get('active');if(!active)return {status:'IDLE'};const plan=await txn.get('plan:'+active);if(!plan)return {status:'HOLD_CORRUPT'};return {status:plan.run_id?'TRACKING':'PENDING',run_id:plan.run_id??null};});}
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
   if(!plan||await txn.get('active')!==planId||plan.run_id&&plan.run_id!==runId)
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
   if(plan?.run_id===runId&&await txn.get('active')===planId)await txn.delete('active');
  });
 }
}
