// One administrator-bound Durable Object per Databricks workspace.
export class VincentRunRegistry {
 constructor(state){this.storage=state.storage;}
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
