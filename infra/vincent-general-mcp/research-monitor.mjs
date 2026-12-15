// The existing secondary journal owns one alarm, scoped to its current
// research lease. This module receives only read and reconciliation functions.
const key='research-monitor-v1';
const terminal=new Set(['TERMINATED','SKIPPED','INTERNAL_ERROR']);
const states=new Set([...terminal,'RUNNING','PENDING','QUEUED','BLOCKED','TERMINATING','WAITING_FOR_RETRY']);
export function researchMonitor(storage,journal,read,close,now=Date.now){
 async function eligible(id){
  if(!Number.isSafeInteger(id)||id<1)return false;
  const c=await journal.current();
  return c?.status==='TRACKING'&&c.run_id===id&&(await journal.researchIds()).includes(id);
 }
 return {
  async status(id){
   const m=await storage.get(key);
   if(!m||m.run_id!==id)return null;
   return {...m,next_check_ms:await storage.getAlarm()};
  },
  async arm(id){
   if(!await eligible(id))return false;
   const scheduled=await storage.getAlarm();
   const needsAlarm=await storage.transaction(async tx=>{
    const old=await tx.get(key);
    if(old?.run_id!==id)await tx.put(key,{run_id:id,checks:0,failures:0});
    return old?.run_id!==id||scheduled===null;
   });
   if(needsAlarm)await storage.setAlarm(now()+10000);
   return (await storage.getAlarm())!==null;
  },
  async tick(){
   const m=await storage.get(key);
   if(!m||!await eligible(m.run_id))return;
   const id=m.run_id;
   let update,done=false;
   try{
    const r=await read(id),state=r?.state?.life_cycle_state,task=r?.tasks?.[0];
    if(r?.run_id!==id||!states.has(state)||r.tasks?.length!==1||task.task_key!=='vincent')throw Error('identity');
    update={checks:m.checks+1,failures:0,checked_ms:now(),state,
     task_state:states.has(task.state?.life_cycle_state)?task.state.life_cycle_state:'UNKNOWN'};
    if(terminal.has(state)){
     const result=await close(id);
     done=result?.status==='TERMINAL';update.reconciled=done;
    }
   }catch{update={failures:m.failures+1,last_error_ms:now()};}
   const reschedule=await storage.transaction(async tx=>{
    const latest=await tx.get(key);
    if(latest?.run_id!==id)return;
    await tx.put(key,{...latest,...update});
    // No compute mutation on errors. Stop on repeated access failures and
    // retain the lease. An authenticated reconciliation can re-arm monitoring.
    return !done&&update.failures<3;
   });
   if(reschedule)await storage.setAlarm(now()+(update.failures?600000:300000));
  }
 };
}
