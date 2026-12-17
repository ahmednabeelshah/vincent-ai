import {makeCpuGroupJournal} from './cpu-group-journal.mjs';
import {pollCpuGroup} from './cpu-group-runtime.mjs';
import {standaloneStore} from './standalone.mjs';
import {researchMonitor} from './research-monitor.mjs';
import {makeGeneralDatabricksTransport} from './general-databricks-transport.mjs';
import {makeCoordinatedJournal} from './general-coordination.mjs';
import {reconcileResearch} from './research-runtime.mjs';
import {transition} from './interactive-notebook-bridge.mjs';
import {nextReport} from './interactive-notebook-monitor.mjs';
// Cloudflare runtime adapter. Not exposed through any HTTP or MCP route.
// A single named object must be shared by every Vincent GPU launch path.
// No production binding or migration is applied by this commit.
import {DurableObject} from 'cloudflare:workers';
import {makeJournal} from './general-lifecycle-journal.mjs';
export class VincentGpuJournal extends DurableObject {
 constructor(ctx,env){super(ctx,env);this.journal=makeJournal(ctx.storage);this.notebookStorage=ctx.storage;
  const api=()=>makeGeneralDatabricksTransport(env);
  this.cpuGroup=makeCpuGroupJournal(ctx.storage);this.cpuApi=api;
  this.cpuShared=env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary');
  this.monitor=researchMonitor(ctx.storage,this.journal,id=>api().getRun(id),id=>
    reconcileResearch(api(),makeCoordinatedJournal(this.journal,env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary')),[id]));
 }
 readStandalone(){return standaloneStore(this.notebookStorage).read();}
 stepStandalone(message){return standaloneStore(this.notebookStorage).step(message);}
 async alarm(){
  const v=await this.cpuGroup.view();
  if(v.status==='CPU_GROUP'){await this.reconcileCpuGroup(false);return;}
  if(v.status==='NO_CPU_GROUP')await this.monitor.tick();
 }
 async scheduleCpu(delay=10000){
  const t=Date.now()+delay,old=await this.notebookStorage.getAlarm();
  if(old===null||old>t)await this.notebookStorage.setAlarm(t);
  return (await this.notebookStorage.getAlarm())!==null;
 }
 async cpuArm(id){
  const r=await this.cpuGroup.status(id);
  if(!r||r.reconciled)return false;return this.scheduleCpu();
 }
 async armResearch(id){
  const r=await this.cpuGroup.status(id);return r?this.cpuArm(id):this.monitor.arm(id);
 }
 async researchStatus(id){
  const r=await this.cpuGroup.status(id);
  return r?{...r,next_check_ms:r.reconciled?null:await this.notebookStorage.getAlarm()}:this.monitor.status(id);
 }
 cpuView(){return this.cpuGroup.view();}
 cpuPlan(x){return this.cpuGroup.plan(x);}
 cpuBegin(x){return this.cpuGroup.begin(x);}
 cpuJoin(x){return this.cpuGroup.join(x);}
 cpuPermit(x){return this.cpuGroup.permit(x);}
 cpuMark(x){return this.cpuGroup.mark(x);}
 cpuRecord(x){return this.cpuGroup.record(x);}
 cpuVerify(x){return this.cpuGroup.verify(x);}
 async reconcileCpuGroup(force=true){
  const view=await this.cpuGroup.view();
  if(view.status!=='CPU_GROUP')return view;
  try{
   const r=await pollCpuGroup({group:this.cpuGroup,shared:this.cpuShared,api:this.cpuApi(),force});
   if(r.needs_alarm||r.status==='HOLD_DRAIN')await this.scheduleCpu(300000);
   return r;
  }catch{return {status:'HOLD_CPU_GROUP_RECONCILE'};}
 }
 async readNotebookReport(){return (await this.notebookStorage.get('interactive-notebook-status-v1'))??null;}
 async writeNotebookReport(x){return this.notebookStorage.transaction(async tx=>{const old=await tx.get('interactive-notebook-status-v1');const result=nextReport(old,x,Date.now());if(result.status===200&&!result.duplicate)await tx.put('interactive-notebook-status-v1',result.record);return {status:result.status};});}
 async readBridgeRecord(){return (await this.notebookStorage.get('interactive-bridge-v1'))??null;}
 async stepBridge(m){return this.notebookStorage.transaction(async tx=>{const old=await tx.get('interactive-bridge-v1');const r=transition(old,m,Date.now());if(r.record)await tx.put('interactive-bridge-v1',r.record);return {status:r.status,reply:r.reply};});}
 researchIds(){return this.journal.researchIds();}
 current(){return this.journal.current();}
 lookupRun(x){return this.journal.lookupRun(x);}
 reserve(x){return this.journal.reserve(x);}
 markSubmissionUncertain(x){return this.journal.markSubmissionUncertain(x);}
 claimUncertainRecovery(x){return this.journal.claimUncertainRecovery(x);}
 async registerObservedRun(x){
  const receipt=await this.journal.registerObservedRun(x);
  if(receipt.status==='TRACKING'&&(await this.journal.researchIds()).includes(x.run_id))
   try{await this.monitor.arm(x.run_id);}catch{return {...receipt,monitoring:false};}
  return receipt;
 }
 markCancellationUncertain(x){return this.journal.markCancellationUncertain(x);}
 observeTerminal(x){return this.journal.observeTerminal(x);}
 confirmTerminal(x){return this.journal.confirmTerminal(x);}
 abandonUnsubmitted(x){return this.journal.abandonUnsubmitted(x);}
}
export function sharedJournal(env){
 if(!env.VINCENT_GPU_JOURNAL||typeof env.VINCENT_GPU_JOURNAL.getByName!=='function')throw Error('Shared coordinator missing');
 return env.VINCENT_GPU_JOURNAL.getByName('vincent-secondary-gpu');
}
