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
  this.monitor=researchMonitor(ctx.storage,this.journal,id=>api().getRun(id),id=>
    reconcileResearch(api(),makeCoordinatedJournal(this.journal,env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary')),[id]));
 }
 readStandalone(){return standaloneStore(this.notebookStorage).read();}
 stepStandalone(message){return standaloneStore(this.notebookStorage).step(message);}
 async alarm(){await this.monitor.tick();}
 armResearch(id){return this.monitor.arm(id);}
 researchStatus(id){return this.monitor.status(id);}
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
