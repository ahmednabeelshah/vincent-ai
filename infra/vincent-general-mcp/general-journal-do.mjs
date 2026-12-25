import {makeCpuGroupJournal} from './cpu-group-journal.mjs';
import {pollCpuGroup} from './cpu-group-runtime.mjs';
import {executeCPUResearch} from './cpu-research-runtime.mjs';
import {inspectReadiness} from './general-readiness-evidence.mjs';
import {nativeAutonomous,readPublic} from './native-autonomous-schedule.mjs';
import {providerQuotaDenied,telegramNotice} from './continuous-operations.mjs';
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
import {makeDurableExternalRunStore} from './run-registration.mjs';
export class VincentGpuJournal extends DurableObject {
 constructor(ctx,env){super(ctx,env);this.journal=makeJournal(ctx.storage);this.notebookStorage=ctx.storage;
  this.externalRuns=makeDurableExternalRunStore(ctx.storage);
  const api=()=>makeGeneralDatabricksTransport(env);
  this.cpuGroup=makeCpuGroupJournal(ctx.storage);this.cpuApi=api;
  this.cpuShared=env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary');
  const coordination=()=>makeCoordinatedJournal({...this.journal,registerObservedRun:x=>this.registerObservedRun(x)},env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary'));
  const nativeLookup=async(id,pending)=>{
    const r=await api().getRun(id),t=r?.tasks?.[0];
    if(r?.run_id!==id||(r.git_source?.git_commit??r.git_snapshot?.used_commit)!==pending.commit||r.tasks?.length!==1||t?.task_key!=='vincent'||!Number.isSafeInteger(t.run_id))return null;
    if(!['TERMINATED','SKIPPED','INTERNAL_ERROR'].includes(r.state?.life_cycle_state))return null;
    const registered=await this.journal.lookupRun({run_id:id});
    if(registered?.status!=='TERMINAL')return null; // existing monitor owns reconciliation
    const result=r.state?.result_state??(r.state?.life_cycle_state==='SKIPPED'?'SKIPPED':'INTERNAL_ERROR');
    let metrics={};
    if(result==='SUCCESS'){
      const output=await api().getOutput(t.run_id),raw=output?.notebook_output?.result;
      if(output?.metadata?.run_id!==t.run_id||output?.notebook_output?.truncated!==false||typeof raw!=='string'||raw.length>32768)return null;
      const doc=JSON.parse(raw),q=doc?.quality_gate?.result;
      if(q&&typeof q==='object')metrics={actual_model:q.actual_model,full_parameters:q.full_parameters,optimizer_steps:q.optimizer_steps,
       correct:q.challenge_after,tested:q.test_rows,pair_both:q.challenge_pair_after,pairs:q.challenge_pairs,
       candidate_eligible:q.candidate_eligible,checkpoint_committed:q.checkpoint_committed,parent_unchanged:q.parent_unchanged};
    }
    return {run_id:id,terminal:true,result,metrics,provider_quota_denied:providerQuotaDenied(r)};
  };
  // Optional narrowly scoped GitHub issue writer in the protected Worker only.
  // Preserve the existing read token and never expose or copy it to a public job.
  const publish=async receipt=>{
    if(typeof env.VINCENT_AUTONOMOUS_FEEDBACK_TOKEN!=='string'||!env.VINCENT_AUTONOMOUS_FEEDBACK_TOKEN)return;
    const raw=JSON.stringify(receipt),last=await ctx.storage.get('native-autonomous-feedback-v1');
    if(last===raw)return;
    const u='https://api.github.com/repos/ahmednabeelshah/vincent-ai/issues/18';
    const headers={Authorization:'Bearer '+env.VINCENT_AUTONOMOUS_FEEDBACK_TOKEN,Accept:'application/vnd.github+json','User-Agent':'vincent-native-autonomous/1','Content-Type':'application/json'};
    const get=await fetch(u,{headers,redirect:'error',signal:AbortSignal.timeout(8000)});
    if(!get.ok)return;
    const issue=await get.json();
    if(issue.title!=='Vincent native 617M — protected Databricks feedback'||!issue.body?.startsWith('<!-- vincent-native-feedback:v1 -->')||issue.state!=='open')return;
    const body='<!-- vincent-native-feedback:v1 -->\nPublic proxy evidence: #17. Protected broker numerical receipt only.\n\n'+String.fromCharCode(96).repeat(3)+'json\n'+JSON.stringify(receipt,null,2)+'\n'+String.fromCharCode(96).repeat(3);
    const put=await fetch(u,{method:'PATCH',headers,body:JSON.stringify({body}),redirect:'error',signal:AbortSignal.timeout(8000)});
    if(put.ok)await ctx.storage.put('native-autonomous-feedback-v1',raw);
  };
  this.autonomous=nativeAutonomous(ctx.storage,{processCPU:async a=>{if((await this.cpuGroup.view()).status!=='NO_CPU_GROUP')return {status:'HOLD_CPU_GROUP'};return executeCPUResearch(env,a,{api:api(),journal:coordination(),inspect:inspectReadiness});},lookup:nativeLookup,arm:id=>this.monitor.arm(id),publicRead:()=>readPublic(undefined,env.VINCENT_GITHUB_READ_TOKEN),publish});
  this.nativePolicy=env.VINCENT_AUTONOMOUS_CPU_POLICY;
  this.sendOwnerNotice=async()=>telegramNotice(ctx.storage,env,await this.autonomous.publicFeedback());
  this.monitor=researchMonitor(ctx.storage,this.journal,id=>api().getRun(id),id=>
    reconcileResearch(api(),makeCoordinatedJournal(this.journal,env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary')),[id]));
 }
 async tickAutonomous(){let result;try{result=await this.autonomous.tick(this.nativePolicy);}catch{result=await this.autonomous.reportError();}try{await this.sendOwnerNotice();}catch{/* No credential output; notification must not change execution state. */}return result;}
 nativeAutonomousPublicFeedback(){return this.autonomous.publicFeedback();}
 nativeAutonomousStatus(){return this.autonomous.status();}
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
 async researchIds(){const base=await this.journal.researchIds(),ext=await this.externalRuns.listIds();return [...new Set([...(Array.isArray(base)?base:[]),...ext])];}
 externalResearchIds(){return this.externalRuns.listIds();}
 getExternalRun(runId){return this.externalRuns.getRun(runId);}
 async registerExternalRun(runId,metadata){
  const receipt=await this.externalRuns.registerExternalRun(runId,metadata);
  if(receipt?.ok===true&&receipt.status==='REGISTERED'){
   try{await this.monitor.arm(runId);}catch{return {...receipt,monitoring:false};}
  }
  return receipt;
 }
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
