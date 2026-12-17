// A reviewed Git commit is the unit of authorization. No caller-supplied code,
// identity, arbitrary job settings or provider endpoints cross this interface.
import {digestHex} from './file-admission.mjs';
import {reviewFileRequest} from './file-review-tool.mjs';
import {githubReadHeaders,jsonBounded} from './github-source.mjs';
import {freeEditionEnrollment} from './general-native-runtime.mjs';
import {reviewedSettings,exactReviewedSettings} from './reviewed-gpu-workload-contract.mjs';
import {A10_RUNNER} from './general-native-a10-contract.mjs';

const repo='ahmednabeelshah/vincent-ai';
const workflow='.github/workflows/vincent-reviewed-research.yml';
const workflowHash='ce16d5553728f2f58fd53a00cf823d0e390f3f5fb92ec4cd2b9a1114b90692cb';
const id=x=>Number.isSafeInteger(x)&&x>0;
const sha=x=>digestHex('SHA-256',x);
const exact=(x,k)=>x&&typeof x==='object'&&!Array.isArray(x)&&Object.keys(x).sort().join('|')===k.slice().sort().join('|');
const terminal=new Set(['TERMINATED','INTERNAL_ERROR','SKIPPED']);
const clock=()=>Math.floor(Date.now()/1000);
const inventory=(runs=[])=>({account:'secondary',project:'vincent',complete:true,observed_at:clock(),
  unresolved_submission:false,unresolved_cancellation:false,runs});
export const researchPolicy=env=>env.VINCENT_GENERAL_EXECUTION_ENABLED==='true'&&
  env.VINCENT_GENERAL_REVIEWED_GPU_ENABLED==='true'&&env.VINCENT_GENERAL_SOURCE_AUTHORIZATION_MODE==='single-owner-v1'&&
  env.VINCENT_GENERAL_AUTHORIZATION_MODE==='owner-standing-v1'&&!!freeEditionEnrollment(env);
export const researchContract={workload_id:'research-v1',workspace:'secondary',accelerator:'GPU_1xA10',
  timeout_seconds:0,task_timeout_seconds:0,paid_compute:false,automatic_registration:true,
  parameters:['action','commit','path','ci_run','digest'],actions:['prepare','submit','prepare_retry','submit_retry','prepare_new','submit_new'],
  optional_parameter:'prior_run_id',request_id:'first 32 hex of review_file digest with dependencies=[]',
  source:'owner push to research/** with Vincent-Review trailer and successful pinned workflow'};
// Compatibility with older host schemas that reject zero. This is an envelope
// alias only; the actual provider job/task settings remain strictly zero.
export function normalizeResearchEnvelope(a){
  return a?.workload_id==='research-v1'&&a.timeout_seconds===600?{...a,timeout_seconds:0}:a;
}
export function validRequest(a,ids){
  const p=a?.parameters;
  return exact(a,['request_id','workload_id','timeout_seconds','parameters'])&&
    a.workload_id==='research-v1'&&a.timeout_seconds===0&&
    exact(p,[...researchContract.parameters,...(Object.hasOwn(p??{},'prior_run_id')?['prior_run_id']:[])])&&
    (!Object.hasOwn(p,'prior_run_id')||id(p.prior_run_id)&&ids.includes(p.prior_run_id))&&
    researchContract.actions.includes(p.action)&&
    (!/_(retry|new)$/.test(p.action)||id(p.prior_run_id))&&typeof p.commit==='string'&&/^[a-f0-9]{40}$/.test(p.commit)&&
    typeof p.path==='string'&&p.path.length<=240&&p.path.endsWith('.py')&&p.path.includes('/')&&
    p.path.split('/').every(x=>/^[A-Za-z0-9_][A-Za-z0-9_.-]*$/.test(x))&&
    id(p.ci_run)&&typeof p.digest==='string'&&/^[a-f0-9]{64}$/.test(p.digest)&&a.request_id===p.digest.slice(0,32);
}
export async function reviewedProfile(env,p,fetcher=fetch,review=reviewFileRequest){
  const b=await review(env,{commit:p.commit,path:p.path,dependencies:[]});
  const entry=b.files[0];
  if(b.files.length!==1||entry.repository!==repo||entry.path!==p.path||entry.commit!==p.commit||
     entry.kind!=='python'||b.digest!==p.digest||await sha(JSON.stringify(b.files))!==p.digest)throw Error('source');
  const get=async route=>jsonBounded(await fetcher('https://api.github.com/repos/'+repo+'/'+route,{
    headers:githubReadHeaders(env.VINCENT_GITHUB_READ_TOKEN),redirect:'error',signal:AbortSignal.timeout(8000)}));
  const ci=await get('actions/runs/'+p.ci_run);
  if(ci.id!==p.ci_run||ci.path!==workflow||ci.event!=='push'||ci.repository?.full_name!==repo||
     ci.head_repository?.full_name!==repo||ci.head_sha!==p.commit||!ci.head_branch?.startsWith('research/')||
     ci.actor?.id!==264768073||ci.actor?.login!=='ahmednabeelshah'||ci.conclusion!=='success'||
     ci.status!=='completed'||ci.head_commit?.id!==p.commit)throw Error('CI');
  const lines=ci.head_commit.message.split('\n').filter(x=>x.startsWith('Vincent-Review:'));
  if(lines.length!==1||lines[0]!=='Vincent-Review: '+p.path+' '+entry.sha256)throw Error('review');
  const wf=await get('contents/'+workflow+'?ref='+p.commit);
  if(wf.type!=='file'||wf.path!==workflow||wf.encoding!=='base64'||
     await sha(Uint8Array.from(atob(wf.content),c=>c.charCodeAt(0)))!==workflowHash)throw Error('workflow');
  return Object.freeze({commit:p.commit,source_sha256:entry.sha256,notebook_path:p.path.slice(0,-3),
    accelerator:'GPU_1xA10',timeout_seconds:0,review_digest:b.digest});
}
// Databricks can omit zero-valued protobuf fields. Never coerce nulls or strings.
export function verifyJob(j,p){
  if(!id(j?.job_id)||j.run_as_user_name!==A10_RUNNER||j.has_more||j.next_page_token)return false;
  const s=structuredClone(j.settings),t=s?.tasks?.[0];
  if(!t||s.tasks.length!==1)return false;
  for(const o of [s,t])if(!Object.hasOwn(o,'timeout_seconds'))o.timeout_seconds=0;
  return exactReviewedSettings(s,p);
}
// A user-canceled attempt with zero execution is historical evidence, not
// a current quota measurement. Only the same free workspace and A10 may be
// requested. No retry loop, workspace switch or paid allocation is permitted.
export function priorEvidence(r,history,job){
  const task=r.tasks?.[0],latest=history?.[0];
  const messages=[r.state?.state_message,task?.state?.state_message].join(' ');
  const quota=/quota|resource.limit|billing|credit.exhaust/i.test(messages);
  const userCanceled=r.state?.result_state==='CANCELED'&&task?.state?.result_state==='CANCELED'&&
    /cancel(?:ed|led) by|user request/i.test(messages);
  const zero=r.execution_duration===0&&task?.execution_duration===0;
  const matches=!!latest&&latest.run_id===r.run_id&&latest.job_id===r.job_id&&
    terminal.has(latest.state?.life_cycle_state)&&terminal.has(r.state?.life_cycle_state)&&
    terminal.has(task?.state?.life_cycle_state)&&r.tasks?.length===1;
  // Jobs get-run can omit compute. Match the exact saved job and task, and
  // reject any conflicting runtime accelerator or notebook identity.
  const saved=job?.settings?.tasks?.[0];
  const jobMatches=!!saved&&id(job.job_id)&&job.job_id===r.job_id&&job.settings.tasks.length===1&&
    !job.has_more&&!job.next_page_token&&saved.task_key===task?.task_key&&
    typeof saved.notebook_task?.notebook_path==='string'&&
    saved.notebook_task.notebook_path.replace(/^\/Workspace\//,'/')===task?.notebook_task?.notebook_path?.replace(/^\/Workspace\//,'/');
  const a10=jobMatches&&saved.compute?.hardware_accelerator==='GPU_1xA10'&&
    (task?.compute?.hardware_accelerator===undefined||task.compute.hardware_accelerator==='GPU_1xA10');
  const ok=matches&&zero&&userCanceled&&a10&&!/billing|credit.exhaust/i.test(messages);
  return {ok,job_id:r.job_id,latest_matches:matches,visible_count:history?.length??0,
    prior_result:r.state?.result_state,zero_execution:zero,a10,job_matches:jobMatches,canceled_by_user:userCanceled,
    historical_quota_signal:quota,historical_gpu_quota_denied:/gpu-quota-denied/i.test(messages),
    provider_capacity_verified:false};
}
// This is a distinct owner request for the same job after a terminal
// allocation refusal. The original claim remains permanently consumed.
export function quotaFailureEvidence(r,history,job){
  const prior=priorEvidence(r,history.runs,job),t=r.tasks?.[0];
  const messages=[r.state?.state_message,t?.state?.state_message].join(' ');
  const ok=prior.latest_matches&&prior.job_matches&&prior.a10&&prior.zero_execution&&
    prior.historical_gpu_quota_denied&&prior.prior_result==='FAILED'&&t?.state?.result_state==='FAILED'&&
    !/billing|credit.exhaust/i.test(messages)&&!history.has_more&&!history.next_page_token&&
    !r.has_more&&!r.next_page_token&&history.runs?.length===1&&r.run_type==='JOB_RUN'&&
    t?.notebook_task?.source==='GIT'&&t.task_key==='vincent'&&
    (!r.git_source?.git_commit||r.git_source.git_commit===job.settings.git_source?.git_commit)&&
    (!r.git_source?.git_snapshot?.used_commit||r.git_source.git_snapshot.used_commit===job.settings.git_source?.git_commit);
  return {...prior,ok,run_id:r.run_id};
}
// A fresh, authenticated owner request may resume the exact same job after a
// verified user cancellation before execution. Native quota remains authoritative.
export function ownerCancellationEvidence(r,history,job){
  const prior=priorEvidence(r,history.runs,job),t=r.tasks?.[0],rows=history.runs??[];
  const ids=rows.map(x=>x.run_id);
  const ok=prior.ok&&!history.has_more&&!history.next_page_token&&
    !r.has_more&&!r.next_page_token&&rows.length>=1&&new Set(ids).size===ids.length&&
    rows.every(x=>id(x.run_id)&&x.job_id===r.job_id&&terminal.has(x.state?.life_cycle_state)&&
      ['FAILED','CANCELED','TIMEDOUT'].includes(x.state?.result_state))&&
    r.run_type==='JOB_RUN'&&t?.notebook_task?.source==='GIT'&&t.task_key==='vincent'&&
    (!r.git_source?.git_commit||r.git_source.git_commit===job.settings.git_source?.git_commit)&&
    (!r.git_source?.git_snapshot?.used_commit||r.git_source.git_snapshot.used_commit===job.settings.git_source?.git_commit);
  return {...prior,ok,run_id:r.run_id,preceding_run_id:rows[1]?.run_id??null};
}
export async function reconcileResearch(api,journal,ids){
  if(typeof journal.reconcileCpuGroup==='function'){
   const cpu=await journal.reconcileCpuGroup();
   if(cpu?.status!=='NO_CPU_GROUP')return cpu;
  }
  const cur=await journal.current();
  if(cur.status!=='TRACKING'||!ids.includes(cur.run_id))return {status:'NO_RESEARCH_LEASE'};
  const r=await api.getRun(cur.run_id);
  if(r.run_id!==cur.run_id||!terminal.has(r.state?.life_cycle_state)||(await api.listActiveRuns()).length)
    return {status:'TRACKING',run_id:cur.run_id};
  return journal.observeTerminal({approval_id:cur.approval_id,run_id:r.run_id,now:clock(),
    inventory:inventory([{run_id:r.run_id,state:r.state.life_cycle_state}])});
}
export async function executeResearch(env,a,{api,journal,inspect,ids,enabled=researchPolicy,verify=reviewedProfile}){
  if(!enabled(env)||!validRequest(a,ids))return {status:'DENIED'};
  const p=a.parameters;
  let stage='SOURCE',job_id,run_id;
  try{
    const reviewed=await verify(env,p);
    const fresh=p.action.endsWith('_new');
    const retry=p.action.endsWith('_retry')||fresh;
    const profile=fresh?Object.freeze({...reviewed,replacement_run_id:p.prior_run_id}):reviewed;
    const settings=reviewedSettings(profile);
    // Same prior run consumes the same approval in either recovery mode.
    const original=await sha('vincent-research-v1:'+profile.source_sha256);
    const approval_sha256=retry?await sha('vincent-same-job-recovery-v1:'+original+':'+p.prior_run_id):original;
    const approval_id=approval_sha256.slice(0,32);
    stage='READINESS';
    const ready=await inspect(env,api);
    if(ready.status!=='SCOPED_EVIDENCE_VERIFIED'||!ready.runner_verified||!ready.volume_read_write_verified||
       !ready.general_executor_oauth_verified||ready.visible_active_count!==0||!ready.both_registries_idle)
      return {status:'HOLD_READINESS',evidence:ready.status,active:ready.visible_active_count,
        general:ready.general_journal_status,legacy:ready.legacy_registry_status};
    if((await journal.current()).status!=='IDLE')return {status:'HOLD_LEASE'};
    stage='PRIOR';
    const old=retry?await journal.lookupRun({run_id:p.prior_run_id}):null;
    if(retry&&(old?.status!=='TERMINAL'||old.run_id!==p.prior_run_id))
      return {status:'HOLD_ORIGINAL_RECEIPT'};
    const prior=p.prior_run_id?await api.researchPrior(p.prior_run_id,retry):null;
    if(p.prior_run_id&&prior?.ok!==true)return {status:'HOLD_PRIOR',prior};
    if(retry){
      // Verify that the latest run was either the original reviewed claim or
      // its exact journaled recovery from the preceding provider run.
      let predecessor=prior.preceding_run_id;
      if(fresh){
        // Read the exact old job, never accept a caller-supplied job identity.
        const baseName=reviewedSettings(reviewed).name;
        const oldName=prior.job_name;
        const suffix=typeof oldName==='string'&&oldName.startsWith(baseName+'-R')?oldName.slice(baseName.length+2):null;
        const previousReplacement=suffix!==null&&/^[1-9][0-9]{0,15}$/.test(suffix)?Number(suffix):null;
        if(oldName!==baseName&&!id(previousReplacement))return {status:'HOLD_JOB_IDENTITY'};
        const oldProfile=previousReplacement?{...reviewed,replacement_run_id:previousReplacement}:reviewed;
        const previousJob=await api.findResearch(reviewedSettings(oldProfile).name);
        if(!previousJob||previousJob.job_id!==prior.job_id||!verifyJob(previousJob,oldProfile))return {status:'HOLD_JOB_IDENTITY'};
        predecessor=predecessor??previousReplacement;
      }
      const previousApproval=predecessor?await sha('vincent-same-job-recovery-v1:'+original+':'+predecessor):original;
      if(old.approval_id!==previousApproval.slice(0,32))return {status:'HOLD_ORIGINAL_RECEIPT'};
    }
    stage='LOOKUP';
    let job=await api.findResearch(settings.name);
    if(job&&!verifyJob(job,profile))return {status:'HOLD_SETTINGS'};
    if(retry&&!fresh&&(!job||prior.run_id!==p.prior_run_id||job.job_id!==prior.job_id))return {status:'HOLD_JOB_IDENTITY'};
    if(fresh&&(job||prior.run_id!==p.prior_run_id))return {status:'HOLD_NEW_JOB_EXISTS'};
    if(!retry&&job&&!await api.researchUnused(job.job_id))return {status:'HOLD_HISTORY'};
    const info={prior,commit:p.commit,digest:p.digest,accelerator:profile.accelerator,paid_compute:false,
      job_timeout_seconds:0,task_timeout_seconds:0,...(fresh?{fresh_job:true,retired_job_id:prior.job_id}: {})};
    if(p.action==='prepare'||p.action==='prepare_retry'||p.action==='prepare_new')return {status:'READY',...info,existing_job_id:job?.job_id??null,compute_submitted:false};
    if((await api.listActiveRuns()).length)return {status:'HOLD_ACTIVE_RUN'};
    stage='RESERVE';
    const claim=await journal.reserve({approval:{approval_id,approval_sha256,verified:true,expires:clock()+300},
      now:clock(),inventory:inventory(),research:true});
    if(claim.status!=='RESERVED')return {status:'HOLD_RESERVATION',reason:claim.status};
    stage='CREATE';
    if(!job&&(!retry||fresh))job_id=await api.createResearch(profile);
    else job_id=job.job_id;
    stage='READBACK';
    job=await api.findResearch(settings.name);
    if(!id(job_id)||job?.job_id!==job_id||!verifyJob(job,profile)||(fresh&&job_id===prior.job_id))
      return {status:'HOLD_READBACK',job_id,keys:Object.keys(job?.settings??{}),task_keys:Object.keys(job?.settings?.tasks?.[0]??{}),
        runner_matches:job?.run_as_user_name===A10_RUNNER};
    if(((!retry||fresh)&&!await api.researchUnused(job_id))||
       (p.prior_run_id&&(await api.researchPrior(p.prior_run_id,retry))?.ok!==true)||
       (await api.listActiveRuns()).length||!enabled(env))return {status:'HOLD_HISTORY',job_id};
    stage='MARK';
    if((await journal.markSubmissionUncertain({approval_id,now:clock()})).status!=='RECONCILE_SUBMISSION')
      return {status:'HOLD_RECONCILE',job_id};
    stage='SUBMISSION';
    run_id=await api.startResearch(job_id,profile,approval_sha256,retry?p.prior_run_id:null);
    if(!id(run_id)||run_id===p.prior_run_id)throw Error('receipt');
    stage='REGISTRATION';
    const record=await journal.registerObservedRun({approval_id,approval_sha256,run_id});
    if(record.status!=='TRACKING')throw Error('journal');
    stage='MONITOR';
    const run=await api.getRun(run_id);
    if(run.run_id!==run_id||run.job_id!==job_id||run.tasks?.length!==1||
       run.tasks[0].task_key!=='vincent'||run.tasks[0].notebook_task?.notebook_path!==profile.notebook_path||
       (run.git_source?.git_commit&&run.git_source.git_commit!==p.commit))throw Error('identity');
    return {status:'SUBMITTED',...info,job_id,run_id,registered:true,settings_verified:true,
      task_run_id:run.tasks[0].run_id,state:run.state?.life_cycle_state};
  }catch(e){
    return {status:'HOLD_'+stage,job_id,run_id,http_status:e.httpStatus??null,
      reason:['CI','review','source','workflow'].includes(e.message)?e.message:undefined};
  }
}
