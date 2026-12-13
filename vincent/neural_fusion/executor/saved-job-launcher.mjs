import {admitBundle,digestHex} from './file-admission.mjs';

const hex = /^[a-f0-9]{64}$/;
const requestId = /^[a-f0-9]{32}$/;
const id = value=>Number.isSafeInteger(value)&&value>0;
const terminal = new Set(['TERMINATED','SKIPPED','INTERNAL_ERROR']);
const gpu = Object.freeze({a10g:'GPU_1xA10',rtx6000:'GPU_1xRTX6000'});
const deny = () => {throw Error('Saved job outside reviewed standing registration');};
const ordered = value => Array.isArray(value)?value.map(ordered):value&&typeof value==='object'
  ?Object.fromEntries(Object.keys(value).sort().map(key=>[key,ordered(value[key])])):value;
export const settingsDigest = settings => digestHex('SHA-256',JSON.stringify(ordered(settings)));

export async function validateSavedJob(job, registration, admission) {
  const s=job?.settings, t=s?.tasks?.[0], entry=admission.entry;
  const notebook=t?.notebook_task, script=t?.spark_python_task;
  if(!id(registration?.jobId)||job?.job_id!==registration.jobId||!s||
    job.run_as_user_name!==registration.runner||
    s.git_source?.git_url!=='https://github.com/'+entry.repository||
    s.git_source?.git_commit!==entry.commit||s.git_source.git_branch!==undefined||s.git_source.git_tag!==undefined||
    s.tasks?.length!==1||t.task_key!=='vincent'||
    s.max_concurrent_runs!==1||s.queue?.enabled!==false||
    s.schedule||s.trigger||s.continuous||
    !t.environment_key||s.environments?.length!==1||s.environments[0].environment_key!==t.environment_key||
    t.existing_cluster_id||t.new_cluster||t.job_cluster_key||s.job_clusters?.length||
    s.timeout_seconds!==admission.timeoutSeconds||t.timeout_seconds!==admission.timeoutSeconds||
    t.max_retries!==0||t.retry_on_timeout!==false||
    (admission.platform==='cpu'?t.compute!==undefined:t.compute?.hardware_accelerator!==gpu[admission.platform])||
    !((entry.kind==='notebook'&&notebook?.source==='GIT'&&notebook.notebook_path===entry.path&&!script)||
      (entry.kind==='python'&&script?.source==='GIT'&&script.python_file===entry.path&&!notebook))||
    !hex.test(registration.settingsSha??'')||await settingsDigest(s)!==registration.settingsSha)deny();
  return job;
}

export function createSavedJobLauncher({policy,inspectReadiness,api,journal,verifyExecuteScope,clock=()=>Math.floor(Date.now()/1000)}) {
  async function owner(auth) {
    if(!await verifyExecuteScope(auth))deny();
  }
  async function verifiedRun(runId, registration) {
    if(!id(runId)||!id(registration?.jobId))deny();
    const record=await journal.lookupRun({run_id:runId});
    if(record.run_id!==runId||!requestId.test(record.approval_id??''))deny();
    const run=await api.getRun(runId);
    if(run.run_id!==runId||run.job_id!==registration.jobId||run.run_as_user_name!==registration.runner||
      run.git_source?.git_commit!==registration.commit||run.git_source?.git_url!=='https://github.com/'+registration.repository)
      deny();
    return {record,run};
  }
  return Object.freeze({
    async submit({bundle,request,registration},auth) {
      await owner(auth);
      if(!requestId.test(request.id??'')||registration.bundleDigest!==bundle.digest||
        registration.repository!==bundle.files[0].repository||registration.commit!==bundle.files[0].commit||
        !policy.registrations?.includes(registration))deny();
      const readiness=await inspectReadiness(registration,request);
      const now=clock();
      if(!Number.isSafeInteger(readiness.observedAt)||readiness.observedAt>now||now-readiness.observedAt>120)deny();
      const admission=await admitBundle({policy,bundle,request,readiness,ownerAuthorized:true});
      await validateSavedJob(await api.getJob(registration.jobId),registration,admission);
      const approval_sha256=await digestHex('SHA-256',JSON.stringify([bundle.digest,registration.settingsSha,request,registration.jobId]));
      const claim={approval_id:request.id,approval_sha256,expires:now+admission.timeoutSeconds+120,verified:true};
      const lease=await journal.reserve({approval:claim,inventory:readiness.inventory,now});
      if(lease.status!=='RESERVED')return {status:lease.status};
      const sent=await journal.markSubmissionUncertain({approval_id:request.id,now:clock()});
      if(sent.status!=='RECONCILE_SUBMISSION')return {status:'HOLD'};
      try {
        const run=await api.runNow({job_id:registration.jobId,idempotency_token:approval_sha256});
        if(!id(run?.run_id))return {status:'RECONCILE_SUBMISSION'};
        const receipt=await journal.registerObservedRun({approval_id:request.id,approval_sha256,run_id:run.run_id});
        return receipt.status==='TRACKING'?{status:'SUBMITTED',run_id:run.run_id}:{status:'RECONCILE_SUBMISSION'};
      } catch {
        return {status:'RECONCILE_SUBMISSION'};
      }
    },
    async status(runId,registration,auth) {
      await owner(auth);
      if(!policy.registrations?.includes(registration))deny();
      const {run}=await verifiedRun(runId,registration);
      return {run_id:runId,life_cycle_state:run.state?.life_cycle_state,result_state:run.state?.result_state??null};
    },
    async cancel(runId,registration,auth) {
      await owner(auth);
      if(!policy.registrations?.includes(registration)||registration.cancelAllowed!==true)deny();
      const {record,run}=await verifiedRun(runId,registration);
      if(terminal.has(run.state?.life_cycle_state))return {status:'ALREADY_TERMINAL'};
      const change=await journal.markCancellationUncertain({approval_id:record.approval_id,run_id:runId});
      if(change.status!=='RECONCILE_CANCELLATION')return {status:'HOLD'};
      try { await api.cancelRun(runId); } catch { /* Terminal status must be reconciled either way. */ }
      return {status:'RECONCILE_CANCELLATION'};
    }
  });
}
