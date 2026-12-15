import {createSavedJobLauncher} from './saved-job-launcher.mjs';
import {createTrustedReadiness} from './trusted-readiness.mjs';

const HEX=/^[a-f0-9]{64}$/;
const COMMIT=/^[a-f0-9]{40}$/;
const ID=/^[a-f0-9]{32}$/;
const safeId=x=>Number.isSafeInteger(x)&&x>0;
const exact=(x,keys)=>!!x&&typeof x==='object'&&!Array.isArray(x)&&Object.keys(x).sort().join(',')===keys.slice().sort().join(',');
const deny=()=>{throw Error('Workload is not in the reviewed registry');};
const fields=['workloadId','workloadClass','account','workspace','volume','jobId','runner','repository','commit','path','dependencies','settingsSha','bundleDigest','platform','operation','maxTimeoutSeconds','minFreeBytes','artifactBytes','checkpointDigest','paidCompute','currency','maxCostMicros','cancelAllowed'];

export function validateWorkloadRegistration(r) {
 if(!exact(r,fields)||! /^[a-z0-9][a-z0-9_-]{0,63}$/.test(r.workloadId)||
   !['gpu_preflight','model_training'].includes(r.workloadClass)||r.account!=='secondary'||
   typeof r.workspace!=='string'||!r.workspace||!r.volume?.startsWith('/Volumes/')||
   !safeId(r.jobId)||typeof r.runner!=='string'||!r.runner||
   !/^[A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+$/.test(r.repository)||!COMMIT.test(r.commit)||
   typeof r.path!=='string'||!r.path.startsWith('notebooks/')||!Array.isArray(r.dependencies)||r.dependencies.length>31||
   !HEX.test(r.settingsSha)||!HEX.test(r.bundleDigest)||!['a10g','rtx6000'].includes(r.platform)||
   !['validate','train','resume'].includes(r.operation)||!Number.isSafeInteger(r.maxTimeoutSeconds)||
   !Number.isSafeInteger(r.minFreeBytes)||r.minFreeBytes<1||!Number.isSafeInteger(r.artifactBytes)||r.artifactBytes<0||
   typeof r.paidCompute!=='boolean'||!/^[A-Z]{3}$/.test(r.currency??'')||
   !Number.isSafeInteger(r.maxCostMicros)||r.maxCostMicros<0||typeof r.cancelAllowed!=='boolean')deny();
 if(r.workloadClass==='gpu_preflight') {
  if(r.operation!=='validate'||r.maxTimeoutSeconds>600||r.artifactBytes!==0||r.minFreeBytes>1048576||
    r.checkpointDigest!==null)deny();
 } else if(r.operation==='validate'||r.maxTimeoutSeconds>14400||r.artifactBytes<1||
   r.minFreeBytes<r.artifactBytes||!HEX.test(r.checkpointDigest??''))deny();
 if(!r.paidCompute&&r.maxCostMicros!==0)deny();
 if(r.paidCompute&&r.maxCostMicros<=0)deny();
 for(const d of r.dependencies) {
  if(!exact(d,['repository','commit','path'])||d.repository!==r.repository||d.commit!==r.commit||
    typeof d.path!=='string'||!d.path||d.path.startsWith('/')||d.path.split('/').includes('..'))deny();
 }
 return Object.freeze({...r,dependencies:Object.freeze(r.dependencies.map(Object.freeze))});
}

/**
 * The only user-selectable value is workloadId. Source, job, settings digest,
 * timeout ceiling, data footprint, spend cap and checkpoint are server-registered.
 * The adapter keeps preflight and model-training requirements distinct.
 */
export function createRegisteredWorkloadExecutor({
 registrations,provider,api,journal,verifyExecuteScope,readBundle,clock=()=>Math.floor(Date.now()/1000)
}) {
 if(!Array.isArray(registrations)||registrations.length<1||registrations.length>32||
   typeof readBundle!=='function')throw Error('Reviewed workload registry required');
 const rows=registrations.map(validateWorkloadRegistration);
 const ids=new Set(rows.map(x=>x.workloadId));
 if(ids.size!==rows.length)throw Error('Duplicate workload registration');
 const bundles=new Map();
 const approvals=[];
 const policy={repositories:{},approvals,registrations:rows};
 for(const r of rows) {
  policy.repositories[r.repository]??=[];
  for(const sourcePath of [r.path,...r.dependencies.map(d=>d.path)]) {
   const root=sourcePath.split('/').slice(0,-1).join('/');
   if(!policy.repositories[r.repository].includes(root))policy.repositories[r.repository].push(root);
  }
  approvals.push({digest:r.bundleDigest,platform:r.platform,operation:r.operation,maxSeconds:r.maxTimeoutSeconds,
   paidCompute:r.paidCompute,currency:r.currency,maxCostMicros:r.maxCostMicros,
   checkpointDigest:r.checkpointDigest??undefined});
 }
 const inspect=createTrustedReadiness({provider,clock});
 const launcher=createSavedJobLauncher({
  policy,inspectReadiness:async(registration,request)=>{
   const evidence=await inspect(registration,request);
   if(registration.workloadClass==='gpu_preflight'&&
     (evidence.storageVerified!==true||evidence.storageCapacitySource!=='bounded-probe'||
      evidence.availableBytes<registration.minFreeBytes||evidence.artifactBytes!==0))
    throw Error('Preflight storage evidence insufficient');
   if(registration.workloadClass==='model_training'&&
     (evidence.storageCapacitySource!=='provider-quota'||
      evidence.availableBytes<registration.minFreeBytes||
      evidence.checkpointDigest!==registration.checkpointDigest))
    throw Error('Training storage or checkpoint evidence insufficient');
   return evidence;
  },
  api,journal,verifyExecuteScope,clock
 });
 async function bundleFor(r) {
  let b=bundles.get(r.workloadId);
  if(!b) {
   b=await readBundle(r);
   if(b?.digest!==r.bundleDigest||b.files?.[0]?.repository!==r.repository||
     b.files?.[0]?.commit!==r.commit||b.files?.[0]?.path!==r.path)deny();
   bundles.set(r.workloadId,b);
  }
  return b;
 }
 return Object.freeze({
  listWorkloads() {return rows.map(r=>({workload_id:r.workloadId,workload_class:r.workloadClass,
   operation:r.operation,platform:r.platform,job_id:r.jobId,commit:r.commit,
   notebook_path:r.path,max_timeout_seconds:r.maxTimeoutSeconds,min_free_bytes:r.minFreeBytes,
   artifact_bytes:r.artifactBytes,checkpoint_required:r.workloadClass==='model_training'}));},
  async submit({workloadId,requestId,timeoutSeconds},authorization) {
   if(typeof workloadId!=='string'||!ID.test(requestId??'')||!Number.isSafeInteger(timeoutSeconds))deny();
   const r=rows.find(x=>x.workloadId===workloadId);if(!r||timeoutSeconds!==r.maxTimeoutSeconds)deny();
   if(r.workloadClass==='gpu_preflight'&&timeoutSeconds>600)deny();
   const bundle=await bundleFor(r);
   return launcher.submit({bundle,request:{id:requestId,operation:r.operation,platform:r.platform,timeoutSeconds},registration:r},authorization);
  },
  async status({workloadId,runId},authorization) {
   const r=rows.find(x=>x.workloadId===workloadId);if(!r||!safeId(runId))deny();
   return launcher.status(runId,r,authorization);
  },
  async cancel({workloadId,runId},authorization) {
   const r=rows.find(x=>x.workloadId===workloadId);if(!r||!safeId(runId))deny();
   return launcher.cancel(runId,r,authorization);
  }
 });
}
