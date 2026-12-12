import {QUEUE,QUEUE_SOURCE,queueSettings,queueStatus} from './sequential-queue.mjs';
import {cpuGrant} from './cpu-acquisition.mjs';
export const JOB_ID=182888777585188,RUN_ID=874538530242099;
export const DEFERRED=Object.freeze([8,11,12,18,21,22,23,24,25,26,27,28,29,30,31,33]);
export const REMOVED=Object.freeze(["acquire_008","acquire_011","acquire_012","acquire_018","acquire_021","acquire_022","acquire_023","acquire_024","acquire_025","acquire_026","acquire_027","acquire_028","acquire_029","acquire_030","acquire_031","acquire_033"]);
const remove=new Set(REMOVED),deferred=new Set(DEFERRED.map(i=>String(i).padStart(3,'0')));
export function updatedTasks(tasks){
 const retained=tasks.filter(t=>!remove.has(t.task_key));
 return retained.map((t,i)=>{const next={...t};if(i){next.depends_on=[{task_key:retained[i-1].task_key}];next.run_if='ALL_SUCCESS';}else{delete next.depends_on;delete next.run_if;}return next;});
}
// Only a fixed early-exit guard for the deferred indices, before package install or HF metadata.
export function guardedSource(source=QUEUE_SOURCE){
 const needle='# MAGIC %pip install';
 if(!source.includes(needle))throw Error('Pinned source mismatch');
 const header=`import json as _vincent_json
from pathlib import Path as _VincentPath
dbutils.widgets.text("ITEM", "preflight")
_vincent_item = dbutils.widgets.get("ITEM")
_vincent_deferred = set(${JSON.stringify([...deferred])})
if _vincent_item in _vincent_deferred:
    _vincent_state = _VincentPath("/Volumes/workspace/default/vincent_checkpoints/neural_fusion/_sequential_v1")
    _vincent_plan = _vincent_json.loads((_vincent_state / "plan.json").read_text())
    _vincent_row = _vincent_plan["items"][int(_vincent_item)]
    _vincent_receipt = _vincent_state / (_vincent_item + ".json")
    _vincent_result = {"id":_vincent_row["id"],"repo":_vincent_row["repo"],"status":"DEFERRED_BY_OWNER","verified":False}
    if not _vincent_receipt.exists():
        _vincent_receipt.write_text(_vincent_json.dumps(_vincent_result))
    else:
        _vincent_result = _vincent_json.loads(_vincent_receipt.read_text())
    dbutils.notebook.exit(_vincent_json.dumps(_vincent_result))
# COMMAND ----------
`;
 const old='records=[json.loads((STATE/("%03d.json"%i)).read_text()) for i in range(len(ROWS))]';
 const replacement=`records=[]
    for i in range(len(ROWS)):
        p=STATE/("%03d.json"%i)
        if p.exists():
            records.append(json.loads(p.read_text()))
        elif "%03d"%i in _vincent_deferred:
            records.append({"id":ROWS[i]["id"],"repo":ROWS[i]["repo"],"status":"DEFERRED_BY_OWNER","verified":False})
        else:
            raise ValueError("Missing non-deferred receipt: "+str(i))`;
 if(!source.includes(old))throw Error('Pinned summary mismatch');
 return source.replace(needle,header+needle).replace(old,replacement);
}
export async function applyFrontierPriority({env,api,registry,clock,authorized}){
 if(!authorized||!cpuGrant(env,clock())||!registry)return {status:'DENIED'};
 let stage='identity';
 try{
  const plan=await registry.lookup(RUN_ID);
  if(plan?.grant?.kind!=='neural-queue'||plan.grant.commit!==QUEUE.commit||plan.run_id!==RUN_ID||plan.grant.workspace_path!==api.queueNotebookPath)return {status:'HOLD_IDENTITY'};
  const current=await queueStatus(api,registry,RUN_ID);
  if(current.job_id!==JOB_ID)return {status:'HOLD_IDENTITY'};
  const active=current.tasks.filter(t=>['RUNNING','PENDING','QUEUED','TERMINATING','WAITING_FOR_RETRY'].includes(t.state));
  if(active.some(t=>remove.has(t.key)))return {status:'HOLD_DEFERRED_TASK_ALREADY_ACTIVE',active:active.map(t=>t.key)};
  stage='saved_job_read';const job=await api.getQueueJob();
  if(job.job_id!==JOB_ID||job.settings?.name!==QUEUE.name||job.settings.max_concurrent_runs!==1||!Array.isArray(job.settings.tasks))throw Error('Job identity mismatch');
  const expected=queueSettings(api.queueNotebookPath).tasks;
  const desired=updatedTasks(expected);
  const byKey=new Map(job.settings.tasks.map(t=>[t.task_key,t]));
  const match=arr=>byKey.size===arr.length&&arr.every(t=>{const a=byKey.get(t.task_key);return a&&a.notebook_task?.notebook_path===t.notebook_task.notebook_path&&a.notebook_task?.base_parameters?.ITEM===t.notebook_task.base_parameters.ITEM&&JSON.stringify((a.depends_on||[]).map(d=>d.task_key))===JSON.stringify((t.depends_on||[]).map(d=>d.task_key));});
  const already=match(desired);
  if(!already&&!match(expected))return {status:'HOLD_JOB_CHANGED'};
  stage='guard_notebook';await api.installFrontierGuard(guardedSource());
  stage='saved_job_update';
  if(!already){
   // Replace the fixed job's tasks in one atomic settings reset, preserving the other saved settings.
   // Do not use the prior failing array-merge/delete combination.
   const settings={...job.settings,tasks:desired.map(t=>{
    const old=byKey.get(t.task_key);
    return {...t,...(old.environment_key?{environment_key:old.environment_key}:{}),...(old.email_notifications?{email_notifications:old.email_notifications}:{}),...(old.notification_settings?{notification_settings:old.notification_settings}:{})};
   })};
   delete settings.format;
   await api.resetQueueJob({job_id:JOB_ID,new_settings:settings});
  }
  stage='verify_job';const after=await api.getQueueJob();
  if(after.job_id!==JOB_ID||after.settings?.tasks?.length!==desired.length||!desired.every(t=>{const a=after.settings.tasks.find(x=>x.task_key===t.task_key);return a&&a.notebook_task?.notebook_path===t.notebook_task.notebook_path&&a.notebook_task?.base_parameters?.ITEM===t.notebook_task.base_parameters.ITEM&&JSON.stringify((a.depends_on||[]).map(d=>d.task_key))===JSON.stringify((t.depends_on||[]).map(d=>d.task_key));}))return {status:'HOLD_VERIFY'};
  stage='live_status';const live=await queueStatus(api,registry,RUN_ID);
  return {status:'UPDATED',job_id:JOB_ID,run_id:RUN_ID,removed:REMOVED.length,remaining_tasks:desired.length,guard_verified:true,live_run_state:live.state,glm_state:live.tasks.find(t=>t.key==='acquire_001')?.state,active_graph_unchanged:true,guard_effect_on_pending_tasks:'not confirmed until task execution'};
 }catch(e){return {status:'HOLD_PRIORITY_UPDATE',stage,reason:/^Databricks (HTTP [0-9]{3}|OAuth HTTP [0-9]{3})$/.test(e.message)?e.message:'UNAVAILABLE'};}
}
