// Owner-authorized additional fixed GPU preflight, same immutable reviewed source.
// No caller-selected notebook, accelerator, workspace, or paid fallback.
export const A10_NAME='Vincent-Native-A10G-Preflight-168fc27';
export const A10_COMMIT='168fc27e8adf4ac7f3e3f72c9a499ea1bb1a88b9';
export const A10_PATH='notebooks/36_vincent_native_gpu_preflight';
export const A10_RUNNER='25bdd244-46f5-4d44-a661-d040d7624235';
export const A10_REPO='https://github.com/ahmednabeelshah/vincent-ai';
export const A10_TIMEOUT=1200;
export const A10_REQUEST='a10a10a10a10a10a10a10a10a10a1001';
export const A10_BUNDLE='160cba6bd56890819a20109853a587df5471006766b19e66c4825ceecbc9f1f4';
const id=x=>Number.isSafeInteger(x)&&x>0;
export function a10Settings(){
 return {name:A10_NAME,run_as:{service_principal_name:A10_RUNNER},git_source:{git_url:A10_REPO,git_provider:'gitHub',git_commit:A10_COMMIT},
 timeout_seconds:A10_TIMEOUT,max_concurrent_runs:1,queue:{enabled:false},environments:[{environment_key:'gpu',spec:{base_environment:'databricks_ai_v6'}}],
 tasks:[{task_key:'vincent',notebook_task:{source:'GIT',notebook_path:A10_PATH},compute:{hardware_accelerator:'GPU_1xA10'},environment_key:'gpu',timeout_seconds:A10_TIMEOUT,max_retries:0,retry_on_timeout:false,disable_auto_optimization:true}]};
}
export function a10JobOK(j){
 const s=j?.settings,t=s?.tasks?.[0],n=t?.notebook_task,g=s?.git_source,e=s?.environments?.[0];
 return !!(id(j?.job_id)&&j.run_as_user_name===A10_RUNNER&&s?.name===A10_NAME&&
 s.timeout_seconds===A10_TIMEOUT&&s.max_concurrent_runs===1&&s.queue?.enabled===false&&!s.schedule&&!s.trigger&&!s.continuous&&
 (!s.parameters||s.parameters.length===0)&&(!s.job_clusters||s.job_clusters.length===0)&&
 g?.git_url===A10_REPO&&g?.git_provider==='gitHub'&&g.git_commit===A10_COMMIT&&!g.git_branch&&!g.git_tag&&
 s.tasks?.length===1&&t.task_key==='vincent'&&t.timeout_seconds===A10_TIMEOUT&&t.max_retries===0&&t.retry_on_timeout!==true&&
 t.disable_auto_optimization===true&&t.environment_key==='gpu'&&t.compute?.hardware_accelerator==='GPU_1xA10'&&
 !t.existing_cluster_id&&!t.new_cluster&&!t.job_cluster_key&&(!t.libraries||t.libraries.length===0)&&(!t.depends_on||t.depends_on.length===0)&&
 n?.source==='GIT'&&n.notebook_path===A10_PATH&&(!n.base_parameters||Object.keys(n.base_parameters).length===0)&&
 s.environments?.length===1&&e.environment_key==='gpu'&&e.spec?.base_environment==='databricks_ai_v6'&&(!e.spec.dependencies||e.spec.dependencies.length===0));
}
