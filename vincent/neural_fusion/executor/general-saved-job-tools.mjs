// General MCP tool surface for immutable, administrator-registered Databricks jobs.
// Deliberately accepts no notebook, path, cluster, parameters, or provider evidence.
const id=/^[a-f0-9]{32}$/;
const run=x=>Number.isSafeInteger(x)&&x>0;
const tools=Object.freeze([
 {name:'vincent_general_saved_workloads',description:'List server-registered saved workloads and their bounded execution classes.',inputSchema:{type:'object',properties:{},additionalProperties:false},annotations:{readOnlyHint:true}},
 {name:'vincent_general_saved_job_submit',description:'Submit one immutable, owner-authorized saved workload using its registered request ID.',inputSchema:{type:'object',properties:{request_id:{type:'string',pattern:'^[a-f0-9]{32}$'},workload_id:{type:'string',pattern:'^[a-z0-9][a-z0-9_-]{0,63}$'},timeout_seconds:{type:'integer',minimum:60,maximum:14400}},required:['request_id','workload_id','timeout_seconds'],additionalProperties:false},annotations:{readOnlyHint:false,destructiveHint:true,idempotentHint:true,openWorldHint:true}},
 {name:'vincent_general_saved_job_status',description:'Read the lifecycle state of a registered saved-job run.',inputSchema:{type:'object',properties:{workload_id:{type:'string',pattern:'^[a-z0-9][a-z0-9_-]{0,63}$'},run_id:{type:'integer',minimum:1,maximum:Number.MAX_SAFE_INTEGER}},required:['workload_id','run_id'],additionalProperties:false},annotations:{readOnlyHint:true}},
 {name:'vincent_general_saved_job_cancel',description:'Cancel only a registered saved-job run whose registration permits cancellation.',inputSchema:{type:'object',properties:{workload_id:{type:'string',pattern:'^[a-z0-9][a-z0-9_-]{0,63}$'},run_id:{type:'integer',minimum:1,maximum:Number.MAX_SAFE_INTEGER}},required:['workload_id','run_id'],additionalProperties:false},annotations:{readOnlyHint:false,destructiveHint:true,idempotentHint:true,openWorldHint:true}}
]);
const names=new Set(tools.map(t=>t.name));
const exact=(x,keys)=>!!x&&typeof x==='object'&&!Array.isArray(x)&&Object.keys(x).sort().join(',')===keys.slice().sort().join(',');
export const savedJobToolDefinitions=()=>tools;
export function isSavedJobTool(name){return names.has(name);}
export function validSavedJobToolArguments(name,a){
 if(name==='vincent_general_saved_workloads')return exact(a,[]);
 if(name==='vincent_general_saved_job_submit')return exact(a,['request_id','workload_id','timeout_seconds'])&&id.test(a.request_id??'')&&typeof a.workload_id==='string'&&Number.isSafeInteger(a.timeout_seconds)&&a.timeout_seconds>=60&&a.timeout_seconds<=14400;
 if(name==='vincent_general_saved_job_status'||name==='vincent_general_saved_job_cancel')return exact(a,['workload_id','run_id'])&&typeof a.workload_id==='string'&&run(a.run_id);
 return false;
}
export async function dispatchSavedJobTool(executor,name,args,authorization){
 if(!executor||!validSavedJobToolArguments(name,args))throw Error('Saved-job tool request denied');
 if(name==='vincent_general_saved_workloads')return {workloads:executor.listWorkloads()};
 if(name==='vincent_general_saved_job_submit')return executor.submit({workloadId:args.workload_id,requestId:args.request_id,timeoutSeconds:args.timeout_seconds},authorization);
 if(name==='vincent_general_saved_job_status')return executor.status({workloadId:args.workload_id,runId:args.run_id},authorization);
 if(name==='vincent_general_saved_job_cancel')return executor.cancel({workloadId:args.workload_id,runId:args.run_id},authorization);
 throw Error('Saved-job tool request denied');
}
