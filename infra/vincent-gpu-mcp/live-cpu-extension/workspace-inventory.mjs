// Discovery is read-only. Historical accelerator requests do not establish quota or price.
export function secondWorkspace(env,primaryHost){
 const {VINCENT_02_HOST:host,VINCENT_02_CLIENT_ID:clientId,VINCENT_02_CLIENT_SECRET:secret}=env;
 if(!host&&!clientId&&!secret)return null;
 if(typeof host!=='string'||!/^https:\/\/dbc-[a-f0-9-]+\.cloud\.databricks\.com\/?$/.test(host)||
    host.replace(/\/$/,'')===primaryHost||!clientId||!secret)throw Error('Invalid second workspace configuration');
 return {host:host.replace(/\/$/,''),clientId,secret};
}
const active=new Set(['QUEUED','PENDING','RUNNING','TERMINATING','BLOCKED','WAITING_FOR_RETRY']);
export function workspaceInventory(response){
 const runs=response?.runs??[];
 if(!Array.isArray(runs)||runs.length>25)throw Error('Invalid workspace inventory');
 const accelerators=new Set();
 let activeVisible=0;
 for(const run of runs){
  if(active.has(run.state?.life_cycle_state))activeVisible++;
  for(const task of run.tasks??[]){
   const hardware=task.compute?.hardware_accelerator;
   if(typeof hardware==='string'&&/^GPU_[A-Za-z0-9_]{1,32}$/.test(hardware))accelerators.add(hardware);
  }
 }
 return {visibility:'verified',sampled_runs:runs.length,active_in_sample:activeVisible,
  more_runs_available:!!(response.has_more||response.next_page_token),
  observed_accelerators:[...accelerators].sort(),quota_verified:false,zero_cost_verified:false};
}
export async function discoverWorkspaces(env,primaryHost,primaryApi,secondaryApi){
 const inventory=async read=>{
  try{return workspaceInventory(await read());}catch(e){
   return {visibility:'blocked',reason:/^Databricks (?:OAuth )?HTTP \d{3}$/.test(e?.message??'')?e.message:'INVENTORY_UNAVAILABLE'};
  }
 };
 const primary=inventory(()=>primaryApi().listRecentRuns());
 let secondary;
 try{
  const profile=secondWorkspace(env,primaryHost);
  secondary=profile?inventory(()=>secondaryApi(profile).listRecentRuns()):{visibility:'unconfigured'};
 }catch{secondary={visibility:'configuration_invalid'};}
 const [first,second]=await Promise.all([primary,secondary]);
 return {existing:first,additional:{...second,execution_enabled:false,checkpoint_portability_verified:false}};
}
