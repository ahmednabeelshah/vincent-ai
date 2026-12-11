// Read-only diagnostic against the exact already-authorized run.
import {makeGeneralDatabricksTransport} from './general-databricks-transport.mjs';
const RUN_ID=685738115387835;
const states=new Set(['QUEUED','PENDING','RUNNING','TERMINATING','TERMINATED','SKIPPED','INTERNAL_ERROR','BLOCKED','WAITING_FOR_RETRY']);
export async function connectionProbe(env,apiFactory=makeGeneralDatabricksTransport){
 const api=apiFactory(env);
 const r=await api.getRun(RUN_ID);
 if(r?.run_id!==RUN_ID||!states.has(r.state?.life_cycle_state))throw Error('Invalid probe response');
 return {databricks_oauth_verified:true,secondary_run_read_verified:true,run_id:RUN_ID,state:r.state.life_cycle_state};
}
