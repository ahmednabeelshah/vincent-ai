import test from 'node:test';
import assert from 'node:assert/strict';
import {secondWorkspace,discoverWorkspaces,workspaceInventory} from './workspace-inventory.mjs';
const primary='https://dbc-ab.cloud.databricks.com', host='https://dbc-cd.cloud.databricks.com';
const env={VINCENT_02_HOST:host,VINCENT_02_CLIENT_ID:'id',VINCENT_02_CLIENT_SECRET:'private'};
test('rejects same host, URL paths, credentials and non-Databricks hosts',()=>{
 for(const h of [primary,host+'/else','https://user@dbc-cd.cloud.databricks.com','https://evil.com'])
  assert.throws(()=>secondWorkspace({...env,VINCENT_02_HOST:h},primary));
});
test('isolates workspace profiles and only exposes bounded accelerator observations',async()=>{
 const r=await discoverWorkspaces(env,primary,()=>({listRecentRuns:async()=>({runs:[]})}),profile=>{
  assert.equal(profile.host,host);assert.equal(profile.secret,'private');
  return {listRecentRuns:async()=>({runs:[{state:{life_cycle_state:'RUNNING'},tasks:[{compute:{hardware_accelerator:'GPU_1xRTX6000'}}]}]})};
 });
 assert.deepEqual(r.existing.observed_accelerators,[]);
 assert.deepEqual(r.additional.observed_accelerators,['GPU_1xRTX6000']);
 assert.equal(r.additional.active_in_sample,1);
 assert.equal(r.additional.execution_enabled,false);
 assert.equal(r.additional.zero_cost_verified,false);
 assert.ok(!JSON.stringify(r).includes('private'));
 assert.throws(()=>workspaceInventory({runs:Array(26)}));
});
